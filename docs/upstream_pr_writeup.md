# Fused CDNA3 (`gfx942`) MFMA FlashAttention for Conditioned Relative Bias and Per Token Sinks

This engineering note isolates the design of `sink_relbias_attn.hip` so other PyTorch and ROCm attention backends can reuse the zero atomic formulation directly.

## 1. The Profiling Bottleneck on MI300X

Instead of rotary positional embeddings, every `48` effective attention evaluations per training step in Inkling-2-Mini rely on two per token structures:

1. **Hidden state conditioned relative bias** (`RelativePositionBias`) computes per token bias tables `rel_logits` of shape `[B, H_q, S, rel_extent]` (`rel_extent = 1024`) and indexes them by relative offset `d = q - k`:
   ```python
   gather_index = relative_distance.clamp(0, rel_extent - 1).expand(B, H_q, S, S)
   position_bias = rel_logits.gather(-1, gather_index)
   ```
2. **Per token attention sinks** (`sink_proj`) concatenate an unmasked virtual logit `sinks[b, h_q, q]` (carrying zero value vector) onto softmax logits before normalization:
   ```python
   combined_logits = torch.cat([attn_weights, sinks], dim=-1).float()
   attn_probs = F.softmax(combined_logits, dim=-1)[..., :-1].to(query.dtype)
   ```

Profiling realistic `B=4, S=1024` AdamW steps on AMD Instinct MI300X under `torch.profiler` and `rocprofv3` showed that even with `torch.compile` enabled, Inductor leaves the gather backward path unfused: `_scatter_gather_elementwise_kernel` (`GatherBackward0` issuing `aten::scatter_add_`) consumed **`115.1 ms`** on `proxy_medium` and **`143.84 ms`** across `64` calls (**`2,247 us`** average per launch) on `proxy_small`. Because multiple `(q, k)` pairs exist inside `gather`, generic autograd backward serializes updates to `d_rel_logits` through global `atomicAdd` operations alongside `O(B * H * S^2)` HBM materialization of `position_bias` and `attn_weights`.

## 2. Mathematical Simplifications and `gfx942` Hardware Mapping

### Direct Index Inversion Makes `d_rel_logits` Atomic Free

When batch item `b`, query head `h`, and query position `q` are held fixed inside one tile row, the mapping between key index `k` and relative distance `d = q - k` is **strictly one to one** (`k = q - d`):

$$\frac{\partial L}{\partial \text{rel\_logits}[b, h, q, d]} = dS[b, h, q, q - d] \quad \text{if } 0 \le q - d \text{ and key } (q - d) \text{ is unmasked, else } 0.$$

Organizing the backward `dQ` pass row wise by `(b, h_q, q_tile)` ensures no two lanes ever touch the same entry of `d_rel_logits`. Each lane adds `rel_logits` directly from HBM into MFMA registers during forward and writes `dS` back cleanly to `d_rel_logits` in backward without atomics or `[B, H, Q, K]` intermediates.

### Sink Softmax Initialization and Gradient

A virtual key with logit `sink_q` and value vector `0` gives an unconditional online softmax starting state:

$$m_0 = \text{sink}_q, \qquad \ell_0 = 1.0, \qquad O_0 = \mathbf{0}.$$

Since $\ell_q \ge 1.0$ holds for every row, padding masks that hide all real keys for leading tokens cannot produce zero denominators or NaNs. Differentiating $P_{q, k} = e^{S_{q,k}} / (e^{\text{sink}_q} + \sum_j e^{S_{q,j}})$ with zero sink value derivative yields a two instruction closed form gradient inside `sink_relbias_bwd_prep_kernel`:

$$D_q = \sum_d dO_{q, d} \cdot O_{q, d}, \qquad \frac{\partial L}{\partial \text{sink}_q} = -e^{\text{sink}_q - LSE_q} \cdot D_q.$$

### Transpose Free CDNA3 MFMA Register Alignment

On CDNA3 (`wavefront64`, defining `col = lane & 15` and `grp = lane >> 4`), `__builtin_amdgcn_mfma_f32_16x16x16bf16_1k(A, B, C)` places operands in registers as follows:

* Operand `A` (`16 x 16`): `A[col, grp*4 + r]` (`r = 0..3`).
* Operand `B` (`16 x 16`): `B[grp*4 + r, col]` (equivalent to row major `MatB[n = col, k = grp*4 + r]`).
* Accumulator `D` (`16 x 16`): `D[grp*4 + r, col]` (`4` rows at fixed column `col` per lane).

Notice that Accumulator `D` shares the exact `(m = grp*4 + r, n = col)` coordinate map of **Operand `B`**. Computing transposed inner products eliminates every register and LDS matrix transpose:

1. **Forward (`sink_relbias_attn_fwd_kernel`)**: Computing $S^T = K @ Q^T$ (`A = K`, `B = Q`) places `S^T[k = grp*4 + r, q = col]` in exact Operand `B` order. Each lane owns one query token `q = col` for the full K/V loop, reads contiguous relative offsets `d, d-1, d-2, d-3` as `k` increments, reduces softmax across groups using just two shuffles (`__shfl_xor(..., 16)` and `__shfl_xor(..., 32)`), and converts $P^T$ to `bf16x4` directly for `O^T += V^T @ P^T`.
2. **Backward `dQ` (`sink_relbias_bwd_dq_kernel`)**: Computing $S^T = K @ Q^T$ and $dP^T = V @ dO^T$ leaves $dS^T = P^T \odot (dP^T - D_q)$ aligned as Operand `B` for `dQ^T += scale * K^T @ dS^T` while writing `d_rel_logits` directly with no atomics.
3. **Backward `dK, dV` (`sink_relbias_bwd_dkdv_kernel`)**: Computing $S = Q @ K^T$ and $dP = dO @ V^T$ leaves $P$ and $dS$ aligned as Operand `B` for `dV^T += dO^T @ P` and `dK^T += scale * Q^T @ dS`. Looping persistently across all GQA query heads `g = 0 .. (H_q / H_kv) - 1` keeps `dK` and `dV` in registers without atomic stores.
4. **LDS Union Budget**: Sharing LDS between input tiles and coalesced output flushes keeps shared memory at `17.4 KB` for `D = 128` (`9.2` to `9.5 KB` for `D = 64`) with zero register spilling (`scratch = 0` under `rocprofv3`: `bwd_dkdv` reports `vgpr=120, agpr=0, lds=9472`; `bwd_dq` reports `vgpr=92, agpr=4, lds=9216` at `D = 64`).

## 3. Measured MI300X Results

| Kernel Benchmark (Fwd + Bwd) | Eager (ms) | `torch.compile` (ms) | HIP (ms) | vs Eager | vs `torch.compile` | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `SinkRelBiasAttn (SWA=1024)` `4x24:8x1024x128` | 7.464 | 5.647 | **3.010** | **2.48x** | **1.88x** | **29.99 TFLOP/s** |
| `SinkRelBiasAttn (Full, R=1024)` `2x24:8x2048x128` | 17.588 | 14.079 | **4.548** | **3.87x** | **3.10x** | **39.68 TFLOP/s** |
| `SinkAttn Packed (Full, doc_ids)` `1x24:8x2048x128` | 8.753 | 6.663 | **3.215** | **2.72x** | **2.07x** | `O(S)` VRAM |
| `SinkAttn Packed (SWA, doc_ids)` `1x24:8x2048x128` | 8.771 | 6.640 | **2.098** | **4.18x** | **3.16x** | `O(S)` VRAM |
| `SoftcapCE BF16` `512x200058` | 3.581 | 0.846 | **0.336** | **10.67x** | **2.52x** | **1831.6 GB/s** |
| `DynamicShortConv1D` `2x2048x2304 H=8` | 2.149 | 0.684 | **0.334** | **6.43x** | **2.05x** | **285.6 GB/s** |
| `ShortConv1D Packed3D` `2x2048x2304 K=4` | 0.951 | 0.324 | **0.301** | **3.16x** | **1.08x** | **313.5 GB/s** |

Accumulating matrix products inside MFMA FP32 registers avoids intermediate BF16 truncation of attention weights and probabilities, matching a full FP32 attention oracle on the `26.4B` `Inkling-2-Mini` checkpoint (`min_cos_sim = 0.99844569` end to end, `min_cos_sim = 0.999363` across attention isolation, `100.00%` top 1 token agreement).

### Packed Sequence (`doc_ids`), Fused Softcap CE, and Dynamic Convolution Extensions

1. **Zero-Leakage `doc_ids` Attention Barriers (`sink_relbias_attn.hip`)**: Passing optional `[B, S]` int32 `doc_ids` allows packed multi-document sequences (`document_ids` / `cu_seqlens`) to stay on the CDNA3 MFMA fast path instead of materializing `[B, H, S, S]` masks and triggering `GatherBackward0`/`scatter_add_`. On a full `26.4B` `Inkling-2-Mini` multimodal packed LoRA training step (`B=1, S=2048`), this cut step latency from `1659.03 ms` (`1234 tok/s`, `98.94 GB`) to **`1192.73 ms` (`1717 tok/s`, `79.48 GB`)** — eliminating `233.6 ms` of `GatherBackward0`/`scatter_add_` and saving `19.46 GB` of HBM3. On `proxy_medium` multimodal + packed + MTP (`B=2, S=1024`), step time improved from `923.86 ms` (`79.98 GB`) to **`844.75 ms` (`62.78 GB`)**.
2. **Fused BF16 Softcap + Online Softmax + In-Place Backward (`softcap_ce.hip`)**: Operating directly on chunked `[M, V=200058]` BF16 GEMM outputs (`tanhf` softcapping + single-pass online softmax saving only `M`-length float32 `LSE` in forward, then overwriting BF16 logits in-place in backward) runs in **`0.336 ms`** per 512-token chunk (`2.52x` faster than `torch.compile`, `10.67x` faster than Eager) and speeds up full `[2048, 2304] -> 200058` chunked linear CE fwd+bwd from `49.51 ms` to `24.88 ms` while eliminating `[C, V]` FP32 logit buffers.
3. **Fused Head-Grouped Dynamic & 3D Packed Short Convolution (`fused_loop_ops.hip`)**: Streaming `[B, S, C]` with warp-shuffle reductions across channels per head eliminates `F.unfold` intermediates, achieving **`0.334 ms`** (`2.05x` faster than `torch.compile`, `6.43x` faster than Eager) for `DynamicShortConv1D` and **`0.301 ms`** (`1.08x` faster than `torch.compile`) for 3D packed `[B, S, K]` causal `ShortConv1D`.

## 4. Standalone API

[`sink_relbias_attn.hip`](../inkling2_rocm/kernels/csrc/sink_relbias_attn.hip) includes only `<hip/hip_runtime.h>` and [`common.cuh`](../inkling2_rocm/kernels/csrc/common.cuh), allowing direct integration into external training stacks through [`sink_relbias_attention`](../inkling2_rocm/kernels/__init__.py):

```python
from inkling2_rocm.kernels import sink_relbias_attention

attn_out = sink_relbias_attention(
    query,         # [B, H_q, S, D], bfloat16, D in {64, 128}
    key,           # [B, H_kv, S, D], bfloat16 (GQA supported)
    value,         # [B, H_kv, S, D], bfloat16
    rel_logits,    # Optional [B, H_q, S, R], bf16 or fp32 (read directly without gather)
    sinks,         # [B, H_q, S] or [B, H_q, S, 1], bf16 or fp32
    k_mask,        # Optional [B, S] key validity mask
    sliding_window,# int (SWA) or None (full causal)
    scaling,       # head_dim ** -0.5
    doc_ids=None,  # Optional [B, S] int document IDs (-1 for masked/padding tokens)
)
```
