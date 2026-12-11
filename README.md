# inkling2-rocm

Standalone PyTorch implementation and custom AMD ROCm HIP kernels (`gfx942`) providing single-GPU feature parity for Thinking Machines' [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`26.4B` multimodal looped MoE + DSpark MTP drafter) and [TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) (`1..5` variable loop passes) on a single **AMD Instinct MI300X** (`192 GB` HBM3, `5.3 TB/s` peak memory bandwidth).

Every model component, checkpoint loader, loss function, generation engine, and `gfx942` HIP kernel is written directly in readable PyTorch ([`inkling2_rocm/`](inkling2_rocm)) and standalone `<hip/hip_runtime.h>` device code ([`inkling2_rocm/kernels/csrc/`](inkling2_rocm/kernels/csrc)) without Megatron or multi-node distributed dependencies.

## What Is Included

* **Multimodal Vision Backbone & Projector ([vision.py](inkling2_rocm/vision.py))**: Exact dynamic-resolution `Inkling2ImageProcessor` (checkerboard RGBA alpha compositing, aspect-preserving grids), `Inkling2MultimodalProcessor` (Inkling-2 chat template and tool schema formatting), and `23`-layer ViT (`2D` axial RoPE, LayerScale, varlen `cu_seqlens` attention, `2x2` spatial merger MLP) integrated into `Inkling2LoopModel` and `Inkling2LoopForConditionalGeneration`.
* **Looped MoE Text Decoder & Variable-Loop Passes ([model.py](inkling2_rocm/model.py))**: `24` physical layers executing middle core `[6, 18)` across configurable `num_loop_passes` (`3` passes / `48` effective layers default; `1..5` passes / `24..72` effective layers for `TML-d24-varloop-research`), zero-leakage packed sequence execution (`document_ids` / `cu_seqlens`), Block/Message Attention Residuals, hybrid sliding-window/full attention with `4`-tap static & dynamic short convolutions, conditioned RelBias + attention sinks, and `grouped_mm` top-8 MoE routing.
* **DSpark Speculative Drafter ([dspark.py](inkling2_rocm/dspark.py))**: Native `317.90M`-parameter `mtp.safetensors` implementation with DFlare layer-tap softmax mixing (`[5, 23, 41, 48]`), `3`-layer half-split `neox` RoPE block-causal transformer, rank-`256` recurrent `Inkling2MarkovHead` with folded embeddings, incremental `DSparkKVCache`, and joint `forward_train`.
* **Stateful Generation Engine ([generate.py](inkling2_rocm/generate.py))**: Autoregressive and Block-`8` DSpark speculative decoding (`generate`, `generate_chat`, `Inkling2GenerationCache`) maintaining exact sliding/full KV caches and rolling `4`-tap conv states across all `48` decoder visits.
* **Chunked Softcap Cross-Entropy & Quantized LoRA/QAT ([loss.py](inkling2_rocm/loss.py), [checkpoint.py](inkling2_rocm/checkpoint.py), [lora.py](inkling2_rocm/lora.py))**: Memory-efficient `SoftcappedLinearCrossEntropyFunction` eliminating full `[N, V]` logit allocations (`V = 200,058`), native NVFP4/MXFP8 deserialization + STE fake quantization, and selective multimodal LoRA adapter injection + merging.
* **Custom `gfx942` HIP Kernels ([kernels/csrc/](inkling2_rocm/kernels/csrc))**: Pure `<hip/hip_runtime.h>` forward/backward kernels compiling cleanly on PyTorch ROCm wheels (`sink_relbias_attn.hip` with packed `doc_ids`, `softcap_ce.hip`, `fused_loop_ops.hip` with `short_conv1d` 3D packed masks & `dynamic_short_conv1d`, and `quant_ste_ops.hip`).

> **Scope note:** Single-GPU MI300X parity is complete across vision, text, MTP/DSpark, packed training, QAT, LoRA, variable-loop passes, and speculative inference; multi-GPU distributed parallelism (EP/CP/FSDP2) is intentionally out of scope for single-node MI300X workflows. See [docs/architecture.md](docs/architecture.md) for full details.

## MI300X Kernel and System Benchmarks

### Custom `gfx942` HIP Kernels vs. PyTorch Eager and `torch.compile`

Measured on AMD Instinct MI300X VF (`bfloat16`) via [`scripts/bench_kernels.py`](scripts/bench_kernels.py) (`runs/bench_kernels.json`) comparing median GPU event latency across all `15` operator configurations against both Eager PyTorch and `torch.compile`:

| Kernel and Shape | Eager (ms) | `torch.compile` (ms) | HIP (ms) | vs Eager | vs `torch.compile` | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `SinkRelBiasAttn (SWA)` `4x24:8x1024x128` (Fwd+Bwd) | 7.464 | 5.647 | **3.010** | **2.48x** | **1.88x** | `186.7 GB/s` \| **29.99 TFLOP/s** |
| `SinkRelBiasAttn (Full)` `2x24:8x2048x128` (Fwd+Bwd) | 17.588 | 14.079 | **4.548** | **3.87x** | **3.10x** | `123.6 GB/s` \| **39.68 TFLOP/s** |
| `SinkAttn Packed (Full, doc_ids)` `1x24:8x2048x128` | 8.753 | 6.663 | **3.215** | **2.72x** | **2.07x** | `87.4 GB/s` (`O(S)` VRAM) |
| `SinkAttn Packed (SWA, doc_ids)` `1x24:8x2048x128` | 8.771 | 6.640 | **2.098** | **4.18x** | **3.16x** | `133.9 GB/s` (`O(S)` VRAM) |
| `SoftcapCE BF16` `512x200058` (Fwd+Bwd) | 3.581 | 0.846 | **0.336** | **10.67x** | **2.52x** | `1831.6 GB/s` (`34.6%`) |
| `SoftcappedSwiGLU` `8192x1152` (Fwd+Bwd) | 0.590 | 0.155 | **0.088** | **6.69x** | **1.76x** | `1712.0 GB/s` (`32.3%`) |
| `BlockAttnRes` `4x1024 M=4 D=2304` (Fwd+Bwd) | 1.934 | 0.726 | **0.563** | **3.43x** | **1.29x** | `804.6 GB/s` (`15.2%`) |
| `MsgAttnRes Q=2` `4x1024 M=3 D=2304` (Fwd+Bwd) | 1.980 | 1.276 | **0.570** | **3.47x** | **2.24x** | `794.8 GB/s` (`15.0%`) |
| `ShortConv1D` `4x1024x1024 K=3` (Fwd+Bwd) | 0.926 | 0.813 | **0.209** | **4.42x** | **3.88x** | `200.3 GB/s` (`3.8%`) |
| `ShortConv1D` `4x1024x2304 K=3` (Fwd+Bwd) | 1.763 | 1.329 | **0.235** | **7.49x** | **5.65x** | `401.0 GB/s` (`7.6%`) |
| `ShortConv1D Packed3D` `2x2048x2304 K=4` (Fwd+Bwd) | 0.951 | 0.324 | **0.301** | **3.16x** | **1.08x** | `313.5 GB/s` (`5.9%`) |
| `DynamicShortConv1D` `2x2048x2304 H=8` (Fwd+Bwd) | 2.149 | 0.684 | **0.334** | **6.43x** | **2.05x** | `285.6 GB/s` (`5.4%`) |
| `NVFP4 Dequant` `128x2304x1152` (Fwd) | 4.562 | 0.451 | **0.419** | **10.88x** | **1.07x** | `2075.5 GB/s` (`39.2%`) |
| `NVFP4 STE FakeQuant` `128x2304x1152` (Fwd) | 70.404 | Inductor crash | **0.947** | **74.37x** | N/A | `2153.1 GB/s` (`40.6%`) |
| `MXFP8 STE FakeQuant` `128x2304x1152` (Fwd) | 7.343 | 0.810 | **0.684** | **10.73x** | **1.18x** | `1986.5 GB/s` (`37.5%`) |

![Custom gfx942 HIP kernel speedups and MI300X HBM utilization](assets/kernel_speedups.png)

Adding packed `doc_ids` document barriers to `sink_relbias_attn.hip`, `3D` packed masks + `dynamic_short_conv1d` to `fused_loop_ops.hip`, and fused BF16 chunked cross-entropy (`softcap_ce.hip`) eliminates `GatherBackward0`/`scatter_add_` (`233.6 ms` across `48` attention calls), softmax materialization (`52.7 ms`), and `[C, V]` FP32 logit buffers in packed multimodal training. See [docs/upstream_pr_writeup.md](docs/upstream_pr_writeup.md) for the kernel formulation.

### Full Step Optimization & Chunked Softcap CE Memory Scaling

Measured via [`scripts/profile_step.py`](scripts/profile_step.py) before and after packed/CE kernel extensions, plus chunked loss memory scaling across sequence lengths (`proxy_medium`, `B=2`, packed `document_ids`):

| Workload | Before (ms / tok/s / VRAM) | After Step-6 Extensions | Net Gain |
| --- | --- | --- | --- |
| `26.4B` `inkling2_mini` MM + Packed + LoRA (`B=1, S=2048`) | `1659.03 ms` / `1234 tok/s` / `98.94 GB` | **`1192.73 ms` / `1717 tok/s` / `79.48 GB`** | **`1.39x` faster (`-19.46 GB`)** |
| `4.5B` `proxy_medium` MM + Packed + MTP (`B=2, S=1024`) | `923.86 ms` / `2217 tok/s` / `79.98 GB` | **`844.75 ms` / `2424 tok/s` / `62.78 GB`** | **`1.09x` faster (`-17.20 GB`)** |
| `proxy_medium` Packed `S=4096` (`chunked=True` vs `False`) | `1664.81 ms` / `4921 tok/s` / `116.42 GB` | **`1646.94 ms` / `4974 tok/s` / `109.89 GB`** | **`-6.53 GB` VRAM & faster** |

![Packed multimodal step latency optimization and chunked softcap CE memory scaling](assets/e2e_step_speedup.png)

## Experimental Validation on MI300X

### 1. Official Checkpoint Parity (`scripts/verify_parity.py --all --use-hip`)

* **Text Decoder (`thinkingmachines/Inkling-2-Mini`, `36` nonpadded tokens)**: PyTorch Eager & Grouped MM vs HF Eager achieves `max_abs_diff = 0.000000`, `min_cos_sim = 0.99999082`, `top1_agree = 100.00%`; Custom HIP + Grouped MM vs FP32 Attn Oracle achieves **`min_cos_sim = 0.99844569`** (`top1_agree = 100.00%`) and `100.00%` top-1 agreement vs HF Auto BF16.
* **Multimodal Vision + Decoder (`thinkingmachines/Inkling-2-Mini`)**:
  * Prompt 0 (`seq_len=42`, `vis_tokens=18`): `vision_min_cos = 0.999883`, `text_min_cos = 0.997971`, `last_tok_cos = 1.000003`, `last_tok_top1_eq = True`.
  * Prompt 1 (`seq_len=59`, `vis_tokens=33`): `vision_min_cos = 0.999435`, `text_min_cos = 0.990707`, `last_tok_cos = 0.999791`, `last_tok_top1_eq = True`.
* **Variable-Loop Depth (`thinkingmachines/TML-d24-varloop-research`, passes `1..5`)**: Exact `100%` (`top1_eq = True`) next-token parity across every loop depth (`1` pass / `24L`: `last_cos = 0.999609`; `2` / `36L`: `0.999753`; `3` / `48L`: `0.999840`; `4` / `60L`: `0.999615`; `5` / `72L`: `0.999749`).

### 2. Real `26.4B` Multimodal ChartQA LoRA Fine-Tuning & DSpark Speculative Speedups

* **ChartQA LoRA + Projector Fine-Tune (`scripts/finetune_real.py --multimodal --hip`)**: Loaded full `26.72B` multimodal + DSpark checkpoint (`53.60 GB` base weights), trained rank-`16` LoRA across `271` multimodal/decoder projections plus co-trained `merger.` projector weights (`42.38M` trainable, `0.159%`) on packed `HuggingFaceM4/ChartQA` pairs (`document_ids`, `use_chunked_loss=True`, loop + layer checkpointing). Loss converged smoothly from **`5.1638` to `0.1024`** in `30` steps at **`267 tok/s`** and **`54.84 GB` peak VRAM**. On held-out validation ChartQA `[Val 2]` (`"What does the blue line represent?"`, ground truth `"Not too much/not at all"`), output sharpened from an incomplete long thought to exact `"Not too much/not at all"`.
* **DSpark Speculative Decoding (`scripts/bench_generate.py`)**: Using real `mtp.safetensors` weights (`Block-8`, `7` drafted tokens per verify pass):
  * **Text** (`prefill=30`, `64` tok): AR `5.74 tok/s` (`22.12 MB` KV) -> **DSpark `11.07 tok/s` (`1.93x`**, `mean_acc = 1.37/7`, `19.6%` accept, `64/64` exact greedy match).
  * **Code** (`prefill=40`, `64` tok): AR `5.75 tok/s` (`24.08 MB` KV) -> **DSpark `9.58 tok/s` (`1.67x`**, `mean_acc = 1.03/7`, `14.8%` accept, `36/64` greedy prefix match).
  * **Multimodal ChartQA** (`prefill=196`, `64` tok): AR `5.82 tok/s` (`54.76 MB` KV) -> **DSpark `11.86 tok/s` (`2.04x`**, `mean_acc = 1.64/7`, `23.4%` accept, `64/64` exact greedy match).

![26.4B multimodal ChartQA LoRA SFT convergence and DSpark speculative decoding speedup](assets/multimodal_finetune_and_dspark.png)

### 3. Scratch Multimodal + MTP Pretraining & Variable-Loop Decode Scaling

* **Joint Multimodal + Packed + DSpark MTP Smoke Run (`scripts/train_proxy.py --preset proxy_small --multimodal --mtp --hip`)**: Training `proxy_small` (`1.31B` total params including multimodal ViT and DSpark head, `32` effective decoder layers, `V = 200,058`) on packed `HuggingFaceM4/ChartQA` sequences for `45` steps converged cleanly without NaNs: LM loss dropped from `12.3704` to **`0.7749`** (`InitLoss = 11.4816 -> FinalLoss = 1.9449`) and DSpark MTP loss dropped from `12.6601` to **`0.5545`** at **`409 tok/s`** and **`13.22 GB` peak VRAM**.
* **Runtime Depth Scaling (`TML-d24-varloop-research`)**: Stateful cached decoding across `1..5` passes transitions smoothly from **`13.29 tok/s` (`9.09 MB` cache, `20 SWA / 4 full` at `24L`)** to `7.94 tok/s` (`36L`), `5.67 tok/s` (`48L`), `4.38 tok/s` (`60L`), and **`3.63 tok/s` (`27.28 MB` cache, `60 SWA / 12 full` at `72L`)**.

![Scratch proxy multimodal + MTP smoke run and TML-d24-varloop decode scaling](assets/proxy_mm_mtp_and_varloop.png)

## Reproducing Results

### Installation

```bash
git clone https://github.com/tasmaikeni13/inkling2-rocm.git
cd inkling2-rocm
pip install -e . --no-deps --no-build-isolation
```

HIP kernels under [`inkling2_rocm/kernels/csrc/`](inkling2_rocm/kernels/csrc) compile on first use when `enable_hip_kernels()` is called, staging files in `~/.cache/inkling2_rocm/hip_build/` so `git status` remains clean.

### Commands

```bash
# Run the full GPU & CPU parity test suite
pytest -v tests/

# Benchmark all 15 gfx942 HIP kernel configurations vs PyTorch Eager & torch.compile
python scripts/bench_kernels.py --out-json runs/bench_kernels.json

# Verify forward logit parity across text, multimodal ViT+decoder, and TML-d24-varloop passes 1..5
python scripts/verify_parity.py --all --use-hip

# Profile multimodal + packed + MTP or 26.4B packed LoRA training steps
python scripts/profile_step.py --preset proxy_medium --batch-size 2 --seq-len 1024 --multimodal --packed --mtp --hip --optimizer adamw
python scripts/profile_step.py --preset inkling2_mini --batch-size 1 --seq-len 2048 --multimodal --packed --lora --loop-ckpt --hip --optimizer adamw

# Benchmark AR vs DSpark speculative decoding & TML-d24-varloop pass scaling
python scripts/bench_generate.py --out-json runs/bench_generate.json

# Fine-tune real 26.4B Inkling-2-Mini on ChartQA (multimodal packed LoRA + merger projector)
python scripts/finetune_real.py --multimodal --hip --steps 30 --train-samples 120 --docs-per-step 4 --lr 8e-5 --out-json runs/finetune_multimodal_26b.json

# Train a proxy multimodal + DSpark MTP model from scratch on MI300X
python scripts/train_proxy.py --preset proxy_small --multimodal --mtp --hip --steps 45 --lr 4e-4 --out-json runs/train_proxy_mm_mtp.json

# Regenerate all benchmark, profiling, fine-tuning, and speculative decoding figures in assets/
python scripts/make_plots.py --scratch-dir runs --assets-dir assets
```

## License

Released under the Apache 2.0 license. See [LICENSE](LICENSE) for full terms.
