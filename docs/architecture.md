# Inkling-2-Mini Architecture and Single MI300X Scope

This document describes the complete single-GPU architecture, module layout, and `gfx942` HIP kernel stack implemented in `inkling2-rocm` for Thinking Machines' [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and variable-loop [`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research).

## Scope Boundary

`inkling2-rocm` implements full single-GPU training, profiling, fine-tuning, and speculative inference parity on a single **AMD Instinct MI300X** (`gfx942`, `192 GB` HBM3) in readable standalone PyTorch:

* **Included**:
  * **Multimodal Vision Backbone & Projector ([vision.py](../inkling2_rocm/vision.py))**: Dynamic-resolution image processor (`Inkling2ImageProcessor` + `Inkling2MultimodalProcessor` with RGBA checkerboard alpha compositing and Inkling-2 chat template), `23`-layer ViT encoder with `2D` axial RoPE, LayerScale, bidirectional varlen `cu_seqlens` self-attention (`Inkling2VisionModel`), and parameter-free `2x2` spatial merger + `2`-layer bias-free GELU projector (`Inkling2VisionMerger`), exposed through `Inkling2LoopModel` and `Inkling2LoopForConditionalGeneration`.
  * **Looped MoE Text Decoder & Variable-Loop Inference ([model.py](../inkling2_rocm/model.py))**: Full `24`-physical-layer / `48`-effective-layer looped decoder (`Inkling2LoopTextModel` and `Inkling2LoopForCausalLM`), dynamic runtime `num_loop_passes` override (`TML-d24-varloop-research` passes `1..5` spanning `24..72` effective layers), zero-leakage packed sequence support (`document_ids` / `cu_seqlens`), NVFP4 and MXFP8 weight unpacking + STE fake quantization (`checkpoint.py`), `grouped_mm` / sorted MoE routing, and selectively freeze/unfreeze multimodal LoRA adapters (`lora.py`).
  * **Chunked Softcapped Linear Cross-Entropy ([loss.py](../inkling2_rocm/loss.py))**: Exact chunk-tiled `SoftcappedLinearCrossEntropyFunction` avoiding `[B, S, V]` logit tensor materialization (`V = 200,058`), backed by custom BF16 single-pass online softmax forward and in-place backward HIP kernels (`softcap_ce.hip`).
  * **DSpark / Multi-Token Prediction Drafter ([dspark.py](../inkling2_rocm/dspark.py))**: Complete standalone `317.90M`-parameter `mtp.safetensors` drafter (`Inkling2DSparkModel`), including DFlare softmax-weighted depth fusion across tapped target layers (`target_layer_ids = [5, 23, 41, 48]`), `3`-layer half-split `neox` RoPE block-causal draft transformer, `rank = 256` recurrent `Inkling2MarkovHead` with folded `U` lookup projection, incremental `DSparkKVCache`, and differentiable `forward_train`.
  * **Stateful Generation Engine ([generate.py](../inkling2_rocm/generate.py))**: Autoregressive and DSpark Block-`8` (`7`-draft-token) speculative decoding (`Inkling2GenerationCache`) maintaining per-visit KV caches (`sliding_attention` ring-cropped vs `full_attention`) and `4`-tap rolling static + dynamic conv state buffers across `48` decoder visits, plus `generate_chat` for multimodal inputs.
  * **Custom `gfx942` HIP Kernels ([inkling2_rocm/kernels/](../inkling2_rocm/kernels/))**: Pure `<hip/hip_runtime.h>` forward/backward extensions compiled on demand without system Thrust headers.
* **Excluded (multi-GPU only)**: Cross-node / multi-GPU Expert Parallelism (EP), Context Parallelism (CP), and FSDP2 sharding. All target workloads fit directly within MI300X's `192 GB` HBM3 memory on a single GPU.

## Component Specifications (`thinkingmachines/Inkling-2-Mini`)

### 1. Dynamic-Resolution Vision Encoder (`Inkling2VisionConfig`)

* **Geometry**: `num_hidden_layers = 23`, `hidden_size = 1024`, `num_attention_heads = 16`, `head_dim = 64`, `mlp_ratio = 4.0` (`intermediate_size = 4096`), `patch_size = 20`, `spatial_merge_size = 2` (`40x40` pixel grid unit), `posemb_grid_size = 32`.
* **Position & Conditioning**: Bilinear `align_corners=False` interpolated 2D position embeddings added to linear patch projections, `[CLS]` token prepended per image, per-image `2D` axial RoPE (`rope_theta = 10000.0`) with width-before-height frequency ordering, and residual LayerScale (`lambda_1, lambda_2`, `layer_scale_init_value = 0.1`).
* **Projector**: Spatial `2x2` merge reshapes `[4 * 1024 = 4096]` visual patches into two bias-free GELU projections (`4096 -> 4096 -> 2304`), scattering into `<|unused_200054|>` (`image_token_id = 200054`) slots inside `Inkling2LoopModel`.

### 2. Looped MoE Text Decoder (`Inkling2LoopConfig`)

* **Physical Depth & Looped Core**: `num_hidden_layers = 24`, split into prefix `[0, 6)`, recurrent core `[6, 18)`, and suffix `[18, 24)`. Core passes default to `loop_num_passes = 3` (`48` effective passes) and support dynamic per-call `num_loop_passes` overrides (`1..5` passes / `24..72` effective layers for `TML-d24-varloop-research`) alongside `loop_checkpointing` and `layer_checkpointing`.
* **Hybrid Sliding-Window & Full Attention Without RoPE**: Layers `(5, 11, 17, 23)` run global causal attention (`hybrid`) with input-dependent `DynamicShortConvolution` on K/V and `LogScale` beyond `log_scaling_n_floor = 8192`; remaining layers run sliding-window attention (`hybrid_sliding`, `sliding_window_size = 1024`) with static `ShortConvolution` (`conv_kernel_size = 4`, residual scaling `1 / sqrt(k + 1)`). GQA pairs `24` query heads with `8` KV heads at `head_dim = 128`, conditioned relative bias (`d_rel = 16`, `rel_extent = 1024`), virtual sink logits (`sink_proj: H -> H_q`), and `sigmoid(gate_proj(x))` output gating.
* **Depth Residuals & Sparse MoE**: Block boundaries (`n_layers_per_attn_res_block = 6`) feed FP32 RMS-normalized `BlockAttentionResidual` and pass-to-pass `MessageAttentionResidual` (`rank = 64` `MessageGate`). Each MoE layer routes over `128` experts (`top_k = 8`, `moe_intermediate_size = 1152`) via FP32 sigmoid gating adjusted post-step with `e_score_correction_bias` (`route_scale = 8.0`), executing `SoftcappedSwiGLU` (`mlp_gate_softcap = 4.0`, `mlp_up_softcap = 25.0`). Layers `0..19` store **NVFP4** weights (`uint8` nibbles + `float8_e4m3fn` scales + FP32 `amax / 2688.0`); layers `20..23` store **MXFP8** weights (`float8_e4m3fn` + `uint8` `ue8m0` exponents).

### 3. DSpark Speculative Drafter (`Inkling2DSparkConfig`)

* **Architecture**: `num_hidden_layers = 3` (`hidden_size = 2304`, `24:8` GQA `head_dim = 128`, `intermediate_size = 9216`, local SWA layers `[0, 2]` with `sliding_window_size = 1024`, global layer `[1]`, half-split `neox` RoPE `rope_theta = 1000000.0`), `block_size = 8` (`7` speculative tokens per draft step), `target_layer_ids = [5, 23, 41, 48]`.
* **DFlare & Recurrent Markov Head**: Learned `softmax(fuse_weight)` blends tapped hidden states before `DraftRMSNorm` per layer. Outputs feed `Inkling2MarkovHead` (`markov_rank = 256` gated recurrence initialized from DFlare row `3`, predicting tokens autoregressively within the `8`-token draft window via pre-folded low-rank embedding factors against `lm_head.weight` with `30.0` softcapping).

## Custom `gfx942` HIP Kernels (`inkling2_rocm/kernels/`)

Each `.hip` translation unit includes only `<hip/hip_runtime.h>` and [`common.cuh`](../inkling2_rocm/kernels/csrc/common.cuh), separating device kernels cleanly from pybind11 host wrappers in [`bindings.cpp`](../inkling2_rocm/kernels/csrc/bindings.cpp). Every operator falls back automatically to pure PyTorch on CPU.

| Source File | Forward and Backward Kernels | Purpose on MI300X |
| --- | --- | --- |
| `csrc/sink_relbias_attn.hip` | `sink_relbias_attn_fwd_kernel`, `bwd_prep_kernel`, `bwd_dq_kernel`, `bwd_dkdv_kernel` | CDNA3 `16x16x16` MFMA FlashAttention reading `rel_logits` on the fly with zero-atomic `d_rel_logits`, virtual sinks, and optional `[B, S]` int32 `doc_ids` barriers for packed sequences in O(`S`) memory. |
| `csrc/softcap_ce.hip` | `softcap_ce_fwd_bf16_kernel`, `softcap_ce_bwd_inplace_bf16_kernel` | Vectorized `uint4` (`8` BF16/load) `tanhf` softcap + single-pass online softmax saving `[M]` FP32 `LSE` (`4B/tok`), followed by in-place BF16 backward overwriting GEMM logit chunks without FP32 logit buffers. |
| `csrc/fused_loop_ops.hip` | `softcapped_swiglu_{fwd,bwd}`, `block_attn_res_{fwd,bwd}`, `short_conv1d_{fwd,bwd}`, `dynamic_short_conv1d_{fwd,bwd}` | Fused gated activations, LDS/register depth attention residuals, `2D`/`3D` (`[B, S, K]` packed) causal `short_conv1d`, and head-grouped warp-reduced `dynamic_short_conv1d` without `F.unfold` intermediates. |
| `csrc/quant_ste_ops.hip` | `nvfp4_dequant`, `nvfp4_ste_fake_quant`, `mxfp8_ste_fake_quant` | Wavefront64 register-shuffle NVFP4 and MXFP8 dequantization and straight-through fake quantization without `argmin` scratch buffers or Inductor compiler crashes. |
