# Inkling-2-Mini Architecture and Single MI300X Scope

This document describes the architectural boundaries and tensor conventions implemented in `inkling2-rocm` for Thinking Machines' `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`) checkpoint.

## Scope Boundary

`inkling2-rocm` focuses on training, profiling, and fine tuning the **text decoder** on a single AMD Instinct MI300X (`gfx942`) GPU without Megatron or distributed launch orchestration:

* **Included**: The `24` physical layer (`48` effective layers per token) looped MoE text decoder (`Inkling2LoopTextModel` and `Inkling2LoopForCausalLM`), NVFP4 and MXFP8 weight unpacking plus straight through fake quantization (`checkpoint.py`), `grouped_mm` and sorted MoE routing, custom `gfx942` HIP kernels (`inkling2_rocm/kernels/`), LoRA adapter injection (`lora.py`), and packed streaming FineWeb pretraining.
* **Excluded by design**: The vision backbone (`model.visual.*`) and speculative Multi Token Prediction head (`mtp.safetensors`). When `load_inkling2_checkpoint` loads the official checkpoint, vision keys are ignored cleanly while every text parameter maps directly with verified shape and logit parity against Hugging Face `transformers`.

## Text Decoder Specification (`thinkingmachines/Inkling-2-Mini`)

All default hyperparameters inside [`Inkling2LoopConfig`](../inkling2_rocm/config.py) match the official text checkpoint (`26.07B` active BF16 text decoder parameters within `26.4B` total weights):

1. **Physical Depth and Looped Core**
   * `num_hidden_layers = 24`, split into prefix `[0, 6)`, recurrent core `[6, 18)`, and suffix `[18, 24)`.
   * Core layers repeat `loop_num_passes = 3` times, yielding `24 + (3 - 1) * 12 = 48` effective decoder passes per token.
   * Both `loop_num_passes` and activation checkpointing (`loop_checkpointing` and `layer_checkpointing`) can be toggled cleanly per experiment.

2. **Hybrid Sliding Window and Full Attention Without RoPE**
   * Every 6th layer (`5, 11, 17, 23`) runs global causal attention (`hybrid`) with input dependent `DynamicShortConvolution` on keys and values plus `LogScale` beyond context floor `log_scaling_n_floor = 8192`. All other layers run sliding window attention (`hybrid_sliding`, `sliding_window_size = 1024`) with static causal `ShortConvolution` (`conv_kernel_size = 4`, residual scaling `1 / sqrt(k + 1)`).
   * Grouped Query Attention pairs `num_attention_heads = 24` query heads with `num_key_value_heads = 8` KV heads at `head_dim = 128`.
   * Rotary embeddings are replaced by three components: **hidden state conditioned relative bias** (`RelativePositionBias`, `d_rel = 16`, `rel_extent = 1024`) indexed by distance `q minus k`; **per token attention sinks** (`sink_proj: H -> H_q`) appended before softmax with zero value row; and **gated output projections** (`sigmoid(gate_proj(x)) * attn_out`).

3. **Block Attention Residuals and Message Routing Across Loop Passes**
   * At every `n_layers_per_attn_res_block = 6` boundary, the decoder appends a block state summary into `block_states`. Both `attention_input` (`1` query on sliding layers, `3` separate Q/K/V queries on global layers) and `mlp_input` (`1` query) compute RMS normalized depth softmax in FP32 (`BlockAttentionResidual`).
   * Beginning on loop pass `2`, `MessageAttentionResidual` retrieves `4` depth attended vectors (`Q, K, V, MLP`) from the preceding pass's history, injecting each through a bottleneck gated update (`rank = 64`, `MessageGate`).

4. **Mixed Precision Sparse Mixture of Experts**
   * Every layer distributes tokens over `n_routed_experts = 128` experts (`top_k = 8`, `moe_intermediate_size = 1152`) using auxiliary loss free FP32 sigmoid gating adjusted post step via `e_score_correction_bias` (`route_scale = 8.0`).
   * Expert MLPs evaluate `SoftcappedSwiGLU` in FP32 (`mlp_gate_softcap = 4.0`, `mlp_up_softcap = 25.0`).
   * Released weights mix formats across depth: layers `0` through `19` store **NVFP4** (E2M1 pairs packed in `uint8`, per `16` column `float8_e4m3fn` scales, and FP32 `amax / 2688.0`), while layers `20` through `23` store **MXFP8** (`float8_e4m3fn` weights plus per `32` column `uint8` `ue8m0` exponents). Checkpoint `w13_weight` rows are deinterleaved into contiguous `(gate, up)` slabs upon load.

## Custom `gfx942` HIP Kernels (`inkling2_rocm/kernels/`)

Each `.hip` translation unit includes only `<hip/hip_runtime.h>` and [`common.cuh`](../inkling2_rocm/kernels/csrc/common.cuh), separating device kernels cleanly from PyTorch pybind11 host wrappers in [`bindings.cpp`](../inkling2_rocm/kernels/csrc/bindings.cpp). All operators fall back automatically to pure PyTorch on CPU.

| Source File | Forward and Backward Kernels | Purpose on MI300X |
| --- | --- | --- |
| `csrc/sink_relbias_attn.hip` | `sink_relbias_attn_fwd_kernel`, `bwd_prep_kernel`, `bwd_dq_kernel`, `bwd_dkdv_kernel` | Replaces quadratic bias materialization and `GatherBackward0` `scatter_add_` atomics using CDNA3 MFMA `16x16x16` and direct zero atomic `d_rel_logits` stores. |
| `csrc/fused_loop_ops.hip` | `softcapped_swiglu_{fwd,bwd}`, `block_attn_res_{fwd,bwd}`, `short_conv1d_{fwd,bwd}` | Removes elementwise launch overhead, eliminates intermediate `torch.cat` copies across depth residuals, and convolves `[B, S, C]` tensors without channel transposes. |
| `csrc/quant_ste_ops.hip` | `nvfp4_dequant`, `nvfp4_ste_fake_quant`, `mxfp8_ste_fake_quant` | Evaluates NVFP4 and MXFP8 straight through fake quantization in wavefront64 registers without `argmin` scratch buffers or Inductor compile failures. |
