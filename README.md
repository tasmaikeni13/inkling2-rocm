# inkling2-rocm

Standalone PyTorch modules and custom AMD ROCm HIP kernels (`gfx942`) for training, profiling, and fine tuning Thinking Machines' [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) looped MoE text decoder on a single **AMD Instinct MI300X** GPU (`192 GB` HBM3, `5.3 TB/s` peak memory bandwidth).

The codebase skips Megatron and custom cluster launch scaffolding in favor of direct, readable PyTorch ([`inkling2_rocm/model.py`](inkling2_rocm/model.py)) paired with standalone HIP C++ kernels ([`inkling2_rocm/kernels/csrc/`](inkling2_rocm/kernels/csrc)) that compile without system Thrust headers inside PyTorch ROCm wheel environments. Every layer, checkpoint loader path, and kernel math choice is documented in place so contributors can read the model and device code side by side.

## What Is Included

* **Looped MoE text decoder**: Full `24` physical layer implementation in [model.py](inkling2_rocm/model.py) executing a `12` layer middle core `[6, 18)` across `3` recurrent passes (`48` effective layers per token), complete with Block Attention Residuals, cross pass Message Gates, hybrid sliding window and full causal attention, hidden state conditioned relative bias, and auxiliary loss free expert routing.
* **Mixed low bit loader and QAT**: Native deserialization and straight through fake quantization for NVFP4 (layers `0` through `19`, E2M1 with E4M3FN block scales) and MXFP8 (layers `20` through `23`, E4M3 with UE8M0 power of two scales) in [checkpoint.py](inkling2_rocm/checkpoint.py).
* **Custom `gfx942` HIP kernels**: Forward and backward kernels compiled purely from `<hip/hip_runtime.h>` covering CDNA3 `16x16x16` MFMA attention with virtual sinks and conditioned relative bias, `SoftcappedSwiGLU`, `BlockAttnRes` and `MessageAttnRes`, `ShortConv1D`, and wavefront shuffle NVFP4 and MXFP8 fake quantization.
* **Training and reproduction scripts**: LoRA adapter helpers ([lora.py](inkling2_rocm/lora.py)), packed streaming FineWeb training utilities ([train.py](inkling2_rocm/train.py)), parity validation, hardware microbenchmarks, loop depth checkpointing ablations, and `26.4B` LoRA fine tuning in [`scripts/`](scripts).

Multimodal vision weights (`model.visual.*`) and the speculative Multi Token Prediction head (`mtp.safetensors`) are excluded by design and skipped automatically during checkpoint loading. See [docs/architecture.md](docs/architecture.md) for the exact architecture layout.

## MI300X Kernel and Step Benchmarks

### Custom `gfx942` Kernels vs. PyTorch Eager and `torch.compile`

Measured on AMD Instinct MI300X (`bfloat16`) via [`scripts/bench_kernels.py`](scripts/bench_kernels.py) taking median GPU event latency across `30` to `80` iterations against both Eager PyTorch and `torch.compile` (algorithmic bandwidth calculated against MI300X's `5300 GB/s` peak HBM3 ceiling):

| Kernel and Shape | Eager (ms) | `torch.compile` (ms) | HIP (ms) | vs Eager | vs `torch.compile` | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `SinkRelBiasAttn (SWA)` `4x24:8x1024x128` (Fwd+Bwd) | 7.603 | 5.636 | **2.944** | **2.58x** | **1.91x** | **30.67 TFLOP/s** |
| `SinkRelBiasAttn (Full)` `2x24:8x2048x128` (Fwd+Bwd) | 17.708 | 14.185 | **4.331** | **4.09x** | **3.28x** | **41.67 TFLOP/s** |
| `SoftcappedSwiGLU` `8192x1152` (Fwd+Bwd) | 0.592 | 0.140 | **0.087** | **6.79x** | **1.60x** | `1732.0 GB/s` (`32.7%`) |
| `BlockAttnRes` `4x1024 M=4 D=2304` (Fwd+Bwd) | 1.937 | 0.716 | **0.551** | **3.52x** | **1.30x** | `822.7 GB/s` (`15.5%`) |
| `MsgAttnRes Q=2` `4x1024 M=3 D=2304` (Fwd+Bwd) | 1.980 | 1.263 | **0.545** | **3.64x** | **2.32x** | `831.6 GB/s` (`15.7%`) |
| `ShortConv1D` `4x1024x1024 K=3` (Fwd+Bwd) | 0.515 | 0.463 | **0.223** | **2.31x** | **2.08x** | `188.0 GB/s` (`3.5%`) |
| `ShortConv1D` `4x1024x2304 K=3` (Fwd+Bwd) | 0.946 | 0.540 | **0.307** | **3.08x** | **1.76x** | `307.3 GB/s` (`5.8%`) |
| `NVFP4 Dequant` `128x2304x1152` (Fwd) | 4.211 | 0.453 | **0.422** | **9.97x** | **1.07x** | `2061.5 GB/s` (`38.9%`) |
| `NVFP4 STE FakeQuant` `128x2304x1152` (Fwd) | 79.159 | Inductor crash | **0.895** | **88.43x** | N/A | `2277.2 GB/s` (`43.0%`) |
| `MXFP8 STE FakeQuant` `128x2304x1152` (Fwd) | 7.762 | 0.820 | **0.690** | **11.25x** | **1.19x** | `1970.2 GB/s` (`37.2%`) |

![Custom gfx942 HIP kernel speedups and MI300X HBM utilization](assets/kernel_speedups.png)

Hardware profiling under `torch.profiler` and `rocprofv3` traced PyTorch's attention slowdown to `RelativePositionBias.gather`, which triggers generic `atomicAdd` contention inside `GatherBackward0` (`115.1 ms` on `proxy_medium`, `143.84 ms` across `64` launches on `proxy_small`) alongside `[B, H, Q, K]` bias materialization. Reading `rel_logits` on the fly inside CDNA3 MFMA kernels eliminates both the gather pass and all atomic updates in `d_rel_logits` and `dK/dV`. The full derivation and `rocprofv3` resource counts (`scratch = 0`) appear in [docs/upstream_pr_writeup.md](docs/upstream_pr_writeup.md).

### Full Model Step Latency and Peak VRAM

Measured via [`scripts/profile_step.py`](scripts/profile_step.py) including forward, backward, and optimizer updates:

| Configuration | Eager (ms / tok/s / VRAM) | `torch.compile` (ms / tok/s / VRAM) | Custom HIP (ms / tok/s / VRAM) | HIP Gain vs Eager |
| --- | --- | --- | --- | --- |
| `proxy_medium` (`4.54B`, `48L`, `B=4 S=1024`, AdamW) | 1269.86 ms / 3226 / 163.03 GB | 1099.20 ms / 3726 / 116.05 GB | **968.38 ms / 4230 / 107.59 GB** | **1.31x** (`-55.44 GB` VRAM) |
| `proxy_medium` with Mixed QAT (AdamW) | 2771.57 ms / 1478 / 178.12 GB | Inductor crash | **992.13 ms / 4129 / 122.69 GB** | **2.79x** (`+23.75 ms` QAT cost) |
| `Inkling-2-Mini` (`26.07B`, `48L`, `B=2 S=512`, SGD) | 1136.26 ms / 901 / 122.52 GB | Recompile limit | **978.65 ms / 1046 / 110.92 GB** | **1.16x** (`-11.60 GB` VRAM) |

![Full model training step latency and peak VRAM on MI300X](assets/e2e_step_speedup.png)

## Experimental Validation on MI300X

### 1. Official Checkpoint Logit Parity (`scripts/verify_parity.py`)

Evaluating `thinkingmachines/Inkling-2-Mini` (`26.07B` active BF16 text decoder parameters, `52.23 GB` allocated) across `36` nonpadded tokens against Hugging Face `transformers`:

| Comparison | `max_abs_diff` | `mean_abs_diff` | `min_cos_sim` | Top 1 Agreement |
| --- | ---: | ---: | ---: | ---: |
| Pure PyTorch Eager vs HF Eager (`use_kernels=False`) | **0.000000** | **0.000000** | **0.99999082** | **100.00%** |
| Pure PyTorch Grouped MM vs HF Auto | **0.000000** | **0.000000** | **0.99999082** | **100.00%** |
| Custom HIP Kernels + Grouped MM vs PyTorch FP32 Attn Oracle | 1.230267 | 0.068008 | **0.99844569** | **100.00%** |
| Custom HIP Kernels + Grouped MM vs HF Auto BF16 | 5.642630 | 0.108262 | 0.96998072 | **100.00%** |

Because `sink_relbias_attn_fwd_kernel` keeps query key scores and value reductions in FP32 inside MFMA accumulators rather than rounding intermediate `[S, S]` attention probability tensors to BF16, its outputs match full FP32 attention arithmetic closely (`min_cos_sim = 0.99844569` across all 48 effective layers).

### 2. Streaming FineWeb Pretraining (`scripts/train_proxy.py`)

Training `proxy_small` (`1.26B` parameters, `32` effective layers, `64` experts top 6, `200,058` token Inkling tokenizer) for `200` steps on streaming `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `B=8`, `S=512`):

* Loss dropped monotonically from `12.1935` to `7.4519` at **`8,594 tok/s`** and **`45.37 GB`** peak VRAM, with gradient norms holding steady around `0.6` to `1.1`.
* Post step `e_score_correction_bias` balancing moved routing from `68.2%` active experts (`9.29x` max load ratio) to **`100.0%` active experts (`2.04x` max load ratio)** without an auxiliary loss term.

![FineWeb pretraining convergence and auxiliary loss free MoE balancing](assets/fineweb_pretraining.png)

### 3. Loop Depth Scaling and Single MI300X `26.4B` LoRA Fine Tuning

Sweeping `loop_num_passes` from `1` (`24L`) to `4` (`60L`) on `proxy_medium` (`4.54B` physical parameters, `B=4, S=1024`) with [`scripts/ablation_loops.py`](scripts/ablation_loops.py) confirms that pass level `loop_checkpointing=True` keeps peak VRAM near constant as recurrence grows (`68.74 GB` at 1 pass, `71.70 GB` at 2 passes, `75.80 GB` at 3 passes, and `75.85 GB` at 4 passes), saving **`51.13 GB`** over uncheckpointed execution (`126.98 GB` at 4 passes).

On the full `thinkingmachines/Inkling-2-Mini` checkpoint, [`scripts/finetune_real.py`](scripts/finetune_real.py) attaches rank `16` LoRA adapters across `168` attention and message gate linear layers (`12.34M` trainable parameters out of `26.08B`, `0.047%`). With loop and layer activation checkpointing enabled on custom HIP kernels, fine tuning ran in **`54.46 GB` peak VRAM** (`52.23 GB` base checkpoint weights) at **`409 tok/s`**, lowering SFT cross entropy loss from `2.3749` to `0.0017` in `25` steps. After folding adapters back into base weights via `merge_lora`:

* **Before LoRA:** `"Question: How does Inkling-2-Mini structure its looped core?\nAnswer: It uses a 3-layer looped core with shared weights..."`
* **After Merge:** `"Question: How does Inkling-2-Mini structure its looped core?\nAnswer: Inkling-2-Mini runs 24 physical decoder layers while looping core layers 6 through 17 across 3 passes, creating 48 effective layers per token."`

![Looped depth VRAM scaling and 26.4B Inkling-2-Mini LoRA fine tuning](assets/loop_ablation_and_lora.png)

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
# Run all 62 architecture, QAT, kernel parity, and LoRA tests
pytest -v tests/

# Benchmark all custom gfx942 HIP kernels against Eager PyTorch and torch.compile
python scripts/bench_kernels.py

# Check forward logit parity against the official 26.4B checkpoint
python scripts/verify_parity.py --use-hip

# Profile training steps (supports --compile, --qat mixed, and --hip)
python scripts/profile_step.py --preset proxy_medium --batch-size 4 --seq-len 1024 --optimizer adamw --hip

# Pretrain a proxy model from scratch on streaming FineWeb Edu
python scripts/train_proxy.py --preset proxy_small --batch-size 8 --seq-len 512 --steps 200 --hip

# Run the loop depth and activation checkpointing ablation
python scripts/ablation_loops.py --preset proxy_medium --batch-size 4 --seq-len 1024 --hip

# Run single MI300X LoRA fine tuning on the real 26.4B Inkling-2-Mini weights
python scripts/finetune_real.py --rank 16 --steps 25 --hip
```

## License

Released under the Apache 2.0 license. See [LICENSE](LICENSE) for full terms.
