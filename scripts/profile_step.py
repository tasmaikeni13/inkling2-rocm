# Copyright 2026 Tasmai Keni
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Profile a realistic Inkling-2-Mini forward+backward training step on MI300X."""

from __future__ import annotations

import argparse
import time
import torch
from torch.profiler import ProfilerActivity, profile

from inkling2_rocm.checkpoint import cast_model_mixed_precision, enable_qat
from inkling2_rocm.config import get_preset_config
from inkling2_rocm.model import Inkling2LoopForCausalLM


def categorize_kernel(name: str) -> str:
    low = name.lower()
    if "gemm" in low or "rocblas" in low or "hipblas" in low or "cijk" in low:
        return "GEMM (rocBLAS/hipBLAS)"
    if "triton" in low:
        return "Triton (torch.compile)"
    if "index_add" in low or "scatter" in low or "index_select" in low or "gather" in low or "sort" in low or "bincount" in low:
        return "MoE Routing / Scatter / Gather"
    if "softmax" in low:
        return "Softmax (Attn / AttnRes)"
    if "conv" in low or "unfold" in low:
        return "ShortConv / DynamicConv"
    if "tanh" in low or "sigmoid" in low or "silu" in low or "elementwise" in low or "vectorized_elementwise" in low:
        return "Elementwise (Softcap / Gates / Casts)"
    if "reduce" in low or "norm" in low or "rsqrt" in low:
        return "Norm / Reduction (RMSNorm / L2Clip)"
    if "cat" in low or "memcpy" in low or "copy" in low or "fill" in low:
        return "Memory Copy / Cat / Zero"
    return "Other"


def run_profile(
    preset: str,
    batch_size: int,
    seq_len: int,
    compile_model: bool,
    qat_mode: str | None,
    use_hip: bool,
    rocprof_only: bool,
) -> None:
    cfg = get_preset_config(preset, use_hip_kernels=use_hip)
    with torch.device("cuda:0"):
        model = Inkling2LoopForCausalLM(cfg)
        cast_model_mixed_precision(model, torch.bfloat16)
    if qat_mode:
        enable_qat(model, qat_mode=qat_mode)
    model.train()

    if compile_model:
        model = torch.compile(model, dynamic=False)

    input_ids = torch.randint(0, cfg.unpadded_vocab_size, (batch_size, seq_len), device="cuda:0")
    labels = input_ids.clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=True)

    def step():
        optimizer.zero_grad(set_to_none=True)
        out = model(input_ids, labels=labels)
        out["loss"].backward()
        optimizer.step()
        return out["loss"]

    # Warmup
    for _ in range(3):
        step()
    torch.cuda.synchronize()

    # Timing
    iters = 5
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - t0) * 1000.0 / iters
    tok_per_s = (batch_size * seq_len) / (step_ms / 1000.0)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print(
        f"\n[Profile] preset={preset} B={batch_size} S={seq_len} compile={compile_model} qat={qat_mode} hip={use_hip}"
    )
    print(f"  Avg step (fwd+bwd+opt): {step_ms:.2f} ms | {tok_per_s:.0f} tok/s | Peak VRAM: {peak_gb:.2f} GB")

    if rocprof_only:
        return

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        with_stack=False,
    ) as prof:
        step()
        torch.cuda.synchronize()

    events = prof.key_averages()
    print("\n--- Top 25 GPU Kernels (by device time) ---")
    print(events.table(sort_by="cuda_time_total", row_limit=25))

    # Aggregate by category
    cat_us: dict[str, float] = {}
    cat_calls: dict[str, int] = {}
    total_gpu_us = 0.0
    for evt in events:
        if evt.device_time_total > 0 and evt.device_type.name == "CUDA":
            pass
    # Use raw event list for exact GPU kernel attribution
    raw = prof.events()
    for evt in raw:
        dt = getattr(evt, "device_time_total", 0.0)
        if dt > 0 and str(getattr(evt, "device_type", "")).endswith("CUDA"):
            c = categorize_kernel(evt.name)
            cat_us[c] = cat_us.get(c, 0.0) + dt
            cat_calls[c] = cat_calls.get(c, 0) + 1
            total_gpu_us += dt

    if total_gpu_us > 0:
        print("\n--- GPU Kernel Breakdown by Category ---")
        for c, us in sorted(cat_us.items(), key=lambda x: -x[1]):
            pct = 100.0 * us / total_gpu_us
            print(f"  {c:<36s} : {us/1000:8.2f} ms ({pct:5.1f}%)  [{cat_calls[c]:5d} launches]")
        print(f"  TOTAL GPU kernel time                 : {total_gpu_us/1000:8.2f} ms (wall={step_ms:.2f} ms)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="inkling2_mini")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--qat", default=None, choices=[None, "mixed", "nvfp4", "mxfp8"])
    p.add_argument("--hip", action="store_true")
    p.add_argument("--rocprof-only", action="store_true")
    args = p.parse_args()
    run_profile(
        args.preset,
        args.batch_size,
        args.seq_len,
        args.compile,
        args.qat,
        args.hip,
        args.rocprof_only,
    )


if __name__ == "__main__":
    main()
