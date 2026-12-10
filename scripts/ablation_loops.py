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

"""Looped-depth ablation (loop_num_passes=1..4) and loop-aware checkpointing study."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from inkling2_rocm.checkpoint import cast_model_mixed_precision
from inkling2_rocm.config import get_preset_config
from inkling2_rocm.kernels import enable_hip_kernels
from inkling2_rocm.model import Inkling2LoopForCausalLM
from inkling2_rocm.train import cosine_lr_factor, stream_packed_batches, update_moe_load_balance_bias


def bench_loop_config(
    preset: str,
    loop_passes: int,
    loop_ckpt: bool,
    layer_ckpt: bool,
    batch_size: int,
    seq_len: int,
    use_hip: bool,
    iters: int = 5,
) -> dict:
    cfg = get_preset_config(
        preset,
        loop_num_passes=loop_passes,
        loop_checkpointing=loop_ckpt,
        layer_checkpointing=layer_ckpt,
        use_hip_kernels=use_hip,
    )
    torch.manual_seed(7)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    with torch.device("cuda:0"):
        model = Inkling2LoopForCausalLM(cfg)
        cast_model_mixed_precision(model, torch.bfloat16)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=True)
    x = torch.randint(0, cfg.unpadded_vocab_size, (batch_size, seq_len), device="cuda:0")

    def step():
        optimizer.zero_grad(set_to_none=True)
        out = model(x, labels=x)
        out["loss"].backward()
        optimizer.step()

    for _ in range(2):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - t0) * 1000.0 / iters
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    tok_s = (batch_size * seq_len) / (step_ms / 1000.0)
    res = {
        "preset": preset,
        "loop_passes": loop_passes,
        "effective_layers": cfg.total_effective_layers,
        "params": model.num_parameters(),
        "loop_checkpointing": loop_ckpt,
        "layer_checkpointing": layer_ckpt,
        "step_ms": round(step_ms, 2),
        "tok_per_s": round(tok_s, 1),
        "peak_vram_gb": round(peak_gb, 2),
    }
    del model, optimizer, x
    gc.collect()
    torch.cuda.empty_cache()
    return res


def eval_loop_convergence(
    preset: str,
    loop_passes: int,
    cached_batches: list[torch.Tensor],
    use_hip: bool,
) -> dict:
    cfg = get_preset_config(preset, loop_num_passes=loop_passes, use_hip_kernels=use_hip)
    torch.manual_seed(42)
    with torch.device("cuda:0"):
        model = Inkling2LoopForCausalLM(cfg)
        cast_model_mixed_precision(model, torch.bfloat16)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1, foreach=True)
    losses = []
    n_steps = len(cached_batches)
    for i, chunk in enumerate(cached_batches):
        c = chunk.to("cuda:0")
        lr_f = cosine_lr_factor(i, max(1, n_steps // 10), n_steps, 0.1)
        for pg in opt.param_groups:
            pg["lr"] = 6e-4 * lr_f
        opt.zero_grad(set_to_none=True)
        out = model(c[:, :-1], labels=c[:, 1:])
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        update_moe_load_balance_bias(model, 2e-3)
        losses.append(float(out["loss"].item()))

    final_loss = sum(losses[-5:]) / min(5, len(losses))
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return {"loop_passes": loop_passes, "effective_layers": cfg.total_effective_layers, "final_loss": round(final_loss, 4), "losses": [round(v, 4) for v in losses]}


def main() -> None:
    p = argparse.ArgumentParser(description="Looped-depth and loop-aware checkpointing ablation")
    p.add_argument("--preset", default="proxy_medium")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--conv-preset", default="proxy_small")
    p.add_argument("--conv-steps", type=int, default=60)
    p.add_argument("--hip", action="store_true")
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    if args.hip:
        enable_hip_kernels()

    print(f"=== Loop-Depth & Checkpointing Scaling ({args.preset}, B={args.batch_size}, S={args.seq_len}, hip={args.hip}) ===")
    scaling_rows = []
    for passes in [1, 2, 3, 4]:
        for l_ckpt in [False, True]:
            row = bench_loop_config(args.preset, passes, l_ckpt, False, args.batch_size, args.seq_len, args.hip)
            scaling_rows.append(row)
            print(
                f"  passes={passes} (eff={row['effective_layers']:2d}L, {row['params']/1e9:.2f}B) | "
                f"loop_ckpt={str(l_ckpt):<5s} | step={row['step_ms']:7.2f} ms | {row['tok_per_s']:7.1f} tok/s | VRAM={row['peak_vram_gb']:6.2f} GB"
            )

    # Same-data convergence across loop_num_passes=1,2,3 on FineWeb-Edu
    print(f"\n=== Same-Data FineWeb-Edu Convergence by Loop Passes ({args.conv_preset}, {args.conv_steps} steps) ===")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    conv_cfg = get_preset_config(args.conv_preset)
    it = stream_packed_batches("HuggingFaceFW/fineweb-edu", "sample-10BT", tok, batch_size=8, seq_len=512, max_vocab_id=conv_cfg.unpadded_vocab_size)
    cached_batches = [next(it) for _ in range(args.conv_steps)]
    it.close()
    del it
    gc.collect()
    conv_rows = []
    for passes in [1, 2, 3]:
        cr = eval_loop_convergence(args.conv_preset, passes, cached_batches, args.hip)
        conv_rows.append(cr)
        print(f"  passes={passes} (eff={cr['effective_layers']:2d}L) -> final_loss={cr['final_loss']:.4f}")

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"scaling": scaling_rows, "convergence": conv_rows}, indent=2))
        print(f"Saved ablation JSON to {out_p}")


if __name__ == "__main__":
    main()
