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

"""Scratch pretraining of an Inkling-2-Mini proxy model on streaming FineWeb-Edu."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from inkling2_rocm.checkpoint import cast_model_mixed_precision, enable_qat
from inkling2_rocm.config import get_preset_config
from inkling2_rocm.kernels import enable_hip_kernels
from inkling2_rocm.model import Inkling2LoopForCausalLM
from inkling2_rocm.train import (
    compute_moe_metrics,
    cosine_lr_factor,
    stream_packed_batches,
    update_moe_load_balance_bias,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Pretrain Inkling-2-Mini proxy on streaming FineWeb-Edu")
    p.add_argument("--preset", default="proxy_small", choices=["proxy_tiny", "proxy_small", "proxy_medium"])
    p.add_argument("--tokenizer", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", default="sample-10BT")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--bias-lr", type=float, default=2e-3, help="Aux-loss-free MoE balance bias update rate")
    p.add_argument("--qat", default=None, choices=[None, "mixed", "nvfp4", "mxfp8"])
    p.add_argument("--hip", action="store_true")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    from transformers import AutoTokenizer

    torch.manual_seed(42)
    if args.hip:
        enable_hip_kernels()

    cfg = get_preset_config(args.preset, use_hip_kernels=args.hip)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    with torch.device("cuda:0"):
        model = Inkling2LoopForCausalLM(cfg)
        cast_model_mixed_precision(model, torch.bfloat16)
    if args.qat:
        enable_qat(model, qat_mode=args.qat)
    model.train()

    n_params = model.num_parameters()
    print(
        f"Training {args.preset} ({n_params/1e6:.1f}M params, eff_layers={cfg.total_effective_layers}, "
        f"hip={args.hip}, qat={args.qat}) on {args.dataset}/{args.dataset_config}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1, foreach=True)
    batch_iter = stream_packed_batches(
        dataset_name=args.dataset,
        dataset_config=args.dataset_config,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        max_vocab_id=cfg.unpadded_vocab_size,
    )

    history: list[dict[str, float]] = []
    torch.cuda.reset_peak_memory_stats()
    tokens_per_step = args.batch_size * args.seq_len
    ema_loss = None

    for step in range(1, args.steps + 1):
        chunk = next(batch_iter).to("cuda:0", non_blocking=True)
        input_ids = chunk[:, :-1]
        labels = chunk[:, 1:]

        lr_scale = cosine_lr_factor(step - 1, args.warmup_steps, args.steps, min_ratio=0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr * lr_scale

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        out = model(input_ids, labels=labels)
        loss = out["loss"]
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()
        update_moe_load_balance_bias(model, update_rate=args.bias_lr)

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        loss_val = float(loss.item())
        ema_loss = loss_val if ema_loss is None else 0.9 * ema_loss + 0.1 * loss_val
        moe_m = compute_moe_metrics(model)
        tok_s = tokens_per_step / max(dt, 1e-6)

        rec = {
            "step": step,
            "tokens_m": round(step * tokens_per_step / 1e6, 4),
            "loss": round(loss_val, 4),
            "ema_loss": round(ema_loss, 4),
            "ppl": round(math.exp(min(loss_val, 20.0)), 2),
            "grad_norm": round(grad_norm, 4),
            "lr": round(args.lr * lr_scale, 7),
            "tok_per_s": round(tok_s, 1),
            "active_expert_frac": round(moe_m["active_expert_frac"], 4),
            "max_load_ratio": round(moe_m["max_load_ratio"], 3),
            "load_cv": round(moe_m["load_cv"], 4),
        }
        history.append(rec)

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(
                f"step {step:4d}/{args.steps} | loss={loss_val:.4f} (ema={ema_loss:.4f}, ppl={rec['ppl']:.1f}) | "
                f"gnorm={grad_norm:.3f} | expert_active={rec['active_expert_frac']*100:.1f}% "
                f"max_load={rec['max_load_ratio']:.2f}x | {tok_s:.0f} tok/s"
            )

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    init_window = sum(r["loss"] for r in history[: min(5, len(history))]) / min(5, len(history))
    final_window = sum(r["loss"] for r in history[-min(10, len(history)) :]) / min(10, len(history))
    mean_tok_s = sum(r["tok_per_s"] for r in history[2:]) / max(1, len(history[2:]))
    print(
        f"\n[Done] InitLoss={init_window:.4f} -> FinalLoss={final_window:.4f} | "
        f"MeanThroughput={mean_tok_s:.0f} tok/s | PeakVRAM={peak_gb:.2f} GB"
    )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "preset": args.preset,
                    "params": n_params,
                    "effective_layers": cfg.total_effective_layers,
                    "hip": args.hip,
                    "qat": args.qat,
                    "batch_size": args.batch_size,
                    "seq_len": args.seq_len,
                    "steps": args.steps,
                    "init_loss": round(init_window, 4),
                    "final_loss": round(final_window, 4),
                    "mean_tok_per_s": round(mean_tok_s, 1),
                    "peak_vram_gb": round(peak_gb, 2),
                    "history": history,
                },
                indent=2,
            )
        )
        print(f"Saved training log to {out_p}")


if __name__ == "__main__":
    main()
