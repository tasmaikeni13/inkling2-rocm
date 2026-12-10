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

"""Single-MI300X LoRA fine-tuning smoke test on real 26.4B Inkling-2-Mini weights."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from inkling2_rocm.checkpoint import load_inkling2_checkpoint
from inkling2_rocm.kernels import enable_hip_kernels
from inkling2_rocm.lora import apply_lora, merge_lora
from inkling2_rocm.train import cosine_lr_factor, generate_greedy


SFT_EXAMPLES = [
    ("Question: What is the GPU target architecture of AMD Instinct MI300X?\nAnswer:", " AMD Instinct MI300X uses the CDNA 3 architecture with target ISA gfx942, 192 GB HBM3 memory, and 5.3 TB/s peak memory bandwidth."),
    ("Question: How does Inkling-2-Mini structure its looped core?\nAnswer:", " Inkling-2-Mini runs 24 physical decoder layers while looping core layers 6 through 17 across 3 passes, creating 48 effective layers per token."),
    ("Question: What mixed low-bit formats store Inkling-2-Mini MoE experts?\nAnswer:", " Layers 0 to 19 store MoE expert weights in NVFP4 with E2M1 nibbles and FP8 block scales, while layers 20 to 23 use MXFP8 with UE8M0 scales."),
    ("Question: Why replace RoPE with Conditioned RelBias and Attention Sinks?\nAnswer:", " Hidden-state-conditioned relative bias and per-token sink logits eliminate explicit RoPE caches while allowing arbitrary sink absorption in attention."),
]


def _build_sft_batch(tokenizer, seq_len: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    input_rows = []
    label_rows = []
    for prompt, answer in SFT_EXAMPLES:
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        a_ids = tokenizer.encode(answer, add_special_tokens=False) + [eos_id]
        ids = (p_ids + a_ids)[:seq_len]
        labs = ([-100] * len(p_ids) + a_ids)[:seq_len]
        pad_n = seq_len - len(ids)
        if pad_n > 0:
            ids = ids + [pad_id] * pad_n
            labs = labs + [-100] * pad_n
        input_rows.append(ids)
        label_rows.append(labs)
    return torch.tensor(input_rows, dtype=torch.long), torch.tensor(label_rows, dtype=torch.long)


def main() -> None:
    p = argparse.ArgumentParser(description="LoRA SFT smoke test on 26.4B Inkling-2-Mini on single MI300X")
    p.add_argument("--repo", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--hip", action="store_true")
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    from transformers import AutoTokenizer

    torch.manual_seed(2026)
    if args.hip:
        enable_hip_kernels()

    tokenizer = AutoTokenizer.from_pretrained(args.repo)
    print(f"Loading 26.4B {args.repo} onto cuda:0 (hip={args.hip})...")
    t_load = time.perf_counter()
    model = load_inkling2_checkpoint(
        args.repo,
        device="cuda:0",
        dtype=torch.bfloat16,
        match_hf_dequant=False,
        use_hip_kernels=args.hip,
        moe_dispatch_mode="grouped_mm",
    )
    model.config.loop_checkpointing = True
    model.config.layer_checkpointing = True
    load_s = time.perf_counter() - t_load
    base_vram_gb = torch.cuda.memory_allocated() / 1e9

    lora_sum = apply_lora(model, rank=args.rank, alpha=args.alpha)
    print(
        f"Loaded in {load_s:.2f}s ({base_vram_gb:.2f} GB) | LoRA r={args.rank}: {lora_sum.adapted_layers} layers, "
        f"{lora_sum.trainable_params/1e6:.2f}M trainable / {lora_sum.total_params/1e9:.2f}B total ({lora_sum.trainable_pct:.3f}%)"
    )

    test_prompts = [p for p, _ in SFT_EXAMPLES[:2]]
    print("\n--- Generations BEFORE Fine-Tuning ---")
    before_gens = {}
    for pr in test_prompts:
        gen = generate_greedy(model, tokenizer, pr, max_new_tokens=36)
        before_gens[pr] = gen
        print(f"Prompt: {pr!r}\n  Output: {gen!r}")

    input_ids, labels = _build_sft_batch(tokenizer, seq_len=args.seq_len)
    input_ids = input_ids.to("cuda:0")
    labels = labels.to("cuda:0")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01, foreach=True)

    model.train()
    torch.cuda.reset_peak_memory_stats()
    losses: list[float] = []
    step_times: list[float] = []

    print(f"\nRunning {args.steps} LoRA SFT steps (B={input_ids.shape[0]}, S={args.seq_len})...")
    for step in range(1, args.steps + 1):
        lr_f = cosine_lr_factor(step - 1, max(1, args.steps // 5), args.steps, min_ratio=0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr * lr_f

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels)
        loss = out["loss"]
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        optimizer.step()
        torch.cuda.synchronize()

        dt = time.perf_counter() - t0
        step_times.append(dt)
        losses.append(float(loss.item()))
        if step == 1 or step % 5 == 0 or step == args.steps:
            tok_s = input_ids.numel() / dt
            print(f"  step {step:3d}/{args.steps} | sft_loss={losses[-1]:.4f} | gnorm={grad_norm:.3f} | {dt*1000:.1f} ms | {tok_s:.0f} tok/s")

    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
    mean_tok_s = input_ids.numel() / (sum(step_times[1:]) / max(1, len(step_times[1:])))
    merge_lora(model)

    print("\n--- Generations AFTER Fine-Tuning (Merged LoRA) ---")
    after_gens = {}
    for pr in test_prompts:
        gen = generate_greedy(model, tokenizer, pr, max_new_tokens=36)
        after_gens[pr] = gen
        print(f"Prompt: {pr!r}\n  Output: {gen!r}")

    print(
        f"\n[Summary] Loss: {losses[0]:.4f} -> {losses[-1]:.4f} | Mean Throughput: {mean_tok_s:.0f} tok/s | Peak VRAM: {peak_vram_gb:.2f} GB"
    )
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "repo": args.repo,
                    "hip": args.hip,
                    "rank": args.rank,
                    "trainable_params": lora_sum.trainable_params,
                    "total_params": lora_sum.total_params,
                    "trainable_pct": round(lora_sum.trainable_pct, 4),
                    "base_vram_gb": round(base_vram_gb, 2),
                    "peak_vram_gb": round(peak_vram_gb, 2),
                    "mean_tok_per_s": round(mean_tok_s, 1),
                    "initial_loss": round(losses[0], 4),
                    "final_loss": round(losses[-1], 4),
                    "losses": [round(v, 4) for v in losses],
                    "before_generations": before_gens,
                    "after_generations": after_gens,
                },
                indent=2,
            )
        )
        print(f"Saved fine-tuning summary to {out_p}")


if __name__ == "__main__":
    main()
