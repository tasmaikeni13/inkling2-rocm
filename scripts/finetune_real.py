"""Fine-tune the real 26.4B Inkling-2-Mini (text or multimodal ChartQA) with LoRA on a single MI300X GPU."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from inkling2_rocm.checkpoint import load_inkling2_checkpoint, load_inkling2_multimodal_checkpoint
from inkling2_rocm.generate import generate_chat
from inkling2_rocm.kernels import enable_hip_kernels
from inkling2_rocm.lora import (
    DEFAULT_LORA_TARGETS,
    MULTIMODAL_LORA_TARGETS,
    apply_lora,
    merge_lora,
)
from inkling2_rocm.train import cosine_lr_factor, generate_greedy
from inkling2_rocm.vision import (
    Inkling2ImageProcessor,
    expand_image_tokens,
    format_chat_prompt,
)

SFT_EXAMPLES = [
    (
        "Question: What is the GPU target architecture of AMD Instinct MI300X?\nAnswer:",
        " AMD Instinct MI300X uses the CDNA 3 architecture with target ISA gfx942, 192 GB HBM3 memory, and 5.3 TB/s peak memory bandwidth.",
    ),
    (
        "Question: How does Inkling-2-Mini structure its looped core?\nAnswer:",
        " Inkling-2-Mini runs 24 physical decoder layers while looping core layers 6 through 17 across 3 passes, creating 48 effective layers per token.",
    ),
    (
        "Question: What mixed low bit formats store Inkling-2-Mini MoE experts?\nAnswer:",
        " Layers 0 to 19 store MoE expert weights in NVFP4 with E2M1 nibbles and FP8 block scales, while layers 20 to 23 use MXFP8 with UE8M0 scales.",
    ),
    (
        "Question: Why replace RoPE with Conditioned RelBias and Attention Sinks?\nAnswer:",
        " Hidden state conditioned relative bias and per token sink logits eliminate explicit RoPE caches while allowing arbitrary sink absorption in attention.",
    ),
]


def _build_sft_batch(tokenizer, seq_len: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize prompt answer pairs, masking prompt tokens with ignore index -100."""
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


def _format_answer_text(raw_label) -> str:
    if isinstance(raw_label, (list, tuple)):
        return str(raw_label[0]) if raw_label else ""
    return str(raw_label)


def _build_packed_chartqa_batches(
    dataset_rows,
    tokenizer,
    img_proc: Inkling2ImageProcessor,
    *,
    docs_per_step: int = 2,
) -> list[dict]:
    """Prepare packed multi-document ChartQA multimodal batches with prompt-masked labels."""
    prepared = []
    for row in dataset_rows:
        img = row["image"]
        query = str(row["query"]).strip()
        ans = _format_answer_text(row["label"]).strip()
        user_msg = {
            "role": "user",
            "content": [{"type": "image", "image": img}, {"type": "text", "text": f"{query} Answer concisely."}],
        }
        vis = img_proc.preprocess(img, dtype=torch.bfloat16, return_dict=True)
        prefix_prompt = expand_image_tokens(
            format_chat_prompt([user_msg], reasoning_effort="none"),
            vis["image_grid_thw"],
        )
        full_prompt = expand_image_tokens(
            format_chat_prompt([user_msg, {"role": "assistant", "content": ans}], reasoning_effort="none"),
            vis["image_grid_thw"],
        )
        p_ids = tokenizer(prefix_prompt, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_prompt, add_special_tokens=False)["input_ids"]
        labs = ([-100] * len(p_ids)) + f_ids[len(p_ids) :]
        prepared.append(
            {
                "input_ids": f_ids,
                "labels": labs,
                "pixel_values": vis["pixel_values"],
                "image_grid_thw": vis["image_grid_thw"],
                "query": query,
                "answer": ans,
                "image": img,
            }
        )

    packed_batches: list[dict] = []
    for start in range(0, len(prepared), docs_per_step):
        group = prepared[start : start + docs_per_step]
        if not group:
            continue
        cat_ids: list[int] = []
        cat_labs: list[int] = []
        cat_docs: list[int] = []
        for doc_idx, item in enumerate(group):
            cat_ids.extend(item["input_ids"])
            cat_labs.extend(item["labels"])
            cat_docs.extend([doc_idx] * len(item["input_ids"]))
        packed_batches.append(
            {
                "input_ids": torch.tensor([cat_ids], dtype=torch.long),
                "labels": torch.tensor([cat_labs], dtype=torch.long),
                "document_ids": torch.tensor([cat_docs], dtype=torch.long),
                "pixel_values": torch.cat([g["pixel_values"] for g in group], dim=0),
                "image_grid_thw": torch.cat([g["image_grid_thw"] for g in group], dim=0),
            }
        )
    return packed_batches


def main() -> None:
    p = argparse.ArgumentParser(description="LoRA SFT on 26.4B Inkling-2-Mini on a single MI300X GPU")
    p.add_argument("--repo", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--multimodal", action="store_true", help="Run multimodal ChartQA + projector + LoRA fine-tuning")
    p.add_argument("--dataset", default="HuggingFaceM4/ChartQA")
    p.add_argument("--train-samples", type=int, default=48)
    p.add_argument("--docs-per-step", type=int, default=2)
    p.add_argument("--max-pixels", type=int, default=256 * 256)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--hip", action="store_true")
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    from transformers import AutoTokenizer

    torch.manual_seed(2026)
    if args.hip:
        enable_hip_kernels()

    tokenizer = AutoTokenizer.from_pretrained(args.repo)
    print(f"Loading 26.4B {args.repo} onto cuda:0 (multimodal={args.multimodal}, hip={args.hip})...")
    t_load = time.perf_counter()

    if args.multimodal:
        model = load_inkling2_multimodal_checkpoint(
            args.repo,
            device="cuda:0",
            dtype=torch.bfloat16,
            match_hf_dequant=False,
            use_hip_kernels=args.hip,
            moe_dispatch_mode="grouped_mm",
            load_mtp=True,
        )
        dspark = model.mtp
        model.config.freeze_vision_tower = True
        model.config.freeze_projector = False
        model.config.freeze_decoder = False
    else:
        model = load_inkling2_checkpoint(
            args.repo,
            device="cuda:0",
            dtype=torch.bfloat16,
            match_hf_dequant=False,
            use_hip_kernels=args.hip,
            moe_dispatch_mode="grouped_mm",
        )
        dspark = None

    model.config.loop_checkpointing = True
    model.config.layer_checkpointing = True
    model.config.use_chunked_loss = True
    load_s = time.perf_counter() - t_load
    base_vram_gb = torch.cuda.memory_allocated() / 1e9

    targets = MULTIMODAL_LORA_TARGETS if args.multimodal else DEFAULT_LORA_TARGETS
    unfreeze = ("merger.",) if args.multimodal else ()
    lora_sum = apply_lora(
        model,
        rank=args.rank,
        alpha=args.alpha,
        target_suffixes=targets,
        unfreeze_prefixes=unfreeze,
    )
    print(
        f"Loaded in {load_s:.2f}s ({base_vram_gb:.2f} GB) | LoRA r={args.rank}: {lora_sum.adapted_layers} layers, "
        f"{lora_sum.trainable_params/1e6:.2f}M trainable / {lora_sum.total_params/1e9:.2f}B total ({lora_sum.trainable_pct:.3f}%)"
    )

    if args.multimodal:
        from datasets import load_dataset

        img_proc = Inkling2ImageProcessor(max_pixels=args.max_pixels)
        train_ds = load_dataset(args.dataset, split=f"train[:{args.train_samples}]")
        val_ds = load_dataset(args.dataset, split="val[:3]")
        packed_batches = _build_packed_chartqa_batches(train_ds, tokenizer, img_proc, docs_per_step=args.docs_per_step)
        eval_items = [
            {"query": str(r["query"]), "label": _format_answer_text(r["label"]), "image": r["image"]}
            for r in val_ds
        ]

        print("\n=== ChartQA Generations PRIOR to Fine-Tuning ===")
        before_gens = []
        for idx, ex in enumerate(eval_items):
            msgs = [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": ex["image"]}, {"type": "text", "text": f"{ex['query']} Answer concisely."}],
                }
            ]
            res = generate_chat(
                model, tokenizer, msgs, reasoning_effort="none", image_processor=img_proc,
                max_new_tokens=64, temperature=0.0, use_dspark=(dspark is not None), mtp=dspark, skip_special_tokens=True
            )
            before_gens.append({"idx": idx, "query": ex["query"], "gt": ex["label"], "pred": (res.text or "").strip()})
            print(f"  [Val {idx}] Q={ex['query']!r} | GT={ex['label']!r} -> Pred={before_gens[-1]['pred']!r}")
    else:
        test_prompts = [p for p, _ in SFT_EXAMPLES[:2]]
        print("\n=== Generations PRIOR to Fine Tuning ===")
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
    tokens_seen: list[int] = []

    print(f"\nRunning {args.steps} LoRA SFT steps (multimodal={args.multimodal})...")
    for step in range(1, args.steps + 1):
        lr_f = cosine_lr_factor(step - 1, max(1, args.steps // 5), args.steps, min_ratio=0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr * lr_f

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        if args.multimodal:
            batch = packed_batches[(step - 1) % len(packed_batches)]
            n_tok = int(batch["input_ids"].numel())
            out = model(
                input_ids=batch["input_ids"].to("cuda:0"),
                labels=batch["labels"].to("cuda:0"),
                document_ids=batch["document_ids"].to("cuda:0"),
                pixel_values=batch["pixel_values"].to("cuda:0"),
                image_grid_thw=batch["image_grid_thw"],
            )
        else:
            n_tok = int(input_ids.numel())
            out = model(input_ids=input_ids, labels=labels)

        loss = out["loss"]
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        optimizer.step()
        torch.cuda.synchronize()

        dt = time.perf_counter() - t0
        step_times.append(dt)
        losses.append(float(loss.item()))
        tokens_seen.append(n_tok)
        if step == 1 or step % 5 == 0 or step == args.steps:
            tok_s = n_tok / dt
            print(
                f"  step {step:3d}/{args.steps} | sft_loss={losses[-1]:.4f} | gnorm={grad_norm:.3f} | "
                f"{dt*1000:.1f} ms | tok={n_tok} ({tok_s:.0f} tok/s)"
            )

    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
    eff_times = step_times[1:] if len(step_times) > 1 else step_times
    eff_toks = tokens_seen[1:] if len(tokens_seen) > 1 else tokens_seen
    mean_tok_s = sum(eff_toks) / max(1e-9, sum(eff_times))
    merge_lora(model)

    if args.multimodal:
        print("\n=== ChartQA Generations AFTER Fine-Tuning (Merged LoRA + DSpark) ===")
        after_gens = []
        for idx, ex in enumerate(eval_items):
            msgs = [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": ex["image"]}, {"type": "text", "text": f"{ex['query']} Answer concisely."}],
                }
            ]
            res = generate_chat(
                model, tokenizer, msgs, reasoning_effort="none", image_processor=img_proc,
                max_new_tokens=64, temperature=0.0, use_dspark=(dspark is not None), mtp=dspark, skip_special_tokens=True
            )
            after_gens.append({"idx": idx, "query": ex["query"], "gt": ex["label"], "pred": (res.text or "").strip()})
            print(f"  [Val {idx}] Q={ex['query']!r} | GT={ex['label']!r} -> Pred={after_gens[-1]['pred']!r}")
    else:
        print("\n=== Generations AFTER Fine Tuning (Merged LoRA) ===")
        after_gens = {}
        for pr in test_prompts:
            gen = generate_greedy(model, tokenizer, pr, max_new_tokens=36)
            after_gens[pr] = gen
            print(f"Prompt: {pr!r}\n  Output: {gen!r}")

    print(
        f"\n[Summary] Loss: {losses[0]:.4f} to {losses[-1]:.4f} | Mean Throughput: {mean_tok_s:.0f} tok/s | Peak VRAM: {peak_vram_gb:.2f} GB"
    )
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "repo": args.repo,
                    "multimodal": args.multimodal,
                    "dataset": args.dataset if args.multimodal else "synthetic_sft",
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
