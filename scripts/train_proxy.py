"""Pretrain an Inkling-2-Mini proxy model (text FineWeb-Edu or packed multimodal + DSpark MTP)."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from inkling2_rocm.checkpoint import cast_model_mixed_precision, enable_qat
from inkling2_rocm.config import get_preset_config
from inkling2_rocm.dspark import Inkling2DSparkModel
from inkling2_rocm.kernels import enable_hip_kernels
from inkling2_rocm.model import Inkling2LoopForCausalLM, Inkling2LoopForConditionalGeneration
from inkling2_rocm.train import (
    compute_moe_metrics,
    cosine_lr_factor,
    stream_packed_batches,
    update_moe_load_balance_bias,
)
from inkling2_rocm.vision import Inkling2ImageProcessor, expand_image_tokens, format_chat_prompt


def _build_chartqa_packed_pool(
    tokenizer,
    cfg,
    max_pixels: int,
    max_samples: int,
    max_seq_len: int,
) -> list[dict]:
    from datasets import load_dataset

    vcfg = cfg.vision_config
    img_proc = Inkling2ImageProcessor(
        patch_size=vcfg.patch_size,
        spatial_merge_size=vcfg.spatial_merge_size,
        max_pixels=max_pixels,
    )
    ds = load_dataset("HuggingFaceM4/ChartQA", split=f"train[:{max_samples}]")
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    max_vocab_id = cfg.unpadded_vocab_size

    items = []
    for row in ds:
        img = row["image"]
        query = str(row["query"]).strip()
        lbl = row["label"][0] if isinstance(row["label"], (list, tuple)) and row["label"] else str(row["label"])
        msgs = [
            {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": query}]},
            {"role": "assistant", "content": str(lbl).strip()},
        ]
        vis = img_proc.preprocess(img, dtype=torch.bfloat16, return_dict=True)
        txt = expand_image_tokens(format_chat_prompt(msgs, reasoning_effort="none"), vis["image_grid_thw"])
        raw_ids = tokenizer(txt, add_special_tokens=False)["input_ids"] + [eos_id]
        ids = [
            cfg.image_token_id if t == 200054 else (t if t < max_vocab_id else (t % max_vocab_id))
            for t in raw_ids
        ]
        items.append({"input_ids": ids, "pixel_values": vis["pixel_values"], "image_grid_thw": vis["image_grid_thw"]})

    batches = []
    for i in range(0, len(items), 2):
        grp = items[i : i + 2]
        if len(grp) < 2:
            continue
        cat_ids: list[int] = []
        cat_docs: list[int] = []
        cat_labs: list[int] = []
        valid_imgs = []
        valid_grids = []
        for doc_id, it in enumerate(grp):
            if len(cat_ids) + len(it["input_ids"]) > max_seq_len:
                break
            cat_ids.extend(it["input_ids"])
            cat_docs.extend([doc_id] * len(it["input_ids"]))
            # Never predict raw placeholder IDs in cross-entropy.
            cat_labs.extend(it["input_ids"])
            valid_imgs.append(it["pixel_values"])
            valid_grids.append(it["image_grid_thw"])
        if not valid_imgs or len(cat_ids) <= 16:
            continue
        batches.append(
            {
                "input_ids": torch.tensor([cat_ids], dtype=torch.long),
                "labels": torch.tensor([cat_labs], dtype=torch.long),
                "document_ids": torch.tensor([cat_docs], dtype=torch.long),
                "pixel_values": torch.cat(valid_imgs, dim=0),
                "image_grid_thw": torch.cat(valid_grids, dim=0),
            }
        )
    return batches


def main() -> None:
    p = argparse.ArgumentParser(description="Pretrain Inkling-2-Mini proxy (text or multimodal + MTP)")
    p.add_argument("--preset", default="proxy_small", choices=["proxy_tiny", "proxy_small", "proxy_medium"])
    p.add_argument("--tokenizer", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", default="sample-10BT")
    p.add_argument("--multimodal", action="store_true")
    p.add_argument("--mtp", action="store_true")
    p.add_argument("--mtp-weight", type=float, default=0.3)
    p.add_argument("--no-chunked-loss", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--bias-lr", type=float, default=2e-3, help="Auxiliary loss free MoE bias update rate")
    p.add_argument("--qat", default=None, choices=[None, "mixed", "nvfp4", "mxfp8"])
    p.add_argument("--hip", action="store_true")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    from transformers import AutoTokenizer

    torch.manual_seed(42)
    if args.hip:
        enable_hip_kernels()

    cfg = get_preset_config(
        args.preset,
        multimodal=args.multimodal,
        mtp=args.mtp,
        use_hip_kernels=args.hip,
        use_chunked_loss=not args.no_chunked_loss,
        freeze_vision_tower=False,
        freeze_projector=False,
        freeze_decoder=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    with torch.device("cuda:0"):
        model = Inkling2LoopForConditionalGeneration(cfg) if args.multimodal else Inkling2LoopForCausalLM(cfg)
        cast_model_mixed_precision(model, torch.bfloat16)
        dspark = Inkling2DSparkModel(cfg.mtp_config).to(dtype=torch.bfloat16) if (args.mtp and cfg.mtp_config is not None) else None
    if args.qat:
        enable_qat(model, qat_mode=args.qat)
    model.train()
    if dspark is not None:
        dspark.train()

    n_params = sum(p_.numel() for p_ in model.parameters()) + (sum(p_.numel() for p_ in dspark.parameters()) if dspark is not None else 0)
    print(
        f"Training {args.preset} ({n_params/1e6:.1f}M params, eff_layers={cfg.total_effective_layers}, "
        f"mm={args.multimodal}, mtp={args.mtp}, chunk_loss={cfg.use_chunked_loss}, hip={args.hip}, qat={args.qat})"
    )

    params = list(model.parameters()) + (list(dspark.parameters()) if dspark is not None else [])
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1, foreach=True)

    mm_pool = None
    batch_iter = None
    if args.multimodal:
        mm_pool = _build_chartqa_packed_pool(
            tokenizer, cfg, max_pixels=192 * 192, max_samples=64, max_seq_len=max(args.seq_len, 768)
        )
        assert len(mm_pool) > 0, "Empty ChartQA multimodal pool"
    else:
        batch_iter = stream_packed_batches(
            dataset_name=args.dataset,
            dataset_config=args.dataset_config,
            tokenizer=tokenizer,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            max_vocab_id=cfg.unpadded_vocab_size,
        )

    text_core = model.model.language_model if args.multimodal else model.model
    aux_ids = tuple(cfg.mtp_config.target_layer_ids) if (dspark is not None and cfg.mtp_config is not None) else None

    history: list[dict[str, float]] = []
    torch.cuda.reset_peak_memory_stats()
    ema_loss = None
    total_tokens_step = 0

    for step in range(1, args.steps + 1):
        lr_scale = cosine_lr_factor(step - 1, args.warmup_steps, args.steps, min_ratio=0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr * lr_scale

        if args.multimodal and mm_pool is not None:
            b = mm_pool[(step - 1) % len(mm_pool)]
            input_ids = b["input_ids"].to("cuda:0")
            labels = b["labels"].to("cuda:0")
            labels = torch.where(input_ids == cfg.image_token_id, -100, labels)
            document_ids = b["document_ids"].to("cuda:0")
            pixel_values = b["pixel_values"].to("cuda:0")
            image_grid_thw = b["image_grid_thw"]
            tokens_step = int(input_ids.numel())
        else:
            chunk = next(batch_iter).to("cuda:0", non_blocking=True)
            input_ids = chunk[:, :-1]
            labels = chunk[:, 1:]
            document_ids = None
            pixel_values = None
            image_grid_thw = None
            tokens_step = int(input_ids.numel())

        total_tokens_step += tokens_step

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        fwd_kwargs = {
            "input_ids": input_ids,
            "labels": labels,
            "document_ids": document_ids,
            "aux_layer_ids": aux_ids,
        }
        if args.multimodal:
            fwd_kwargs["pixel_values"] = pixel_values
            fwd_kwargs["image_grid_thw"] = image_grid_thw

        out = model(**fwd_kwargs)
        lm_loss = out["loss"]
        total_loss = lm_loss
        mtp_loss_val = 0.0
        if dspark is not None:
            mtp_out = dspark.forward_train(
                input_ids,
                out["aux_hidden_states"],
                text_core.embed_tokens,
                text_core.embed_tokens.embed_norm,
                model.lm_head.weight,
                labels=labels,
                max_blocks=4,
            )
            mtp_loss_val = float(mtp_out["loss"].item())
            total_loss = total_loss + args.mtp_weight * mtp_out["loss"]

        assert torch.isfinite(total_loss), f"Non-finite loss at step {step}: {total_loss}"
        total_loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
        optimizer.step()
        update_moe_load_balance_bias(model, update_rate=args.bias_lr)

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        loss_val = float(lm_loss.item())
        ema_loss = loss_val if ema_loss is None else 0.9 * ema_loss + 0.1 * loss_val
        moe_m = compute_moe_metrics(model)
        tok_s = tokens_step / max(dt, 1e-6)

        rec = {
            "step": step,
            "tokens_m": round(total_tokens_step / 1e6, 4),
            "loss": round(loss_val, 4),
            "ema_loss": round(ema_loss, 4),
            "mtp_loss": round(mtp_loss_val, 4),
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
            mtp_msg = f" | mtp={mtp_loss_val:.4f}" if dspark is not None else ""
            print(
                f"step {step:4d}/{args.steps} | lm_loss={loss_val:.4f} (ema={ema_loss:.4f}){mtp_msg} | "
                f"gnorm={grad_norm:.3f} | expert_active={rec['active_expert_frac']*100:.1f}% "
                f"max_load={rec['max_load_ratio']:.2f}x | {tok_s:.0f} tok/s"
            )

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    init_window = sum(r["loss"] for r in history[: min(5, len(history))]) / min(5, len(history))
    final_window = sum(r["loss"] for r in history[-min(10, len(history)) :]) / min(10, len(history))
    mean_tok_s = sum(r["tok_per_s"] for r in history[2:]) / max(1, len(history[2:]))
    print(
        f"\n[Done] InitLoss={init_window:.4f} to FinalLoss={final_window:.4f} | "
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
                    "multimodal": args.multimodal,
                    "mtp": args.mtp,
                    "use_chunked_loss": cfg.use_chunked_loss,
                    "hip": args.hip,
                    "qat": args.qat,
                    "batch_size": 1 if args.multimodal else args.batch_size,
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
