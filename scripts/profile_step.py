"""Profile realistic multimodal, packed-sequence, and MTP training steps on MI300X (`gfx942`)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from inkling2_rocm.checkpoint import cast_model_mixed_precision, enable_qat
from inkling2_rocm.config import get_preset_config
from inkling2_rocm.dspark import Inkling2DSparkModel
from inkling2_rocm.lora import (
    DEFAULT_LORA_TARGETS,
    MULTIMODAL_LORA_TARGETS,
    apply_lora,
)
from inkling2_rocm.model import Inkling2LoopForCausalLM, Inkling2LoopForConditionalGeneration


def categorize_kernel(name: str) -> str:
    """Group low-level ROCm GPU kernel names into functional categories."""
    low = name.lower()
    if (
        "inkling_hip" in low
        or "sink_relbias" in low
        or "softcapped_swiglu" in low
        or "block_attn_res" in low
        or "short_conv1d" in low
        or "softcap_ce" in low
        or "nvfp4" in low
        or "mxfp8" in low
    ):
        return "Custom HIP (inkling_hip)"
    if "gemm" in low or "rocblas" in low or "hipblas" in low or "cijk" in low:
        return "GEMM (rocBLAS / hipBLAS)"
    if "triton" in low:
        return "Triton (torch.compile)"
    if "index_add" in low or "scatter" in low or "index_select" in low or "gather" in low or "sort" in low or "bincount" in low:
        return "MoE Routing / Scatter / Gather"
    if "softmax" in low:
        return "Softmax (Attn / CE / AttnRes)"
    if "conv" in low or "unfold" in low:
        return "ShortConv / DynamicConv"
    if "tanh" in low or "sigmoid" in low or "silu" in low or "elementwise" in low or "vectorized_elementwise" in low:
        return "Elementwise (Softcap / Gates / Casts)"
    if "reduce" in low or "norm" in low or "rsqrt" in low:
        return "Norm / Reduction (RMSNorm / L2Clip)"
    if "cat" in low or "memcpy" in low or "copy" in low or "fill" in low:
        return "Memory Copy / Cat / Zero"
    return "Other"


def _build_synthetic_batch(
    cfg,
    batch_size: int,
    seq_len: int,
    *,
    multimodal: bool,
    packed: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor | None]:
    """Construct synthetic text/multimodal/packed-document tensors without host image decoding overhead."""
    input_ids = torch.randint(0, max(128, cfg.unpadded_vocab_size - 128), (batch_size, seq_len), device=device)
    labels = input_ids.clone()
    pixel_values = None
    image_grid_thw = None

    if multimodal and cfg.vision_config is not None:
        vcfg = cfg.vision_config
        gh, gw = 8, 8  # 64 merged visual tokens per image
        n_merged_per_img = gh * gw
        if n_merged_per_img * batch_size >= seq_len * batch_size // 2:
            gh = gw = 4
            n_merged_per_img = gh * gw
        side = vcfg.spatial_merge_size * vcfg.patch_size
        pixel_values = torch.randn(
            batch_size * n_merged_per_img,
            side,
            side,
            vcfg.num_channels,
            device=device,
            dtype=dtype,
        )
        image_grid_thw = torch.tensor(
            [[1, gh, gw] for _ in range(batch_size)],
            device=device,
            dtype=torch.long,
        )
        for b in range(batch_size):
            input_ids[b, 4 : 4 + n_merged_per_img] = cfg.image_token_id
            labels[b, 4 : 4 + n_merged_per_img] = -100

    document_ids = None
    if packed:
        document_ids = torch.zeros((batch_size, seq_len), device=device, dtype=torch.long)
        s1 = seq_len // 3
        s2 = (2 * seq_len) // 3
        document_ids[:, s1:s2] = 1
        document_ids[:, s2:] = 2

    return {
        "input_ids": input_ids,
        "labels": labels,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "document_ids": document_ids,
    }


def run_profile(
    preset: str,
    batch_size: int,
    seq_len: int,
    compile_model: bool,
    qat_mode: str | None,
    use_hip: bool,
    rocprof_only: bool,
    optimizer_name: str,
    *,
    multimodal: bool = False,
    packed: bool = False,
    mtp: bool = False,
    use_lora: bool = False,
    use_chunked_loss: bool = True,
    loss_chunk_size: int = 2048,
    loop_ckpt: bool = False,
    grad_ckpt: bool = False,
    json_out: str | None = None,
) -> dict:
    """Warm up and profile one training step, printing latency, VRAM, and kernel histograms."""
    if use_hip:
        from inkling2_rocm.kernels import enable_hip_kernels

        enable_hip_kernels()

    cfg = get_preset_config(
        preset,
        multimodal=multimodal,
        mtp=mtp,
        use_hip_kernels=use_hip,
        use_chunked_loss=use_chunked_loss,
        loss_chunk_size=loss_chunk_size,
        loop_checkpointing=loop_ckpt,
        layer_checkpointing=grad_ckpt,
        freeze_vision_tower=False,
        freeze_projector=False,
        freeze_decoder=False,
    )
    device = torch.device("cuda:0")
    with device:
        if multimodal:
            model = Inkling2LoopForConditionalGeneration(cfg)
        else:
            model = Inkling2LoopForCausalLM(cfg)
        cast_model_mixed_precision(model, torch.bfloat16)

        dspark = None
        if mtp and cfg.mtp_config is not None:
            dspark = Inkling2DSparkModel(cfg.mtp_config).to(dtype=torch.bfloat16)

    if use_lora:
        targets = MULTIMODAL_LORA_TARGETS if multimodal else DEFAULT_LORA_TARGETS
        unfreeze = ("merger.",) if multimodal else ()
        lora_summary = apply_lora(model, rank=16, alpha=32.0, target_suffixes=targets, unfreeze_prefixes=unfreeze)
        print(
            f"[LoRA] adapted={lora_summary.adapted_layers} trainable={lora_summary.trainable_params / 1e6:.2f}M "
            f"({lora_summary.trainable_pct:.3f}%)"
        )

    if qat_mode:
        enable_qat(model, qat_mode=qat_mode)
    model.train()
    if dspark is not None:
        dspark.train()

    if compile_model:
        model = torch.compile(model, dynamic=False)

    batch = _build_synthetic_batch(
        cfg,
        batch_size,
        seq_len,
        multimodal=multimodal,
        packed=packed,
        device=device,
        dtype=torch.bfloat16,
    )
    aux_ids = tuple(cfg.mtp_config.target_layer_ids) if (dspark is not None and cfg.mtp_config is not None) else None

    params = [p for p in model.parameters() if p.requires_grad]
    if dspark is not None:
        params.extend(p for p in dspark.parameters() if p.requires_grad)

    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(params, lr=1e-4, foreach=True)
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(params, lr=1e-4, foreach=True)
    else:
        optimizer = None

    text_core = model.model.language_model if multimodal else model.model

    def step():
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        else:
            model.zero_grad(set_to_none=True)
            if dspark is not None:
                dspark.zero_grad(set_to_none=True)

        fwd_kwargs = {
            "input_ids": batch["input_ids"],
            "labels": batch["labels"],
            "document_ids": batch["document_ids"],
            "aux_layer_ids": aux_ids,
        }
        if multimodal:
            fwd_kwargs["pixel_values"] = batch["pixel_values"]
            fwd_kwargs["image_grid_thw"] = batch["image_grid_thw"]

        out = model(**fwd_kwargs)
        total_loss = out["loss"]
        if dspark is not None:
            mtp_out = dspark.forward_train(
                batch["input_ids"],
                out["aux_hidden_states"],
                text_core.embed_tokens,
                text_core.embed_tokens.embed_norm,
                model.lm_head.weight,
                labels=batch["labels"],
                max_blocks=4,
            )
            total_loss = total_loss + 0.3 * mtp_out["loss"]

        total_loss.backward()
        if optimizer is not None:
            optimizer.step()
        return total_loss

    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        step()
    torch.cuda.synchronize()

    iters = 5
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - t0) * 1000.0 / iters
    tok_per_s = (batch_size * seq_len) / (step_ms / 1000.0)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print(
        f"\n[Profile] preset={preset} B={batch_size} S={seq_len} mm={multimodal} packed={packed} "
        f"mtp={mtp} lora={use_lora} chunk_loss={use_chunked_loss} compile={compile_model} qat={qat_mode} hip={use_hip}"
    )
    print(f"  Avg step (fwd+bwd+opt): {step_ms:.2f} ms | {tok_per_s:.0f} tok/s | Peak VRAM: {peak_gb:.2f} GB")

    summary: dict = {
        "preset": preset,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "multimodal": multimodal,
        "packed": packed,
        "mtp": mtp,
        "lora": use_lora,
        "use_chunked_loss": use_chunked_loss,
        "loss_chunk_size": loss_chunk_size,
        "loop_ckpt": loop_ckpt,
        "grad_ckpt": grad_ckpt,
        "compile": compile_model,
        "qat": qat_mode,
        "hip": use_hip,
        "optimizer": optimizer_name,
        "step_ms": round(step_ms, 2),
        "tok_per_s": round(tok_per_s, 1),
        "peak_vram_gb": round(peak_gb, 3),
    }

    if rocprof_only:
        if json_out:
            Path(json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(json_out).write_text(json.dumps(summary, indent=2))
        return summary

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        with_stack=False,
    ) as prof:
        step()
        torch.cuda.synchronize()

    events = prof.key_averages()
    print("\n=== Top 25 GPU Kernels (by device time) ===")
    print(events.table(sort_by="cuda_time_total", row_limit=25))

    cat_us: dict[str, float] = {}
    cat_calls: dict[str, int] = {}
    kern_us: dict[str, float] = {}
    kern_calls: dict[str, int] = {}
    total_gpu_us = 0.0
    for evt in prof.events():
        dt = getattr(evt, "device_time_total", 0.0)
        if dt > 0 and str(getattr(evt, "device_type", "")).endswith("CUDA"):
            c = categorize_kernel(evt.name)
            cat_us[c] = cat_us.get(c, 0.0) + dt
            cat_calls[c] = cat_calls.get(c, 0) + 1
            kern_us[evt.name] = kern_us.get(evt.name, 0.0) + dt
            kern_calls[evt.name] = kern_calls.get(evt.name, 0) + 1
            total_gpu_us += dt

    if total_gpu_us > 0:
        print("\n=== Top 25 Raw Device Kernels ===")
        top_raw = []
        for kname, us in sorted(kern_us.items(), key=lambda x: -x[1])[:25]:
            pct = 100.0 * us / total_gpu_us
            short = kname if len(kname) <= 78 else kname[:75] + "..."
            print(f"  {us/1000:7.2f} ms ({pct:4.1f}%) [{kern_calls[kname]:5d}x] {short}")
            top_raw.append({"kernel": kname, "ms": round(us / 1000.0, 3), "pct": round(pct, 2), "calls": kern_calls[kname]})

        print("\n=== GPU Kernel Breakdown by Category ===")
        cats = {}
        for c, us in sorted(cat_us.items(), key=lambda x: -x[1]):
            pct = 100.0 * us / total_gpu_us
            print(f"  {c:<38s} : {us/1000:8.2f} ms ({pct:5.1f}%)  [{cat_calls[c]:5d} launches]")
            cats[c] = {"ms": round(us / 1000.0, 3), "pct": round(pct, 2), "calls": cat_calls[c]}
        print(f"  {'TOTAL GPU kernel time':<38s} : {total_gpu_us/1000:8.2f} ms (wall={step_ms:.2f} ms)")
        summary["total_gpu_ms"] = round(total_gpu_us / 1000.0, 2)
        summary["categories"] = cats
        summary["top_kernels"] = top_raw

    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Profile multimodal, packed, and MTP training steps")
    p.add_argument("--preset", default="inkling2_mini")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--qat", default=None, choices=[None, "mixed", "nvfp4", "mxfp8"])
    p.add_argument("--hip", action="store_true")
    p.add_argument("--multimodal", action="store_true")
    p.add_argument("--packed", action="store_true")
    p.add_argument("--mtp", action="store_true")
    p.add_argument("--lora", action="store_true")
    p.add_argument("--no-chunked-loss", action="store_true")
    p.add_argument("--loss-chunk-size", type=int, default=2048)
    p.add_argument("--loop-ckpt", action="store_true")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--rocprof-only", action="store_true")
    p.add_argument("--optimizer", default="sgd", choices=["sgd", "adamw", "none"])
    p.add_argument("--json-out", default=None)
    args = p.parse_args()
    run_profile(
        args.preset,
        args.batch_size,
        args.seq_len,
        args.compile,
        args.qat,
        args.hip,
        args.rocprof_only,
        args.optimizer,
        multimodal=args.multimodal,
        packed=args.packed,
        mtp=args.mtp,
        use_lora=args.lora,
        use_chunked_loss=not args.no_chunked_loss,
        loss_chunk_size=args.loss_chunk_size,
        loop_ckpt=args.loop_ckpt,
        grad_ckpt=args.grad_ckpt,
        json_out=args.json_out,
    )


if __name__ == "__main__":
    main()
