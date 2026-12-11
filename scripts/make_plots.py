"""Render benchmark, profiling, multimodal fine-tuning, and speculative decoding plots into `assets/`."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
    }
)


def plot_kernel_speedups(bench_json: Path, out_path: Path) -> None:
    """Plot custom gfx942 HIP kernel speedups vs Eager/torch.compile and MI300X HBM3 bandwidth."""
    rows = json.loads(bench_json.read_text())
    labels = [f"{r['name']}\n({r['shape']})" for r in rows]
    y = np.arange(len(rows))
    sp_eager = [r["speedup_vs_eager"] for r in rows]
    sp_comp = [
        r["speedup_vs_compile"] if not (r["speedup_vs_compile"] is None or math.isnan(r["speedup_vs_compile"])) else 0.0
        for r in rows
    ]
    bw_pct = [r["pct_mi300x_peak"] for r in rows]
    tflops_map = {i: r.get("tflops") for i, r in enumerate(rows) if "tflops" in r}

    fig_h = max(6.4, 0.52 * len(rows))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, fig_h), gridspec_kw={"width_ratios": [1.35, 1.0]}, sharey=True)

    bars_comp = ax1.barh(y - 0.18, sp_comp, height=0.34, color="#2563eb", label="Speedup vs torch.compile")
    bars_eager = ax1.barh(y + 0.18, sp_eager, height=0.34, color="#f97316", alpha=0.88, label="Speedup vs Eager PyTorch")
    ax1.axvline(1.0, color="#374151", linestyle="--", linewidth=1.2, label="1.0x parity")
    ax1.set_xscale("log")
    ax1.set_xlim(0.7, max(200.0, max(sp_eager) * 2.2))
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlabel("Speedup Ratio (log scale, higher is better)")
    ax1.set_title("Custom gfx942 HIP Kernels vs Eager and torch.compile (MI300X)")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5)

    for i, (bc, be) in enumerate(zip(bars_comp, bars_eager)):
        vc = sp_comp[i]
        ve = sp_eager[i]
        if vc > 0:
            ax1.text(vc * 1.07, bc.get_y() + bc.get_height() / 2, f"{vc:.2f}x", va="center", fontsize=7.8, color="#1d4ed8", fontweight="bold")
        else:
            ax1.text(1.12, bc.get_y() + bc.get_height() / 2, "Inductor CRASH", va="center", fontsize=7.5, color="#dc2626", fontweight="bold")
        ax1.text(ve * 1.07, be.get_y() + be.get_height() / 2, f"{ve:.1f}x", va="center", fontsize=7.8, color="#c2410c", fontweight="bold")

    bars_bw = ax2.barh(y, bw_pct, height=0.56, color="#0d9488", alpha=0.9)
    ax2.set_xlim(0, max(62.0, max(bw_pct) * 1.38))
    ax2.set_xlabel("Effective HBM3 Bandwidth (% of MI300X 5.3 TB/s peak)")
    ax2.set_title("MI300X Hardware Bandwidth and Tensor Core Throughput")
    for i, b in enumerate(bars_bw):
        bw_val = rows[i]["bw_gbs"]
        txt = f"{bw_val:.0f} GB/s ({bw_pct[i]:.1f}%)"
        if i in tflops_map:
            txt += f" | {tflops_map[i]:.1f} TFLOP/s"
        ax2.text(bw_pct[i] + 0.9, b.get_y() + b.get_height() / 2, txt, va="center", fontsize=7.8, color="#115e59", fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_e2e_and_packed_scaling(
    sdir: Path,
    out_path: Path,
) -> None:
    """Plot before/after Step-6 end-to-end profiles and packed + chunked softcap CE scaling."""
    p26_before = json.loads((sdir / "profile_26b_mm_packed_lora.json").read_text())
    p26_after = json.loads((sdir / "profile_26b_mm_packed_lora_after.json").read_text())
    pm_before = json.loads((sdir / "profile_proxy_medium_mm_packed_mtp.json").read_text())
    pm_after = json.loads((sdir / "profile_proxy_medium_mm_packed_mtp_after.json").read_text())
    chunked_rows = json.loads((sdir / "ablation_packed_chunked.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.1))

    cats = [
        "26.4B Inkling-2-Mini\nMM + Packed + LoRA (B=1, S=2048)",
        "4.5B proxy_medium\nMM + Packed + MTP (B=2, S=1024)",
    ]
    before_ms = [p26_before["step_ms"], pm_before["step_ms"]]
    after_ms = [p26_after["step_ms"], pm_after["step_ms"]]
    before_gb = [p26_before["peak_vram_gb"], pm_before["peak_vram_gb"]]
    after_gb = [p26_after["peak_vram_gb"], pm_after["peak_vram_gb"]]

    x = np.arange(len(cats))
    w = 0.32
    ax1.bar(x - w / 2, before_ms, width=w, color="#94a3b8", label="Pre-Extension Packed Fallback")
    ax1.bar(x + w / 2, after_ms, width=w, color="#0d9488", label="With Packed doc_ids + SoftcapCE + DynConv HIP")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9)
    ax1.set_ylabel("Step Latency (ms for fwd+bwd+opt, lower is better)")
    ax1.set_ylim(0, max(before_ms) * 1.28)
    ax1.set_title("Packed Multimodal Training Step Optimization on MI300X")
    ax1.legend(loc="upper right", fontsize=8.3)

    for i in range(len(cats)):
        sp = before_ms[i] / after_ms[i]
        dg = after_gb[i] - before_gb[i]
        ax1.text(x[i] - w / 2, before_ms[i] + 28, f"{before_ms[i]:.0f} ms\n({before_gb[i]:.1f} GB)", ha="center", fontsize=8.2, color="#475569")
        ax1.text(x[i] + w / 2, after_ms[i] + 28, f"{after_ms[i]:.0f} ms ({sp:.2f}x)\n({after_gb[i]:.1f} GB, {dg:+.1f}G)", ha="center", fontsize=8.2, color="#0f766e", fontweight="bold")

    seqs = sorted({r["seq_len"] for r in chunked_rows})
    v_chunked = [next(r["peak_vram_gb"] for r in chunked_rows if r["seq_len"] == s and r["chunked_loss"]) for s in seqs]
    v_eager = [next(r["peak_vram_gb"] for r in chunked_rows if r["seq_len"] == s and not r["chunked_loss"]) for s in seqs]
    t_chunked = [next(r["tok_s"] for r in chunked_rows if r["seq_len"] == s and r["chunked_loss"]) for s in seqs]

    x2 = np.arange(len(seqs))
    w2 = 0.34
    ax2.bar(x2 - w2 / 2, v_eager, width=w2, color="#f97316", alpha=0.88, label="Materialized [B, S, V=200K] Logits")
    ax2.bar(x2 + w2 / 2, v_chunked, width=w2, color="#2563eb", label="HIP Chunked Softcap CE (use_chunked_loss=True)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"S={s}\n(doc_ids packed)" for s in seqs], fontsize=9)
    ax2.set_ylabel("Peak Allocated VRAM (GB, lower is better)")
    ax2.set_ylim(0, max(v_eager) * 1.24)
    ax2.set_title("Packed Document Scaling & Chunked Softcap CE Memory (4.5B, B=2)")
    ax2.legend(loc="upper left", fontsize=8.3)

    for i in range(len(seqs)):
        dv = v_chunked[i] - v_eager[i]
        ax2.text(x2[i] - w2 / 2 - 0.02, v_eager[i] + 2.2, f"{v_eager[i]:.1f}G", ha="center", fontsize=8.0, color="#c2410c")
        ax2.text(x2[i] + w2 / 2 + 0.04, v_chunked[i] + 2.2, f"{v_chunked[i]:.1f}G\n({dv:+.1f}G)\n{t_chunked[i]:.0f} tok/s", ha="center", fontsize=7.6, color="#1d4ed8", fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_multimodal_finetune_and_dspark(
    ft_json: Path,
    gen_json: Path,
    out_path: Path,
) -> None:
    """Plot 26.4B ChartQA multimodal LoRA loss curve and DSpark speculative decoding speedup."""
    ft = json.loads(ft_json.read_text())
    gen = json.loads(gen_json.read_text())
    spec = gen["dspark_speculative"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))

    steps = np.arange(1, len(ft["losses"]) + 1)
    ax1.plot(steps, ft["losses"], "o-", color="#7c3aed", linewidth=2.2, markersize=4.5, label="ChartQA Packed LoRA + Merger SFT Loss")
    ax1.set_ylim(-0.2, max(ft["losses"]) * 1.18)
    ax1.set_xlabel(f"Step (r={ft['rank']}, {ft['trainable_params']/1e6:.2f}M trainable / {ft['total_params']/1e9:.2f}B total)")
    ax1.set_ylabel("Chunked Softcap Cross-Entropy Loss")
    ax1.set_title(f"26.7B Multimodal ChartQA LoRA+Projector SFT ({ft['peak_vram_gb']:.2f} GB VRAM)")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.annotate(
        f"Init: {ft['initial_loss']:.2f}",
        (1, ft["losses"][0]),
        textcoords="offset points",
        xytext=(-2, -26),
        ha="left",
        fontsize=8.5,
        fontweight="bold",
        color="#5b21b6",
    )
    ax1.annotate(
        f"Final: {ft['final_loss']:.4f}\n({ft['mean_tok_per_s']:.0f} tok/s, {ft['peak_vram_gb']:.1f} GB)",
        (len(steps), ft["losses"][-1]),
        textcoords="offset points",
        xytext=(-12, 85),
        ha="right",
        fontsize=8.5,
        fontweight="bold",
        color="#5b21b6",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#ddd6fe", alpha=0.92),
    )

    p_labels = [r["prompt_type"] for r in spec]
    ar_tps = [r["ar_decode_tok_s"] for r in spec]
    sp_tps = [r["dspark_decode_tok_s"] for r in spec]
    x = np.arange(len(p_labels))
    w = 0.34

    ax2.bar(x - w / 2, ar_tps, width=w, color="#94a3b8", label="Autoregressive (KV + 4-Tap Conv Cache)")
    ax2.bar(x + w / 2, sp_tps, width=w, color="#0d9488", label="DSpark Speculative (mtp.safetensors, Block-8)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(p_labels, fontsize=9.2)
    ax2.set_ylabel("Decode Throughput (tokens/s, higher is better)")
    ax2.set_ylim(0, max(sp_tps) * 1.32)
    ax2.set_title("26.4B Inkling-2-Mini Decode Speedup via DSpark MTP on MI300X")
    ax2.legend(loc="upper left", fontsize=8.5)

    for i, r in enumerate(spec):
        ax2.text(x[i] - w / 2, ar_tps[i] + 0.25, f"{ar_tps[i]:.2f}\ntok/s", ha="center", fontsize=8.2, color="#475569")
        ax2.text(
            x[i] + w / 2,
            sp_tps[i] + 0.25,
            f"{sp_tps[i]:.2f} tok/s ({r['speedup']:.2f}x)\nacc={r['mean_accepted_per_step']:.2f}/7 ({r['acceptance_rate']*100:.1f}%)",
            ha="center",
            fontsize=8.0,
            color="#0f766e",
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_proxy_mm_mtp_and_varloop(
    train_json: Path,
    gen_json: Path,
    out_path: Path,
) -> None:
    """Plot scratch multimodal + DSpark MTP pretraining curves and variable-loop decode scaling."""
    tr = json.loads(train_json.read_text())
    vl = json.loads(gen_json.read_text())["varloop_decode_scaling"]
    hist = tr["history"]

    steps = [r["step"] for r in hist]
    lm_loss = [r["loss"] for r in hist]
    ema_loss = [r["ema_loss"] for r in hist]
    mtp_loss = [r["mtp_loss"] for r in hist]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))

    ax1.plot(steps, lm_loss, color="#93c5fd", linewidth=1.2, alpha=0.75, label="LM step loss")
    ax1.plot(steps, ema_loss, color="#1d4ed8", linewidth=2.2, label="LM EMA loss (0.9)")
    ax1.plot(steps, mtp_loss, color="#0d9488", linewidth=2.0, linestyle="--", label="DSpark MTP loss")
    ax1.set_xlabel("Training Step (Packed ChartQA Multimodal + MTP)")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"{tr['preset']} ({tr['params']/1e9:.2f}B, {tr['effective_layers']}L) Joint MM + MTP Smoke Run ({tr['peak_vram_gb']:.1f} GB)")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.annotate(
        f"Init LM: {tr['init_loss']:.2f} -> Final EMA: {ema_loss[-1]:.2f}\nMTP: {mtp_loss[0]:.2f} -> {mtp_loss[-1]:.2f} ({tr['mean_tok_per_s']:.0f} tok/s)",
        (steps[-1], ema_loss[-1]),
        textcoords="offset points",
        xytext=(-6, 130),
        ha="right",
        fontsize=8.3,
        color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
    )

    passes = [r["passes"] for r in vl]
    tps = [r["decode_tok_s"] for r in vl]
    kv_mb = [r["kv_cache_mb"] for r in vl]
    plabels = [f"{r['passes']} pass\n({r['effective_layers']}L)" for r in vl]

    ax2.plot(passes, tps, "o-", color="#2563eb", linewidth=2.3, markersize=6, label="Decode tok/s")
    ax2.set_xlim(0.6, 5.4)
    ax2.set_xticks(passes)
    ax2.set_xticklabels(plabels, fontsize=9)
    ax2.set_ylabel("Decode Throughput (tokens/s)", color="#1d4ed8")
    ax2.set_ylim(0, max(tps) * 1.25)
    ax2.set_title("TML-d24-varloop-research Runtime Depth Scaling (26.4B)")

    for p_v, tv in zip(passes, tps):
        ax2.annotate(f"{tv:.2f} tok/s", (p_v, tv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.3, color="#1d4ed8", fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(passes, kv_mb, "s--", color="#dc2626", linewidth=2.0, markersize=5.5, label="Active KV+Conv Cache (MB)")
    ax2_r.set_ylabel("KV + 4-Tap Conv Cache (MB)", color="#b91c1c")
    ax2_r.set_ylim(0, max(kv_mb) * 1.35)
    for p_v, kv in zip(passes, kv_mb):
        ax2_r.annotate(f"{kv:.1f} MB", (p_v, kv), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.0, color="#b91c1c")

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper center", fontsize=8.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate benchmark, profiling, multimodal, and DSpark plots under assets/")
    p.add_argument("--scratch-dir", default="runs")
    p.add_argument("--assets-dir", default="assets")
    args = p.parse_args()

    sdir = Path(args.scratch_dir)
    adir = Path(args.assets_dir)
    adir.mkdir(parents=True, exist_ok=True)

    plot_kernel_speedups(sdir / "bench_kernels.json", adir / "kernel_speedups.png")
    plot_e2e_and_packed_scaling(sdir, adir / "e2e_step_speedup.png")
    plot_multimodal_finetune_and_dspark(
        sdir / "finetune_multimodal_26b.json",
        sdir / "bench_generate.json",
        adir / "multimodal_finetune_and_dspark.png",
    )
    plot_proxy_mm_mtp_and_varloop(
        sdir / "train_proxy_mm_mtp.json",
        sdir / "bench_generate.json",
        adir / "proxy_mm_mtp_and_varloop.png",
    )
    print("Generated all 4 figures in", adir.resolve())


if __name__ == "__main__":
    main()
