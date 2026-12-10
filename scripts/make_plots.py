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

"""Generate publication-quality plots in assets/ from recorded MI300X experiment JSONs."""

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
    rows = json.loads(bench_json.read_text())
    labels = [f"{r['name']}\n({r['shape']})" for r in rows]
    y = np.arange(len(rows))
    sp_eager = [r["speedup_vs_eager"] for r in rows]
    sp_comp = [r["speedup_vs_compile"] if not (r["speedup_vs_compile"] is None or math.isnan(r["speedup_vs_compile"])) else 0.0 for r in rows]
    bw_pct = [r["pct_mi300x_peak"] for r in rows]
    tflops_map = {i: r.get("tflops") for i, r in enumerate(rows) if "tflops" in r}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]}, sharey=True)

    # Panel 1: Speedups vs Eager (log) and torch.compile (annotated cleanly)
    bars_comp = ax1.barh(y - 0.18, sp_comp, height=0.34, color="#2563eb", label="Speedup vs torch.compile")
    bars_eager = ax1.barh(y + 0.18, sp_eager, height=0.34, color="#f97316", alpha=0.88, label="Speedup vs Eager PyTorch")
    ax1.axvline(1.0, color="#374151", linestyle="--", linewidth=1.2, label="1.0x parity")
    ax1.set_xscale("log")
    ax1.set_xlim(0.7, 220)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Speedup Ratio (log scale, higher is better)")
    ax1.set_title("Custom gfx942 HIP Kernels vs Eager & torch.compile")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5)

    for i, (bc, be) in enumerate(zip(bars_comp, bars_eager)):
        vc = sp_comp[i]
        ve = sp_eager[i]
        if vc > 0:
            ax1.text(vc * 1.07, bc.get_y() + bc.get_height() / 2, f"{vc:.2f}x", va="center", fontsize=8, color="#1d4ed8", fontweight="bold")
        else:
            ax1.text(1.12, bc.get_y() + bc.get_height() / 2, "Inductor CRASH", va="center", fontsize=7.8, color="#dc2626", fontweight="bold")
        ax1.text(ve * 1.07, be.get_y() + be.get_height() / 2, f"{ve:.1f}x", va="center", fontsize=8, color="#c2410c", fontweight="bold")

    # Panel 2: HBM3 Bandwidth & Tensor Core TFLOP/s
    bars_bw = ax2.barh(y, bw_pct, height=0.55, color="#0d9488", alpha=0.9)
    ax2.set_xlim(0, 62)
    ax2.set_xlabel("Effective HBM3 Bandwidth (% of MI300X 5.3 TB/s peak)")
    ax2.set_title("MI300X Hardware Utilization & Roofline Context")
    for i, b in enumerate(bars_bw):
        bw_val = rows[i]["bw_gbs"]
        txt = f"{bw_val:.0f} GB/s ({bw_pct[i]:.1f}%)"
        if i in tflops_map:
            txt += f" | {tflops_map[i]:.1f} TFLOP/s"
        ax2.text(bw_pct[i] + 1.0, b.get_y() + b.get_height() / 2, txt, va="center", fontsize=8, color="#115e59", fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_e2e_step(out_path: Path) -> None:
    # Exact MI300X profiler step results (proxy_medium B=4 S=1024 AdamW, QAT Mixed, and 26.4B inkling2_mini B=2 S=512 SGD)
    categories = [
        "proxy_medium (4.5B)\nB=4, S=1024, AdamW",
        "proxy_medium QAT\nNVFP4+MXFP8, AdamW",
        "Inkling-2-Mini (26.4B)\nB=2, S=512, SGD",
    ]
    eager_ms = [1269.86, 2771.57, 1136.26]
    compile_ms = [1099.20, np.nan, np.nan]
    hip_ms = [968.38, 992.13, 978.65]

    eager_vram = [163.03, 178.12, 122.52]
    compile_vram = [116.05, np.nan, np.nan]
    hip_vram = [107.59, 122.69, 110.92]

    x = np.arange(len(categories))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Latency
    b1 = ax1.bar(x - w, eager_ms, width=w, color="#94a3b8", label="Eager PyTorch")
    b2 = ax1.bar(x, [v if not np.isnan(v) else 0 for v in compile_ms], width=w, color="#2563eb", label="torch.compile")
    b3 = ax1.bar(x + w, hip_ms, width=w, color="#0d9488", label="Custom HIP (inkling2-rocm)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=9)
    ax1.set_ylabel("Step Time (ms / fwd+bwd+opt, lower is better)")
    ax1.set_ylim(0, 3200)
    ax1.set_title("End-to-End Training Step Latency on MI300X")
    ax1.legend(loc="upper right", fontsize=8.5)

    for i in range(len(categories)):
        ax1.text(x[i] - w, eager_ms[i] + 55, f"{eager_ms[i]:.0f}ms", ha="center", fontsize=8.2)
        if not np.isnan(compile_ms[i]):
            ax1.text(x[i], compile_ms[i] + 55, f"{compile_ms[i]:.0f}ms", ha="center", fontsize=8.2, color="#1d4ed8")
        else:
            ax1.text(x[i], 110, "N/A", ha="center", fontsize=7.5, color="#64748b", rotation=90)
        sp = eager_ms[i] / hip_ms[i]
        ax1.text(x[i] + w, hip_ms[i] + 55, f"{hip_ms[i]:.0f}ms\n({sp:.2f}x)", ha="center", fontsize=8.2, color="#0f766e", fontweight="bold")

    # Peak VRAM
    ax2.bar(x - w, eager_vram, width=w, color="#94a3b8", label="Eager PyTorch")
    ax2.bar(x, [v if not np.isnan(v) else 0 for v in compile_vram], width=w, color="#2563eb", label="torch.compile")
    ax2.bar(x + w, hip_vram, width=w, color="#0d9488", label="Custom HIP (inkling2-rocm)")
    ax2.axhline(192.0, color="#dc2626", linestyle=":", linewidth=1.2, label="MI300X HBM3 Limit (192 GB)")

    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=9)
    ax2.set_ylabel("Peak Allocated VRAM (GB, lower is better)")
    ax2.set_ylim(0, 210)
    ax2.set_title("Peak Memory Footprint Across Real Configurations")
    ax2.legend(loc="upper right", fontsize=8.5)

    for i in range(len(categories)):
        ax2.text(x[i] - w, eager_vram[i] + 4, f"{eager_vram[i]:.1f}G", ha="center", fontsize=8.2)
        if not np.isnan(compile_vram[i]):
            ax2.text(x[i], compile_vram[i] + 4, f"{compile_vram[i]:.1f}G", ha="center", fontsize=8.2, color="#1d4ed8")
        else:
            ax2.text(x[i], 10, "N/A", ha="center", fontsize=7.5, color="#64748b", rotation=90)
        delta = hip_vram[i] - eager_vram[i]
        ax2.text(x[i] + w, hip_vram[i] + 4, f"{hip_vram[i]:.1f}G\n({delta:+.1f}G)", ha="center", fontsize=8.2, color="#0f766e", fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fineweb_pretraining(train_json: Path, out_path: Path) -> None:
    d = json.loads(train_json.read_text())
    hist = d["history"]
    steps = [r["step"] for r in hist]
    loss = [r["loss"] for r in hist]
    ema = [r["ema_loss"] for r in hist]
    gnorm = [r["grad_norm"] for r in hist]
    active_pct = [r["active_expert_frac"] * 100.0 for r in hist]
    max_load = [r["max_load_ratio"] for r in hist]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    ax1.plot(steps, loss, color="#93c5fd", linewidth=1.2, alpha=0.8, label="Raw step loss")
    ax1.plot(steps, ema, color="#1d4ed8", linewidth=2.3, label="EMA loss (0.9)")
    ax1.set_xlabel("Training Step (FineWeb-Edu sample-10BT, B=8, S=512)")
    ax1.set_ylabel("Cross-Entropy Loss", color="#1d4ed8")
    ax1.set_title(f"proxy_small ({d['params']/1e9:.2f}B, {d['effective_layers']} eff. layers) FineWeb-Edu Pretraining")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(steps, gnorm, color="#f97316", linewidth=1.2, alpha=0.65, label="Grad norm")
    ax1_r.set_ylabel("Gradient Norm", color="#c2410c")
    ax1_r.set_ylim(0, max(gnorm) * 1.25)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)

    ax2.plot(steps, active_pct, color="#0d9488", linewidth=2.2, label="Active Experts (%)")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Active Experts (%)", color="#0f766e")
    ax2.set_ylim(55, 105)
    ax2.set_title("Aux-Loss-Free Router Balancing (e_score_correction_bias)")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(steps, max_load, color="#dc2626", linewidth=2.0, linestyle="--", label="Max Load Ratio (max/mean)")
    ax2_r.set_ylabel("Max Load Ratio (ideal = 1.0x)", color="#b91c1c")
    ax2_r.set_ylim(0, max(max_load) * 1.15)

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_loop_ablation_and_lora(ablation_json: Path, finetune_json: Path, out_path: Path) -> None:
    ab = json.loads(ablation_json.read_text())["scaling"]
    ft = json.loads(finetune_json.read_text())

    passes = sorted({r["loop_passes"] for r in ab})
    no_ckpt = [next(r for r in ab if r["loop_passes"] == p and not r["loop_checkpointing"]) for p in passes]
    yes_ckpt = [next(r for r in ab if r["loop_passes"] == p and r["loop_checkpointing"]) for p in passes]

    eff_labels = [f"{r['loop_passes']} pass\n({r['effective_layers']}L)" for r in no_ckpt]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Left: Loop Checkpointing VRAM & Throughput Tradeoff
    ax1.plot(passes, [r["peak_vram_gb"] for r in no_ckpt], "o-", color="#dc2626", linewidth=2.2, label="Peak VRAM (no loop_ckpt)")
    ax1.plot(passes, [r["peak_vram_gb"] for r in yes_ckpt], "s-", color="#0d9488", linewidth=2.2, label="Peak VRAM (loop_checkpointing=True)")
    for i, p in enumerate(passes):
        y_off_no = -14 if p == 2 else 8
        ax1.annotate(f"{no_ckpt[i]['peak_vram_gb']:.1f}G", (p, no_ckpt[i]["peak_vram_gb"]), textcoords="offset points", xytext=(0, y_off_no), ha="center", fontsize=8.5, color="#b91c1c")
        ax1.annotate(f"{yes_ckpt[i]['peak_vram_gb']:.1f}G", (p, yes_ckpt[i]["peak_vram_gb"]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color="#0f766e")

    ax1.set_xticks(passes)
    ax1.set_xticklabels(eff_labels)
    ax1.set_ylabel("Peak Allocated VRAM (GB)")
    ax1.set_ylim(55, 148)
    ax1.set_title("Looped-Depth VRAM Scaling (4.54B Physical Weights)")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(passes, [r["tok_per_s"] for r in no_ckpt], "^--", color="#2563eb", alpha=0.75, label="tok/s (no loop_ckpt)")
    ax1_r.plot(passes, [r["tok_per_s"] for r in yes_ckpt], "v:", color="#6366f1", alpha=0.75, label="tok/s (loop_ckpt=True)")
    ax1_r.set_ylabel("Throughput (tokens/s)", color="#1d4ed8")
    ax1_r.set_ylim(1800, 11000)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8)

    # Right: Real 26.4B Inkling-2-Mini LoRA SFT loss convergence
    ft_steps = np.arange(1, len(ft["losses"]) + 1)
    ax2.plot(ft_steps, ft["losses"], "o-", color="#7c3aed", linewidth=2.2, markersize=4.5)
    ax2.set_xlabel("LoRA Fine-Tuning Step (rank=16, 12.34M trainable / 26.08B total)")
    ax2.set_ylabel("SFT Cross-Entropy Loss")
    ax2.set_title(f"26.4B Inkling-2-Mini LoRA SFT on Single MI300X ({ft['peak_vram_gb']:.2f} GB VRAM)")
    ax2.annotate(
        f"Init: {ft['initial_loss']:.2f}",
        (1, ft["losses"][0]),
        textcoords="offset points",
        xytext=(14, 6),
        fontsize=8.8,
        fontweight="bold",
        color="#5b21b6",
    )
    ax2.annotate(
        f"Final: {ft['final_loss']:.4f}\n({ft['mean_tok_per_s']:.0f} tok/s, {ft['peak_vram_gb']:.1f} GB)",
        (len(ft_steps), ft["losses"][-1]),
        textcoords="offset points",
        xytext=(-10, 26),
        ha="right",
        fontsize=8.8,
        fontweight="bold",
        color="#5b21b6",
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scratch-dir", default="/root/.gemini/antigravity-cli/brain/c89a0c2c-eb34-4e1c-93d5-ed7135792540/scratch")
    p.add_argument("--assets-dir", default="assets")
    args = p.parse_args()

    sdir = Path(args.scratch_dir)
    adir = Path(args.assets_dir)
    adir.mkdir(parents=True, exist_ok=True)

    plot_kernel_speedups(sdir / "bench_all.json", adir / "kernel_speedups.png")
    plot_e2e_step(adir / "e2e_step_speedup.png")
    plot_fineweb_pretraining(sdir / "train_proxy_fineweb.json", adir / "fineweb_pretraining.png")
    plot_loop_ablation_and_lora(sdir / "ablation_loops.json", sdir / "finetune_real.json", adir / "loop_ablation_and_lora.png")
    print("Generated all 4 figures in", adir.resolve())


if __name__ == "__main__":
    main()
