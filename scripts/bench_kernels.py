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

"""Microbenchmark suite comparing gfx942 HIP kernels vs Eager PyTorch & torch.compile."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from inkling2_rocm.checkpoint import dequantize_nvfp4_experts, mxfp8_fake_quant_ste, nvfp4_fake_quant_ste, quantize_to_nvfp4
from inkling2_rocm.model import build_masks_and_distances, sink_attention_forward
from inkling2_rocm.kernels import (
    block_attn_res as hip_block_attn_res,
    mxfp8_ste_fake_quant as hip_mxfp8_ste,
    nvfp4_dequantize as hip_nvfp4_dequant,
    nvfp4_ste_fake_quant as hip_nvfp4_ste,
    short_conv1d as hip_short_conv1d,
    sink_relbias_attention as hip_sink_relbias_attn,
    softcapped_swiglu_fused as hip_softcapped_swiglu_fused,
)
from inkling2_rocm.kernels.build import load_hip_extension

MI300X_PEAK_BW_GBS = 5300.0  # 5.3 TB/s HBM3 peak bandwidth


def _time_cuda_fn(fn: Callable[[], None], warmup: int = 25, iters: int = 80) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    return statistics.median(times_ms)


def _format_row(name: str, shape: str, eager_ms: float, compile_ms: float, hip_ms: float, total_bytes: int) -> dict:
    bw_gbs = (total_bytes / 1e9) / (hip_ms / 1e3)
    pct_peak = 100.0 * bw_gbs / MI300X_PEAK_BW_GBS
    sp_eager = eager_ms / hip_ms
    sp_comp = compile_ms / hip_ms
    print(
        f"{name:<30} {shape:<18} | Eager: {eager_ms:7.3f} ms | Compile: {compile_ms:7.3f} ms | "
        f"HIP: {hip_ms:7.3f} ms | vs Eager: {sp_eager:5.2f}x | vs Comp: {sp_comp:5.2f}x | "
        f"BW: {bw_gbs:7.1f} GB/s ({pct_peak:4.1f}%)"
    )
    return {
        "name": name,
        "shape": shape,
        "eager_ms": round(eager_ms, 4),
        "compile_ms": round(compile_ms, 4),
        "hip_ms": round(hip_ms, 4),
        "speedup_vs_eager": round(sp_eager, 3),
        "speedup_vs_compile": round(sp_comp, 3),
        "hbm_bytes": int(total_bytes),
        "bw_gbs": round(bw_gbs, 2),
        "pct_mi300x_peak": round(pct_peak, 2),
    }


def bench_softcapped_swiglu() -> dict:
    rows, inter = 8192, 1152
    gu = (torch.randn(rows, 2 * inter, device="cuda", dtype=torch.bfloat16) * 1.5).requires_grad_(True)
    go = torch.randn(rows, inter, device="cuda", dtype=torch.bfloat16)

    def ref_fn(x: torch.Tensor) -> torch.Tensor:
        g, u = x.chunk(2, dim=-1)
        gf, uf = g.float(), u.float()
        return (torch.tanh(gf * 0.25) * 4.0 * torch.sigmoid(gf) * torch.tanh(uf * 0.04) * 25.0).to(x.dtype)

    comp_fn = torch.compile(ref_fn)

    def run_eager():
        gu.grad = None
        y = ref_fn(gu)
        y.backward(go)

    def run_compile():
        gu.grad = None
        y = comp_fn(gu)
        y.backward(go)

    def run_hip():
        gu.grad = None
        y = hip_softcapped_swiglu_fused(gu, 4.0, 25.0)
        y.backward(go)

    e_ms = _time_cuda_fn(run_eager)
    c_ms = _time_cuda_fn(run_compile)
    h_ms = _time_cuda_fn(run_hip)
    # Fwd reads gu (2*I*2B) + writes out (I*2B); Bwd reads gu (2*I*2B) + go (I*2B) + writes d_gu (2*I*2B) = 10 * rows * I * 2 bytes
    total_bytes = rows * inter * 2 * 8
    return _format_row("SoftcappedSwiGLU (Fwd+Bwd)", f"{rows}x{inter}", e_ms, c_ms, h_ms, total_bytes)


def bench_block_attn_res(B: int = 4, S: int = 1024, M: int = 4, Q: int = 1, D: int = 2304) -> dict:
    bs = (torch.randn(B, S, M, D, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    pt = (torch.randn(B, S, D, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    q = (torch.randn(Q, D, device="cuda", dtype=torch.float32) * 0.25).requires_grad_(True)
    go = torch.randn(B, S, Q, D, device="cuda", dtype=torch.float32)

    def ref_fn(b: torch.Tensor, p: torch.Tensor, q_: torch.Tensor) -> torch.Tensor:
        stacked = torch.cat([b, p.unsqueeze(-2)], dim=-2).float()
        normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + 1e-6)
        scores = torch.matmul(q_, normed.transpose(-2, -1)) * (D**-0.5)
        w = F.softmax(scores, dim=-1, dtype=torch.float32)
        return torch.matmul(w, normed)

    comp_fn = torch.compile(ref_fn)

    def run(fn):
        bs.grad = None
        pt.grad = None
        q.grad = None
        y = fn(bs, pt, q)
        y.backward(go)

    e_ms = _time_cuda_fn(lambda: run(ref_fn))
    c_ms = _time_cuda_fn(lambda: run(comp_fn))
    h_ms = _time_cuda_fn(lambda: run(hip_block_attn_res))
    # Minimal HBM traffic: fwd reads bs(M*D*2) + pt(D*2), writes out(Q*D*4); bwd reads same + go(Q*D*4), writes d_bs(M*D*2) + d_pt(D*2)
    n_tok = B * S
    total_bytes = n_tok * D * (4 * (M + 1) * 2 + 2 * Q * 4)
    label = "BlockAttnRes (Fwd+Bwd)" if Q == 1 else f"MsgAttnRes Q={Q} (Fwd+Bwd)"
    return _format_row(label, f"{B}x{S} M={M} D={D}", e_ms, c_ms, h_ms, total_bytes)


def bench_short_conv1d(B: int = 4, S: int = 1024, C: int = 1024, K: int = 3) -> dict:
    x = (torch.randn(B, S, C, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    w = (torch.randn(C, 1, K, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    mask = torch.ones(B, S, device="cuda", dtype=torch.bool)
    mask[:, :4] = False
    go = torch.randn(B, S, C, device="cuda", dtype=torch.bfloat16)
    inv_scale = 1.0 / math.sqrt(K + 1)

    def ref_fn(xin: torch.Tensor, win: torch.Tensor, minp: torch.Tensor) -> torch.Tensor:
        xf = xin.float()
        res = xf
        xf = (xf * minp[:, :, None]).transpose(1, 2)
        c_out = F.conv1d(xf, win.squeeze(1).float().unsqueeze(1), padding=K - 1, groups=C)[:, :, :S]
        return ((c_out.transpose(1, 2) + res) * inv_scale).to(xin.dtype)

    comp_fn = torch.compile(ref_fn)

    def run_ref(fn):
        x.grad = None
        w.grad = None
        y = fn(x, w, mask)
        y.backward(go)

    def run_hip():
        x.grad = None
        w.grad = None
        y = hip_short_conv1d(x, w, mask)
        y.backward(go)

    e_ms = _time_cuda_fn(lambda: run_ref(ref_fn))
    c_ms = _time_cuda_fn(lambda: run_ref(comp_fn))
    h_ms = _time_cuda_fn(run_hip)
    # Fwd: read x + write out = 2 * B*S*C*2B; Bwd: read go + x + write dx = 3 * B*S*C*2B -> 5 * B*S*C*2B
    total_bytes = B * S * C * 2 * 5
    return _format_row("ShortConv1D (Fwd+Bwd)", f"{B}x{S}x{C} K={K}", e_ms, c_ms, h_ms, total_bytes)


def bench_nvfp4_dequant() -> dict:
    E, R, C = 128, 2304, 1152
    w_src = torch.randn(E, R, C, device="cuda", dtype=torch.bfloat16) * 0.2
    with torch.no_grad():
        wu8, sfp8, amax, denom = quantize_to_nvfp4(w_src, chunk_experts=32)
    del w_src
    torch.cuda.empty_cache()

    def ref_fn(u, s, a, d):
        return dequantize_nvfp4_experts(u, s, a, d, out_dtype=torch.bfloat16, chunk_experts=32, cast_scales_to_out_dtype=False)

    comp_fn = torch.compile(lambda u, s, a, d: dequantize_nvfp4_experts(u, s, a, d, out_dtype=torch.bfloat16, chunk_experts=128, cast_scales_to_out_dtype=False))

    e_ms = _time_cuda_fn(lambda: ref_fn(wu8, sfp8, amax, denom), warmup=10, iters=30)
    c_ms = _time_cuda_fn(lambda: comp_fn(wu8, sfp8, amax, denom), warmup=10, iters=30)
    h_ms = _time_cuda_fn(lambda: hip_nvfp4_dequant(wu8, sfp8, amax, denom), warmup=10, iters=30)
    # Bytes: read wu8 (0.5B/elem) + sfp8 (1/16 B/elem) + write bf16 out (2B/elem)
    total_bytes = wu8.numel() + sfp8.numel() + (E * R * C * 2)
    return _format_row("NVFP4 Dequant (Fwd)", f"{E}x{R}x{C}", e_ms, c_ms, h_ms, total_bytes)


def bench_nvfp4_ste() -> dict:
    E, R, C = 128, 2304, 1152
    w = torch.randn(E, R, C, device="cuda", dtype=torch.bfloat16) * 0.2

    with torch.no_grad():
        e_ms = _time_cuda_fn(lambda: nvfp4_fake_quant_ste(w), warmup=5, iters=15)
        comp_fn = torch.compile(lambda x: nvfp4_fake_quant_ste(x))
        try:
            c_ms = _time_cuda_fn(lambda: comp_fn(w), warmup=5, iters=15)
        except Exception as exc:
            print(f"[NVFP4 STE] torch.compile failed ({type(exc).__name__}); falling back to Eager baseline for comparison.")
            c_ms = float("nan")
        h_ms = _time_cuda_fn(lambda: hip_nvfp4_ste(w), warmup=10, iters=30)
    # Minimal HBM traffic: pass1 reads w (2B) + pass2 reads w (2B) + writes out (2B) = 6B/elem
    total_bytes = w.numel() * 2 * 3
    return _format_row("NVFP4 STE FakeQuant (Fwd)", f"{E}x{R}x{C}", e_ms, c_ms, h_ms, total_bytes)


def bench_mxfp8_ste() -> dict:
    E, R, C = 128, 2304, 1152
    w = torch.randn(E, R, C, device="cuda", dtype=torch.bfloat16) * 0.2

    with torch.no_grad():
        e_ms = _time_cuda_fn(lambda: mxfp8_fake_quant_ste(w), warmup=8, iters=25)
        comp_fn = torch.compile(lambda x: mxfp8_fake_quant_ste(x))
        try:
            c_ms = _time_cuda_fn(lambda: comp_fn(w), warmup=8, iters=25)
        except Exception as exc:
            print(f"[MXFP8 STE] torch.compile failed ({type(exc).__name__}); falling back to Eager baseline for comparison.")
            c_ms = float("nan")
        h_ms = _time_cuda_fn(lambda: hip_mxfp8_ste(w), warmup=10, iters=30)
    # Single pass reads w (2B) + writes out (2B) = 4B/elem
    total_bytes = w.numel() * 2 * 2
    return _format_row("MXFP8 STE FakeQuant (Fwd)", f"{E}x{R}x{C}", e_ms, c_ms, h_ms, total_bytes)


def bench_sink_relbias_attn(
    B: int = 4, H_q: int = 24, H_kv: int = 8, S: int = 1024, D: int = 128, window: int | None = 1024, rel_ext: int = 1024
) -> dict:
    q = (torch.randn(B, H_q, S, D, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    k = (torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    v = (torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    rel_logits = (torch.randn(B, H_q, S, rel_ext, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    sinks = (torch.randn(B, H_q, S, 1, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    go = torch.randn(B, S, H_q, D, device="cuda", dtype=torch.bfloat16)

    scaling = D**-0.5
    win_arg = window if window is not None else S + 1
    mask_map, dist_map, _ = build_masks_and_distances(S, q.device, q.dtype, win_arg, attention_mask=None)
    m_key = "full_attention" if window is None else "sliding_attention"
    attn_mask = mask_map[m_key]
    rel_dist = dist_map[m_key]
    gather_idx = rel_dist.clamp(0, rel_ext - 1).expand(B, H_q, -1, -1)
    zero_mask = (rel_dist < 0) | (rel_dist >= rel_ext)

    def ref_fn(qin, kin, vin, relin, sinksin):
        pos_bias = relin.gather(-1, gather_idx).masked_fill(zero_mask, 0.0)
        return sink_attention_forward(
            qin, kin, vin, H_q // H_kv, scaling, attention_mask=attn_mask, position_bias=pos_bias, sinks=sinksin
        )

    comp_fn = torch.compile(ref_fn)

    def run_ref(fn):
        q.grad = None
        k.grad = None
        v.grad = None
        rel_logits.grad = None
        sinks.grad = None
        y = fn(q, k, v, rel_logits, sinks)
        y.backward(go)

    def run_hip():
        q.grad = None
        k.grad = None
        v.grad = None
        rel_logits.grad = None
        sinks.grad = None
        y = hip_sink_relbias_attn(q, k, v, rel_logits, sinks, None, window, scaling)
        y.backward(go)

    e_ms = _time_cuda_fn(lambda: run_ref(ref_fn), warmup=10, iters=30)
    c_ms = _time_cuda_fn(lambda: run_ref(comp_fn), warmup=10, iters=30)
    h_ms = _time_cuda_fn(run_hip, warmup=10, iters=30)

    # Effective HBM minimal bytes for Fwd+Bwd (Q, K, V, O, dO, dQ, dK, dV + rel + d_rel) vs Eager S^2 materialization!
    qkv_bytes = B * (H_q + 2 * H_kv) * S * D * 2
    rel_bytes = B * H_q * S * min(S, rel_ext) * 2
    # Read QKV + rel + dO + O + write O + dQKV + d_rel
    total_bytes = 3 * (B * H_q * S * D * 2) + 2 * (2 * B * H_kv * S * D * 2) + 2 * (B * H_q * S * D * 2) + 2 * rel_bytes
    label = f"SinkRelBiasAttn ({'SWA' if window else 'Full'})"
    row = _format_row(label, f"{B}x{H_q}:{H_kv}x{S}x{D}", e_ms, c_ms, h_ms, total_bytes)
    # Also compute causal attention FLOPs (fwd=2*B*Hq*S^2*D for full / window, bwd=2.5x fwd = 7*B*Hq*window_eff*D)
    s_eff = min(S, window) if window is not None else S
    attn_pairs = B * H_q * (S * s_eff - s_eff * (s_eff - 1) / 2.0) if s_eff == S else B * H_q * (S * s_eff - s_eff * (s_eff - 1) / 2.0)
    # Wait: fwd matmuls = 4 * pairs * D, bwd matmuls = 10 * pairs * D -> 14 * pairs * D FLOPs
    total_flops = 14.0 * attn_pairs * D
    tflops = (total_flops / 1e12) / (h_ms / 1e3)
    row["tflops"] = round(tflops, 2)
    print(f"    -> Effective Tensor Core throughput: {tflops:.2f} TFLOP/s (Fwd+Bwd)")
    return row


def main():
    parser = argparse.ArgumentParser(description="Benchmark gfx942 HIP kernels vs Eager & torch.compile")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    load_hip_extension()
    print(f"GPU: {torch.cuda.get_device_name(0)} | Peak HBM3: {MI300X_PEAK_BW_GBS:.0f} GB/s")
    print("=" * 130)

    results = []
    results.append(bench_sink_relbias_attn(B=4, H_q=24, H_kv=8, S=1024, D=128, window=1024, rel_ext=1024))
    results.append(bench_sink_relbias_attn(B=2, H_q=24, H_kv=8, S=2048, D=128, window=None, rel_ext=1024))
    results.append(bench_softcapped_swiglu())
    results.append(bench_block_attn_res(B=4, S=1024, M=4, Q=1, D=2304))
    results.append(bench_block_attn_res(B=4, S=1024, M=3, Q=2, D=2304))
    results.append(bench_short_conv1d(B=4, S=1024, C=1024, K=3))
    results.append(bench_short_conv1d(B=4, S=1024, C=2304, K=3))
    results.append(bench_nvfp4_dequant())
    results.append(bench_nvfp4_ste())
    results.append(bench_mxfp8_ste())

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"Saved benchmark JSON to {out_path}")


if __name__ == "__main__":
    main()
