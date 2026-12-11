"""Microbenchmark custom gfx942 HIP kernels against Eager PyTorch and torch.compile."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from inkling2_rocm.checkpoint import (
    dequantize_nvfp4_experts,
    mxfp8_fake_quant_ste,
    nvfp4_fake_quant_ste,
    quantize_to_nvfp4,
)
from inkling2_rocm.model import build_masks_and_distances, sink_attention_forward
from inkling2_rocm.kernels import (
    block_attn_res as hip_block_attn_res,
    dynamic_short_conv1d as hip_dynamic_short_conv1d,
    mxfp8_ste_fake_quant as hip_mxfp8_ste,
    nvfp4_dequantize as hip_nvfp4_dequant,
    nvfp4_ste_fake_quant as hip_nvfp4_ste,
    short_conv1d as hip_short_conv1d,
    sink_relbias_attention as hip_sink_relbias_attn,
    softcap_ce_backward_inplace as hip_softcap_ce_bwd_inplace,
    softcap_ce_forward as hip_softcap_ce_fwd,
    softcapped_swiglu_fused as hip_softcapped_swiglu_fused,
)
from inkling2_rocm.kernels.build import load_hip_extension

MI300X_PEAK_BW_GBS = 5300.0  # Nominal MI300X HBM3 memory bandwidth ceiling (5.3 TB/s)


def _time_cuda_fn(fn: Callable[[], None], warmup: int = 25, iters: int = 80) -> float:
    """Measure median elapsed device time in milliseconds using HIP/CUDA events."""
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
    """Format one comparison row and compute effective algorithmic HBM bandwidth utilization."""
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
    """Benchmark forward plus backward SoftcappedSwiGLU at MI300X MoE token shapes."""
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
    # Minimal HBM traffic across fwd+bwd touches gu (2*I), out (I), go (I), and d_gu (2*I) with cached read of gu (2*I).
    total_bytes = rows * inter * 2 * 8
    return _format_row("SoftcappedSwiGLU (Fwd+Bwd)", f"{rows}x{inter}", e_ms, c_ms, h_ms, total_bytes)


def bench_block_attn_res(B: int = 4, S: int = 1024, M: int = 4, Q: int = 1, D: int = 2304) -> dict:
    """Benchmark forward plus backward BlockAttnRes (Q=1) and MsgAttnRes (Q>1)."""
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
    n_tok = B * S
    total_bytes = n_tok * D * (4 * (M + 1) * 2 + 2 * Q * 4)
    label = "BlockAttnRes (Fwd+Bwd)" if Q == 1 else f"MsgAttnRes Q={Q} (Fwd+Bwd)"
    return _format_row(label, f"{B}x{S} M={M} D={D}", e_ms, c_ms, h_ms, total_bytes)


def bench_short_conv1d(B: int = 4, S: int = 1024, C: int = 1024, K: int = 3) -> dict:
    """Benchmark causal ShortConv1D forward plus backward against channel transposed PyTorch Conv1d."""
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
    total_bytes = B * S * C * 2 * 5
    return _format_row("ShortConv1D (Fwd+Bwd)", f"{B}x{S}x{C} K={K}", e_ms, c_ms, h_ms, total_bytes)


def bench_short_conv1d_packed3d(B: int = 2, S: int = 2048, C: int = 2304, K: int = 4) -> dict:
    """Benchmark packed 3D `[B, S, K]` causal ShortConv1D forward+backward vs Eager & Compile."""
    x = (torch.randn(B, S, C, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    w = (torch.randn(C, K, device="cuda", dtype=torch.float32) * 0.5).requires_grad_(True)
    doc_ids = torch.cat([torch.zeros(B, S // 2, device="cuda", dtype=torch.long), torch.ones(B, S - S // 2, device="cuda", dtype=torch.long)], dim=1)
    mask3d = torch.stack(
        [doc_ids >= 0] + [(doc_ids >= 0) & (F.pad(doc_ids[:, :-lag], (lag, 0), value=-1) == doc_ids) for lag in range(1, K)],
        dim=-1,
    )
    go = torch.randn(B, S, C, device="cuda", dtype=torch.bfloat16)
    inv_scale = 1.0 / math.sqrt(K + 1)

    def ref_fn(xin: torch.Tensor, win: torch.Tensor, m3: torch.Tensor) -> torch.Tensor:
        xf = xin.float()
        windows = F.pad(xf, (0, 0, K - 1, 0)).unfold(1, K, 1)
        windows = windows * m3.flip(-1)[:, :, None, :].to(windows.dtype)
        return (((windows * win.view(1, 1, C, K)).sum(-1) + xf) * inv_scale).to(xin.dtype)

    comp_fn = torch.compile(ref_fn, dynamic=False)

    def run_fn(fn):
        x.grad = None
        w.grad = None
        y = fn(x, w, mask3d)
        y.backward(go)

    e_ms = _time_cuda_fn(lambda: run_fn(ref_fn), warmup=10, iters=30)
    c_ms = _time_cuda_fn(lambda: run_fn(comp_fn), warmup=10, iters=30)
    h_ms = _time_cuda_fn(lambda: run_fn(hip_short_conv1d), warmup=10, iters=30)
    total_bytes = B * S * C * 2 * 5 + B * S * K * 2
    return _format_row("ShortConv1D Packed3D (Fwd+Bwd)", f"{B}x{S}x{C} K={K}", e_ms, c_ms, h_ms, total_bytes)


def bench_dynamic_short_conv1d(B: int = 2, S: int = 2048, C: int = 2304, H: int = 8, K: int = 4) -> dict:
    """Benchmark head-grouped DynamicShortConv1D (fwd+bwd) vs Eager unfold and torch.compile."""
    x = (torch.randn(B, S, C, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    sw = (torch.randn(K, C, device="cuda", dtype=torch.float32) * 0.3).requires_grad_(True)
    dw = (torch.randn(B, S, H, K, device="cuda", dtype=torch.float32) * 0.3).requires_grad_(True)
    go = torch.randn(B, S, C, device="cuda", dtype=torch.bfloat16)
    inv_scale = 1.0 / math.sqrt(2 * K + 1)

    def ref_fn(xin: torch.Tensor, swin: torch.Tensor, dwin: torch.Tensor) -> torch.Tensor:
        xf = xin.float()
        wt = swin.T.view(H, C // H, K) + dwin.unsqueeze(-2)
        wins = F.pad(xf.transpose(1, 2), (K - 1, 0)).unfold(-1, K, 1).flip(-1).transpose(1, 2).reshape(*wt.shape)
        return (((wins * wt).sum(-1).reshape(B, S, C) + xf) * inv_scale).to(xin.dtype)

    comp_fn = torch.compile(ref_fn, dynamic=False)

    def run_fn(fn):
        x.grad = None
        sw.grad = None
        dw.grad = None
        y = fn(x, sw, dw)
        y.backward(go)

    e_ms = _time_cuda_fn(lambda: run_fn(ref_fn), warmup=10, iters=30)
    c_ms = _time_cuda_fn(lambda: run_fn(comp_fn), warmup=10, iters=30)
    h_ms = _time_cuda_fn(lambda: run_fn(hip_dynamic_short_conv1d), warmup=10, iters=30)
    total_bytes = B * S * C * 2 * 5 + B * S * H * K * 4 * 2
    return _format_row("DynamicShortConv1D (Fwd+Bwd)", f"{B}x{S}x{C} H={H}", e_ms, c_ms, h_ms, total_bytes)


def bench_softcap_ce(M: int = 512, V: int = 200058, softcap: float = 30.0) -> dict:
    """Benchmark fused BF16 Softcap + Online Softmax + In-Place Cross-Entropy backward."""
    raw = torch.randn(M, V, device="cuda", dtype=torch.bfloat16)
    tgt = torch.randint(0, V, (M,), device="cuda", dtype=torch.long)
    inv_cap = 1.0 / softcap
    grad_scale = 1.0 / float(M)

    def ref_fn():
        rf = raw.float()
        th = torch.tanh(rf * inv_cap)
        nll = F.cross_entropy(softcap * th, tgt, reduction="sum")
        rf2 = raw.float()
        th2 = torch.tanh(rf2 * inv_cap)
        p = F.softmax(softcap * th2, dim=-1)
        p[torch.arange(M, device=raw.device), tgt] -= 1.0
        p.mul_(grad_scale).mul_(1.0 - th2 * th2)
        return p.to(torch.bfloat16), nll

    comp_fn = torch.compile(ref_fn, dynamic=False)
    buf = raw.clone()

    def run_hip():
        nll, lse = hip_softcap_ce_fwd(raw, tgt, softcap)
        hip_softcap_ce_bwd_inplace(buf, tgt, lse, softcap, grad_scale)
        return buf, nll

    e_ms = _time_cuda_fn(ref_fn, warmup=10, iters=30)
    c_ms = _time_cuda_fn(comp_fn, warmup=10, iters=30)
    h_ms = _time_cuda_fn(run_hip, warmup=10, iters=30)
    # Fwd reads raw BF16 once (M*V*2); Bwd inplace reads+writes BF16 once (2*M*V*2).
    total_bytes = 3 * M * V * 2
    return _format_row("SoftcapCE BF16 (Fwd+Bwd)", f"{M}x{V}", e_ms, c_ms, h_ms, total_bytes)


def bench_sink_relbias_attn_packed(
    B: int = 1, H_q: int = 24, H_kv: int = 8, S: int = 2048, D: int = 128, window: int | None = None, rel_ext: int = 1024
) -> dict:
    """Benchmark packed doc-isolated `sink_relbias_attention` vs materialized-mask PyTorch."""
    q = (torch.randn(B, H_q, S, D, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    k = (torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    v = (torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    rel_logits = (torch.randn(B, H_q, S, rel_ext, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    sinks = (torch.randn(B, H_q, S, 1, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    go = torch.randn(B, S, H_q, D, device="cuda", dtype=torch.bfloat16)
    doc_ids = torch.cat([torch.zeros(B, S // 2, device="cuda", dtype=torch.long), torch.ones(B, S - S // 2, device="cuda", dtype=torch.long)], dim=1)

    scaling = D**-0.5
    win_arg = window if window is not None else S + 1
    mask_map, dist_map, _ = build_masks_and_distances(S, q.device, q.dtype, win_arg, document_ids=doc_ids)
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
        q.grad = k.grad = v.grad = rel_logits.grad = sinks.grad = None
        y = fn(q, k, v, rel_logits, sinks)
        y.backward(go)

    def run_hip():
        q.grad = k.grad = v.grad = rel_logits.grad = sinks.grad = None
        y = hip_sink_relbias_attn(q, k, v, rel_logits, sinks, None, window, scaling, doc_ids=doc_ids)
        y.backward(go)

    e_ms = _time_cuda_fn(lambda: run_ref(ref_fn), warmup=6, iters=20)
    c_ms = _time_cuda_fn(lambda: run_ref(comp_fn), warmup=6, iters=20)
    h_ms = _time_cuda_fn(run_hip, warmup=6, iters=20)
    rel_bytes = B * H_q * S * min(S, rel_ext) * 2
    total_bytes = 3 * (B * H_q * S * D * 2) + 2 * (2 * B * H_kv * S * D * 2) + 2 * (B * H_q * S * D * 2) + 2 * rel_bytes
    label = f"SinkAttn Packed ({'SWA' if window else 'Full'})"
    return _format_row(label, f"{B}x{H_q}:{H_kv}x{S}x{D}", e_ms, c_ms, h_ms, total_bytes)


def bench_nvfp4_dequant() -> dict:
    """Benchmark full layer (128 experts) NVFP4 to BF16 weight unpacking."""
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
    total_bytes = wu8.numel() + sfp8.numel() + (E * R * C * 2)
    return _format_row("NVFP4 Dequant (Fwd)", f"{E}x{R}x{C}", e_ms, c_ms, h_ms, total_bytes)


def bench_nvfp4_ste() -> dict:
    """Benchmark NVFP4 QAT STE fake quantization at full 128 expert MoE layer size."""
    E, R, C = 128, 2304, 1152
    w = torch.randn(E, R, C, device="cuda", dtype=torch.bfloat16) * 0.2

    with torch.no_grad():
        e_ms = _time_cuda_fn(lambda: nvfp4_fake_quant_ste(w), warmup=5, iters=15)
        comp_fn = torch.compile(lambda x: nvfp4_fake_quant_ste(x))
        try:
            c_ms = _time_cuda_fn(lambda: comp_fn(w), warmup=5, iters=15)
        except Exception as exc:
            print(f"[NVFP4 STE] torch.compile failed ({type(exc).__name__}); recording NaN.")
            c_ms = float("nan")
        h_ms = _time_cuda_fn(lambda: hip_nvfp4_ste(w), warmup=10, iters=30)
    total_bytes = w.numel() * 2 * 3
    return _format_row("NVFP4 STE FakeQuant (Fwd)", f"{E}x{R}x{C}", e_ms, c_ms, h_ms, total_bytes)


def bench_mxfp8_ste() -> dict:
    """Benchmark MXFP8 QAT STE fake quantization at full 128 expert MoE layer size."""
    E, R, C = 128, 2304, 1152
    w = torch.randn(E, R, C, device="cuda", dtype=torch.bfloat16) * 0.2

    with torch.no_grad():
        e_ms = _time_cuda_fn(lambda: mxfp8_fake_quant_ste(w), warmup=8, iters=25)
        comp_fn = torch.compile(lambda x: mxfp8_fake_quant_ste(x))
        try:
            c_ms = _time_cuda_fn(lambda: comp_fn(w), warmup=8, iters=25)
        except Exception as exc:
            print(f"[MXFP8 STE] torch.compile failed ({type(exc).__name__}); recording NaN.")
            c_ms = float("nan")
        h_ms = _time_cuda_fn(lambda: hip_mxfp8_ste(w), warmup=10, iters=30)
    total_bytes = w.numel() * 2 * 2
    return _format_row("MXFP8 STE FakeQuant (Fwd)", f"{E}x{R}x{C}", e_ms, c_ms, h_ms, total_bytes)


def bench_sink_relbias_attn(
    B: int = 4, H_q: int = 24, H_kv: int = 8, S: int = 1024, D: int = 128, window: int | None = 1024, rel_ext: int = 1024
) -> dict:
    """Benchmark fused CDNA3 MFMA attention (fwd+bwd) against reference gather+softmax attention."""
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

    rel_bytes = B * H_q * S * min(S, rel_ext) * 2
    total_bytes = 3 * (B * H_q * S * D * 2) + 2 * (2 * B * H_kv * S * D * 2) + 2 * (B * H_q * S * D * 2) + 2 * rel_bytes
    label = f"SinkRelBiasAttn ({'SWA' if window else 'Full'})"
    row = _format_row(label, f"{B}x{H_q}:{H_kv}x{S}x{D}", e_ms, c_ms, h_ms, total_bytes)

    # Count causal or sliding window attention pairs and exact fwd+bwd MFMA FLOPs (4 fwd + 10 bwd = 14 * pairs * D).
    s_eff = min(S, window) if window is not None else S
    attn_pairs = B * H_q * (S * s_eff - s_eff * (s_eff - 1) / 2.0)
    total_flops = 14.0 * attn_pairs * D
    tflops = (total_flops / 1e12) / (h_ms / 1e3)
    row["tflops"] = round(tflops, 2)
    print(f"    Effective Tensor Core throughput: {tflops:.2f} TFLOP/s (Fwd+Bwd)")
    return row


def main():
    parser = argparse.ArgumentParser(description="Benchmark gfx942 HIP kernels against PyTorch")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    load_hip_extension()
    # Ensure global model dispatch remains disabled so Eager and torch.compile baselines never invoke HIP ops.
    from inkling2_rocm.model import get_hip_ops

    assert get_hip_ops() is None, "Global HIP ops must stay disabled during PyTorch baseline benchmarks"
    print(f"GPU: {torch.cuda.get_device_name(0)} | Peak HBM3: {MI300X_PEAK_BW_GBS:.0f} GB/s")
    print("=" * 130)

    results = []
    results.append(bench_sink_relbias_attn(B=4, H_q=24, H_kv=8, S=1024, D=128, window=1024, rel_ext=1024))
    results.append(bench_sink_relbias_attn(B=2, H_q=24, H_kv=8, S=2048, D=128, window=None, rel_ext=1024))
    results.append(bench_sink_relbias_attn_packed(B=1, H_q=24, H_kv=8, S=2048, D=128, window=None, rel_ext=1024))
    results.append(bench_sink_relbias_attn_packed(B=1, H_q=24, H_kv=8, S=2048, D=128, window=1024, rel_ext=1024))
    results.append(bench_softcap_ce(M=512, V=200058, softcap=30.0))
    results.append(bench_softcapped_swiglu())
    results.append(bench_block_attn_res(B=4, S=1024, M=4, Q=1, D=2304))
    results.append(bench_block_attn_res(B=4, S=1024, M=3, Q=2, D=2304))
    results.append(bench_short_conv1d(B=4, S=1024, C=1024, K=3))
    results.append(bench_short_conv1d(B=4, S=1024, C=2304, K=3))
    results.append(bench_short_conv1d_packed3d(B=2, S=2048, C=2304, K=4))
    results.append(bench_dynamic_short_conv1d(B=2, S=2048, C=2304, H=8, K=4))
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
