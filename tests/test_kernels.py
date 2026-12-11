"""Forward and backward numerical parity tests for all custom gfx942 HIP kernels."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from inkling2_rocm.checkpoint import (
    dequantize_nvfp4_experts,
    mxfp8_fake_quant_ste as py_mxfp8_ste,
    nvfp4_fake_quant_ste as py_nvfp4_ste,
)
from inkling2_rocm.kernels import (
    block_attn_res as hip_block_attn_res,
    dynamic_short_conv1d as hip_dynamic_short_conv1d,
    mxfp8_ste_fake_quant as hip_mxfp8_ste,
    nvfp4_dequantize as hip_nvfp4_dequantize,
    nvfp4_ste_fake_quant as hip_nvfp4_ste,
    short_conv1d as hip_short_conv1d,
    sink_relbias_attention as hip_sink_relbias_attn,
    softcap_ce_backward_inplace as hip_softcap_ce_bwd_inplace,
    softcap_ce_forward as hip_softcap_ce_fwd,
    softcapped_swiglu as hip_softcapped_swiglu,
    softcapped_swiglu_fused as hip_softcapped_swiglu_fused,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm/CUDA GPU required")


def _ref_softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor, cap_g: float = 4.0, cap_u: float = 25.0) -> torch.Tensor:
    g, u = gate.float(), up.float()
    return (torch.tanh(g / cap_g) * cap_g * torch.sigmoid(g) * torch.tanh(u / cap_u) * cap_u).to(gate.dtype)


def _ref_block_attn_res(bs: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    stacked = torch.cat([bs, partial.unsqueeze(-2)], dim=-2).float()
    normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    h = normed.shape[-1]
    q = query.float().view(-1, h).expand(*normed.shape[:-2], -1, -1)
    scores = torch.matmul(q, normed.transpose(-2, -1)) * (h**-0.5)
    weights = F.softmax(scores, dim=-1, dtype=torch.float32)
    return torch.matmul(weights, normed)


def _ref_short_conv1d(x: torch.Tensor, weight: torch.Tensor, conv_mask: torch.Tensor | None) -> torch.Tensor:
    k = weight.shape[-1]
    w2d = weight.squeeze(1) if weight.dim() == 3 else weight
    xf = x.float()
    res = xf
    if conv_mask is not None:
        xf = xf * conv_mask[:, :, None].to(xf.dtype)
    xt = xf.transpose(1, 2)
    conv_out = F.conv1d(xt, w2d.float().unsqueeze(1), padding=k - 1, groups=xt.shape[1])[:, :, : x.shape[1]]
    return ((conv_out.transpose(1, 2) + res) / math.sqrt(k + 1)).to(x.dtype)


@pytest.mark.parametrize("shape", [(128, 1152), (512, 2304), (37, 259)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_softcapped_swiglu_fwd_bwd(shape, dtype):
    """Compare aligned and unaligned SoftcappedSwiGLU forward and backward outputs."""
    torch.manual_seed(42)
    rows, inter = shape
    gu_ref = torch.randn(rows, 2 * inter, device="cuda", dtype=dtype) * 2.5
    # Exercise extreme positive, extreme negative, and zero boundary regions on row 0.
    with torch.no_grad():
        gu_ref[0, : min(16, inter)] = 18.0
        gu_ref[0, inter : inter + min(16, inter)] = -18.0
        gu_ref[0, min(16, inter) : min(32, inter)] = 0.0
    gu_ref.requires_grad_(True)
    gu_hip = gu_ref.detach().clone().requires_grad_(True)

    g_ref, u_ref = gu_ref.chunk(2, dim=-1)
    out_ref = _ref_softcapped_swiglu(g_ref, u_ref, 4.0, 25.0)
    out_hip = hip_softcapped_swiglu_fused(gu_hip, 4.0, 25.0)

    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)
    out_hip.backward(grad_out)

    atol, rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-5, 1e-5)
    assert out_hip.dtype == dtype
    assert torch.allclose(out_hip, out_ref, atol=atol, rtol=rtol)
    assert torch.allclose(gu_hip.grad, gu_ref.grad, atol=atol, rtol=rtol)

    # Also validate the separate (gate, up) signature.
    g2 = g_ref.detach().clone().requires_grad_(True)
    u2 = u_ref.detach().clone().requires_grad_(True)
    out2 = hip_softcapped_swiglu(g2, u2, 4.0, 25.0)
    out2.backward(grad_out)
    assert torch.allclose(out2, out_ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("cfg", [(2, 64, 4, 1, 2304), (3, 17, 5, 3, 129), (4, 128, 4, 2, 1024)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_block_attn_res_fwd_bwd(cfg, dtype):
    """Test single query, multi query Q=2 register path, and Q=3 general path for BlockAttnRes."""
    torch.manual_seed(123)
    B, S, M, Q, D = cfg
    bs_ref = (torch.randn(B, S, M, D, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
    p_ref = (torch.randn(B, S, D, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
    q_shape = (D,) if Q == 1 else (Q, D)
    q_ref = (torch.randn(*q_shape, device="cuda", dtype=torch.float32) * 0.25).requires_grad_(True)

    bs_hip = bs_ref.detach().clone().requires_grad_(True)
    p_hip = p_ref.detach().clone().requires_grad_(True)
    q_hip = q_ref.detach().clone().requires_grad_(True)

    out_ref = _ref_block_attn_res(bs_ref, p_ref, q_ref)
    out_hip = hip_block_attn_res(bs_hip, p_hip, q_hip)

    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)
    out_hip.backward(grad_out)

    assert out_hip.dtype == torch.float32
    assert torch.allclose(out_hip, out_ref, atol=2e-5, rtol=2e-5)
    g_atol, g_rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (2e-4, 2e-4)
    assert torch.allclose(bs_hip.grad, bs_ref.grad, atol=g_atol, rtol=g_rtol)
    assert torch.allclose(p_hip.grad, p_ref.grad, atol=g_atol, rtol=g_rtol)
    assert torch.allclose(q_hip.grad, q_ref.grad, atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("cfg", [(4, 128, 1024, 3), (3, 37, 131, 5), (2, 16, 2304, 3)])
@pytest.mark.parametrize("use_mask", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_short_conv1d_fwd_bwd(cfg, use_mask, dtype):
    """Verify sequence tiled ShortConv1D across aligned channels, odd widths, and padding masks."""
    torch.manual_seed(77)
    B, S, C, K = cfg
    x_ref = (torch.randn(B, S, C, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
    w_ref = (torch.randn(C, 1, K, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
    mask = None
    if use_mask:
        mask = torch.ones(B, S, device="cuda", dtype=torch.bool)
        mask[0, : min(5, S)] = False
        mask[-1, S // 2 :] = False

    x_hip = x_ref.detach().clone().requires_grad_(True)
    w_hip = w_ref.detach().clone().requires_grad_(True)

    out_ref = _ref_short_conv1d(x_ref, w_ref, mask)
    out_hip = hip_short_conv1d(x_hip, w_hip, mask)

    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)
    out_hip.backward(grad_out)

    atol, rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
    assert out_hip.dtype == dtype
    assert torch.allclose(out_hip, out_ref, atol=atol, rtol=rtol)
    assert torch.allclose(x_hip.grad, x_ref.grad, atol=atol, rtol=rtol)
    assert torch.allclose(w_hip.grad, w_ref.grad, atol=atol, rtol=rtol)


def test_nvfp4_dequant_exhaustive_fp8_and_shapes():
    """Verify bit exact NVFP4 decoding over all 254 finite OCP E4M3FN scales and scalar fallback."""
    torch.manual_seed(99)
    valid_fp8_bytes = torch.tensor([i for i in range(256) if (i & 0x7F) != 0x7F], device="cuda", dtype=torch.uint8)
    scale_u8 = valid_fp8_bytes.repeat(4)[: 16 * 16].view(2, 8, 16)
    scale_fp8 = scale_u8.view(torch.float8_e4m3fn)
    weight_u8 = torch.randint(0, 256, (2, 8, 128), device="cuda", dtype=torch.uint8)
    amax = torch.tensor([3.5, 0.125], device="cuda", dtype=torch.float32)
    denom = torch.tensor([6.0 * 448.0], device="cuda", dtype=torch.float32)

    ref = dequantize_nvfp4_experts(weight_u8, scale_fp8, amax, denom, out_dtype=torch.bfloat16, cast_scales_to_out_dtype=False)
    hip = hip_nvfp4_dequantize(weight_u8, scale_fp8, amax, denom)
    assert hip.dtype == torch.bfloat16
    assert torch.equal(hip, ref), f"Max diff: {(hip.float() - ref.float()).abs().max()}"

    # Validate scalar kernel when packed columns are not a multiple of 8.
    w_odd = torch.randint(0, 256, (3, 5, 10), device="cuda", dtype=torch.uint8)
    s_odd = torch.ones((3, 5, 2), device="cuda", dtype=torch.float32).to(torch.float8_e4m3fn)
    amax_3 = torch.tensor([1.0, 2.5, 0.01], device="cuda", dtype=torch.float32)
    ref_odd = dequantize_nvfp4_experts(
        torch.cat([w_odd, torch.zeros_like(w_odd[:, :, :6])], dim=-1),
        s_odd, amax_3, denom, out_dtype=torch.bfloat16, cast_scales_to_out_dtype=False
    )[:, :, :20]
    hip_odd = hip_nvfp4_dequantize(w_odd, s_odd, amax_3, denom)
    assert torch.equal(hip_odd, ref_odd)


@pytest.mark.parametrize("shape", [(8, 64, 1152), (5, 17, 48)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_nvfp4_ste_fake_quant_fwd_bwd(shape, dtype):
    """Compare wavefront shuffle NVFP4 STE kernel against reference quantization and identity grad."""
    torch.manual_seed(2026)
    w_ref = (torch.randn(*shape, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
    # Include an all zero expert and an extreme outlier scale expert.
    with torch.no_grad():
        w_ref[0].zero_()
        w_ref[1, 0, :] *= 50.0
    w_hip = w_ref.detach().clone().requires_grad_(True)

    from inkling2_rocm.checkpoint import quantize_to_nvfp4
    with torch.no_grad():
        packed, scale_fp8, amax, denom = quantize_to_nvfp4(w_ref)
        ref_dq = dequantize_nvfp4_experts(packed, scale_fp8, amax, denom, out_dtype=dtype, cast_scales_to_out_dtype=False)

    hip_out = hip_nvfp4_ste(w_hip)
    go = torch.randn_like(hip_out)
    hip_out.backward(go)

    assert hip_out.dtype == dtype
    diff = (hip_out.float() - ref_dq.float()).abs()
    mismatch_frac = (diff > 1e-2).float().mean().item()
    assert mismatch_frac == 0.0, f"Max diff={diff.max().item()}, mismatch_frac={mismatch_frac}"
    assert torch.equal(w_hip.grad, go.to(w_hip.grad.dtype))


@pytest.mark.parametrize("shape", [(4, 64, 2304), (3, 19, 96)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_mxfp8_ste_fake_quant_fwd_bwd(shape, dtype):
    """Compare single pass MXFP8 STE kernel against PyTorch reference and identity grad."""
    torch.manual_seed(303)
    w_ref = (torch.randn(*shape, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
    with torch.no_grad():
        w_ref[0, 0, :] = 0.0
        w_ref[1, 0, :] *= 100.0
    w_hip = w_ref.detach().clone().requires_grad_(True)

    ref_out = py_mxfp8_ste(w_ref)
    hip_out = hip_mxfp8_ste(w_hip)

    go = torch.randn_like(hip_out)
    ref_out.backward(go)
    hip_out.backward(go)

    assert hip_out.dtype == dtype
    diff = (hip_out.float() - ref_out.float()).abs()
    assert torch.allclose(hip_out, ref_out, atol=1e-2, rtol=2e-2), f"Max diff={diff.max().item()}"
    assert torch.equal(w_hip.grad, w_ref.grad)


@pytest.mark.parametrize(
    "cfg",
    [
        (2, 12, 4, 128, 128, None, 64),   # Full causal, D=128, GQA 3x, S exceeds R
        (2, 24, 8, 256, 128, 96, 96),     # Inkling-2-Mini GQA 24:8 D=128, window 96
        (2, 8, 4, 131, 64, None, 64),     # Unaligned length S=131, D=64, GQA 2x
        (1, 8, 4, 193, 64, 72, 72),       # Unaligned length S=193, sliding window 72, D=64
    ],
)
@pytest.mark.parametrize("use_pad_mask", [False, True])
@pytest.mark.parametrize("rel_dtype", [torch.bfloat16, torch.float32])
def test_sink_relbias_attention_fwd_bwd(cfg, use_pad_mask, rel_dtype):
    """Validate forward output and all five gradients (dQ, dK, dV, d_sinks, d_rel_logits)."""
    from inkling2_rocm.model import build_masks_and_distances, sink_attention_forward

    torch.manual_seed(942)
    B, H_q, H_kv, S, D, window, rel_ext = cfg
    scaling = D**-0.5

    q_ref = (torch.randn(B, H_q, S, D, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    k_ref = (torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    v_ref = (torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    rel_ref = (torch.randn(B, H_q, S, rel_ext, device="cuda", dtype=rel_dtype) * 0.25).requires_grad_(True)
    sinks_ref = (torch.randn(B, H_q, S, 1, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)

    k_mask = None
    if use_pad_mask:
        k_mask = torch.ones(B, S, device="cuda", dtype=torch.bool)
        # Mask leading positions so early queries see zero valid keys and depend purely on sinks.
        k_mask[0, :3] = False
        if B > 1:
            k_mask[-1, -17:] = False

    q_hip = q_ref.detach().clone().requires_grad_(True)
    k_hip = k_ref.detach().clone().requires_grad_(True)
    v_hip = v_ref.detach().clone().requires_grad_(True)
    rel_hip = rel_ref.detach().clone().requires_grad_(True)
    sinks_hip = sinks_ref.detach().clone().requires_grad_(True)

    win_arg = window if window is not None else S + 1
    mask_map, dist_map, _ = build_masks_and_distances(S, q_ref.device, q_ref.dtype, win_arg, attention_mask=k_mask)
    m_key = "full_attention" if window is None else "sliding_attention"
    attn_mask = mask_map[m_key]
    rel_dist = dist_map[m_key]
    gather_idx = rel_dist.clamp(0, rel_ext - 1).expand(B, H_q, -1, -1)
    pos_bias = rel_ref.gather(-1, gather_idx).masked_fill((rel_dist < 0) | (rel_dist >= rel_ext), 0.0)
    out_ref = sink_attention_forward(
        q_ref, k_ref, v_ref, H_q // H_kv, scaling, attention_mask=attn_mask, position_bias=pos_bias, sinks=sinks_ref
    )

    out_hip = hip_sink_relbias_attn(q_hip, k_hip, v_hip, rel_hip, sinks_hip, k_mask, window, scaling)

    go = torch.randn_like(out_ref)
    out_ref.backward(go)
    out_hip.backward(go)

    assert out_hip.shape == out_ref.shape and out_hip.dtype == torch.bfloat16
    assert not torch.isnan(out_hip).any()
    assert torch.allclose(out_hip, out_ref, atol=2e-2, rtol=2e-2), f"Out max diff: {(out_hip - out_ref).abs().max()}"
    for name, gh, gr in [
        ("dQ", q_hip.grad, q_ref.grad),
        ("dK", k_hip.grad, k_ref.grad),
        ("dV", v_hip.grad, v_ref.grad),
        ("d_sinks", sinks_hip.grad, sinks_ref.grad),
        ("d_rel_logits", rel_hip.grad, rel_ref.grad),
    ]:
        assert not torch.isnan(gh).any(), f"NaN in {name}"
        atol, rtol = (2e-2, 2e-2) if gr.dtype == torch.bfloat16 else (1e-2, 1e-2)
        assert torch.allclose(gh, gr, atol=atol, rtol=rtol), (
            f"{name} max diff={(gh.float() - gr.float()).abs().max().item()}, "
            f"mean={(gh.float() - gr.float()).abs().mean().item()}"
        )


@pytest.mark.parametrize("window", [None, 48])
@pytest.mark.parametrize("rel_dtype", [torch.bfloat16, torch.float32])
def test_sink_relbias_attention_packed_docs_fwd_bwd(window, rel_dtype):
    """Validate packed `doc_ids` document barriers and padding isolation across all gradients."""
    from inkling2_rocm.model import build_masks_and_distances, sink_attention_forward

    torch.manual_seed(943)
    B, H_q, H_kv, S, D, rel_ext = 2, 12, 4, 131, 128, 64
    scaling = D**-0.5

    doc_ids = torch.full((B, S), -1, device="cuda", dtype=torch.long)
    doc_ids[0, :41] = 0
    doc_ids[0, 41:99] = 1
    doc_ids[0, 99:120] = 2
    doc_ids[1, 7:64] = 0
    doc_ids[1, 64:131] = 1

    q_ref = (torch.randn(B, H_q, S, D, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    k_ref = (torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    v_ref = (torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    rel_ref = (torch.randn(B, H_q, S, rel_ext, device="cuda", dtype=rel_dtype) * 0.25).requires_grad_(True)
    sinks_ref = (torch.randn(B, H_q, S, 1, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)

    q_hip = q_ref.detach().clone().requires_grad_(True)
    k_hip = k_ref.detach().clone().requires_grad_(True)
    v_hip = v_ref.detach().clone().requires_grad_(True)
    rel_hip = rel_ref.detach().clone().requires_grad_(True)
    sinks_hip = sinks_ref.detach().clone().requires_grad_(True)

    win_arg = window if window is not None else S + 1
    mask_map, dist_map, _ = build_masks_and_distances(S, q_ref.device, q_ref.dtype, win_arg, document_ids=doc_ids)
    m_key = "full_attention" if window is None else "sliding_attention"
    attn_mask = mask_map[m_key]
    rel_dist = dist_map[m_key]
    gather_idx = rel_dist.clamp(0, rel_ext - 1).expand(B, H_q, -1, -1)
    pos_bias = rel_ref.gather(-1, gather_idx).masked_fill((rel_dist < 0) | (rel_dist >= rel_ext), 0.0)
    out_ref = sink_attention_forward(
        q_ref, k_ref, v_ref, H_q // H_kv, scaling, attention_mask=attn_mask, position_bias=pos_bias, sinks=sinks_ref
    )
    out_hip = hip_sink_relbias_attn(q_hip, k_hip, v_hip, rel_hip, sinks_hip, None, window, scaling, doc_ids=doc_ids)

    go = torch.randn_like(out_ref)
    out_ref.backward(go)
    out_hip.backward(go)

    assert not torch.isnan(out_hip).any()
    assert torch.allclose(out_hip, out_ref, atol=2e-2, rtol=2e-2)
    assert (out_hip[1, :7] == 0).all()
    for name, gh, gr in [
        ("dQ", q_hip.grad, q_ref.grad),
        ("dK", k_hip.grad, k_ref.grad),
        ("dV", v_hip.grad, v_ref.grad),
        ("d_sinks", sinks_hip.grad, sinks_ref.grad),
        ("d_rel_logits", rel_hip.grad, rel_ref.grad),
    ]:
        atol, rtol = (2e-2, 2e-2) if gr.dtype == torch.bfloat16 else (1e-2, 1e-2)
        assert torch.allclose(gh, gr, atol=atol, rtol=rtol), f"{name} mismatch"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_short_conv1d_packed_3d_mask_fwd_bwd(dtype):
    """Validate 3D per-tap `[B, S, K]` packed document isolation in `short_conv1d`."""
    torch.manual_seed(944)
    B, S, C, K = 2, 77, 132, 4
    doc_ids = torch.cat([torch.zeros(B, 31, device="cuda", dtype=torch.long), torch.ones(B, S - 31, device="cuda", dtype=torch.long)], dim=1)
    doc_ids[0, -5:] = -1
    tap_masks = [doc_ids >= 0] + [
        (doc_ids >= 0) & (F.pad(doc_ids[:, :-lag], (lag, 0), value=-1) == doc_ids) for lag in range(1, K)
    ]
    mask3d = torch.stack(tap_masks, dim=-1)

    x_ref = (torch.randn(B, S, C, device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
    w_ref = (torch.randn(C, K, device="cuda", dtype=torch.float32) * 0.3).requires_grad_(True)
    x_hip = x_ref.detach().clone().requires_grad_(True)
    w_hip = w_ref.detach().clone().requires_grad_(True)

    windows = F.pad(x_ref.float(), (0, 0, K - 1, 0)).unfold(1, K, 1)
    windows = windows * mask3d.flip(-1)[:, :, None, :].float()
    out_ref = (((windows * w_ref.view(1, 1, C, K)).sum(-1) + x_ref.float()) / ((K + 1) ** 0.5)).to(dtype)
    out_hip = hip_short_conv1d(x_hip, w_hip, mask3d)

    go = torch.randn_like(out_ref)
    out_ref.backward(go)
    out_hip.backward(go)

    atol, rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-5, 1e-5)
    assert torch.allclose(out_hip, out_ref, atol=atol, rtol=rtol)
    assert torch.allclose(x_hip.grad, x_ref.grad, atol=atol, rtol=rtol)
    assert torch.allclose(w_hip.grad, w_ref.grad, atol=2e-2 if dtype == torch.bfloat16 else 1e-5, rtol=2e-2)


@pytest.mark.parametrize("mask_kind", ["none", "2d", "3d"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dynamic_short_conv1d_fwd_bwd(mask_kind, dtype):
    """Validate `dynamic_short_conv1d` forward + (dx, d_static_w, d_dyn_w) parity against PyTorch."""
    torch.manual_seed(945)
    B, S, C, H, K = 2, 73, 256, 4, 4
    doc_ids = torch.cat([torch.zeros(B, 29, device="cuda", dtype=torch.long), torch.ones(B, S - 29, device="cuda", dtype=torch.long)], dim=1)
    doc_ids[1, :4] = -1
    if mask_kind == "none":
        mask = None
    elif mask_kind == "2d":
        mask = doc_ids >= 0
    else:
        mask = torch.stack(
            [doc_ids >= 0] + [(doc_ids >= 0) & (F.pad(doc_ids[:, :-lag], (lag, 0), value=-1) == doc_ids) for lag in range(1, K)],
            dim=-1,
        )

    x_ref = (torch.randn(B, S, C, device="cuda", dtype=dtype) * 0.4).requires_grad_(True)
    sw_ref = (torch.randn(K, C, device="cuda", dtype=torch.float32) * 0.3).requires_grad_(True)
    dw_ref = (torch.randn(B, S, H, K, device="cuda", dtype=torch.float32) * 0.3).requires_grad_(True)
    x_hip = x_ref.detach().clone().requires_grad_(True)
    sw_hip = sw_ref.detach().clone().requires_grad_(True)
    dw_hip = dw_ref.detach().clone().requires_grad_(True)

    xf = x_ref.float()
    pad_mask = mask[..., 0] if (mask is not None and mask.ndim == 3) else mask
    xm = (xf * pad_mask[:, :, None].float()) if pad_mask is not None else xf
    wt = sw_ref.T.view(H, C // H, K) + dw_ref.unsqueeze(-2)
    wins = F.pad(xm.transpose(1, 2), (K - 1, 0)).unfold(-1, K, 1).flip(-1).transpose(1, 2).reshape(*wt.shape)
    if mask is not None and mask.ndim == 3:
        wins = wins * mask[:, :, None, None, :].float()
    out_ref = (((wins * wt).sum(-1).reshape(B, S, C) + xf) / ((2 * K + 1) ** 0.5)).to(dtype)
    out_hip = hip_dynamic_short_conv1d(x_hip, sw_hip, dw_hip, mask)

    go = torch.randn_like(out_ref)
    out_ref.backward(go)
    out_hip.backward(go)

    atol, rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-5, 1e-5)
    assert torch.allclose(out_hip, out_ref, atol=atol, rtol=rtol)
    assert torch.allclose(x_hip.grad, x_ref.grad, atol=atol, rtol=rtol)
    g_atol, g_rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (2e-5, 2e-5)
    assert torch.allclose(sw_hip.grad, sw_ref.grad, atol=g_atol, rtol=g_rtol)
    assert torch.allclose(dw_hip.grad, dw_ref.grad, atol=g_atol, rtol=g_rtol)


@pytest.mark.parametrize("softcap", [30.0, 0.0])
@pytest.mark.parametrize("vocab_size", [37, 2043, 50257])
def test_softcap_ce_fwd_bwd_unaligned_and_linear(softcap, vocab_size):
    """Validate fused BF16 `softcap_ce` kernels (arbitrary vocab alignment + ignore_index + loss.py)."""
    from inkling2_rocm.loss import softcapped_linear_cross_entropy

    torch.manual_seed(946)
    M, D = 19, 128
    logits = (torch.randn(M, vocab_size, device="cuda", dtype=torch.bfloat16) * 1.5).requires_grad_(False)
    targets = torch.randint(0, vocab_size, (M,), device="cuda", dtype=torch.long)
    targets[0] = -100
    targets[5] = -100
    active_n = int((targets >= 0).sum().item())

    ref_l = logits.float().detach().requires_grad_(True)
    sc_ref = softcap * torch.tanh(ref_l / softcap) if softcap > 0.0 else ref_l
    lse_ref = torch.logsumexp(sc_ref, dim=-1)
    valid = targets >= 0
    loss_ref = F.cross_entropy(sc_ref[valid], targets[valid], reduction="sum") / float(active_n)
    loss_ref.backward()

    nll_hip, lse_hip = hip_softcap_ce_fwd(logits, targets, softcap)
    loss_hip = nll_hip.sum() / float(active_n)
    gbuf = logits.clone()
    hip_softcap_ce_bwd_inplace(gbuf, targets, lse_hip, softcap, 1.0 / float(active_n))

    assert torch.allclose(lse_hip, lse_ref, atol=1e-4, rtol=1e-4)
    assert abs(loss_hip.item() - loss_ref.item()) < 1e-4
    assert torch.allclose(gbuf.float(), ref_l.grad, atol=2e-3, rtol=2e-2)

    x = torch.randn(2, 64, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(vocab_size, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    lbl = torch.randint(0, vocab_size, (2, 64), device="cuda", dtype=torch.long)
    lbl[:, 10:15] = -100
    xr, wr = x.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True)

    l_ref = softcapped_linear_cross_entropy(xr, wr, lbl, softcap=softcap, chunk_size=32, use_hip=False)
    l_ref.backward()
    l_hip = softcapped_linear_cross_entropy(x, w, lbl, softcap=softcap, chunk_size=32, use_hip=True)
    l_hip.backward()

    assert abs(l_hip.item() - l_ref.item()) < 1e-3
    assert F.cosine_similarity(x.grad.float().flatten(), xr.grad.float().flatten(), dim=0).item() > 0.9999
    assert F.cosine_similarity(w.grad.float().flatten(), wr.grad.float().flatten(), dim=0).item() > 0.9999
