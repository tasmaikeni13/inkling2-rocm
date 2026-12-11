"""PyTorch autograd bridges to custom `gfx942` HIP kernels with CPU fallbacks."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from .build import load_hip_extension


def _ext() -> Any:
    """Load or return the cached compiled HIP extension module."""
    return load_hip_extension(force_rebuild=False)


# Softcapped SwiGLU activation


class _SoftcappedSwiGLUFunction(torch.autograd.Function):
    """Custom autograd node saving only the concatenated `[..., 2 * I]` projection."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, cap_g: float, cap_u: float) -> torch.Tensor:
        ext = _ext()
        gu = gate_up.contiguous()
        ctx.save_for_backward(gu)
        ctx.cap_g = float(cap_g)
        ctx.cap_u = float(cap_u)
        return ext.softcapped_swiglu_fwd(gu, ctx.cap_g, ctx.cap_u)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (gu,) = ctx.saved_tensors
        ext = _ext()
        grad_gu = ext.softcapped_swiglu_bwd(grad_out.contiguous(), gu, ctx.cap_g, ctx.cap_u)
        return grad_gu, None, None


def softcapped_swiglu_fused(gate_up: torch.Tensor, cap_g: float = 4.0, cap_u: float = 25.0) -> torch.Tensor:
    """Compute `cap_g * tanh(g / cap_g) * sigmoid(g) * cap_u * tanh(u / cap_u)` on `[..., 2 * I]`."""
    if gate_up.is_cuda:
        return _SoftcappedSwiGLUFunction.apply(gate_up, cap_g, cap_u)
    gate, up = gate_up.chunk(2, dim=-1)
    g, u = gate.float(), up.float()
    return (torch.tanh(g / cap_g) * cap_g * torch.sigmoid(g) * torch.tanh(u / cap_u) * cap_u).to(gate.dtype)


def softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor, cap_g: float = 4.0, cap_u: float = 25.0) -> torch.Tensor:
    """Compute fused SoftcappedSwiGLU from separate `(gate, up)` slices."""
    if gate.is_cuda:
        gate_up = torch.cat([gate, up], dim=-1)
        return _SoftcappedSwiGLUFunction.apply(gate_up, cap_g, cap_u)
    g, u = gate.float(), up.float()
    return (torch.tanh(g / cap_g) * cap_g * torch.sigmoid(g) * torch.tanh(u / cap_u) * cap_u).to(gate.dtype)


# Block Attention Residuals and cross pass Message Attention Residuals


class _BlockAttnResFunction(torch.autograd.Function):
    """Autograd bridge caching RMS inverse norms and softmax weights for backward."""

    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial: torch.Tensor,
        query: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        ext = _ext()
        bs = block_states.contiguous()
        pt = partial.contiguous()
        q = query.contiguous()
        out, inv_rms, weights = ext.block_attn_res_fwd(bs, pt, q, float(eps))
        ctx.save_for_backward(bs, pt, q, inv_rms, weights)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        bs, pt, q, inv_rms, weights = ctx.saved_tensors
        ext = _ext()
        d_bs, d_pt, d_q = ext.block_attn_res_bwd(grad_out.contiguous(), bs, pt, q, inv_rms, weights)
        return d_bs, d_pt, d_q, None


def block_attn_res(
    block_states: torch.Tensor,
    partial_state: torch.Tensor,
    query: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Aggregate block history and current partial state via RMS normalized depth attention."""
    if block_states.is_cuda:
        return _BlockAttnResFunction.apply(block_states, partial_state, query, eps)
    stacked = torch.cat([block_states, partial_state.unsqueeze(-2)], dim=-2).float()
    normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    h = normed.shape[-1]
    q = query.float().view(-1, h).expand(*normed.shape[:-2], -1, -1)
    scores = torch.matmul(q, normed.transpose(-2, -1)) * (h**-0.5)
    weights = F.softmax(scores, dim=-1, dtype=torch.float32)
    return torch.matmul(weights, normed)


# Causal depthwise ShortConv1D with residual scaling


class _ShortConv1DFunction(torch.autograd.Function):
    """Autograd bridge for `(B, S, C)` causal depthwise convolution without transposes."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        conv_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        ext = _ext()
        xc = x.contiguous()
        wc = weight.contiguous()
        mc = conv_mask.contiguous() if conv_mask is not None else None
        ctx.save_for_backward(xc, wc, mc)
        return ext.short_conv1d_fwd(xc, wc, mc)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xc, wc, mc = ctx.saved_tensors
        ext = _ext()
        dx, dw = ext.short_conv1d_bwd(grad_out.contiguous(), xc, wc, mc)
        return dx, dw, None


def short_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply causal depthwise convolution plus unmasked residual scaled by `1 / sqrt(K + 1)`."""
    if x.is_cuda and weight.shape[-1] <= 8:
        w2d = weight.squeeze(1) if weight.dim() == 3 else weight
        return _ShortConv1DFunction.apply(x, w2d, conv_mask)
    k = weight.shape[-1]
    w2d = weight.squeeze(1) if weight.dim() == 3 else weight
    input_dtype = x.dtype
    xf = x.float()
    res = xf
    if conv_mask is not None and conv_mask.ndim == 3:
        windows = F.pad(xf, (0, 0, k - 1, 0)).unfold(1, k, 1)
        windows = windows * conv_mask.flip(-1)[:, :, None, :].to(windows.dtype)
        conv_out = (windows * w2d.float().view(1, 1, -1, k)).sum(dim=-1)
        return ((conv_out + res) / math.sqrt(k + 1)).to(input_dtype)
    if conv_mask is not None:
        xf = xf * conv_mask[:, :, None].to(xf.dtype)
    xt = xf.transpose(1, 2)
    conv_out = F.conv1d(xt, w2d.float().unsqueeze(1), padding=k - 1, groups=xt.shape[1])[:, :, : x.shape[1]]
    return ((conv_out.transpose(1, 2) + res) / math.sqrt(k + 1)).to(input_dtype)


class _DynamicShortConv1DFunction(torch.autograd.Function):
    """Autograd bridge for head-grouped dynamic causal short convolution."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        static_weight: torch.Tensor,
        dynamic_weights: torch.Tensor,
        conv_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        ext = _ext()
        xc = x.contiguous()
        swc = static_weight.contiguous()
        dwc = dynamic_weights.contiguous()
        mc = conv_mask.contiguous() if conv_mask is not None else None
        ctx.save_for_backward(xc, swc, dwc, mc)
        return ext.dynamic_short_conv1d_fwd(xc, swc, dwc, mc)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xc, swc, dwc, mc = ctx.saved_tensors
        ext = _ext()
        dx, dsw, ddw = ext.dynamic_short_conv1d_bwd(grad_out.contiguous(), xc, swc, dwc, mc)
        return dx, dsw, ddw, None


def dynamic_short_conv1d(
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    conv_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply head-grouped dynamic causal depthwise conv + unmasked residual scaled by `1 / sqrt(2*K + 1)`."""
    k = static_weight.shape[0]
    if x.is_cuda and k <= 8 and (x.shape[-1] % dynamic_weights.shape[2] == 0):
        return _DynamicShortConv1DFunction.apply(x, static_weight, dynamic_weights, conv_mask)

    bsz, seq_len, channels = x.shape
    num_heads = dynamic_weights.shape[2]
    input_dtype = x.dtype
    xf = x.float()
    residual = xf
    pad_mask = conv_mask[..., 0] if (conv_mask is not None and conv_mask.ndim == 3) else conv_mask
    if pad_mask is not None:
        xf = xf * pad_mask[:, :, None].to(xf.dtype)
    xt = xf.transpose(1, 2)
    weights = static_weight.float().T.view(num_heads, -1, k) + dynamic_weights.float().unsqueeze(-2)
    context = F.pad(xt, (k - 1, 0))[..., -(seq_len + k - 1) :]
    windows = context.unfold(-1, k, 1).flip(-1).transpose(1, 2).reshape(*weights.shape)
    if conv_mask is not None and conv_mask.ndim == 3:
        windows = windows * conv_mask[:, :, None, None, :].to(windows.dtype)
    conv_out = (windows * weights).sum(-1).reshape(bsz, seq_len, channels)
    return ((conv_out + residual) / math.sqrt(2 * k + 1)).to(input_dtype)


# Fused Softcapped Cross-Entropy primitives (no full [N, V] FP32 allocation)


def softcap_ce_forward(
    raw_logits_bf16: torch.Tensor,
    targets: torch.Tensor,
    softcap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token `(nll, lse)` directly from BF16 logits `[M, V]` via single-pass online softmax."""
    if raw_logits_bf16.is_cuda:
        nll, lse = _ext().softcap_ce_fwd(raw_logits_bf16, targets, float(softcap))
        return nll, lse
    rf = raw_logits_bf16.float()
    lg = softcap * torch.tanh(rf / softcap) if softcap > 0.0 else rf
    lse = torch.logsumexp(lg, dim=-1)
    nll = torch.zeros_like(lse)
    valid = targets >= 0
    if valid.any():
        nll[valid] = F.cross_entropy(lg[valid], targets[valid], reduction="none")
    return nll, lse


def softcap_ce_backward_inplace(
    buf_logits_bf16: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    softcap: float,
    grad_scale: float,
) -> torch.Tensor:
    """Overwrite BF16 `[M, V]` raw logits in-place with softcapped cross-entropy gradients in BF16."""
    if buf_logits_bf16.is_cuda and buf_logits_bf16.dtype == torch.bfloat16:
        return _ext().softcap_ce_bwd_inplace(buf_logits_bf16, targets, lse, float(softcap), float(grad_scale))
    rf = buf_logits_bf16.float()
    th = torch.tanh(rf / softcap) if softcap > 0.0 else None
    lg = softcap * th if th is not None else rf
    probs = torch.exp(lg - lse.unsqueeze(-1))
    valid = targets >= 0
    if valid.any():
        rows = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        probs[rows, targets[valid]] -= 1.0
    else:
        probs.zero_()
    if ~valid.all():
        probs[~valid] = 0.0
    probs.mul_(grad_scale)
    if th is not None:
        probs.mul_(1.0 - th * th)
    buf_logits_bf16.copy_(probs.to(buf_logits_bf16.dtype))
    return buf_logits_bf16


# Native mixed low bit (NVFP4 and MXFP8) dequantization and STE quantization


def nvfp4_dequantize(
    weight_u8: torch.Tensor,
    scale_fp8: torch.Tensor,
    amax: torch.Tensor,
    denom: torch.Tensor,
) -> torch.Tensor:
    """Unpack NVFP4 nibble weights and FP8 block scales into BF16 on GPU or CPU."""
    if weight_u8.is_cuda:
        return _ext().nvfp4_dequant(weight_u8, scale_fp8, amax, denom)
    from ..checkpoint import dequantize_nvfp4_experts

    return dequantize_nvfp4_experts(weight_u8, scale_fp8, amax, denom, out_dtype=torch.bfloat16)


class _NVFP4STEFunction(torch.autograd.Function):
    """Quantize weights to NVFP4 on forward and preserve identity gradients on backward."""

    @staticmethod
    def forward(ctx, weight: torch.Tensor) -> torch.Tensor:
        return _ext().nvfp4_ste_fake_quant(weight)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output


class _MXFP8STEFunction(torch.autograd.Function):
    """Quantize weights to MXFP8 on forward and preserve identity gradients on backward."""

    @staticmethod
    def forward(ctx, weight: torch.Tensor) -> torch.Tensor:
        return _ext().mxfp8_ste_fake_quant(weight)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output


def nvfp4_ste_fake_quant(weight: torch.Tensor) -> torch.Tensor:
    """Scratch free wavefront64 HIP NVFP4 straight through fake quantization."""
    if weight.is_cuda and weight.dim() == 3 and weight.shape[-1] % 16 == 0:
        return _NVFP4STEFunction.apply(weight)
    from ..checkpoint import nvfp4_fake_quant_ste

    return nvfp4_fake_quant_ste(weight)


def mxfp8_ste_fake_quant(weight: torch.Tensor) -> torch.Tensor:
    """Scratch free wavefront64 HIP MXFP8 straight through fake quantization."""
    if weight.is_cuda and weight.shape[-1] % 32 == 0:
        return _MXFP8STEFunction.apply(weight)
    from ..checkpoint import mxfp8_fake_quant_ste

    return mxfp8_fake_quant_ste(weight)


# Fused CDNA3 MFMA FlashAttention with conditioned relative bias and sinks


class _SinkRelBiasAttnFunction(torch.autograd.Function):
    """Autograd bridge for fused causal or sliding window attention with sinks and RelBias."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        rel_logits: torch.Tensor | None,
        sinks: torch.Tensor,
        k_mask: torch.Tensor | None,
        sliding_window: int,
        attn_scale: float,
        doc_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        ext = _ext()
        # The HIP kernel indexes sinks as 3D [B, H_q, S].
        sinks_3d = sinks.squeeze(-1) if sinks.dim() == 4 else sinks
        out, lse = ext.sink_relbias_attn_fwd(
            query, key, value, rel_logits, sinks_3d, k_mask, int(sliding_window), float(attn_scale), doc_ids
        )
        ctx.save_for_backward(query, key, value, out, lse, rel_logits, sinks_3d, k_mask, doc_ids)
        ctx.sinks_was_4d = sinks.dim() == 4
        ctx.sliding_window = int(sliding_window)
        ctx.attn_scale = float(attn_scale)
        return out.to(query.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, out, lse, rel_logits, sinks_3d, k_mask, doc_ids = ctx.saved_tensors
        ext = _ext()
        dq, dk, dv, d_rel, d_sinks = ext.sink_relbias_attn_bwd(
            grad_out.contiguous(),
            q,
            k,
            v,
            out,
            lse,
            rel_logits,
            sinks_3d,
            k_mask,
            ctx.sliding_window,
            ctx.attn_scale,
            doc_ids,
        )
        if ctx.sinks_was_4d:
            d_sinks = d_sinks.unsqueeze(-1)
        d_rel_ret = d_rel if (rel_logits is not None) else None
        return dq, dk, dv, d_rel_ret, d_sinks, None, None, None, None


def sink_relbias_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor,
    k_mask: torch.Tensor | None,
    sliding_window: int | None,
    scaling: float,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute attention with unmasked per token sinks and optional relative distance bias.

    When running BF16 with head dimension 64 or 128 on ROCm GPU, dispatches directly
    to custom CDNA3 MFMA kernels that read `rel_logits` on the fly without materializing
    an `[B, H_q, S, S]` score or bias tensor. Supports packed `doc_ids` barriers inside
    both forward and backward passes. On CPU or unsupported dtypes, falls back to
    explicit `torch.gather` plus reference PyTorch attention.
    """
    head_dim = query.shape[-1]
    if query.is_cuda and query.dtype == torch.bfloat16 and head_dim in (64, 128):
        win = 0 if sliding_window is None else int(sliding_window)
        return _SinkRelBiasAttnFunction.apply(
            query, key, value, rel_logits, sinks, k_mask, win, float(scaling), doc_ids
        )

    from ..model import build_masks_and_distances, sink_attention_forward

    b, h_q, s, _ = query.shape
    num_kv_groups = h_q // key.shape[1]
    win = sliding_window if sliding_window is not None else s + 1
    mask_map, dist_map, _ = build_masks_and_distances(
        s, query.device, query.dtype, win, attention_mask=k_mask, document_ids=doc_ids
    )
    attn_mask = mask_map["full_attention" if sliding_window is None else "sliding_attention"]
    rel_dist = dist_map["full_attention" if sliding_window is None else "sliding_attention"]
    pos_bias = None
    if rel_logits is not None:
        r_ext = rel_logits.shape[-1]
        g_idx = rel_dist.clamp(0, r_ext - 1).expand(b, h_q, -1, -1)
        pos_bias = rel_logits.gather(-1, g_idx).masked_fill((rel_dist < 0) | (rel_dist >= r_ext), 0.0)
    sinks_4d = sinks.unsqueeze(-1) if sinks.dim() == 3 else sinks
    return sink_attention_forward(
        query, key, value, num_kv_groups, scaling, attention_mask=attn_mask, position_bias=pos_bias, sinks=sinks_4d
    )


class HipKernelBundle:
    """Method bundle registered with `model.set_hip_ops` when HIP acceleration is active."""

    softcapped_swiglu = staticmethod(softcapped_swiglu)
    softcapped_swiglu_fused = staticmethod(softcapped_swiglu_fused)
    block_attn_res = staticmethod(block_attn_res)
    short_conv1d = staticmethod(short_conv1d)
    dynamic_short_conv1d = staticmethod(dynamic_short_conv1d)
    softcap_ce_forward = staticmethod(softcap_ce_forward)
    softcap_ce_backward_inplace = staticmethod(softcap_ce_backward_inplace)
    nvfp4_dequantize = staticmethod(nvfp4_dequantize)
    nvfp4_ste_fake_quant = staticmethod(nvfp4_ste_fake_quant)
    mxfp8_ste_fake_quant = staticmethod(mxfp8_ste_fake_quant)
    sink_relbias_attention = staticmethod(sink_relbias_attention)


def enable_hip_kernels(verify_compile: bool = True) -> HipKernelBundle:
    """Compile or load `gfx942` HIP kernels and register them globally with `model.py`."""
    from ..model import set_hip_ops

    if verify_compile:
        load_hip_extension(force_rebuild=False)
    bundle = HipKernelBundle()
    set_hip_ops(bundle)
    return bundle
