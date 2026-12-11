"""Memory-efficient softcapped linear cross-entropy losses for single-GPU MI300X training."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class SoftcappedLinearCrossEntropyFunction(torch.autograd.Function):
    """Chunked linear + softcap (`s * tanh(z / s)`) + cross-entropy without full `[N, V]` allocation."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x_active: torch.Tensor,  # [M, D]
        weight: torch.Tensor,  # [V, D]
        t_active: torch.Tensor,  # [M] valid target indices in [0, V)
        softcap: float,
        chunk_size: int,
    ) -> torch.Tensor:
        ctx.softcap = float(softcap)
        ctx.chunk_size = int(chunk_size)
        ctx.x_dtype = x_active.dtype
        ctx.w_dtype = weight.dtype

        num_tokens = x_active.shape[0]
        if num_tokens == 0:
            ctx.save_for_backward(x_active, weight, t_active)
            return torch.zeros((), device=x_active.device, dtype=torch.float32)

        total_nll = torch.zeros((), device=x_active.device, dtype=torch.float32)
        with torch.no_grad():
            w_compute = weight
            for start in range(0, num_tokens, chunk_size):
                end = min(start + chunk_size, num_tokens)
                xc = x_active[start:end]
                if xc.dtype != w_compute.dtype:
                    xc = xc.to(w_compute.dtype)
                raw = F.linear(xc, w_compute).float()
                if softcap > 0.0:
                    logits = softcap * torch.tanh(raw / softcap)
                else:
                    logits = raw
                total_nll = total_nll + F.cross_entropy(logits, t_active[start:end], reduction="sum")

        ctx.save_for_backward(x_active, weight, t_active)
        return total_nll / float(num_tokens)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        x_active, weight, t_active = ctx.saved_tensors
        softcap: float = ctx.softcap
        chunk_size: int = ctx.chunk_size
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]

        num_tokens = x_active.shape[0]
        grad_x = torch.empty_like(x_active) if need_dx else None
        grad_w_fp32 = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32) if need_dw else None

        if num_tokens == 0:
            grad_w = grad_w_fp32.to(weight.dtype) if grad_w_fp32 is not None else None
            return grad_x, grad_w, None, None, None

        scale = (grad_output.float() / float(num_tokens)).reshape(1, 1)

        with torch.no_grad():
            for start in range(0, num_tokens, chunk_size):
                end = min(start + chunk_size, num_tokens)
                c_len = end - start
                xc = x_active[start:end]
                xc_gemm = xc if xc.dtype == weight.dtype else xc.to(weight.dtype)
                raw = F.linear(xc_gemm, weight).float()
                if softcap > 0.0:
                    inv_cap = 1.0 / softcap
                    th = torch.tanh(raw * inv_cap)
                    logits = softcap * th
                else:
                    th = None
                    logits = raw

                probs = F.softmax(logits, dim=-1)
                row_idx = torch.arange(c_len, device=logits.device)
                probs[row_idx, t_active[start:end]] -= 1.0
                probs.mul_(scale)
                if th is not None:
                    probs.mul_(1.0 - th * th)

                if need_dx:
                    dx_c = torch.matmul(probs.to(weight.dtype), weight)
                    grad_x[start:end] = dx_c.to(ctx.x_dtype)
                if need_dw:
                    # Accumulate weight gradients in FP32 across chunks before casting back.
                    grad_w_fp32.addmm_(probs.T, xc.float())

        grad_w = grad_w_fp32.to(ctx.w_dtype) if grad_w_fp32 is not None else None
        return grad_x, grad_w, None, None, None


def softcapped_linear_cross_entropy(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    softcap: float = 30.0,
    ignore_index: int = -100,
    shift_labels: bool = True,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Compute next-token cross-entropy with logit softcapping in O(chunk_size * V) memory."""
    if shift_labels:
        x = hidden_states[..., :-1, :].reshape(-1, hidden_states.shape[-1])
        t = labels[..., 1:].reshape(-1)
    else:
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        t = labels.reshape(-1)

    active_mask = t != ignore_index
    if not bool(active_mask.any().item()):
        return (hidden_states.sum() * 0.0 + lm_head_weight.sum() * 0.0).float()

    x_active = x[active_mask]
    t_active = t[active_mask]
    loss = SoftcappedLinearCrossEntropyFunction.apply(
        x_active, lm_head_weight, t_active, float(softcap), int(chunk_size)
    )
    return loss


__all__ = [
    "SoftcappedLinearCrossEntropyFunction",
    "softcapped_linear_cross_entropy",
]
