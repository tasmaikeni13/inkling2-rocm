"""Standalone pure PyTorch implementation of the Inkling-2-Mini looped MoE text decoder."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from .config import Inkling2LoopConfig, Inkling2VisionConfig
from .loss import softcapped_linear_cross_entropy
from .vision import (
    Inkling2VisionEmbeddings,
    Inkling2VisionEncoderLayer,
    Inkling2VisionModel,
)


# Global dispatcher table populated at runtime when `enable_hip_kernels()` succeeds.
_HIP_OPS: Any = None


def set_hip_ops(ops: Any) -> None:
    """Register or clear the active HIP kernel bundle used by decoder layers."""
    global _HIP_OPS
    _HIP_OPS = ops


def get_hip_ops() -> Any:
    """Return the currently registered HIP kernel bundle, or None when running pure PyTorch."""
    return _HIP_OPS


class RMSNorm(nn.Module):
    """Root Mean Square LayerNorm computing variance in FP32 and scaling by learned weights."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * x).to(input_dtype)


class UnweightedRMSNorm(nn.Module):
    """Parameter free RMS normalization used inside Attention Residual and message gates."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.variance_epsilon)
        return x.to(input_dtype)


class L2Clip(nn.Module):
    """Bound vector norms along the final dimension to `threshold` without shrinking smaller ones."""

    def __init__(self, threshold: float) -> None:
        super().__init__()
        self.threshold = threshold

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        return (x * (self.threshold / (norm + 1e-6)).clamp(max=1.0)).to(input_dtype)


class ScaledL2Clip(nn.Module):
    """Apply learned per head scaling before capping vector L2 magnitude at `threshold`."""

    def __init__(self, num_heads: int, head_dim: int, threshold: float) -> None:
        super().__init__()
        self.threshold = threshold
        self.scale = nn.Parameter(torch.ones(num_heads, head_dim))

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.float() * self.scale.float()
        norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        return (x * (self.threshold / (norm + 1e-6)).clamp(max=1.0)).to(input_dtype)


class LogScale(nn.Module):
    """Boost query vectors smoothly past context length `n_floor` via YaRN style log scaling."""

    def __init__(self, config: Inkling2LoopConfig) -> None:
        super().__init__()
        self.log_scaling_alpha = config.log_scaling_alpha
        self.log_scaling_n_floor = config.log_scaling_n_floor

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        # Apply multiplier 1 + alpha * log(max((pos + 1) / n_floor, 1)) per token position.
        scale = 1.0 + self.log_scaling_alpha * torch.log(
            ((position_ids + 1).float() / self.log_scaling_n_floor).clamp(min=1.0)
        )
        return (hidden_states.float() * scale[..., None, None]).to(input_dtype)


class LogScaledL2Clip(nn.Module):
    """Composite normalization combining learned head scaling, L2 clipping, and log context scaling."""

    def __init__(self, config: Inkling2LoopConfig, num_heads: int, head_dim: int, threshold: float) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(num_heads, head_dim))
        self.l2_clip = L2Clip(threshold)
        self.log_scale = LogScale(config)

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = self.l2_clip(hidden_states.float() * self.scale.float()).to(input_dtype)
        return self.log_scale(x, position_ids)


class RelativePositionBias(nn.Module):
    """Hidden state conditioned relative positional bias replacing rotary embeddings.

    Each query position projects its normalized hidden state into a table of shape
    `[B, H, Q, rel_extent]`, where column `d` stores the logit offset added when the
    causal distance `q minus k` equals `d`.
    """

    def __init__(self, config: Inkling2LoopConfig, num_heads: int, rel_extent: int, log_scaling: bool) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.rel_extent = rel_extent
        self.linear = nn.Linear(config.hidden_size, num_heads * config.d_rel, bias=False)
        self.norm = (
            LogScaledL2Clip(config, num_heads, config.d_rel, config.rel_l2_clip_threshold)
            if log_scaling
            else ScaledL2Clip(num_heads, config.d_rel, config.rel_l2_clip_threshold)
        )
        self.proj = nn.Parameter(torch.empty(config.d_rel, rel_extent))

    def forward_logits(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """Compute unindexed `[B, H, Q, rel_extent]` logits consumed directly by fused attention."""
        rel_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        rel_states = self.norm(rel_states, position_ids)
        return (rel_states @ self.proj).transpose(1, 2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        relative_distance: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Materialize `[B, H, Q, K]` additive bias when running pure PyTorch attention."""
        rel_logits = self.forward_logits(hidden_states, position_ids)
        gather_index = relative_distance.clamp(0, self.rel_extent - 1).expand(*rel_logits.shape[:2], -1, -1)
        position_bias = rel_logits.gather(-1, gather_index)
        return position_bias.masked_fill((relative_distance < 0) | (relative_distance >= self.rel_extent), 0.0)


def apply_mask_to_padding_states(hidden_states: torch.Tensor, conv_mask: torch.Tensor | None) -> torch.Tensor:
    """Zero out padded key positions prior to causal convolution so padding leaks nowhere forward."""
    if conv_mask is None:
        return hidden_states
    dtype = hidden_states.dtype
    return (hidden_states * conv_mask[:, :, None]).to(dtype)


class ShortConvolution(nn.Module):
    """Causal depthwise 1D convolution with variance preserving residual scaling `1 / sqrt(K + 1)`."""

    def __init__(self, hidden_size: int, conv_kernel_size: int, use_hip_kernels: bool = True) -> None:
        super().__init__()
        self.conv_kernel_size = conv_kernel_size
        self.use_hip_kernels = use_hip_kernels
        self.conv1d = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=conv_kernel_size,
            groups=hidden_size,
            padding=conv_kernel_size - 1,
            bias=False,
        )
        self.inv_scale = 1.0 / math.sqrt(conv_kernel_size + 1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        dynamic_input: torch.Tensor | None = None,
        conv_mask: torch.Tensor | None = None,
        conv_cache: Any = None,
        visit_idx: int = 0,
        conv_idx: int = 2,
    ) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        seq_len = hidden_states.shape[1]
        k = self.conv_kernel_size

        if conv_cache is not None:
            x = apply_mask_to_padding_states(hidden_states.float(), conv_mask).transpose(1, 2)
            buf, prev_len = conv_cache.stage_conv(visit_idx, conv_idx, x, k)
            if (
                prev_len == 0
                and self.use_hip_kernels
                and _HIP_OPS is not None
                and hasattr(_HIP_OPS, "short_conv1d")
                and hidden_states.is_cuda
                and k <= 8
                and (conv_mask is None or conv_mask.ndim == 2)
            ):
                return _HIP_OPS.short_conv1d(hidden_states, self.conv1d.weight, conv_mask)
            weight = self.conv1d.weight.squeeze(1).float()
            out = F.conv1d(
                buf,
                weight.unsqueeze(1),
                bias=None,
                padding=k - 1,
                groups=buf.shape[1],
            )[:, :, prev_len : prev_len + seq_len].transpose(1, 2)
            return ((out + hidden_states.float()) * self.inv_scale).to(input_dtype)

        # Use custom HIP sequence tiled conv directly on (B, S, C) layout when eligible on GPU.
        if (
            self.use_hip_kernels
            and _HIP_OPS is not None
            and hasattr(_HIP_OPS, "short_conv1d")
            and hidden_states.is_cuda
            and k <= 8
        ):
            return _HIP_OPS.short_conv1d(hidden_states, self.conv1d.weight, conv_mask)

        x = hidden_states.float()
        residual = x
        weight = self.conv1d.weight.squeeze(1).float()  # [C, k], index 0=oldest .. k-1=newest

        if conv_mask is not None and conv_mask.ndim == 3:
            windows = F.pad(x, (0, 0, k - 1, 0)).unfold(1, k, 1)  # [B, S, C, k] (oldest..newest)
            windows = windows * conv_mask.flip(-1)[:, :, None, :].to(windows.dtype)
            out = (windows * weight.view(1, 1, -1, k)).sum(dim=-1)
            return ((out + residual) * self.inv_scale).to(input_dtype)

        x = apply_mask_to_padding_states(x, conv_mask).transpose(1, 2)
        out = F.conv1d(
            x,
            weight.unsqueeze(1),
            bias=None,
            padding=k - 1,
            groups=x.shape[1],
        )[:, :, :seq_len]
        out = out.transpose(1, 2)
        return ((out + residual) * self.inv_scale).to(input_dtype)


class DynamicShortConvolution(nn.Module):
    """Input conditioned causal depthwise convolution applied to full attention K and V."""

    def __init__(
        self,
        hidden_size: int,
        input_size: int,
        num_heads: int,
        conv_kernel_size: int,
        use_hip_kernels: bool = True,
    ) -> None:
        super().__init__()
        self.conv_kernel_size = conv_kernel_size
        self.num_heads = num_heads
        self.use_hip_kernels = use_hip_kernels
        self.static_weight = nn.Parameter(torch.zeros(conv_kernel_size, hidden_size))
        self.weight_proj = nn.Linear(input_size, num_heads * conv_kernel_size, bias=False)
        self.inv_scale = 1.0 / math.sqrt(2 * conv_kernel_size + 1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        dynamic_input: torch.Tensor,
        conv_mask: torch.Tensor | None = None,
        conv_cache: Any = None,
        visit_idx: int = 0,
        conv_idx: int = 0,
    ) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        batch_size, seq_len, channels = hidden_states.shape
        k = self.conv_kernel_size

        # Predict per token, per head dynamic filter taps and combine with static channel taps.
        dynamic_weights = self.weight_proj(dynamic_input).view(batch_size, seq_len, self.num_heads, k)

        if (
            conv_cache is None
            and self.use_hip_kernels
            and _HIP_OPS is not None
            and hasattr(_HIP_OPS, "dynamic_short_conv1d")
            and hidden_states.is_cuda
            and k <= 8
            and channels % self.num_heads == 0
        ):
            return _HIP_OPS.dynamic_short_conv1d(hidden_states, self.static_weight, dynamic_weights, conv_mask)

        x = hidden_states.float()
        residual = x
        pad_mask = conv_mask[..., 0] if (conv_mask is not None and conv_mask.ndim == 3) else conv_mask
        x = apply_mask_to_padding_states(x, pad_mask).transpose(1, 2)  # [B, C, S]
        if conv_cache is not None:
            x, _ = conv_cache.stage_conv(visit_idx, conv_idx, x, k)

        weights = self.static_weight.float().T.view(self.num_heads, -1, k) + dynamic_weights.float().unsqueeze(-2)
        context = F.pad(x, (k - 1, 0))[..., -(seq_len + k - 1) :]
        # Flip windows along kernel dimension so tap 0 multiplies the newest causal element.
        windows = context.unfold(-1, k, 1).flip(-1).transpose(1, 2)  # [B, S, C, k]
        windows = windows.reshape(*weights.shape)
        if conv_mask is not None and conv_mask.ndim == 3:
            windows = windows * conv_mask[:, :, None, None, :].to(windows.dtype)
        conv_out = (windows * weights).sum(-1).reshape(batch_size, seq_len, channels)
        return ((conv_out + residual) * self.inv_scale).to(input_dtype)


class QueryProjection(nn.Module):
    """Project hidden states into normalized multihead queries `[B, H_q, S, D]`."""

    def __init__(self, config: Inkling2LoopConfig, num_heads: int, head_dim: int, log_scaling: bool) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.linear = nn.Linear(config.hidden_size, num_heads * head_dim, bias=False)
        self.norm = (
            LogScaledL2Clip(config, num_heads, head_dim, config.qk_l2_clip_threshold)
            if log_scaling
            else ScaledL2Clip(num_heads, head_dim, config.qk_l2_clip_threshold)
        )

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        states = self.linear(hidden_states)
        states = states.view(*states.shape[:-1], -1, self.head_dim)
        return self.norm(states, position_ids).transpose(1, 2)


class KeyValueProjection(nn.Module):
    """Project K or V with causal short convolution and type specific normalization."""

    def __init__(
        self,
        config: Inkling2LoopConfig,
        num_heads: int,
        head_dim: int,
        is_key: bool,
        dynamic: bool = False,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.linear = nn.Linear(config.hidden_size, num_heads * head_dim, bias=False)
        self.sconv = (
            DynamicShortConvolution(
                num_heads * head_dim,
                config.hidden_size,
                num_heads,
                config.sconv_kernel_size,
                use_hip_kernels=config.use_hip_kernels,
            )
            if dynamic
            else ShortConvolution(
                num_heads * head_dim, config.sconv_kernel_size, use_hip_kernels=config.use_hip_kernels
            ).to(dtype=torch.float32)
        )
        # Keys receive L2 magnitude clipping while values use parameter free RMS normalization.
        self.norm = (
            L2Clip(config.qk_l2_clip_threshold)
            if is_key
            else UnweightedRMSNorm(eps=config.rms_norm_eps)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        conv_mask: torch.Tensor | None = None,
        conv_cache: Any = None,
        visit_idx: int = 0,
        conv_idx: int = 0,
    ) -> torch.Tensor:
        states = self.linear(hidden_states)
        states = self.sconv(
            states,
            hidden_states,
            conv_mask=conv_mask,
            conv_cache=conv_cache,
            visit_idx=visit_idx,
            conv_idx=conv_idx,
        )
        states = states.view(*states.shape[:-1], -1, self.head_dim)
        return self.norm(states).transpose(1, 2)


class GatedOutputProjection(nn.Module):
    """Modulate multihead attention outputs by `sigmoid(gate_proj(x))` before linear projection."""

    def __init__(self, config: Inkling2LoopConfig, num_heads: int, head_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, num_heads * head_dim, bias=False)
        self.linear = nn.Linear(num_heads * head_dim, config.hidden_size, bias=False)

    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.gate_proj(hidden_states).float())
        attn_output = (attn_output.float() * gate).to(attn_output.dtype)
        return self.linear(attn_output)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Broadcast GQA key/value heads `n_rep` times along the head axis to align with queries."""
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def sink_attention_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    num_key_value_groups: int,
    scaling: float,
    attention_mask: torch.Tensor | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference PyTorch causal softmax attention with additive bias and virtual sink logits.

    Appending `sinks` to the softmax denominator without adding a sink value row allows
    attention heads to dump probability mass cleanly and guarantees nonnegative softmax
    denominators even when every key is masked.
    """
    key_states = repeat_kv(key, num_key_value_groups)
    value_states = repeat_kv(value, num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if position_bias is not None:
        attn_weights = attn_weights + position_bias
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    if sinks is not None:
        combined_logits = torch.cat([attn_weights, sinks], dim=-1).float()
        attn_probs = F.softmax(combined_logits, dim=-1)[..., :-1].to(query.dtype)
    else:
        attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)

    attn_output = torch.matmul(attn_probs, value_states)
    return attn_output.transpose(1, 2).contiguous()


class Inkling2Attention(nn.Module):
    """Hybrid sliding window or full causal GQA attention with sinks and conditioned RelBias."""

    def __init__(self, config: Inkling2LoopConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_sliding = config.layer_types[layer_idx] == "hybrid_sliding"
        self.head_dim = config.swa_head_dim if self.is_sliding else config.head_dim
        self.num_heads = config.swa_num_attention_heads if self.is_sliding else config.num_attention_heads
        self.num_key_value_heads = (
            config.swa_num_key_value_heads if self.is_sliding else config.num_key_value_heads
        )
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.sliding_window = config.sliding_window_size if self.is_sliding else None
        self.rel_extent = config.sliding_window_size if self.is_sliding else config.rel_extent
        self.scaling = self.head_dim**-0.5

        self.q_proj = QueryProjection(config, self.num_heads, self.head_dim, log_scaling=not self.is_sliding)
        self.k_proj = KeyValueProjection(
            config, self.num_key_value_heads, self.head_dim, is_key=True, dynamic=not self.is_sliding
        )
        self.v_proj = KeyValueProjection(
            config, self.num_key_value_heads, self.head_dim, is_key=False, dynamic=not self.is_sliding
        )
        self.o_proj = GatedOutputProjection(config, self.num_heads, self.head_dim)
        self.sink_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        self.relative_position_bias = RelativePositionBias(
            config, self.num_heads, self.rel_extent, log_scaling=not self.is_sliding
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        relative_distance: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        conv_mask: torch.Tensor | None = None,
        key_hidden_states: torch.Tensor | None = None,
        value_hidden_states: torch.Tensor | None = None,
        cache: Any = None,
        visit_idx: int = 0,
        doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Full attention layers pass separate Q/K/V depth streams; sliding layers share one stream.
        k_in = hidden_states if key_hidden_states is None else key_hidden_states
        v_in = hidden_states if value_hidden_states is None else value_hidden_states
        input_shape = hidden_states.shape[:-1]

        query_states = self.q_proj(hidden_states, position_ids)
        key_states = self.k_proj(k_in, conv_mask=conv_mask, conv_cache=cache, visit_idx=visit_idx, conv_idx=0)
        value_states = self.v_proj(v_in, conv_mask=conv_mask, conv_cache=cache, visit_idx=visit_idx, conv_idx=1)

        if cache is not None:
            key_states, value_states = cache.stage_kv(visit_idx, key_states, value_states)

        # Dispatch directly to custom CDNA3 MFMA FlashAttention when eligible on GPU.
        # Supports uncached prefill and packed document sequences (`doc_ids`).
        k_mask_2d = conv_mask if (conv_mask is not None and conv_mask.ndim == 2) else None
        if (
            self.config.use_hip_kernels
            and _HIP_OPS is not None
            and hasattr(_HIP_OPS, "sink_relbias_attention")
            and query_states.is_cuda
            and query_states.dtype == torch.bfloat16
            and self.head_dim in (64, 128)
            and attention_mask is None
            and query_states.shape[2] == key_states.shape[2]
        ):
            rel_logits = self.relative_position_bias.forward_logits(hidden_states, position_ids)
            sinks = self.sink_proj(hidden_states).transpose(1, 2)
            attn_output = _HIP_OPS.sink_relbias_attention(
                query_states,
                key_states,
                value_states,
                rel_logits,
                sinks,
                k_mask_2d,
                self.sliding_window,
                self.scaling,
                doc_ids=doc_ids,
            )
        else:
            position_bias = self.relative_position_bias(hidden_states, relative_distance, position_ids)
            sinks = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
            attn_output = sink_attention_forward(
                query_states,
                key_states,
                value_states,
                self.num_key_value_groups,
                self.scaling,
                attention_mask=attention_mask,
                position_bias=position_bias,
                sinks=sinks,
            )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output, hidden_states)


class Softcap(nn.Module):
    """Smoothly bound magnitudes via `softcap * tanh(x / softcap)`."""

    def __init__(self, softcap: float) -> None:
        super().__init__()
        self.softcap = softcap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x / self.softcap) * self.softcap


class SoftcappedSwiGLU(nn.Module):
    """SwiGLU activation with independent tanh softcaps on gate and up branches in FP32."""

    def __init__(self, config: Inkling2LoopConfig) -> None:
        super().__init__()
        self.gate_softcap_val = config.mlp_gate_softcap
        self.up_softcap_val = config.mlp_up_softcap
        self.use_hip_kernels = config.use_hip_kernels

    def forward_fused(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Accept concatenated `[..., 2 * I]` expert outputs without extra slice copies."""
        if self.use_hip_kernels and _HIP_OPS is not None and hasattr(_HIP_OPS, "softcapped_swiglu_fused"):
            return _HIP_OPS.softcapped_swiglu_fused(gate_up, self.gate_softcap_val, self.up_softcap_val)
        gate, up = gate_up.chunk(2, dim=-1)
        return self.forward(gate, up)

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.use_hip_kernels and _HIP_OPS is not None and hasattr(_HIP_OPS, "softcapped_swiglu"):
            return _HIP_OPS.softcapped_swiglu(gate, up, self.gate_softcap_val, self.up_softcap_val)
        input_dtype = gate.dtype
        g = gate.float()
        u = up.float()
        g_cap = torch.tanh(g / self.gate_softcap_val) * self.gate_softcap_val
        u_cap = torch.tanh(u / self.up_softcap_val) * self.up_softcap_val
        return (g_cap * torch.sigmoid(g) * u_cap).to(input_dtype)


class TopKRouter(nn.Module):
    """Auxiliary loss free sigmoid top k router running in FP32."""

    def __init__(self, config: Inkling2LoopConfig) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, dtype=torch.float32))
        self.routed_scaling_factor = config.route_scale
        self.register_buffer(
            "e_score_correction_bias",
            torch.zeros(self.num_experts, dtype=torch.float32),
        )

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.float().reshape(-1, self.hidden_dim)
        logits = F.linear(flat, self.weight)
        scores = torch.sigmoid(logits)
        # Correction bias perturbs top k selection only, leaving true affinity weights clean.
        indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, weights * self.routed_scaling_factor, indices


class MoEExperts(nn.Module):
    """Expert FFN bank supporting `grouped_mm`, deterministic sorted, and reference execution."""

    def __init__(self, config: Inkling2LoopConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = SoftcappedSwiGLU(config)

    def _get_effective_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Override point for QAT STE fake quantization wrappers."""
        return self.gate_up_proj, self.down_proj

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self.act_fn.forward_fused(gate_up)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        gate_up_w, down_w = self._get_effective_weights()
        mode = self.config.moe_dispatch_mode
        if mode == "reference":
            return self._forward_reference(hidden_states, top_k_index, top_k_weights, gate_up_w, down_w)
        if mode == "grouped_mm" and hidden_states.is_cuda and hasattr(torch, "_grouped_mm"):
            return self._forward_grouped_mm(hidden_states, top_k_index, top_k_weights, gate_up_w, down_w)
        return self._forward_sorted(hidden_states, top_k_index, top_k_weights, gate_up_w, down_w)

    def _forward_grouped_mm(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        gate_up_w: torch.Tensor,
        down_w: torch.Tensor,
    ) -> torch.Tensor:
        """Sort token dispatches by expert ID and execute a single batched `_grouped_mm` pair."""
        num_tokens, top_k = top_k_index.shape
        expert_ids = top_k_index.reshape(-1)
        expert_ids_g, perm = torch.sort(expert_ids)
        token_idx = torch.div(perm, top_k, rounding_mode="floor")
        selected_x = hidden_states.index_select(0, token_idx)

        tokens_per_expert = torch.histc(
            expert_ids_g.int(), bins=self.num_experts, min=0, max=self.num_experts - 1
        )
        offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

        # Match tensor dtypes strictly before invoking _grouped_mm on ROCm.
        if selected_x.dtype != gate_up_w.dtype:
            selected_x = selected_x.to(gate_up_w.dtype)
        gate_up = torch._grouped_mm(selected_x, gate_up_w.transpose(-2, -1), offs=offsets)
        act = self._apply_gate(gate_up)
        if act.dtype != down_w.dtype:
            act = act.to(down_w.dtype)
        down_out = torch._grouped_mm(act, down_w.transpose(-2, -1), offs=offsets)

        # Scatter sorted expert outputs back to original token positions, then weight and sum.
        unsorted = torch.empty_like(down_out)
        unsorted.index_copy_(0, perm, down_out)
        weighted = unsorted.view(num_tokens, top_k, self.hidden_dim).float() * top_k_weights.float().unsqueeze(-1)
        return weighted.sum(dim=1).to(hidden_states.dtype)

    def _forward_reference(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        gate_up_w: torch.Tensor,
        down_w: torch.Tensor,
    ) -> torch.Tensor:
        """Unbatched per expert loop matching upstream Hugging Face reference order."""
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]
            current_hidden = self._apply_gate(F.linear(current_state, gate_up_w[e]))
            current_hidden = F.linear(current_hidden, down_w[e])
            current_hidden = current_hidden * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden.float())

        return final_hidden_states.to(hidden_states.dtype)

    def _forward_sorted(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        gate_up_w: torch.Tensor,
        down_w: torch.Tensor,
    ) -> torch.Tensor:
        """CPU/GPU fallback sorting tokens stably by expert before linear slices."""
        num_tokens, top_k = top_k_index.shape
        flat_experts = top_k_index.reshape(-1)
        flat_weights = top_k_weights.reshape(-1)

        with torch.no_grad():
            perm = torch.argsort(flat_experts, stable=True)
            sorted_experts = flat_experts[perm]
            counts = torch.bincount(sorted_experts, minlength=self.num_experts)
            counts_cpu = counts.tolist()
            token_indices = torch.div(perm, top_k, rounding_mode="floor")

        sorted_x = hidden_states.index_select(0, token_indices)
        flat_weights.index_select(0, perm)

        outputs = []
        offset = 0
        for e, cnt in enumerate(counts_cpu):
            if cnt == 0:
                continue
            x_e = sorted_x[offset : offset + cnt]
            offset += cnt
            h_e = self._apply_gate(F.linear(x_e, gate_up_w[e]))
            outputs.append(F.linear(h_e, down_w[e]))

        if not outputs:
            return torch.zeros_like(hidden_states)

        cat_out = torch.cat(outputs, dim=0)
        unsorted = torch.empty_like(cat_out)
        unsorted.index_copy_(0, perm, cat_out)
        weighted = unsorted.view(num_tokens, top_k, self.hidden_dim).float() * top_k_weights.float().unsqueeze(-1)
        return weighted.sum(dim=1).to(hidden_states.dtype)


class SparseMoeBlock(nn.Module):
    """Top k router coupled with expert dispatch and routing histogram capture."""

    def __init__(self, config: Inkling2LoopConfig, layer_idx: int) -> None:
        super().__init__()
        self.experts = MoEExperts(config, layer_idx=layer_idx)
        self.gate = TopKRouter(config)
        self.last_expert_counts: torch.Tensor | None = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_dim = hidden_states.shape
        flat = hidden_states.view(-1, hidden_dim)
        _, routing_weights, selected_experts = self.gate(flat)
        with torch.no_grad():
            self.last_expert_counts = torch.bincount(
                selected_experts.reshape(-1), minlength=self.gate.num_experts
            )
        out = self.experts(flat, selected_experts, routing_weights)
        return out.reshape(batch_size, seq_len, hidden_dim)


def _attn_res_pytorch(
    block_states: torch.Tensor,
    partial_state: torch.Tensor,
    query: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Reference FP32 depth attention over stacked block summaries and partial state."""
    stacked = torch.cat([block_states, partial_state.unsqueeze(-2)], dim=-2).float()
    normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    hidden_size = normed.shape[-1]
    q = query.float().view(-1, hidden_size).expand(*normed.shape[:-2], -1, -1)
    scores = torch.matmul(q, normed.transpose(-2, -1)) * (hidden_size**-0.5)
    weights = F.softmax(scores, dim=-1, dtype=torch.float32)
    return torch.matmul(weights, normed)


class BlockAttentionResidual(nn.Module):
    """Depth wise Attention Residual aggregating completed block states in FP32."""

    def __init__(self, config: Inkling2LoopConfig, num_queries: int = 1) -> None:
        super().__init__()
        shape = (config.hidden_size,) if num_queries == 1 else (num_queries, config.hidden_size)
        self.query = nn.Parameter(torch.zeros(*shape, dtype=torch.float32))
        self.norm = UnweightedRMSNorm(eps=config.rms_norm_eps)
        self.eps = config.rms_norm_eps
        self.num_queries = num_queries
        self.use_hip_kernels = config.use_hip_kernels

    def forward(self, block_states: torch.Tensor, partial_block_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if (
            self.use_hip_kernels
            and _HIP_OPS is not None
            and hasattr(_HIP_OPS, "block_attn_res")
            and block_states.is_cuda
            and (block_states.shape[-2] + 1) <= 16
            and self.num_queries <= 8
        ):
            q_2d = self.query.view(self.num_queries, -1)
            out = _HIP_OPS.block_attn_res(block_states, partial_block_states, q_2d, self.eps)
            return out.unbind(-2)
        out = _attn_res_pytorch(block_states, partial_block_states, self.query, self.eps)
        return out.unbind(-2)


class MessageAttentionResidual(nn.Module):
    """Cross pass Attention Residual querying `(Q, K, V, MLP)` messages from the prior loop pass."""

    def __init__(self, config: Inkling2LoopConfig) -> None:
        super().__init__()
        shape = (config.num_loop_layers, 4, config.hidden_size)
        self.query = nn.Parameter(torch.zeros(*shape, dtype=torch.float32))
        self.norm = UnweightedRMSNorm(eps=config.rms_norm_eps)
        self.eps = config.rms_norm_eps
        self.use_hip_kernels = config.use_hip_kernels

    def forward(
        self,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        loop_layer_idx: int,
    ) -> torch.Tensor:
        q = self.query[loop_layer_idx]
        if (
            self.use_hip_kernels
            and _HIP_OPS is not None
            and hasattr(_HIP_OPS, "block_attn_res")
            and block_states.is_cuda
            and (block_states.shape[-2] + 1) <= 16
        ):
            return _HIP_OPS.block_attn_res(block_states, partial_block_states, q, self.eps)
        return _attn_res_pytorch(block_states, partial_block_states, q, self.eps)


class MessageGate(nn.Module):
    """Low rank gated mixing injecting a prior pass message into current hidden states.

    Computes `(1 - tanh(forget)) * h + tanh(message_gain) * message` from RMS
    normalized `[h, message]` features projected through a bottleneck of width `loop_gate_rank`.
    """

    def __init__(self, config: Inkling2LoopConfig) -> None:
        super().__init__()
        self.norm = UnweightedRMSNorm(eps=config.rms_norm_eps)
        self.eps = config.rms_norm_eps
        self.down_proj = nn.Linear(2 * config.hidden_size, config.loop_gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(config.loop_gate_rank, config.hidden_size, bias=False, dtype=torch.float32)
        self.message_gate_proj = nn.Linear(config.loop_gate_rank, config.hidden_size, bias=False, dtype=torch.float32)
        self.use_hip_kernels = config.use_hip_kernels

    def forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        h = hidden_states.float()
        m = message.float()
        gate_in = torch.cat([self.norm(h), self.norm(m)], dim=-1)
        bottleneck = self.down_proj(gate_in.to(self.down_proj.weight.dtype)).float()
        forget_gate = torch.tanh(self.forget_gate_proj(bottleneck))
        message_gate = torch.tanh(self.message_gate_proj(bottleneck))
        return (1.0 - forget_gate) * h + message_gate * m


class Inkling2DecoderLayer(nn.Module):
    """Unified sliding or full attention decoder layer with optional cross pass message gates."""

    def __init__(self, config: Inkling2LoopConfig, layer_idx: int, is_loop_layer: bool) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_sliding = config.layer_types[layer_idx] == "hybrid_sliding"
        self.attention_type = "sliding_attention" if self.is_sliding else "full_attention"
        self.is_loop_layer = is_loop_layer
        self.is_block_boundary = (layer_idx % config.n_layers_per_attn_res_block) == 0

        # Global layers use three separate AttnRes queries for Q, K, and V inputs.
        num_attn_queries = 1 if self.is_sliding else 3
        self.attention_input = BlockAttentionResidual(config, num_queries=num_attn_queries) if layer_idx > 0 else None
        self.mlp_input = BlockAttentionResidual(config, num_queries=1)
        self.self_attn = Inkling2Attention(config, layer_idx)
        self.mlp = SparseMoeBlock(config, layer_idx=layer_idx)

        if self.is_sliding:
            self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        else:
            self.q_input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
            self.k_input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
            self.v_input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_convolution = ShortConvolution(
            config.hidden_size, config.sconv_kernel_size, use_hip_kernels=config.use_hip_kernels
        ).to(dtype=torch.float32)
        self.post_mlp_convolution = ShortConvolution(
            config.hidden_size, config.sconv_kernel_size, use_hip_kernels=config.use_hip_kernels
        ).to(dtype=torch.float32)

        if is_loop_layer:
            self.q_message_gate = MessageGate(config)
            self.k_message_gate = MessageGate(config)
            self.v_message_gate = MessageGate(config)
            self.mlp_message_gate = MessageGate(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        block_states: torch.Tensor,
        position_ids: torch.Tensor,
        relative_distance: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        conv_mask: torch.Tensor | None = None,
        messages: torch.Tensor | None = None,
        cache: Any = None,
        visit_idx: int = 0,
        doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.is_sliding:
            if self.attention_input is not None:
                hidden_states = self.attention_input(block_states, hidden_states)[0]
            if messages is None:
                q_h = k_h = v_h = self.input_layernorm(hidden_states).to(dtype)
            else:
                q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)
                q_h = self.input_layernorm(self.q_message_gate(hidden_states, q_msg)).to(dtype)
                k_h = self.input_layernorm(self.k_message_gate(hidden_states, k_msg)).to(dtype)
                v_h = self.input_layernorm(self.v_message_gate(hidden_states, v_msg)).to(dtype)
        else:
            if self.attention_input is None:
                q_h = k_h = v_h = hidden_states
            else:
                q_h, k_h, v_h = self.attention_input(block_states, hidden_states)
            if messages is not None:
                q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)
                q_h = self.q_message_gate(q_h, q_msg)
                k_h = self.k_message_gate(k_h, k_msg)
                v_h = self.v_message_gate(v_h, v_msg)
            q_h = self.q_input_layernorm(q_h).to(dtype)
            k_h = self.k_input_layernorm(k_h).to(dtype)
            v_h = self.v_input_layernorm(v_h).to(dtype)

        attn_out = self.self_attn(
            q_h,
            position_ids=position_ids,
            relative_distance=relative_distance,
            attention_mask=attention_mask,
            conv_mask=conv_mask,
            key_hidden_states=k_h,
            value_hidden_states=v_h,
            cache=cache,
            visit_idx=visit_idx,
            doc_ids=doc_ids,
        )
        hidden_states = self.post_attention_convolution(
            attn_out, conv_mask=conv_mask, conv_cache=cache, visit_idx=visit_idx, conv_idx=2
        )

        # At block boundaries, fold the incoming residual stream into block history
        # and start a fresh partial accumulator for the next block of layers.
        residual = hidden_states = hidden_states.float()
        if self.is_block_boundary:
            block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
        else:
            residual = hidden_states = block_residual.float() + hidden_states

        hidden_states = self.mlp_input(block_states, hidden_states)[0]
        if messages is not None:
            hidden_states = self.mlp_message_gate(hidden_states, mlp_msg)
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states).to(dtype))
        hidden_states = self.post_mlp_convolution(
            hidden_states, conv_mask=conv_mask, conv_cache=cache, visit_idx=visit_idx, conv_idx=3
        )
        return (residual + hidden_states).to(dtype)


class NormedEmbedding(nn.Embedding):
    """Token embedding table followed immediately by RMS normalization."""

    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int | None, eps: float) -> None:
        super().__init__(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.embed_norm = RMSNorm(embedding_dim, eps=eps)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(super().forward(input_ids))


def resolve_packed_sequence_args(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    *,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    document_ids: torch.LongTensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    conv_kernel_size: int = 4,
) -> tuple[torch.Tensor | None, torch.LongTensor, torch.LongTensor | None, torch.Tensor | None]:
    """Normalize packed `document_ids` / `cu_seqlens` into local `position_ids` and tap masks."""
    if cu_seqlens is not None:
        if document_ids is not None:
            raise ValueError("Specify at most one of document_ids or cu_seqlens")
        if batch_size != 1:
            raise ValueError(f"cu_seqlens packing expects batch_size == 1, got {batch_size}")
        doc = torch.full((1, seq_len), -1, device=device, dtype=torch.long)
        starts = cu_seqlens.tolist()
        for doc_idx in range(len(starts) - 1):
            s0, s1 = int(starts[doc_idx]), int(starts[doc_idx + 1])
            if s1 > s0:
                doc[0, max(0, s0) : min(seq_len, s1)] = doc_idx
        document_ids = doc

    if document_ids is None:
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        return attention_mask, position_ids, None, None

    eff_doc = document_ids.to(device=device, dtype=torch.long)
    if attention_mask is not None:
        eff_doc = torch.where(attention_mask.bool().to(device=device), eff_doc, -1)

    if position_ids is None:
        is_start = torch.ones_like(eff_doc, dtype=torch.bool)
        if seq_len > 1:
            is_start[:, 1:] = eff_doc[:, 1:] != eff_doc[:, :-1]
        idx = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
        doc_starts = torch.cummax(torch.where(is_start, idx, 0), dim=-1).values
        position_ids = torch.where(eff_doc >= 0, idx - doc_starts, 0)

    tap_masks: list[torch.Tensor] = [eff_doc >= 0]
    for lag in range(1, conv_kernel_size):
        if seq_len <= lag:
            tap_masks.append(torch.zeros_like(eff_doc, dtype=torch.bool))
        else:
            prev = F.pad(eff_doc[:, :-lag], (lag, 0), value=-1)
            tap_masks.append((eff_doc >= 0) & (prev == eff_doc))
    doc_conv_mask = torch.stack(tap_masks, dim=-1)  # [B, S, K]
    eff_attn_mask = (eff_doc >= 0) if attention_mask is None else (attention_mask.bool() & (eff_doc >= 0))
    return eff_attn_mask, position_ids, eff_doc, doc_conv_mask


def build_masks_and_distances(
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
    sliding_window_size: int,
    attention_mask: torch.Tensor | None = None,
    document_ids: torch.LongTensor | None = None,
    *,
    past_seen: int = 0,
    kv_len_full: int | None = None,
    kv_offset_full: int = 0,
    kv_len_sw: int | None = None,
    kv_offset_sw: int = 0,
    cumulative_mask: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor | None]:
    """Construct causal masks, sliding window masks, and relative distance matrices `[Q, K]`."""
    klen_f = seq_len if kv_len_full is None else kv_len_full
    klen_s = seq_len if kv_len_sw is None else kv_len_sw
    q_pos = torch.arange(past_seen, past_seen + seq_len, device=device)
    k_pos_f = torch.arange(kv_offset_full, kv_offset_full + klen_f, device=device)
    k_pos_s = torch.arange(kv_offset_sw, kv_offset_sw + klen_s, device=device)
    rel_dist_f = q_pos[:, None] - k_pos_f[None, :]
    rel_dist_s = q_pos[:, None] - k_pos_s[None, :]
    neg_inf = torch.finfo(dtype).min

    causal_ok = rel_dist_f >= 0
    sliding_ok = (rel_dist_s >= 0) & (rel_dist_s < sliding_window_size)

    eff_k_mask = cumulative_mask if cumulative_mask is not None else attention_mask
    if eff_k_mask is not None:
        eff_b = eff_k_mask.bool()
        full_pad = eff_b[:, kv_offset_full : kv_offset_full + klen_f][:, None, None, :]
        sw_pad = eff_b[:, kv_offset_sw : kv_offset_sw + klen_s][:, None, None, :]
        full_ok = causal_ok[None, None, :, :] & full_pad
        sw_ok = sliding_ok[None, None, :, :] & sw_pad
        conv_mask: torch.Tensor | None = attention_mask.bool() if attention_mask is not None else None
    else:
        full_ok = causal_ok[None, None, :, :]
        sw_ok = sliding_ok[None, None, :, :]
        conv_mask = None

    if document_ids is not None:
        same_doc = (document_ids[:, None, :, None] == document_ids[:, None, None, :]) & (
            document_ids[:, None, None, :] >= 0
        )
        full_ok = full_ok & same_doc
        sw_ok = sw_ok & same_doc

    full_mask = torch.where(full_ok, 0.0, neg_inf).to(dtype)
    sliding_mask = torch.where(sw_ok, 0.0, neg_inf).to(dtype)
    mask_map = {"full_attention": full_mask, "sliding_attention": sliding_mask}
    dist_map = {"full_attention": rel_dist_f, "sliding_attention": rel_dist_s}
    return mask_map, dist_map, conv_mask


class Inkling2LoopTextModel(nn.Module):
    """Inkling-2-Mini looped MoE text decoder supporting pass and layer checkpointing."""

    def __init__(self, config: Inkling2LoopConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = NormedEmbedding(
            config.vocab_size, config.hidden_size, config.pad_token_id, config.rms_norm_eps
        )
        self.layers = nn.ModuleList(
            [
                Inkling2DecoderLayer(
                    config,
                    layer_idx=i,
                    is_loop_layer=(config.loop_layer_index_start <= i < config.loop_layer_index_end),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.message_input = MessageAttentionResidual(config)
        self.final_input = BlockAttentionResidual(config, num_queries=1)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def _run_layer(
        self,
        layer: Inkling2DecoderLayer,
        hidden_states: torch.Tensor,
        block_states: torch.Tensor,
        position_ids: torch.Tensor,
        relative_distance: torch.Tensor,
        attention_mask: torch.Tensor,
        conv_mask: torch.Tensor | None,
        messages: torch.Tensor | None,
        cache: Any = None,
        visit_idx: int = 0,
        doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.config.layer_checkpointing and self.training:
            return torch_checkpoint(
                lambda h, bs, pid, rd, am, cm, msg, l=layer, vid=visit_idx, did=doc_ids: l(
                    h, bs, pid, rd, am, cm, msg, visit_idx=vid, doc_ids=did
                ),
                hidden_states,
                block_states,
                position_ids,
                relative_distance,
                attention_mask,
                conv_mask,
                messages,
                use_reentrant=False,
            )
        return layer(
            hidden_states,
            block_states,
            position_ids=position_ids,
            relative_distance=relative_distance,
            attention_mask=attention_mask,
            conv_mask=conv_mask,
            messages=messages,
            cache=cache,
            visit_idx=visit_idx,
            doc_ids=doc_ids,
        )

    def _run_loop_pass(
        self,
        hidden_states: torch.Tensor,
        block_states: torch.Tensor,
        position_ids: torch.Tensor,
        mask_map: dict[str, torch.Tensor],
        dist_map: dict[str, torch.Tensor],
        conv_mask: torch.Tensor | None,
        previous_block_states: torch.Tensor | None,
        previous_hidden_states: torch.Tensor | None,
        visit_offset: int = 0,
        tap_visits: tuple[int, ...] = (),
        cache: Any = None,
        doc_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Run one pass across the middle recurrent core, optionally capturing tap states."""
        loop_start = self.config.loop_layer_index_start
        loop_end = self.config.loop_layer_index_end
        tap_set = set(tap_visits)
        captured: dict[int, torch.Tensor] = {}
        for loop_layer_idx, layer in enumerate(self.layers[loop_start:loop_end]):
            visit_id = visit_offset + loop_layer_idx
            if visit_id in tap_set:
                captured[visit_id] = hidden_states
            messages = (
                self.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)
                if previous_block_states is not None
                else None
            )
            new_hidden = self._run_layer(
                layer,
                hidden_states,
                block_states,
                position_ids,
                dist_map[layer.attention_type],
                mask_map[layer.attention_type],
                conv_mask,
                messages,
                cache=cache,
                visit_idx=visit_id,
                doc_ids=doc_ids,
            )
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden
        if not tap_visits:
            return hidden_states, block_states
        return (hidden_states, block_states, *(captured[v] for v in tap_visits))

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        aux_layer_ids: list[int] | tuple[int, ...] | None = None,
        document_ids: torch.LongTensor | None = None,
        cu_seqlens: torch.LongTensor | None = None,
        num_loop_passes: int | None = None,
        cache: Any = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        batch_size, seq_len, hidden_size = inputs_embeds.shape
        device = inputs_embeds.device

        past_seen = cache.seen_tokens if cache is not None else 0
        if cache is not None and position_ids is None and document_ids is None and cu_seqlens is None:
            position_ids = (
                torch.arange(past_seen, past_seen + seq_len, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(batch_size, -1)
            )

        eff_attn_mask, position_ids, eff_doc_ids, doc_conv_mask = resolve_packed_sequence_args(
            batch_size,
            seq_len,
            device,
            attention_mask=attention_mask,
            position_ids=position_ids,
            document_ids=document_ids,
            cu_seqlens=cu_seqlens,
            conv_kernel_size=self.config.sconv_kernel_size,
        )
        passes = self.config.loop_num_passes if num_loop_passes is None else int(num_loop_passes)
        if passes < 1:
            raise ValueError(f"num_loop_passes ({passes}) must be >= 1")

        cum_mask = cache.stage_attention_mask(batch_size, seq_len, eff_attn_mask, device) if cache is not None else None

        # Skip allocating [Q, K] masks and relative distance matrices when fused HIP attention is eligible.
        use_fused_attn = (
            self.config.use_hip_kernels
            and _HIP_OPS is not None
            and hasattr(_HIP_OPS, "sink_relbias_attention")
            and inputs_embeds.is_cuda
            and inputs_embeds.dtype == torch.bfloat16
            and self.config.head_dim in (64, 128)
            and self.config.swa_head_dim in (64, 128)
            and past_seen == 0
        )
        fused_doc_ids = eff_doc_ids if use_fused_attn else None
        if use_fused_attn:
            if doc_conv_mask is not None:
                conv_mask = doc_conv_mask
            elif eff_attn_mask is not None:
                conv_mask = eff_attn_mask.bool()
            else:
                conv_mask = None
            mask_map = {"full_attention": None, "sliding_attention": None}
            dist_map = {"full_attention": None, "sliding_attention": None}
        else:
            if cache is not None:
                kv_len_f, kv_off_f = past_seen + seq_len, 0
                kv_len_s, kv_off_s = cache.get_sliding_kv_range(seq_len)
            else:
                kv_len_f, kv_off_f = seq_len, 0
                kv_len_s, kv_off_s = seq_len, 0
            mask_map, dist_map, conv_mask = build_masks_and_distances(
                seq_len,
                device,
                inputs_embeds.dtype,
                self.config.sliding_window_size,
                eff_attn_mask,
                document_ids=eff_doc_ids,
                past_seen=past_seen,
                kv_len_full=kv_len_f,
                kv_offset_full=kv_off_f,
                kv_len_sw=kv_len_s,
                kv_offset_sw=kv_off_s,
                cumulative_mask=cum_mask,
            )
            if doc_conv_mask is not None:
                conv_mask = doc_conv_mask

        tap_order = tuple(aux_layer_ids) if aux_layer_ids is not None else ()
        tap_set = set(tap_order)
        aux_captured: dict[int, torch.Tensor] = {}

        hidden_states = inputs_embeds
        block_states = inputs_embeds.new_zeros(batch_size, seq_len, 0, hidden_size)

        loop_start = self.config.loop_layer_index_start
        loop_end = self.config.loop_layer_index_end
        core_len = self.config.num_loop_layers

        # Prefix layers before the recurrent core.
        for visit_id, layer in enumerate(self.layers[:loop_start]):
            if visit_id in tap_set:
                aux_captured[visit_id] = hidden_states
            new_hidden = self._run_layer(
                layer,
                hidden_states,
                block_states,
                position_ids,
                dist_map[layer.attention_type],
                mask_map[layer.attention_type],
                conv_mask,
                None,
                cache=cache,
                visit_idx=visit_id,
                doc_ids=fused_doc_ids,
            )
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden

        # Preserve prefix state cleanly so passes 1..N restart from the loop boundary
        # while reading block history produced by the immediately preceding pass.
        pre_loop_hidden = hidden_states
        pre_loop_blocks = block_states
        num_pre_loop_blocks = pre_loop_blocks.shape[-2]

        # Loop pass 0 runs without cross pass messages.
        pass0_taps = tuple(sorted(v for v in tap_set if loop_start <= v < loop_start + core_len))
        pass0_out = self._run_loop_pass(
            hidden_states,
            block_states,
            position_ids,
            mask_map,
            dist_map,
            conv_mask,
            None,
            None,
            visit_offset=loop_start,
            tap_visits=pass0_taps,
            cache=cache,
            doc_ids=fused_doc_ids,
        )
        hidden_states, block_states = pass0_out[0], pass0_out[1]
        for vid, tensor in zip(pass0_taps, pass0_out[2:]):
            aux_captured[vid] = tensor

        # Subsequent passes can be wrapped in loop level activation checkpointing
        # to trade modest recomputation for constant VRAM across loop depths.
        for pass_idx in range(1, passes):
            prev_blocks = block_states[..., num_pre_loop_blocks + 1 :, :]
            prev_hidden = hidden_states
            v_off = loop_start + pass_idx * core_len
            pass_taps = tuple(sorted(v for v in tap_set if v_off <= v < v_off + core_len))
            if self.config.loop_checkpointing and self.training and cache is None:
                pass_out = torch_checkpoint(
                    lambda ph, pb, pvb, pvh, vo=v_off, pt=pass_taps: self._run_loop_pass(
                        ph, pb, position_ids, mask_map, dist_map, conv_mask, pvb, pvh,
                        visit_offset=vo, tap_visits=pt, doc_ids=fused_doc_ids,
                    ),
                    pre_loop_hidden,
                    pre_loop_blocks,
                    prev_blocks,
                    prev_hidden,
                    use_reentrant=False,
                )
            else:
                pass_out = self._run_loop_pass(
                    pre_loop_hidden,
                    pre_loop_blocks,
                    position_ids,
                    mask_map,
                    dist_map,
                    conv_mask,
                    prev_blocks,
                    prev_hidden,
                    visit_offset=v_off,
                    tap_visits=pass_taps,
                    cache=cache,
                    doc_ids=fused_doc_ids,
                )
            hidden_states, block_states = pass_out[0], pass_out[1]
            for vid, tensor in zip(pass_taps, pass_out[2:]):
                aux_captured[vid] = tensor

        # Suffix layers after the recurrent core.
        suffix_offset = loop_start + passes * core_len
        for idx, layer in enumerate(self.layers[loop_end:]):
            visit_id = suffix_offset + idx
            if visit_id in tap_set:
                aux_captured[visit_id] = hidden_states
            new_hidden = self._run_layer(
                layer,
                hidden_states,
                block_states,
                position_ids,
                dist_map[layer.attention_type],
                mask_map[layer.attention_type],
                conv_mask,
                None,
                cache=cache,
                visit_idx=visit_id,
                doc_ids=fused_doc_ids,
            )
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden

        hidden_states = self.final_input(block_states, hidden_states)[0]
        final_out = self.norm(hidden_states).to(inputs_embeds.dtype)
        final_visit = self.config.num_hidden_layers + (passes - 1) * core_len
        if final_visit in tap_set:
            aux_captured[final_visit] = final_out
        if aux_layer_ids is not None:
            return final_out, [aux_captured[v] for v in tap_order]
        return final_out


def _init_inkling2_module_weights(
    module: nn.Module,
    text_std: float,
    vision_std: float | None = None,
    layer_scale_init: float = 0.1,
) -> None:
    if isinstance(module, Inkling2VisionEmbeddings):
        v_std = text_std if vision_std is None else vision_std
        nn.init.normal_(module.class_embedding, mean=0.0, std=v_std)
        nn.init.normal_(module.cls_position_embedding, mean=0.0, std=v_std)
    elif isinstance(module, Inkling2VisionEncoderLayer):
        nn.init.constant_(module.lambda_1, layer_scale_init)
        nn.init.constant_(module.lambda_2, layer_scale_init)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=text_std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=text_std)
    elif isinstance(module, nn.Conv1d):
        nn.init.normal_(module.weight, mean=0.0, std=text_std)
    elif isinstance(module, RMSNorm):
        nn.init.ones_(module.weight)
    elif isinstance(module, RelativePositionBias):
        nn.init.normal_(module.proj, mean=0.0, std=text_std)
    elif isinstance(module, MoEExperts):
        nn.init.normal_(module.gate_up_proj, mean=0.0, std=text_std)
        nn.init.normal_(module.down_proj, mean=0.0, std=text_std)
    elif isinstance(module, TopKRouter):
        nn.init.normal_(module.weight, mean=0.0, std=text_std)
        nn.init.zeros_(module.e_score_correction_bias)
    elif isinstance(module, (ScaledL2Clip, LogScaledL2Clip)):
        nn.init.ones_(module.scale)
    elif isinstance(module, DynamicShortConvolution):
        nn.init.zeros_(module.static_weight)
    elif isinstance(module, (BlockAttentionResidual, MessageAttentionResidual)):
        nn.init.zeros_(module.query)


def _mask_packed_labels(
    labels: torch.LongTensor,
    document_ids: torch.LongTensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
) -> torch.LongTensor:
    if document_ids is None and cu_seqlens is None:
        return labels
    if document_ids is None:
        assert cu_seqlens is not None
        doc = torch.full((1, labels.shape[1]), -1, device=labels.device, dtype=torch.long)
        starts = cu_seqlens.tolist()
        for doc_idx in range(len(starts) - 1):
            s0, s1 = int(starts[doc_idx]), int(starts[doc_idx + 1])
            if s1 > s0:
                doc[0, max(0, s0) : min(labels.shape[1], s1)] = doc_idx
        document_ids = doc
    eff = labels.clone()
    doc = document_ids.to(device=labels.device, dtype=torch.long)
    eff[doc < 0] = -100
    if eff.shape[1] > 1:
        cross_doc = doc[:, 1:] != doc[:, :-1]
        eff[:, 1:][cross_doc] = -100
    return eff


def _compute_lm_head_and_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear,
    logit_softcap: Softcap,
    config: Inkling2LoopConfig,
    labels: torch.LongTensor | None,
    document_ids: torch.LongTensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    return_logits: bool | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    want_logits = (return_logits is True) or (labels is None and return_logits is not False)
    eff_labels = (
        _mask_packed_labels(labels, document_ids=document_ids, cu_seqlens=cu_seqlens)
        if labels is not None
        else None
    )
    if eff_labels is not None and config.use_chunked_loss and not want_logits:
        loss = softcapped_linear_cross_entropy(
            hidden_states,
            lm_head.weight,
            eff_labels,
            softcap=config.final_logit_softcapping,
            chunk_size=config.loss_chunk_size,
            use_hip=config.use_hip_kernels,
        )
        return None, loss

    logits = logit_softcap(lm_head(hidden_states).float())
    loss = None
    if eff_labels is not None:
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = eff_labels[..., 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            ignore_index=-100,
        )
    return (logits if want_logits or return_logits is None else None), loss


def _update_layers_router_biases(layers: nn.ModuleList, gamma: float) -> None:
    with torch.no_grad():
        for layer in layers:
            counts = layer.mlp.last_expert_counts
            if counts is None:
                continue
            avg = counts.float().mean()
            delta = torch.sign(avg - counts.float()) * gamma
            layer.mlp.gate.e_score_correction_bias.add_(delta)


def _collect_layers_routing_stats(layers: nn.ModuleList) -> dict[str, float]:
    loads = []
    active_fracs = []
    for layer in layers:
        counts = layer.mlp.last_expert_counts
        if counts is None or counts.sum() == 0:
            continue
        c = counts.float()
        mean_c = c.mean().clamp(min=1e-9)
        loads.append((c.max() / mean_c).item())
        active_fracs.append((c > 0).float().mean().item())
    if not loads:
        return {"max_load_ratio": 0.0, "active_expert_frac": 0.0}
    return {
        "max_load_ratio": sum(loads) / len(loads),
        "active_expert_frac": sum(active_fracs) / len(active_fracs),
    }


class Inkling2LoopForCausalLM(nn.Module):
    """Causal language model combining `Inkling2LoopTextModel` with softcapped LM head logits."""

    def __init__(self, config: Inkling2LoopConfig) -> None:
        super().__init__()
        self.config = config
        self.model = Inkling2LoopTextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.unpadded_vocab_size, bias=False)
        self.logit_softcap = Softcap(config.final_logit_softcapping)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        _init_inkling2_module_weights(module, text_std=self.config.initializer_range)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        labels: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        aux_layer_ids: list[int] | tuple[int, ...] | None = None,
        document_ids: torch.LongTensor | None = None,
        cu_seqlens: torch.LongTensor | None = None,
        num_loop_passes: int | None = None,
        return_logits: bool | None = None,
        cache: Any = None,
    ) -> dict[str, Any]:
        model_out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            aux_layer_ids=aux_layer_ids,
            document_ids=document_ids,
            cu_seqlens=cu_seqlens,
            num_loop_passes=num_loop_passes,
            cache=cache,
        )
        if aux_layer_ids is not None:
            hidden_states, aux_hidden_states = model_out
        else:
            hidden_states, aux_hidden_states = model_out, None
        logits, loss = _compute_lm_head_and_loss(
            hidden_states,
            self.lm_head,
            self.logit_softcap,
            self.config,
            labels,
            document_ids=document_ids,
            cu_seqlens=cu_seqlens,
            return_logits=return_logits,
        )
        out: dict[str, Any] = {"logits": logits, "loss": loss, "last_hidden_state": hidden_states}
        if aux_hidden_states is not None:
            out["aux_hidden_states"] = aux_hidden_states
        return out

    def update_router_biases(self, gamma: float = 1e-3) -> None:
        """Apply auxiliary loss free MoE expert bias corrections from the latest routing counts."""
        _update_layers_router_biases(self.model.layers, gamma)

    def collect_routing_stats(self) -> dict[str, float]:
        """Compute average max load ratio and active expert fraction across layers."""
        return _collect_layers_routing_stats(self.model.layers)


class Inkling2LoopModel(nn.Module):
    """Multimodal base model combining `Inkling2VisionModel` and `Inkling2LoopTextModel`."""

    def __init__(self, config: Inkling2LoopConfig) -> None:
        super().__init__()
        self.config = config
        vision_config = config.vision_config
        if vision_config is None:
            vision_config = Inkling2VisionConfig.for_text_config(config.hidden_size)
        self.vision_config = vision_config
        self.vision_tower = Inkling2VisionModel(
            vision_config, layer_checkpointing=config.layer_checkpointing
        )
        self.language_model = Inkling2LoopTextModel(config)

    def get_input_embeddings(self) -> NormedEmbedding:
        return self.language_model.embed_tokens

    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return self.vision_tower(pixel_values=pixel_values, image_grid_thw=image_grid_thw)

    def _build_image_placeholder_mask(
        self,
        input_ids: torch.LongTensor | None,
        inputs_embeds: torch.Tensor,
        image_embeds: torch.Tensor,
    ) -> torch.Tensor:
        token_id = self.config.image_token_id
        if input_ids is None:
            tok_emb = self.get_input_embeddings()(
                torch.tensor(token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            token_mask = (inputs_embeds == tok_emb).all(dim=-1)
        else:
            token_mask = input_ids == token_id

        n_tokens = int(token_mask.sum().item())
        if n_tokens != image_embeds.shape[0]:
            raise ValueError(
                f"Multimodal image token count mismatch: prompt has {n_tokens} placeholders "
                f"(id={token_id}), but vision encoder produced {image_embeds.shape[0]} features"
            )
        return token_mask.unsqueeze(-1).expand_as(inputs_embeds)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        aux_layer_ids: list[int] | tuple[int, ...] | None = None,
        document_ids: torch.LongTensor | None = None,
        cu_seqlens: torch.LongTensor | None = None,
        num_loop_passes: int | None = None,
        cache: Any = None,
    ) -> dict[str, Any]:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.language_model.embed_tokens(input_ids)

        image_outputs = None
        if pixel_values is not None:
            if image_grid_thw is None:
                raise ValueError("image_grid_thw is required whenever pixel_values is provided")
            image_outputs = self.get_image_features(pixel_values=pixel_values, image_grid_thw=image_grid_thw)
            image_embeds = image_outputs["pooler_output"].to(
                device=inputs_embeds.device, dtype=inputs_embeds.dtype
            )
            image_mask = self._build_image_placeholder_mask(input_ids, inputs_embeds, image_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        lm_out = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            aux_layer_ids=aux_layer_ids,
            document_ids=document_ids,
            cu_seqlens=cu_seqlens,
            num_loop_passes=num_loop_passes,
            cache=cache,
        )
        if aux_layer_ids is not None:
            last_hidden, aux_hidden_states = lm_out
        else:
            last_hidden, aux_hidden_states = lm_out, None
        res: dict[str, Any] = {
            "last_hidden_state": last_hidden,
            "image_outputs": image_outputs,
        }
        if aux_hidden_states is not None:
            res["aux_hidden_states"] = aux_hidden_states
        return res


class Inkling2LoopForConditionalGeneration(nn.Module):
    """Full multimodal Inkling-2 looped MoE model with vision tower, projector, and LM head."""

    def __init__(self, config: Inkling2LoopConfig) -> None:
        super().__init__()
        self.config = config
        self.model = Inkling2LoopModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.unpadded_vocab_size, bias=False)
        self.logit_softcap = Softcap(config.final_logit_softcapping)
        self.apply(self._init_weights)
        self.configure_trainable_components(
            freeze_vision_tower=config.freeze_vision_tower,
            freeze_projector=config.freeze_projector,
            freeze_decoder=config.freeze_decoder,
        )

    def _init_weights(self, module: nn.Module) -> None:
        vision_cfg = self.model.vision_config
        _init_inkling2_module_weights(
            module,
            text_std=self.config.initializer_range,
            vision_std=vision_cfg.initializer_range,
            layer_scale_init=vision_cfg.layer_scale_init_value,
        )

    def configure_trainable_components(
        self,
        *,
        freeze_vision_tower: bool | None = None,
        freeze_projector: bool | None = None,
        freeze_decoder: bool | None = None,
    ) -> None:
        """Selectively freeze or unfreeze ViT backbone, 2x2 merger projector, and decoder+head."""
        fv = self.config.freeze_vision_tower if freeze_vision_tower is None else freeze_vision_tower
        fp = self.config.freeze_projector if freeze_projector is None else freeze_projector
        fd = self.config.freeze_decoder if freeze_decoder is None else freeze_decoder
        self.config.freeze_vision_tower = fv
        self.config.freeze_projector = fp
        self.config.freeze_decoder = fd

        for name, param in self.model.vision_tower.named_parameters():
            if name.startswith("merger."):
                param.requires_grad_(not fp)
            else:
                param.requires_grad_(not fv)
        for param in self.model.language_model.parameters():
            param.requires_grad_(not fd)
        for param in self.lm_head.parameters():
            param.requires_grad_(not fd)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        labels: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        aux_layer_ids: list[int] | tuple[int, ...] | None = None,
        document_ids: torch.LongTensor | None = None,
        cu_seqlens: torch.LongTensor | None = None,
        num_loop_passes: int | None = None,
        return_logits: bool | None = None,
        cache: Any = None,
    ) -> dict[str, Any]:
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            aux_layer_ids=aux_layer_ids,
            document_ids=document_ids,
            cu_seqlens=cu_seqlens,
            num_loop_passes=num_loop_passes,
            cache=cache,
        )
        hidden_states = outputs["last_hidden_state"]
        logits, loss = _compute_lm_head_and_loss(
            hidden_states,
            self.lm_head,
            self.logit_softcap,
            self.config,
            labels,
            document_ids=document_ids,
            cu_seqlens=cu_seqlens,
            return_logits=return_logits,
        )
        out: dict[str, Any] = {
            "logits": logits,
            "loss": loss,
            "last_hidden_state": hidden_states,
            "image_outputs": outputs["image_outputs"],
        }
        if "aux_hidden_states" in outputs:
            out["aux_hidden_states"] = outputs["aux_hidden_states"]
        return out

    def update_router_biases(self, gamma: float = 1e-3) -> None:
        _update_layers_router_biases(self.model.language_model.layers, gamma)

    def collect_routing_stats(self) -> dict[str, float]:
        return _collect_layers_routing_stats(self.model.language_model.layers)

    def num_parameters(self, effective_looped: bool = False) -> int:
        """Count physical parameters or expand loop weights by `loop_num_passes`."""
        total = sum(p.numel() for p in self.parameters())
        if not effective_looped:
            return total
        loop_params = sum(
            p.numel()
            for layer in self.model.language_model.layers[
                self.config.loop_layer_index_start : self.config.loop_layer_index_end
            ]
            for p in layer.parameters()
        )
        return total + (self.config.loop_num_passes - 1) * loop_params
