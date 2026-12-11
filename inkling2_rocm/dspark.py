"""Standalone DSpark / Multi-Token Prediction (MTP) drafter for Inkling-2-Mini."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from .config import Inkling2DSparkConfig, Inkling2LoopConfig


class DraftRMSNorm(nn.Module):
    """RMSNorm executed in FP32 accumulation and rounded back to input dtype."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x * inv_rms * self.weight.float()).to(input_dtype)


def compute_neox_rope(
    positions: torch.Tensor,
    head_dim: int,
    rope_theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 half-split (`neox`) cosine/sine rotary embeddings for `[..., L]` positions."""
    half = head_dim // 2
    inv_freq = 1.0 / (
        float(rope_theta)
        ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim)
    )
    angles = positions.unsqueeze(-1).float() * inv_freq
    cos_h = angles.cos()
    sin_h = angles.sin()
    return torch.cat([cos_h, cos_h], dim=-1), torch.cat([sin_h, sin_h], dim=-1)


def apply_neox_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply FP32 half-split (`x1, x2 -> (-x2, x1)`) RoPE to `[B, S, H, D]` tensors."""
    orig_dtype = x.dtype
    xf = x.float()
    x1, x2 = xf.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    cos_u = cos.unsqueeze(-2)
    sin_u = sin.unsqueeze(-2)
    return ((xf * cos_u) + (rotated * sin_u)).to(orig_dtype)


@dataclass
class DSparkKVCache:
    """Incremental context K/V cache across the 3 DSpark draft layers."""

    layer_kv: list[tuple[torch.Tensor, torch.Tensor]]  # Each [B, T, n_kv_heads, head_dim]
    last_aux_features: torch.Tensor | None  # [B, n_taps, hidden_size] for last committed token

    @property
    def context_len(self) -> int:
        if not self.layer_kv:
            return 0
        return self.layer_kv[0][0].shape[1]


class Inkling2DraftSelfAttention(nn.Module):
    """Bidirectional draft block attention over DFlare context K/V and draft block K/V."""

    def __init__(self, config: Inkling2DSparkConfig, is_local: bool) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_key_value_groups
        self.sliding_window_size = config.sliding_window_size
        self.block_size = config.block_size
        self.rope_theta = config.rope_theta
        self.is_local = is_local
        self.scaling = self.head_dim**-0.5

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(self.hidden_size, q_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, self.hidden_size, bias=False)

        self.k_proj_ctx = nn.Linear(self.hidden_size, kv_dim, bias=False)
        self.v_proj_ctx = nn.Linear(self.hidden_size, kv_dim, bias=False)

        self.q_norm = DraftRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = DraftRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm_ctx = DraftRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def project_context_kv(
        self,
        context_hidden: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project DFlare-mixed context states `[B, T, H]` into RoPE-encoded context `(K, V)`."""
        bsz, seq_len, _ = context_hidden.shape
        k_ctx = self.k_proj_ctx(context_hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        k_ctx = self.k_norm_ctx(k_ctx)
        cos, sin = compute_neox_rope(positions, self.head_dim, self.rope_theta)
        k_ctx = apply_neox_rope(k_ctx, cos, sin)
        v_ctx = self.v_proj_ctx(context_hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        return k_ctx, v_ctx

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        context_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend block queries over `[context_kv, self_block_kv]`."""
        bsz, q_len, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim))
        k_blk = self.k_norm(self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim))
        v_blk = self.v_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim)

        cos, sin = compute_neox_rope(positions, self.head_dim, self.rope_theta)
        q = apply_neox_rope(q, cos, sin)
        k_blk = apply_neox_rope(k_blk, cos, sin)

        if context_kv is not None and context_kv[0].shape[1] > 0:
            k_ctx, v_ctx = context_kv
            k_all = torch.cat([k_ctx, k_blk], dim=1)
            v_all = torch.cat([v_ctx, v_blk], dim=1)
        else:
            k_all = k_blk
            v_all = v_blk

        q_h = q.transpose(1, 2)
        k_h = k_all.transpose(1, 2)
        v_h = v_all.transpose(1, 2)

        if self.num_kv_groups > 1:
            k_h = k_h.repeat_interleave(self.num_kv_groups, dim=1)
            v_h = v_h.repeat_interleave(self.num_kv_groups, dim=1)

        out_h = F.scaled_dot_product_attention(
            q_h,
            k_h,
            v_h,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=self.scaling,
        )
        out = out_h.transpose(1, 2).contiguous().reshape(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class Inkling2DraftMLP(nn.Module):
    """Standard SiLU SwiGLU feed-forward network inside DSpark layers."""

    def __init__(self, config: Inkling2DSparkConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x).float()).to(x.dtype) * self.up_proj(x))


class Inkling2DraftLayer(nn.Module):
    """Single DSpark transformer decoder block with dedicated DFlare feature norm."""

    def __init__(self, config: Inkling2DSparkConfig, is_local: bool) -> None:
        super().__init__()
        self.input_layernorm = DraftRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DraftRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.dflare_norm = DraftRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Inkling2DraftSelfAttention(config, is_local=is_local)
        self.mlp = Inkling2DraftMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        context_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states),
            positions=positions,
            context_kv=context_kv,
            attn_mask=attn_mask,
        )
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class Inkling2MarkovHead(nn.Module):
    """Recurrent (`rnn_hidden`) rank-256 autoregressive correction head over draft steps."""

    def __init__(self, config: Inkling2DSparkConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.markov_rank = config.markov_rank
        self.softcap = float(config.final_logit_softcapping)

        self.markov_w1 = nn.Embedding(config.vocab_size, config.markov_rank)
        self.rnn_proj = nn.Linear(
            2 * config.markov_rank + 2 * config.hidden_size,
            3 * config.markov_rank,
            bias=True,
        )
        self.hidden_out = nn.Linear(config.markov_rank, config.hidden_size, bias=True)
        self.dflare_norm = DraftRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self._folded_weight: torch.Tensor | None = None
        self._folded_bias: torch.Tensor | None = None

    @torch.no_grad()
    def invalidate_folded_cache(self) -> None:
        self._folded_weight = None
        self._folded_bias = None

    @torch.no_grad()
    def refresh_folded_weights(self, lm_head_weight: torch.Tensor) -> None:
        """Fold `hidden_out` into `lm_head_weight` in FP64 for zero-overhead inference steps."""
        proj = self.hidden_out.weight.double()
        bias = self.hidden_out.bias.double()
        num_rows = lm_head_weight.shape[0]
        folded_w = lm_head_weight.new_empty((num_rows, self.markov_rank))
        folded_b = lm_head_weight.new_empty((num_rows,))
        for start in range(0, num_rows, 4096):
            sl = slice(start, start + 4096)
            head_slice = lm_head_weight[sl].double()
            folded_w[sl].copy_((head_slice @ proj).to(lm_head_weight.dtype))
            folded_b[sl].copy_((head_slice @ bias).to(lm_head_weight.dtype))
        self._folded_weight = folded_w
        self._folded_bias = folded_b

    def forward_step(
        self,
        state: torch.Tensor,
        prev_tokens: torch.Tensor,
        head_hidden_i: torch.Tensor,
        f_rnn: torch.Tensor,
        base_logits_i: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        use_folded: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance recurrent Markov state by one speculative step and return softcapped logits."""
        dtype = head_hidden_i.dtype
        r = self.markov_rank
        inputs = torch.cat([state, self.markov_w1(prev_tokens), head_hidden_i, f_rnn], dim=-1)
        raw = F.linear(inputs.float(), self.rnn_proj.weight.float(), self.rnn_proj.bias.float())
        gate_raw, cand_raw, out_raw = raw.split(r, dim=-1)

        gate = torch.sigmoid(gate_raw.to(dtype))
        cand = torch.tanh(cand_raw.to(dtype))
        one = torch.ones((), device=state.device, dtype=dtype)
        new_state = gate * state + (one - gate) * cand
        latent = torch.tanh(out_raw.to(dtype))

        if use_folded and not self.training and self._folded_weight is not None and self._folded_bias is not None:
            bias = F.linear(latent.to(self._folded_weight.dtype), self._folded_weight, self._folded_bias)
        else:
            hidden_delta = self.hidden_out(latent.to(self.hidden_out.weight.dtype))
            bias = F.linear(hidden_delta, lm_head_weight.to(hidden_delta.dtype))

        combined = (base_logits_i.float() + bias.float()).to(dtype)
        logits = self.softcap * torch.tanh(combined.float() / self.softcap)
        return new_state, logits


class Inkling2DSparkModel(nn.Module):
    """Complete Inkling-2 DSpark drafter (`mtp.safetensors`): DFlare + 3L transformer + Markov head."""

    def __init__(self, config: Inkling2DSparkConfig) -> None:
        super().__init__()
        self.config = config
        local_set = set(config.local_layer_ids)
        self.layers = nn.ModuleList(
            [Inkling2DraftLayer(config, is_local=(i in local_set)) for i in range(config.num_hidden_layers)]
        )
        self.norm = DraftRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.markov_head = Inkling2MarkovHead(config)
        self.fuse_weight = nn.Parameter(
            torch.zeros(config.num_hidden_layers + 1, len(config.target_layer_ids))
        )
        self.mask_embed = nn.Parameter(torch.zeros(config.hidden_size))

    @property
    def dtype(self) -> torch.dtype:
        return self.mask_embed.dtype

    def mix_dflare(
        self,
        aux_features: torch.Tensor,
        row_idx: int,
        norm: DraftRMSNorm,
    ) -> torch.Tensor:
        """Softmax-weighted mixture across tapped target layers followed by DFlare RMSNorm."""
        alpha = F.softmax(self.fuse_weight.float(), dim=-1)[row_idx]
        while alpha.ndim < aux_features.ndim - 1:
            alpha = alpha.unsqueeze(0)
        mixed = (aux_features.float() * alpha.unsqueeze(-1)).sum(dim=-2)
        return norm(mixed.to(aux_features.dtype))

    @staticmethod
    def stack_aux_features(aux_hidden_states: list[torch.Tensor]) -> torch.Tensor:
        """Stack list of `[B, S, H]` target tap tensors into `[B, S, n_taps, H]`."""
        return torch.stack(aux_hidden_states, dim=-2)

    def precompute_context_kv(
        self,
        aux_hidden_states: list[torch.Tensor] | torch.Tensor,
        context_positions: torch.Tensor,
    ) -> DSparkKVCache:
        """Compute per-layer context K/V cache from target model's tapped aux hidden states."""
        aux = (
            self.stack_aux_features(aux_hidden_states)
            if isinstance(aux_hidden_states, (list, tuple))
            else aux_hidden_states
        )
        layer_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            ctx_hidden = self.mix_dflare(aux, idx, layer.dflare_norm)
            k_ctx, v_ctx = layer.self_attn.project_context_kv(ctx_hidden, context_positions)
            layer_kv.append((k_ctx, v_ctx))
        last_aux = aux[:, -1, :, :] if aux.shape[1] > 0 else None
        return DSparkKVCache(layer_kv=layer_kv, last_aux_features=last_aux)

    def append_context_kv(
        self,
        cache: DSparkKVCache,
        new_aux_hidden_states: list[torch.Tensor] | torch.Tensor,
        new_positions: torch.Tensor,
    ) -> DSparkKVCache:
        """Incrementally append verified target tokens' context K/V into an existing DSpark cache."""
        aux = (
            self.stack_aux_features(new_aux_hidden_states)
            if isinstance(new_aux_hidden_states, (list, tuple))
            else new_aux_hidden_states
        )
        if aux.shape[1] == 0:
            return cache
        for idx, layer in enumerate(self.layers):
            ctx_hidden = self.mix_dflare(aux, idx, layer.dflare_norm)
            k_new, v_new = layer.self_attn.project_context_kv(ctx_hidden, new_positions)
            old_k, old_v = cache.layer_kv[idx]
            cache.layer_kv[idx] = (torch.cat([old_k, k_new], dim=1), torch.cat([old_v, v_new], dim=1))
        cache.last_aux_features = aux[:, -1, :, :]
        return cache

    def embed_block(
        self,
        anchor_ids: torch.LongTensor,
        embed_tokens: nn.Embedding,
        embed_norm: nn.Module,
    ) -> torch.Tensor:
        """Construct `[B, block_size, H]` block inputs: normalized anchor embedding + `(block-1)` masks."""
        bsz = anchor_ids.shape[0]
        anchor_emb = embed_norm(embed_tokens(anchor_ids))
        masks = self.mask_embed.to(anchor_emb.dtype).view(1, 1, -1).expand(
            bsz, self.config.block_size - 1, -1
        )
        return torch.cat([anchor_emb.unsqueeze(1), masks], dim=1)

    def forward_block_hidden(
        self,
        anchor_ids: torch.LongTensor,
        anchor_pos: torch.Tensor | int,
        context_kv: list[tuple[torch.Tensor, torch.Tensor]],
        embed_tokens: nn.Embedding,
        embed_norm: nn.Module,
        context_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the 3-layer DSpark transformer on `[B, block_size]` and return `[B, block_size - 1, H]`."""
        bsz = anchor_ids.shape[0]
        dev = anchor_ids.device
        block_size = self.config.block_size
        hidden = self.embed_block(anchor_ids, embed_tokens, embed_norm)

        if isinstance(anchor_pos, int):
            base_pos = torch.full((bsz, 1), anchor_pos, device=dev, dtype=torch.long)
        else:
            base_pos = anchor_pos.to(device=dev, dtype=torch.long).view(bsz, 1)
        offsets = torch.arange(block_size, device=dev, dtype=torch.long).unsqueeze(0)
        block_positions = base_pos + offsets

        ctx_len = context_kv[0][0].shape[1] if context_kv else 0
        local_win = self.config.sliding_window_size + block_size

        for idx, layer in enumerate(self.layers):
            layer_ctx = context_kv[idx] if context_kv else None
            attn_mask: torch.Tensor | None = None
            if ctx_len > 0 and (layer.self_attn.is_local or context_mask is not None):
                # Local layers see only [max(0, block_end - 1 - (win + block)), ctx_len) + block
                ctx_ok = (
                    context_mask.bool()
                    if context_mask is not None
                    else torch.ones((bsz, ctx_len), device=dev, dtype=torch.bool)
                )
                if layer.self_attn.is_local:
                    block_end_last = base_pos + (block_size - 1)
                    lo = (block_end_last - local_win).clamp_min(0)
                    ctx_idx = torch.arange(ctx_len, device=dev, dtype=torch.long).unsqueeze(0)
                    ctx_ok = ctx_ok & (ctx_idx >= lo)
                blk_ok = torch.ones((bsz, block_size), device=dev, dtype=torch.bool)
                full_ok = torch.cat([ctx_ok, blk_ok], dim=1)  # [B, ctx_len + block_size]
                attn_mask = full_ok[:, None, None, :].expand(bsz, 1, block_size, ctx_len + block_size)
            hidden = layer(hidden, positions=block_positions, context_kv=layer_ctx, attn_mask=attn_mask)

        normed = self.norm(hidden)
        return normed[:, 1:, :]

    def propose(
        self,
        anchor_ids: torch.LongTensor,
        anchor_pos: torch.Tensor | int,
        cache: DSparkKVCache,
        embed_tokens: nn.Embedding,
        embed_norm: nn.Module,
        lm_head_weight: torch.Tensor,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        context_mask: torch.Tensor | None = None,
    ) -> tuple[torch.LongTensor, torch.Tensor]:
        """Auto-regressively sample `block_size - 1` speculative tokens via DSpark's Markov head."""
        if cache.last_aux_features is None:
            raise ValueError("DSparkKVCache must hold non-empty context before proposing draft tokens")
        bsz = anchor_ids.shape[0]
        head_hidden = self.forward_block_hidden(
            anchor_ids,
            anchor_pos,
            cache.layer_kv,
            embed_tokens=embed_tokens,
            embed_norm=embed_norm,
            context_mask=context_mask,
        )
        base_logits = F.linear(head_hidden, lm_head_weight.to(head_hidden.dtype))
        f_rnn = self.mix_dflare(
            cache.last_aux_features, self.config.num_hidden_layers, self.markov_head.dflare_norm
        )

        state = head_hidden.new_zeros((bsz, self.config.markov_rank))
        prev = anchor_ids
        draft_tokens: list[torch.Tensor] = []
        draft_logits: list[torch.Tensor] = []

        for step in range(self.config.num_speculative_tokens):
            state, logits_step = self.markov_head.forward_step(
                state,
                prev,
                head_hidden[:, step, :],
                f_rnn,
                base_logits[:, step, :],
                lm_head_weight,
                use_folded=True,
            )
            if temperature <= 0.0:
                next_tok = logits_step.argmax(dim=-1)
            else:
                scaled = logits_step.float() / float(temperature)
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cum_probs = probs.cumsum(dim=-1)
                    drop = cum_probs > float(top_p)
                    drop[..., 1:] = drop[..., :-1].clone()
                    drop[..., 0] = False
                    sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
                    probs = F.softmax(sorted_logits, dim=-1)
                    sampled_sorted = torch.multinomial(probs, num_samples=1)
                    next_tok = sorted_idx.gather(-1, sampled_sorted).squeeze(-1)
                else:
                    probs = F.softmax(scaled, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
            draft_tokens.append(next_tok)
            draft_logits.append(logits_step)
            prev = next_tok

        return torch.stack(draft_tokens, dim=1), torch.stack(draft_logits, dim=1)

    def forward_train(
        self,
        input_ids: torch.LongTensor,
        aux_hidden_states: list[torch.Tensor],
        embed_tokens: nn.Embedding,
        embed_norm: nn.Module,
        lm_head_weight: torch.Tensor,
        *,
        labels: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        max_blocks: int = 8,
    ) -> dict[str, torch.Tensor]:
        """Differentiable block-wise MTP training loss over target context features and Markov head."""
        bsz, seq_len = input_ids.shape
        block_size = self.config.block_size
        n_spec = self.config.num_speculative_tokens
        dev = input_ids.device

        if seq_len <= block_size:
            raise ValueError(f"Sequence length ({seq_len}) must exceed DSpark block_size ({block_size})")

        target_ids = input_ids if labels is None else labels
        pos = torch.arange(seq_len, device=dev).unsqueeze(0).expand(bsz, -1)
        aux = self.stack_aux_features(aux_hidden_states)

        # Sample disjoint block anchors across the valid suffix (starting >= 1 so anchor has committed context t-1).
        stride = max(block_size, (seq_len - block_size) // max(1, max_blocks))
        anchor_starts = list(range(1, seq_len - n_spec, stride))[:max_blocks]
        if not anchor_starts:
            anchor_starts = [1]

        num_blocks = len(anchor_starts)
        q_blocks: list[torch.Tensor] = []
        q_pos_list: list[torch.Tensor] = []
        block_f_rnn_aux: list[torch.Tensor] = []
        prev_seq_blocks: list[torch.Tensor] = []
        tgt_seq_blocks: list[torch.Tensor] = []
        blk_mask_rows: list[torch.Tensor] = []

        valid_ctx = (
            attention_mask.bool()
            if attention_mask is not None
            else torch.ones((bsz, seq_len), device=dev, dtype=torch.bool)
        )
        ctx_indices = torch.arange(seq_len, device=dev)

        for m, a in enumerate(anchor_starts):
            anchor_tok = input_ids[:, a]
            q_blocks.append(self.embed_block(anchor_tok, embed_tokens, embed_norm))
            blk_pos = torch.arange(a, a + block_size, device=dev).unsqueeze(0).expand(bsz, -1)
            q_pos_list.append(blk_pos)
            block_f_rnn_aux.append(aux[:, a - 1, :, :])
            prev_seq_blocks.append(input_ids[:, a : a + n_spec])
            tgt_seq_blocks.append(target_ids[:, a + 1 : a + 1 + n_spec])

            # Cross-block isolation: block m sees context keys < a and only its own block keys.
            row_ctx = valid_ctx & (ctx_indices.unsqueeze(0) < a)
            row_blk = torch.zeros((bsz, num_blocks * block_size), device=dev, dtype=torch.bool)
            row_blk[:, m * block_size : (m + 1) * block_size] = True
            row = torch.cat([row_ctx, row_blk], dim=1)  # [B, seq_len + M * block_size]
            blk_mask_rows.append(row.unsqueeze(1).expand(bsz, block_size, -1))

        hidden = torch.cat(q_blocks, dim=1)  # [B, M * block_size, H]
        q_positions = torch.cat(q_pos_list, dim=1)
        base_mask = torch.cat(blk_mask_rows, dim=1)  # [B, M * block_size, seq_len + M * block_size]

        ctx_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            ctx_h = self.mix_dflare(aux, idx, layer.dflare_norm)
            ctx_kv.append(layer.self_attn.project_context_kv(ctx_h, pos))

        for idx, layer in enumerate(self.layers):
            layer_mask = base_mask
            if layer.self_attn.is_local:
                local_win = self.config.sliding_window_size + block_size
                # Match DSpark block window semantics: every query inside a block shares the block end bound.
                block_ends = torch.tensor(
                    [a + block_size - 1 for a in anchor_starts], device=dev, dtype=torch.long
                ).repeat_interleave(block_size)
                lo = (block_ends - local_win).view(1, -1, 1)
                ctx_ok = layer_mask[..., :seq_len] & (ctx_indices.view(1, 1, seq_len) >= lo)
                layer_mask = torch.cat([ctx_ok, layer_mask[..., seq_len:]], dim=-1)
            hidden = layer(
                hidden,
                positions=q_positions,
                context_kv=ctx_kv[idx],
                attn_mask=layer_mask.unsqueeze(1),
            )

        normed = self.norm(hidden).view(bsz, num_blocks, block_size, self.config.hidden_size)
        spec_hidden = normed[:, :, 1:, :].reshape(bsz * num_blocks, n_spec, self.config.hidden_size)
        base_logits = F.linear(spec_hidden, lm_head_weight.to(spec_hidden.dtype))

        f_rnn_in = torch.stack(block_f_rnn_aux, dim=1).reshape(bsz * num_blocks, -1, self.config.hidden_size)
        f_rnn = self.mix_dflare(f_rnn_in, self.config.num_hidden_layers, self.markov_head.dflare_norm)

        prev_ids = torch.stack(prev_seq_blocks, dim=1).reshape(bsz * num_blocks, n_spec)
        tgt_ids = torch.stack(tgt_seq_blocks, dim=1).reshape(bsz * num_blocks, n_spec)
        prev_safe = prev_ids.clamp(min=0, max=self.config.vocab_size - 1)

        state = spec_hidden.new_zeros((bsz * num_blocks, self.config.markov_rank))
        total_loss = spec_hidden.new_zeros((), dtype=torch.float32)
        total_valid = 0
        logits_steps: list[torch.Tensor] = []

        for step in range(n_spec):
            state, logits_step = self.markov_head.forward_step(
                state,
                prev_safe[:, step],
                spec_hidden[:, step, :],
                f_rnn,
                base_logits[:, step, :],
                lm_head_weight,
                use_folded=False,
            )
            logits_steps.append(logits_step)
            step_tgt = tgt_ids[:, step]
            valid_mask = step_tgt != -100
            n_val = int(valid_mask.sum().item())
            if n_val > 0:
                total_loss = total_loss + F.cross_entropy(logits_step, step_tgt, ignore_index=-100, reduction="sum")
                total_valid += n_val

        loss = total_loss / max(1, total_valid)
        return {
            "loss": loss,
            "logits": torch.stack(logits_steps, dim=1),
            "targets": tgt_ids,
        }


def load_dspark_model(
    ckpt_dir: str | Path,
    config: Inkling2DSparkConfig | Inkling2LoopConfig,
    *,
    lm_head_weight: torch.Tensor | None = None,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> Inkling2DSparkModel:
    """Load `mtp.safetensors` weights into `Inkling2DSparkModel` and fold `hidden_out`."""
    dspark_cfg = config.mtp_config if isinstance(config, Inkling2LoopConfig) else config
    if dspark_cfg is None:
        raise ValueError("Checkpoint configuration has no mtp_config for DSpark")
    if isinstance(dspark_cfg, dict):
        dspark_cfg = Inkling2DSparkConfig.from_hf_dict(dspark_cfg)

    mtp_path = Path(ckpt_dir)
    if mtp_path.is_dir():
        mtp_path = mtp_path / "mtp.safetensors"
    if not mtp_path.exists():
        raise FileNotFoundError(f"MTP weights file not found: {mtp_path}")

    with torch.device("meta"):
        drafter = Inkling2DSparkModel(dspark_cfg)
    drafter = drafter.to_empty(device=device).to(dtype=dtype)

    params = dict(drafter.named_parameters())
    loaded: set[str] = set()
    with safe_open(str(mtp_path), framework="pt", device="cpu") as f:
        for key in f.keys():
            if key not in params:
                raise KeyError(f"Unexpected MTP checkpoint tensor: {key}")
            src = f.get_tensor(key)
            tgt = params[key]
            tgt.data.copy_(src.to(device=device, dtype=tgt.dtype))
            loaded.add(key)

    missing = set(params.keys()) - loaded
    if missing:
        raise RuntimeError(f"Missing {len(missing)} parameters when loading DSpark MTP: {sorted(missing)}")

    if lm_head_weight is not None:
        drafter.markov_head.refresh_folded_weights(lm_head_weight)
    return drafter


__all__ = [
    "DSparkKVCache",
    "DraftRMSNorm",
    "Inkling2DSparkModel",
    "Inkling2DraftLayer",
    "Inkling2DraftMLP",
    "Inkling2DraftSelfAttention",
    "Inkling2MarkovHead",
    "apply_neox_rope",
    "compute_neox_rope",
    "load_dspark_model",
]
