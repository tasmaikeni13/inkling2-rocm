"""Stateful KV + 4-tap convolution generation engine with DSpark speculative decoding."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .dspark import DSparkKVCache, Inkling2DSparkModel
from .model import (
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopTextModel,
)
from .vision import Inkling2ImageProcessor, Inkling2MultimodalProcessor, format_chat_prompt, extract_images_from_messages, expand_image_tokens


class Inkling2GenerationCache:
    """Stateful per-visit KV cache and 4-tap causal conv state cache across looped passes.

    Separates `sliding_attention` caches (retaining up to `sliding_window_size - 1` tokens)
    from `full_attention` caches across all `num_hidden_layers + (passes - 1) * num_loop_layers`
    logical decoder visits, while staging inputs for exact rollback on speculative rejection.
    """

    def __init__(
        self,
        is_sliding_per_visit: list[bool],
        sliding_window_size: int,
        conv_kernel_size: int = 4,
    ) -> None:
        self.num_visits = len(is_sliding_per_visit)
        self.is_sliding = list(is_sliding_per_visit)
        self.sliding_window_size = int(sliding_window_size)
        self.conv_kernel_size = int(conv_kernel_size)
        self.seen_tokens = 0

        self.key_cache: list[torch.Tensor | None] = [None] * self.num_visits
        self.value_cache: list[torch.Tensor | None] = [None] * self.num_visits
        self.conv_states: list[list[torch.Tensor | None]] = [[None, None, None, None] for _ in range(self.num_visits)]

        # Ephemeral per-step buffers kept until `commit_step(accepted_len, step_q_len)` finalizes them.
        self._staged_kv: list[tuple[torch.Tensor, torch.Tensor, int] | None] = [None] * self.num_visits
        self._staged_conv: list[list[tuple[torch.Tensor, int] | None]] = [
            [None, None, None, None] for _ in range(self.num_visits)
        ]
        self.cumulative_attention_mask: torch.Tensor | None = None
        self._staged_mask: torch.Tensor | None = None

    @classmethod
    def for_model(
        cls,
        model: Inkling2LoopForCausalLM | Inkling2LoopForConditionalGeneration,
        *,
        num_loop_passes: int | None = None,
    ) -> "Inkling2GenerationCache":
        cfg = model.config
        passes = cfg.loop_num_passes if num_loop_passes is None else int(num_loop_passes)
        loop_start = cfg.loop_layer_index_start
        loop_end = cfg.loop_layer_index_end
        visit_layers = (
            list(range(0, loop_start))
            + [idx for _ in range(passes) for idx in range(loop_start, loop_end)]
            + list(range(loop_end, cfg.num_hidden_layers))
        )
        is_sliding = [cfg.layer_types[i] == "hybrid_sliding" for i in visit_layers]
        return cls(
            is_sliding_per_visit=is_sliding,
            sliding_window_size=cfg.sliding_window_size,
            conv_kernel_size=cfg.sconv_kernel_size,
        )

    @property
    def num_sliding_layers(self) -> int:
        return sum(1 for s in self.is_sliding if s)

    @property
    def num_full_layers(self) -> int:
        return sum(1 for s in self.is_sliding if not s)

    def get_sliding_kv_range(self, q_len: int) -> tuple[int, int]:
        """Return `(kv_len, kv_offset)` for local sliding-window layers on this step."""
        retained = min(self.seen_tokens, max(0, self.sliding_window_size - 1))
        return retained + q_len, self.seen_tokens - retained

    def stage_attention_mask(
        self,
        batch_size: int,
        q_len: int,
        step_mask: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor | None:
        if self.cumulative_attention_mask is None and step_mask is None:
            self._staged_mask = None
            return None
        cur = (
            step_mask.bool().to(device=device)
            if step_mask is not None
            else torch.ones((batch_size, q_len), device=device, dtype=torch.bool)
        )
        if self.cumulative_attention_mask is None:
            if self.seen_tokens > 0:
                prev = torch.ones((batch_size, self.seen_tokens), device=device, dtype=torch.bool)
                staged = torch.cat([prev, cur], dim=1)
            else:
                staged = cur
        else:
            staged = torch.cat([self.cumulative_attention_mask, cur], dim=1)
        self._staged_mask = staged
        return staged

    def stage_conv(
        self,
        visit_idx: int,
        conv_idx: int,
        x_step: torch.Tensor,
        kernel_size: int,
    ) -> tuple[torch.Tensor, int]:
        """Prepend saved conv history to `x_step` `[B, C, q_len]` and stage full buffer."""
        prev = self.conv_states[visit_idx][conv_idx]
        if prev is None:
            buf = x_step
            prev_len = 0
        else:
            buf = torch.cat([prev, x_step], dim=-1)
            prev_len = prev.shape[-1]
        self._staged_conv[visit_idx][conv_idx] = (buf, prev_len)
        return buf, prev_len

    def stage_kv(
        self,
        visit_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Concatenate new `[B, H_kv, q_len, D]` K/V onto this visit's retained cache."""
        prev_k = self.key_cache[visit_idx]
        prev_v = self.value_cache[visit_idx]
        if prev_k is None or prev_v is None:
            k_full, v_full = k_new, v_new
            prev_len = 0
        else:
            prev_len = prev_k.shape[2]
            k_full = torch.cat([prev_k, k_new], dim=2)
            v_full = torch.cat([prev_v, v_new], dim=2)
        self._staged_kv[visit_idx] = (k_full, v_full, prev_len)
        return k_full, v_full

    def commit_step(self, accepted_len: int, step_q_len: int) -> None:
        """Finalize staged KV/conv caches after accepting `accepted_len <= step_q_len` tokens."""
        if not (0 <= accepted_len <= step_q_len):
            raise ValueError(f"accepted_len={accepted_len} must lie in [0, {step_q_len}]")
        max_conv_hist = max(0, self.conv_kernel_size - 1)
        max_sw_hist = max(0, self.sliding_window_size - 1)

        for v in range(self.num_visits):
            staged_kv = self._staged_kv[v]
            if staged_kv is not None:
                k_full, v_full, prev_len = staged_kv
                keep_end = prev_len + accepted_len
                k_keep = k_full[:, :, :keep_end, :]
                v_keep = v_full[:, :, :keep_end, :]
                if self.is_sliding[v] and keep_end > max_sw_hist:
                    k_keep = k_keep[:, :, -max_sw_hist:, :]
                    v_keep = v_keep[:, :, -max_sw_hist:, :]
                self.key_cache[v] = k_keep.contiguous()
                self.value_cache[v] = v_keep.contiguous()
                self._staged_kv[v] = None

            for c in range(4):
                staged_c = self._staged_conv[v][c]
                if staged_c is not None:
                    buf, prev_c_len = staged_c
                    end_pos = prev_c_len + accepted_len
                    start_pos = max(0, end_pos - max_conv_hist)
                    self.conv_states[v][c] = buf[:, :, start_pos:end_pos].contiguous()
                    self._staged_conv[v][c] = None

        if self._staged_mask is not None:
            self.cumulative_attention_mask = self._staged_mask[:, : self.seen_tokens + accepted_len].contiguous()
            self._staged_mask = None

        self.seen_tokens += accepted_len

    def kv_cache_bytes(self) -> int:
        total = 0
        for k, v in zip(self.key_cache, self.value_cache):
            if k is not None:
                total += k.numel() * k.element_size()
            if v is not None:
                total += v.numel() * v.element_size()
        for convs in self.conv_states:
            for c in convs:
                if c is not None:
                    total += c.numel() * c.element_size()
        return total


@dataclass
class GenerationStats:
    """Telemetry recorded across prefill, decode, cache memory, and optional DSpark acceptance."""

    prefill_tokens: int
    tokens_generated: int
    prefill_time_s: float
    decode_time_s: float
    total_time_s: float
    tokens_per_sec: float
    decode_tokens_per_sec: float
    used_dspark: bool
    spec_steps: int
    total_drafted: int
    total_accepted: int
    mean_accepted_per_step: float
    acceptance_rate: float
    kv_cache_mb: float
    num_loop_passes: int
    sliding_cache_layers: int
    full_cache_layers: int


@dataclass
class GenerationResult:
    """Container returned by `generate(...)` and `generate_chat(...)`."""

    sequences: torch.LongTensor
    generated_ids: torch.LongTensor
    stats: GenerationStats
    text: str | None = None


def _get_text_backbone(
    model: Inkling2LoopForCausalLM | Inkling2LoopForConditionalGeneration,
) -> Inkling2LoopTextModel:
    if isinstance(model, Inkling2LoopForConditionalGeneration):
        return model.model.language_model
    return model.model


def _build_sampling_probs(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
) -> torch.Tensor:
    scaled = logits.float() / float(temperature)
    if top_k > 0 and top_k < scaled.shape[-1]:
        kth = torch.topk(scaled, top_k, dim=-1).values[..., -1:]
        scaled = scaled.masked_fill(scaled < kth, float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = probs.cumsum(dim=-1)
        drop = cum_probs > float(top_p)
        drop[..., 1:] = drop[..., :-1].clone()
        drop[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        scaled = scaled.scatter(-1, sorted_idx, sorted_logits)
    return F.softmax(scaled, dim=-1)


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    generator: torch.Generator | None = None,
) -> torch.LongTensor:
    """Sample `[B]` next token IDs using greedy argmax or temperature/top-k/top-p filtering."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    probs = _build_sampling_probs(logits, temperature=temperature, top_p=top_p, top_k=top_k)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def _trim_at_eos(tokens: list[int], eos_token_id: int | None, remaining_budget: int) -> tuple[list[int], bool]:
    out: list[int] = []
    hit_eos = False
    for tok in tokens:
        if len(out) >= remaining_budget:
            break
        out.append(tok)
        if eos_token_id is not None and tok == eos_token_id:
            hit_eos = True
            break
    return out, hit_eos


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def generate(
    model: Inkling2LoopForCausalLM | Inkling2LoopForConditionalGeneration,
    input_ids: torch.LongTensor,
    *,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    eos_token_id: int | None = None,
    num_loop_passes: int | None = None,
    use_dspark: bool = False,
    mtp: Inkling2DSparkModel | None = None,
    generator: torch.Generator | None = None,
) -> GenerationResult:
    """Generate continuations from text or multimodal prompts with optional DSpark drafting."""
    if input_ids.ndim != 2:
        raise ValueError(f"Expected input_ids [B, S], got shape {tuple(input_ids.shape)}")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")

    dev = input_ids.device
    cfg = model.config
    passes = cfg.loop_num_passes if num_loop_passes is None else int(num_loop_passes)
    eos_id = cfg.eos_token_id if eos_token_id is None else eos_token_id

    drafter = mtp if mtp is not None else getattr(model, "mtp", None)
    if use_dspark:
        if drafter is None:
            raise ValueError("use_dspark=True requires an attached `mtp` or `model.mtp` DSpark drafter")
        if input_ids.shape[0] != 1:
            raise ValueError("DSpark speculative decoding currently supports batch_size == 1")
        if passes != cfg.loop_num_passes:
            raise ValueError(
                f"DSpark target_layer_ids are calibrated for loop_num_passes={cfg.loop_num_passes}, got {passes}"
            )
        if drafter.markov_head._folded_weight is None:
            drafter.markov_head.refresh_folded_weights(model.lm_head.weight)

    was_training = model.training
    model.eval()
    if drafter is not None:
        drafter.eval()

    bsz, prompt_len = input_ids.shape
    if max_new_tokens == 0:
        return GenerationResult(
            sequences=input_ids,
            generated_ids=input_ids.new_empty((bsz, 0)),
            stats=GenerationStats(
                prefill_tokens=prompt_len,
                tokens_generated=0,
                prefill_time_s=0.0,
                decode_time_s=0.0,
                total_time_s=0.0,
                tokens_per_sec=0.0,
                decode_tokens_per_sec=0.0,
                used_dspark=False,
                spec_steps=0,
                total_drafted=0,
                total_accepted=0,
                mean_accepted_per_step=0.0,
                acceptance_rate=0.0,
                kv_cache_mb=0.0,
                num_loop_passes=passes,
                sliding_cache_layers=0,
                full_cache_layers=0,
            ),
        )

    cache = Inkling2GenerationCache.for_model(model, num_loop_passes=passes)
    text_backbone = _get_text_backbone(model)
    aux_ids = drafter.config.target_layer_ids if use_dspark else None

    _sync_if_cuda(dev)
    t_start = time.perf_counter()

    # 1) Initial prompt prefill (text-only or multimodal vision+text).
    prefill_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "num_loop_passes": passes,
        "cache": cache,
        "return_logits": True,
    }
    if aux_ids is not None:
        prefill_kwargs["aux_layer_ids"] = aux_ids
    if isinstance(model, Inkling2LoopForConditionalGeneration):
        prefill_kwargs["pixel_values"] = pixel_values
        prefill_kwargs["image_grid_thw"] = image_grid_thw

    prefill_out = model(**prefill_kwargs)
    cache.commit_step(accepted_len=prompt_len, step_q_len=prompt_len)

    next_tok = sample_next_token(
        prefill_out["logits"][:, -1, :],
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        generator=generator,
    )

    _sync_if_cuda(dev)
    t_prefill_done = time.perf_counter()
    prefill_time_s = t_prefill_done - t_start

    # Initialize speculative context K/V cache cleanly if DSpark is active and budget remains.
    spec_steps = 0
    total_drafted = 0
    total_accepted = 0

    if use_dspark and max_new_tokens > 1 and next_tok[0].item() != eos_id:
        assert drafter is not None
        generated: list[int] = [int(next_tok[0].item())]
        ctx_pos = torch.arange(prompt_len, device=dev).unsqueeze(0)
        d_cache: DSparkKVCache = drafter.precompute_context_kv(prefill_out["aux_hidden_states"], ctx_pos)
        anchor = next_tok  # [1] token at position `cache.seen_tokens`
        n_spec = drafter.config.num_speculative_tokens

        while len(generated) < max_new_tokens:
            anchor_pos = cache.seen_tokens
            draft_toks, draft_logits = drafter.propose(
                anchor,
                anchor_pos,
                d_cache,
                embed_tokens=text_backbone.embed_tokens,
                embed_norm=text_backbone.embed_tokens.embed_norm,
                lm_head_weight=model.lm_head.weight,
                temperature=temperature,
                top_p=top_p,
            )
            block_ids = torch.cat([anchor.unsqueeze(1), draft_toks], dim=1)  # [1, block_size]
            step_q_len = block_ids.shape[1]
            ver_out = model(
                block_ids,
                num_loop_passes=passes,
                aux_layer_ids=aux_ids,
                cache=cache,
                return_logits=True,
            )
            t_logits = ver_out["logits"]  # [1, block_size, V]

            acc = 0
            fallback_tok: int
            if temperature <= 0.0:
                target_preds = t_logits[0].argmax(dim=-1).tolist()
                draft_list = draft_toks[0].tolist()
                for d_id, t_id in zip(draft_list, target_preds[:-1]):
                    if d_id == t_id:
                        acc += 1
                    else:
                        break
                fallback_tok = int(target_preds[acc])
                accepted_ids = draft_list[:acc]
            else:
                # Lossless Leviathan speculative rejection sampling matching target distribution.
                accepted_ids = []
                draft_list = draft_toks[0].tolist()
                fallback_tok = -1
                for j, d_id in enumerate(draft_list):
                    p_t = _build_sampling_probs(
                        t_logits[0, j], temperature=temperature, top_p=top_p, top_k=top_k
                    )
                    p_d = _build_sampling_probs(
                        draft_logits[0, j], temperature=temperature, top_p=top_p, top_k=0
                    )
                    ratio = (p_t[d_id] / p_d[d_id].clamp_min(1e-12)).clamp(max=1.0)
                    u = torch.rand((), device=dev, generator=generator)
                    if u <= ratio:
                        accepted_ids.append(d_id)
                        acc += 1
                    else:
                        residual = (p_t - p_d).clamp_min(0.0)
                        residual_sum = residual.sum()
                        if residual_sum > 0:
                            residual = residual / residual_sum
                        else:
                            residual = p_t
                        fallback_tok = int(torch.multinomial(residual, 1, generator=generator).item())
                        break
                if fallback_tok < 0:
                    fallback_tok = int(
                        sample_next_token(
                            t_logits[:, acc, :],
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            generator=generator,
                        )[0].item()
                    )

            spec_steps += 1
            total_drafted += n_spec
            total_accepted += acc

            step_tokens = accepted_ids + [fallback_tok]
            emitted_step, hit_eos = _trim_at_eos(step_tokens, eos_id, max_new_tokens - len(generated))
            generated.extend(emitted_step)

            accepted_len = 1 + acc
            cache.commit_step(accepted_len=accepted_len, step_q_len=step_q_len)
            if hit_eos or len(generated) >= max_new_tokens:
                break

            accepted_aux = [h[:, :accepted_len, :] for h in ver_out["aux_hidden_states"]]
            new_pos = torch.arange(anchor_pos, anchor_pos + accepted_len, device=dev).unsqueeze(0)
            drafter.append_context_kv(d_cache, accepted_aux, new_pos)
            anchor = torch.tensor([fallback_tok], device=dev, dtype=torch.long)

        gen_tensor = torch.tensor([generated], device=dev, dtype=torch.long)
    else:
        # Standard incremental batched autoregressive decode using KV + 4-tap conv caches.
        generated_cols = [next_tok.unsqueeze(1)]
        finished = (next_tok == eos_id) if eos_id is not None else torch.zeros(bsz, device=dev, dtype=torch.bool)
        cur_tok = next_tok.unsqueeze(1)

        while len(generated_cols) < max_new_tokens and not bool(finished.all().item()):
            step_out = model(
                cur_tok,
                num_loop_passes=passes,
                cache=cache,
                return_logits=True,
            )
            cache.commit_step(accepted_len=1, step_q_len=1)
            next_tok = sample_next_token(
                step_out["logits"][:, -1, :],
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                generator=generator,
            )
            if eos_id is not None:
                pad_tok = cfg.pad_token_id if cfg.pad_token_id is not None else eos_id
                next_tok = torch.where(finished, pad_tok, next_tok)
                finished = finished | (next_tok == eos_id)
            generated_cols.append(next_tok.unsqueeze(1))
            cur_tok = next_tok.unsqueeze(1)

        gen_tensor = torch.cat(generated_cols, dim=1)[:, :max_new_tokens]

    _sync_if_cuda(dev)
    t_end = time.perf_counter()
    decode_time_s = max(1e-9, t_end - t_prefill_done)
    total_time_s = max(1e-9, t_end - t_start)
    n_gen = int(gen_tensor.shape[1])

    if was_training:
        model.train()

    stats = GenerationStats(
        prefill_tokens=prompt_len,
        tokens_generated=n_gen,
        prefill_time_s=prefill_time_s,
        decode_time_s=decode_time_s,
        total_time_s=total_time_s,
        tokens_per_sec=n_gen / total_time_s,
        decode_tokens_per_sec=n_gen / decode_time_s,
        used_dspark=bool(use_dspark),
        spec_steps=spec_steps,
        total_drafted=total_drafted,
        total_accepted=total_accepted,
        mean_accepted_per_step=(total_accepted / spec_steps) if spec_steps > 0 else 0.0,
        acceptance_rate=(total_accepted / total_drafted) if total_drafted > 0 else 0.0,
        kv_cache_mb=cache.kv_cache_bytes() / 1e6,
        num_loop_passes=passes,
        sliding_cache_layers=cache.num_sliding_layers,
        full_cache_layers=cache.num_full_layers,
    )
    return GenerationResult(
        sequences=torch.cat([input_ids, gen_tensor], dim=1),
        generated_ids=gen_tensor,
        stats=stats,
    )


def generate_chat(
    model: Inkling2LoopForCausalLM | Inkling2LoopForConditionalGeneration,
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    reasoning_effort: str | float | int | None = "high",
    tools: Sequence[dict[str, Any]] | None = None,
    images: Sequence[Any] | None = None,
    image_processor: Inkling2ImageProcessor | None = None,
    skip_special_tokens: bool = False,
    **gen_kwargs: Any,
) -> GenerationResult:
    """Format multimodal/text conversation via Inkling-2 chat template and generate reply."""
    first_param = next(model.parameters())
    dev = first_param.device
    img_proc = image_processor or Inkling2ImageProcessor()

    extracted = list(images) if images is not None else extract_images_from_messages(messages)
    prompt = format_chat_prompt(messages, reasoning_effort=reasoning_effort, tools=tools)
    pixel_values = None
    image_grid_thw = None

    if extracted:
        vis = img_proc.preprocess(extracted, dtype=first_param.dtype)
        pixel_values = vis["pixel_values"].to(device=dev)
        image_grid_thw = vis["image_grid_thw"]
        prompt = expand_image_tokens(prompt, image_grid_thw)

    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
    res = generate(
        model,
        ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        **gen_kwargs,
    )
    res.text = tokenizer.decode(res.generated_ids[0].tolist(), skip_special_tokens=skip_special_tokens)
    return res


__all__ = [
    "GenerationResult",
    "GenerationStats",
    "Inkling2GenerationCache",
    "generate",
    "generate_chat",
    "sample_next_token",
]
