"""Training helpers for streaming FineWeb datasets, MoE balancing, and scheduling."""

from __future__ import annotations

import math
from typing import Iterator

import torch
import torch.nn as nn


def cosine_lr_factor(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.1) -> float:
    """Return a multiplier in `[min_ratio, 1.0]` following linear warmup and cosine decay."""
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    if total_steps <= warmup_steps:
        return 1.0
    progress = min(1.0, float(step - warmup_steps) / float(total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def compute_moe_metrics(model: nn.Module) -> dict[str, float]:
    """Summarize active expert utilization and load balance ratios across MoE routers."""
    active_fracs: list[float] = []
    max_ratios: list[float] = []
    cvs: list[float] = []
    for module in model.modules():
        counts = getattr(module, "last_expert_counts", None)
        if counts is None or counts.numel() == 0:
            continue
        c = counts.float()
        mean_c = c.mean().clamp(min=1e-6)
        active_fracs.append(float((c > 0).float().mean().item()))
        max_ratios.append(float((c.max() / mean_c).item()))
        cvs.append(float((c.std(unbiased=False) / mean_c).item()))

    if not active_fracs:
        return {"active_expert_frac": 0.0, "max_load_ratio": 0.0, "load_cv": 0.0}
    return {
        "active_expert_frac": sum(active_fracs) / len(active_fracs),
        "max_load_ratio": sum(max_ratios) / len(max_ratios),
        "load_cv": sum(cvs) / len(cvs),
    }


@torch.no_grad()
def update_moe_load_balance_bias(model: nn.Module, update_rate: float = 1e-3) -> None:
    """Adjust `e_score_correction_bias` after an optimizer step without an auxiliary loss.

    Experts receiving more tokens than the layer mean have their bias nudged down,
    while underutilized experts receive a positive step of size `update_rate`.
    Because bias adjustments act only during discrete expert selection, gradients to
    gate weights remain clean.
    """
    if update_rate <= 0.0:
        return
    for module in model.modules():
        counts = getattr(module, "last_expert_counts", None)
        gate = getattr(module, "gate", None)
        if counts is None or gate is None or not hasattr(gate, "e_score_correction_bias"):
            continue
        c = counts.float()
        mean_c = c.mean()
        gate.e_score_correction_bias.add_(update_rate * torch.sign(mean_c - c))


def stream_packed_batches(
    dataset_name: str,
    dataset_config: str | None,
    tokenizer,
    batch_size: int,
    seq_len: int,
    text_column: str = "text",
    split: str = "train",
    max_vocab_id: int | None = None,
) -> Iterator[torch.Tensor]:
    """Stream a Hugging Face text dataset into packed `(batch_size, seq_len + 1)` batches.

    Documents are tokenized cleanly, separated by `eos_token_id`, and concatenated
    into a rolling buffer so training steps never waste compute on padding tokens.
    Each chunk has length `seq_len + 1` to align autoregressive inputs with next
    token labels.
    """
    from datasets import load_dataset

    ds = load_dataset(dataset_name, name=dataset_config, split=split, streaming=True)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    chunk_len = seq_len + 1
    buf: list[int] = []
    batch: list[list[int]] = []

    for row in ds:
        txt = row.get(text_column, "")
        if not txt:
            continue
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if max_vocab_id is not None:
            ids = [t % max_vocab_id for t in ids]
        buf.extend(ids)
        buf.append(eos_id % max_vocab_id if max_vocab_id is not None else eos_id)

        while len(buf) >= chunk_len:
            batch.append(buf[:chunk_len])
            buf = buf[chunk_len:]
            if len(batch) == batch_size:
                yield torch.tensor(batch, dtype=torch.long)
                batch = []


@torch.no_grad()
def generate_greedy(
    model: nn.Module,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 48,
    device: str | torch.device = "cuda:0",
) -> str:
    """Run causal greedy decoding to inspect model completions during SFT evaluation."""
    was_training = model.training
    model.eval()
    ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    eos = tokenizer.eos_token_id
    for _ in range(max_new_tokens):
        out = model(input_ids=ids)
        next_tok = out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_tok], dim=-1)
        if eos is not None and int(next_tok.item()) == eos:
            break
    if was_training:
        model.train()
    return tokenizer.decode(ids[0], skip_special_tokens=True)
