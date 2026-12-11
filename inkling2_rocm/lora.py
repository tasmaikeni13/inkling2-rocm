"""Low rank adaptation utilities for fine tuning Inkling-2-Mini on a single MI300X GPU."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# Attention projections and cross pass message down projections share weights cleanly
# across loop iterations and adapt the whole decoder without modifying dense MoE tensors.
DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj.linear",
    "k_proj.linear",
    "v_proj.linear",
    "o_proj.linear",
    "o_proj.gate_proj",
    "q_message_gate.down_proj",
    "k_message_gate.down_proj",
    "v_message_gate.down_proj",
    "mlp_message_gate.down_proj",
)

VISION_LORA_TARGETS: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.out_proj",
    "merger.linear_1",
    "merger.linear_2",
)

MULTIMODAL_LORA_TARGETS: tuple[str, ...] = DEFAULT_LORA_TARGETS + VISION_LORA_TARGETS


class LoRALinear(nn.Module):
    """Wrap a frozen linear layer with trainable rank `r` factors `(alpha / r) * B @ A`."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {rank}")

        # Freeze the underlying checkpoint weight and optional bias in place.
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = rank
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        # Place adapter matrices on the same device and dtype as the wrapped weight.
        # Initialize A with Kaiming uniform and B with zeros so initial predictions
        # match the pretrained base model identically.
        w_dev = base_layer.weight.device
        w_dtype = base_layer.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((rank, self.in_features), device=w_dev, dtype=w_dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, rank), device=w_dev, dtype=w_dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        """Expose underlying weight so custom callers can inspect shape or dtype directly."""
        return self.base_layer.weight

    @property
    def bias(self) -> torch.Tensor | None:
        """Expose underlying optional bias parameter."""
        return self.base_layer.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        x_in = x.to(self.lora_A.dtype) if x.dtype != self.lora_A.dtype else x
        delta = F.linear(F.linear(self.dropout(x_in), self.lora_A), self.lora_B)
        return base_out + (delta * self.scaling).to(base_out.dtype)

    def merge(self) -> nn.Linear:
        """Fold the learned low rank update into `base_layer.weight` in FP32 and unwrap."""
        with torch.no_grad():
            delta_w = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
            self.base_layer.weight.add_(delta_w.to(self.base_layer.weight.dtype))
        return self.base_layer


@dataclass
class LoRASummary:
    """Parameter statistics returned after attaching LoRA adapters."""

    adapted_layers: int
    trainable_params: int
    total_params: int
    trainable_pct: float


def _matches_target(full_name: str, targets: tuple[str, ...]) -> bool:
    return any(full_name.endswith(t) for t in targets)


def apply_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0,
    target_suffixes: tuple[str, ...] = DEFAULT_LORA_TARGETS,
    freeze_base: bool = True,
    unfreeze_prefixes: tuple[str, ...] = (),
) -> LoRASummary:
    """Attach `LoRALinear` modules onto matching projections and freeze base weights."""
    if freeze_base:
        for param in model.parameters():
            param.requires_grad_(False)

    # Collect target submodules first so mutating parent attributes never interferes
    # with `model.named_modules()` iteration.
    adapted = 0
    replacements: list[tuple[nn.Module, str, LoRALinear]] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and _matches_target(name, target_suffixes):
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            replacements.append((parent, attr, LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout)))

    for parent, attr, wrapped in replacements:
        setattr(parent, attr, wrapped)
        adapted += 1

    if unfreeze_prefixes:
        for name, param in model.named_parameters():
            if any(name.startswith(prefix) or prefix in name for prefix in unfreeze_prefixes):
                param.requires_grad_(True)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = 100.0 * trainable / max(total, 1)
    return LoRASummary(
        adapted_layers=adapted,
        trainable_params=trainable,
        total_params=total,
        trainable_pct=pct,
    )


def merge_lora(model: nn.Module) -> int:
    """Fold every `LoRALinear` delta back into its underlying `nn.Linear` for inference."""
    merged = 0
    replacements: list[tuple[nn.Module, str, nn.Linear]] = []
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            replacements.append((parent, attr, module.merge()))
    for parent, attr, base in replacements:
        setattr(parent, attr, base)
        merged += 1
    return merged
