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

"""Lightweight LoRA adapters for single-MI300X fine-tuning of Inkling-2-Mini."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class LoRALinear(nn.Module):
    """Wrap a frozen ``nn.Linear`` layer with trainable low-rank ``B @ A`` adapters."""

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
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = rank
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        w_dev = base_layer.weight.device
        w_dtype = base_layer.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((rank, self.in_features), device=w_dev, dtype=w_dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, rank), device=w_dev, dtype=w_dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_layer.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        x_in = x.to(self.lora_A.dtype) if x.dtype != self.lora_A.dtype else x
        delta = F.linear(F.linear(self.dropout(x_in), self.lora_A), self.lora_B)
        return base_out + (delta * self.scaling).to(base_out.dtype)

    def merge(self) -> nn.Linear:
        """Fold LoRA delta into the wrapped linear layer and return it."""
        with torch.no_grad():
            delta_w = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
            self.base_layer.weight.add_(delta_w.to(self.base_layer.weight.dtype))
        return self.base_layer


@dataclass
class LoRASummary:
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
) -> LoRASummary:
    """Inject ``LoRALinear`` adapters into matching modules and freeze base weights."""
    if freeze_base:
        for param in model.parameters():
            param.requires_grad_(False)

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
    """Merge all ``LoRALinear`` modules back into plain ``nn.Linear`` layers."""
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
