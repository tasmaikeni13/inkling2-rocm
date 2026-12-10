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

"""Unit tests for LoRA injection/merging and training helper metrics."""

from __future__ import annotations

import torch

from inkling2_rocm.checkpoint import cast_model_mixed_precision
from inkling2_rocm.config import get_preset_config
from inkling2_rocm.lora import LoRALinear, apply_lora, merge_lora
from inkling2_rocm.model import Inkling2LoopForCausalLM
from inkling2_rocm.train import compute_moe_metrics, cosine_lr_factor, update_moe_load_balance_bias


def test_lora_apply_step_and_merge_parity():
    torch.manual_seed(11)
    cfg = get_preset_config("proxy_tiny", use_hip_kernels=False)
    model = Inkling2LoopForCausalLM(cfg)
    summary = apply_lora(model, rank=4, alpha=8.0)
    assert summary.adapted_layers > 0
    assert 0.0 < summary.trainable_pct < 20.0

    # Zero-init B means initial logits match base model identically
    x = torch.randint(0, cfg.unpadded_vocab_size, (2, 16))
    model.eval()
    with torch.no_grad():
        logits_before = model(x)["logits"]

    # Run 2 training steps on LoRA adapters only
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(2):
        opt.zero_grad()
        loss = model(x, labels=x)["loss"]
        loss.backward()
        opt.step()

    model.eval()
    test_layer = next(m for m in model.modules() if isinstance(m, LoRALinear))
    probe = torch.randn(2, 8, test_layer.in_features, dtype=torch.float32)
    with torch.no_grad():
        layer_adapted = test_layer(probe)
        logits_adapted = model(x)["logits"]
    assert not torch.allclose(logits_before, logits_adapted)

    merged_count = merge_lora(model)
    assert merged_count == summary.adapted_layers
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    with torch.no_grad():
        layer_merged = test_layer.base_layer(probe)
        logits_merged = model(x)["logits"]
    assert torch.allclose(layer_adapted, layer_merged, atol=1e-5, rtol=1e-5)
    assert torch.allclose(logits_adapted, logits_merged, atol=1e-4, rtol=1e-4)

    # Also verify BF16 single-layer LoRA merge works cleanly with cast_model_mixed_precision
    m_bf = Inkling2LoopForCausalLM(cfg)
    cast_model_mixed_precision(m_bf, torch.bfloat16)
    apply_lora(m_bf, rank=4, alpha=8.0)
    l_bf = next(m for m in m_bf.modules() if isinstance(m, LoRALinear))
    with torch.no_grad():
        l_bf.lora_B.normal_(0.0, 0.02)
        p_bf = torch.randn(2, 8, l_bf.in_features, dtype=torch.bfloat16)
        y_adapt = l_bf(p_bf)
        l_bf.merge()
        y_merged = l_bf.base_layer(p_bf)
    assert torch.allclose(y_adapt, y_merged, atol=2e-2, rtol=2e-2)


def test_moe_load_balance_and_lr_schedule():
    cfg = get_preset_config("proxy_tiny", use_hip_kernels=False)
    model = Inkling2LoopForCausalLM(cfg)
    x = torch.randint(0, cfg.unpadded_vocab_size, (2, 24))
    _ = model(x)
    metrics = compute_moe_metrics(model)
    assert 0.0 < metrics["active_expert_frac"] <= 1.0
    assert metrics["max_load_ratio"] >= 1.0

    bias_before = model.model.layers[0].mlp.gate.e_score_correction_bias.clone()
    update_moe_load_balance_bias(model, update_rate=1e-2)
    bias_after = model.model.layers[0].mlp.gate.e_score_correction_bias
    assert not torch.equal(bias_before, bias_after)

    assert cosine_lr_factor(0, 10, 100) < 0.2
    assert abs(cosine_lr_factor(9, 10, 100) - 1.0) < 1e-6
    assert abs(cosine_lr_factor(100, 10, 100, min_ratio=0.1) - 0.1) < 1e-6
