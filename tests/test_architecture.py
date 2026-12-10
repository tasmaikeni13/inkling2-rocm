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

"""Unit tests for the configurable Inkling-2-Mini looped-MoE PyTorch architecture."""

from __future__ import annotations

import pytest
import torch

from inkling2_rocm.checkpoint import cast_model_mixed_precision
from inkling2_rocm.config import Inkling2LoopConfig, get_preset_config
from inkling2_rocm.model import Inkling2LoopForCausalLM


def test_config_presets_and_validation() -> None:
    cfg_mini = get_preset_config("inkling2_mini")
    assert cfg_mini.num_hidden_layers == 24
    assert cfg_mini.loop_num_passes == 3
    assert cfg_mini.total_effective_layers == 48

    cfg_tiny = get_preset_config("proxy_tiny")
    assert cfg_tiny.total_effective_layers == 12 + 2 * 4

    with pytest.raises(ValueError):
        Inkling2LoopConfig(
            num_hidden_layers=12,
            n_layers_per_attn_res_block=4,
            loop_layer_index_start=3,  # not divisible by 4
            loop_layer_index_end=8,
            loop_num_passes=2,
        )


def test_sorted_vs_reference_moe_parity() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = get_preset_config("proxy_tiny", use_hip_kernels=False, moe_dispatch_mode="reference")
    torch.manual_seed(42)
    m_ref = Inkling2LoopForCausalLM(cfg).to(device=device)
    cast_model_mixed_precision(m_ref, torch.bfloat16)
    m_ref.eval()

    x = torch.randint(0, cfg.unpadded_vocab_size, (2, 17), device=device)
    attn_mask = torch.ones_like(x)
    attn_mask[0, -4:] = 0

    with torch.no_grad():
        logits_ref = m_ref(x, attention_mask=attn_mask)["logits"]
        m_ref.config.moe_dispatch_mode = "sorted"
        logits_sorted = m_ref(x, attention_mask=attn_mask)["logits"]
        if torch.cuda.is_available() and hasattr(torch, "_grouped_mm"):
            # Single MoE layer grouped_mm vs reference exactness check
            h = torch.randn(34, cfg.hidden_size, device=device, dtype=torch.bfloat16)
            _, w, idx = m_ref.model.layers[0].mlp.gate(h)
            m_ref.config.moe_dispatch_mode = "reference"
            e_ref = m_ref.model.layers[0].mlp.experts(h, idx, w)
            m_ref.config.moe_dispatch_mode = "grouped_mm"
            e_gmm = m_ref.model.layers[0].mlp.experts(h, idx, w)
            assert (e_ref - e_gmm).abs().max().item() < 1e-2

    max_diff = (logits_ref - logits_sorted).abs().max().item()
    assert max_diff < 1e-4, f"Sorted vs reference MoE mismatch: {max_diff}"


@pytest.mark.parametrize("num_passes", [1, 2, 3, 4])
def test_configurable_loop_passes_fwd_bwd(num_passes: int) -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = get_preset_config("proxy_tiny", loop_num_passes=num_passes, use_hip_kernels=False)
    model = Inkling2LoopForCausalLM(cfg).to(device=device)
    cast_model_mixed_precision(model, torch.bfloat16)
    model.train()

    x = torch.randint(0, cfg.unpadded_vocab_size, (2, 24), device=device)
    out = model(x, labels=x)
    loss = out["loss"]
    assert torch.isfinite(loss)
    loss.backward()

    # Check shared loop layers and message gates received gradients when num_passes > 1
    loop_layer = model.model.layers[cfg.loop_layer_index_start]
    assert loop_layer.self_attn.q_proj.linear.weight.grad is not None
    if num_passes > 1:
        assert loop_layer.q_message_gate.down_proj.weight.grad is not None
        assert model.model.message_input.query.grad is not None
    else:
        assert loop_layer.q_message_gate.down_proj.weight.grad is None


def test_loop_aware_checkpointing_gradient_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("Requires GPU")
    cfg = get_preset_config("proxy_tiny", use_hip_kernels=False, loop_checkpointing=False)
    torch.manual_seed(0)
    m1 = Inkling2LoopForCausalLM(cfg).to("cuda:0")
    cast_model_mixed_precision(m1, torch.bfloat16)

    cfg_ckpt = get_preset_config("proxy_tiny", use_hip_kernels=False, loop_checkpointing=True)
    m2 = Inkling2LoopForCausalLM(cfg_ckpt).to("cuda:0")
    cast_model_mixed_precision(m2, torch.bfloat16)
    m2.load_state_dict(m1.state_dict())

    x = torch.randint(0, cfg.unpadded_vocab_size, (2, 32), device="cuda:0")
    loss1 = m1(x, labels=x)["loss"]
    loss1.backward()
    loss2 = m2(x, labels=x)["loss"]
    loss2.backward()

    assert torch.allclose(loss1, loss2, atol=1e-4, rtol=1e-4)
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        if p1.grad is not None:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-2, rtol=1e-2), f"Grad mismatch at {n1}"
