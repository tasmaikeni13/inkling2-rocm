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

"""Unit tests for NVFP4/MXFP8 quantization, dequantization, and STE QAT."""

from __future__ import annotations

import torch

from inkling2_rocm.checkpoint import (
    cast_model_mixed_precision,
    dequantize_mxfp8_experts,
    dequantize_nvfp4_experts,
    enable_qat,
    mxfp8_fake_quant_ste,
    nvfp4_fake_quant_ste,
    quantize_to_nvfp4,
)
from inkling2_rocm.config import get_preset_config
from inkling2_rocm.model import Inkling2LoopForCausalLM


def test_nvfp4_roundtrip_and_ste_grad() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(7)
    w = torch.randn(4, 32, 64, device=device, dtype=torch.bfloat16) * 0.05
    w_req = w.detach().clone().requires_grad_(True)

    packed, scale_fp8, amax, denom = quantize_to_nvfp4(w)
    assert packed.dtype == torch.uint8
    assert packed.shape == (4, 32, 32)
    assert scale_fp8.dtype == torch.float8_e4m3fn
    assert scale_fp8.shape == (4, 32, 4)

    dq = dequantize_nvfp4_experts(packed, scale_fp8, amax, denom, out_dtype=torch.bfloat16)
    rel_err = (dq.float() - w.float()).norm() / w.float().norm()
    assert rel_err < 0.25, f"NVFP4 reconstruction rel_err too high: {rel_err}"

    # Verify STE gradient passes straight through identically
    fq = nvfp4_fake_quant_ste(w_req)
    assert torch.allclose(fq, dq)
    grad_out = torch.randn_like(fq)
    fq.backward(grad_out)
    assert torch.allclose(w_req.grad, grad_out)


def test_mxfp8_ste_roundtrip_and_grad() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(11)
    w = torch.randn(4, 32, 64, device=device, dtype=torch.bfloat16) * 0.1
    w_req = w.detach().clone().requires_grad_(True)

    fq = mxfp8_fake_quant_ste(w_req)
    rel_err = (fq.float() - w.float()).norm() / w.float().norm()
    assert rel_err < 0.05, f"MXFP8 reconstruction rel_err too high: {rel_err}"

    grad_out = torch.randn_like(fq)
    fq.backward(grad_out)
    assert torch.allclose(w_req.grad, grad_out)


def test_dequantize_mxfp8_explicit_exponent() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    w_fp8 = torch.ones(2, 4, 64, device=device).to(torch.float8_e4m3fn)
    # scale=128 => 2^(128-127)=2.0; scale=126 => 2^(-1)=0.5
    scales = torch.tensor([[[128, 126]] * 4, [[127, 129]] * 4], dtype=torch.uint8, device=device)
    dq = dequantize_mxfp8_experts(w_fp8, scales, out_dtype=torch.float32)
    assert torch.allclose(dq[0, 0, :32], torch.full((32,), 2.0, device=device))
    assert torch.allclose(dq[0, 0, 32:], torch.full((32,), 0.5, device=device))
    assert torch.allclose(dq[1, 0, 32:], torch.full((32,), 4.0, device=device))


def test_enable_qat_training_step() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = get_preset_config("proxy_tiny", use_hip_kernels=False)
    model = Inkling2LoopForCausalLM(cfg).to(device=device)
    cast_model_mixed_precision(model, torch.bfloat16)
    enable_qat(model, qat_mode="mixed")
    model.train()

    x = torch.randint(0, cfg.unpadded_vocab_size, (2, 16), device=device)
    loss = model(x, labels=x)["loss"]
    loss.backward()
    assert model.model.layers[0].mlp.experts.gate_up_proj.grad is not None
    assert model.model.layers[-1].mlp.experts.down_proj.grad is not None
