"""Tests for chunked softcapped linear cross-entropy, document-packed zero leakage, and varloop."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from inkling2_rocm.checkpoint import cast_model_mixed_precision
from inkling2_rocm.config import get_preset_config
from inkling2_rocm.loss import softcapped_linear_cross_entropy
from inkling2_rocm.model import Inkling2LoopForCausalLM, Inkling2LoopForConditionalGeneration
from inkling2_rocm.vision import Inkling2ImageProcessor


def _device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("train_weight", [True, False])
def test_chunked_softcap_ce_exact_fwd_bwd(dtype: torch.dtype, train_weight: bool) -> None:
    dev = _device()
    if dtype == torch.bfloat16 and dev.type == "cpu":
        pytest.skip("BF16 CE test runs on GPU")

    torch.manual_seed(42)
    bsz, seq_len, hidden, vocab = 2, 19, 64, 157
    x = torch.randn(bsz, seq_len, hidden, device=dev, dtype=dtype, requires_grad=True)
    w = torch.randn(vocab, hidden, device=dev, dtype=dtype, requires_grad=train_weight)
    labels = torch.randint(0, vocab, (bsz, seq_len), device=dev)
    labels[0, :5] = -100
    labels[1, -3:] = -100

    # Eager reference
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(train_weight)
    raw = F.linear(x_ref[..., :-1, :], w_ref).float()
    logits = 30.0 * torch.tanh(raw / 30.0)
    loss_ref = F.cross_entropy(logits.reshape(-1, vocab), labels[..., 1:].reshape(-1), ignore_index=-100)
    loss_ref.backward()

    # Chunked loss with small non-aligned chunk_size=7
    loss_chunked = softcapped_linear_cross_entropy(
        x, w, labels, softcap=30.0, chunk_size=7
    )
    loss_chunked.backward()

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    assert torch.allclose(loss_chunked, loss_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(x.grad.float(), x_ref.grad.float(), atol=tol, rtol=tol)
    if train_weight:
        assert w.grad is not None and w_ref.grad is not None
        assert torch.allclose(w.grad.float(), w_ref.grad.float(), atol=tol, rtol=tol)
    else:
        assert w.grad is None

    # All-masked edge case returns zero with zero grads and no NaNs
    all_masked = torch.full_like(labels, -100)
    x.grad = None
    loss_empty = softcapped_linear_cross_entropy(x, w, all_masked, softcap=30.0, chunk_size=7)
    loss_empty.backward()
    assert loss_empty.item() == 0.0
    assert torch.isfinite(x.grad).all() and x.grad.abs().max().item() == 0.0


def test_packed_sequences_zero_leakage_fwd_and_bwd() -> None:
    dev = _device()
    cfg = get_preset_config("proxy_tiny", use_hip_kernels=False, use_chunked_loss=False)
    torch.manual_seed(123)
    model = Inkling2LoopForCausalLM(cfg).to(dev)
    model.eval()

    # Two independent documents with different lengths
    doc0_a = torch.randint(0, cfg.unpadded_vocab_size, (1, 9), device=dev)
    doc0_b = torch.randint(0, cfg.unpadded_vocab_size, (1, 9), device=dev)
    doc1 = torch.randint(0, cfg.unpadded_vocab_size, (1, 11), device=dev)
    pad = torch.zeros((1, 3), dtype=torch.long, device=dev)

    packed_a = torch.cat([doc0_a, doc1, pad], dim=1)
    packed_b = torch.cat([doc0_b, doc1, pad], dim=1)
    cu = torch.tensor([0, 9, 20], dtype=torch.long, device=dev)
    doc_ids = torch.tensor(
        [[0] * 9 + [1] * 11 + [-1] * 3], dtype=torch.long, device=dev
    )

    with torch.no_grad():
        logits_unpacked_1 = model(doc1)["logits"][0]
        logits_packed_a = model(packed_a, cu_seqlens=cu)["logits"][0, 9:20]
        logits_packed_b = model(packed_b, document_ids=doc_ids)["logits"][0, 9:20]

    assert torch.allclose(logits_packed_a, logits_unpacked_1, atol=1e-4, rtol=1e-4)
    assert torch.allclose(logits_packed_b, logits_unpacked_1, atol=1e-4, rtol=1e-4)

    # Now check backward parameter gradient equivalence: packed loss equals token-weighted average of unpacked losses
    model.train()
    m_packed = Inkling2LoopForCausalLM(cfg).to(dev)
    m_packed.load_state_dict(model.state_dict())
    m_packed.train()

    packed_in = torch.cat([doc0_a, doc1], dim=1)  # len = 20, no padding
    cu_2 = torch.tensor([0, 9, 20], dtype=torch.long, device=dev)
    out_p = m_packed(packed_in, labels=packed_in, cu_seqlens=cu_2)
    # 8 predicted tokens in doc0 + 10 predicted tokens in doc1 = 18 valid next-token targets
    out_p["loss"].backward()

    model.zero_grad(set_to_none=True)
    l0 = model(doc0_a, labels=doc0_a)["loss"]
    l1 = model(doc1, labels=doc1)["loss"]
    weighted_loss = (8.0 * l0 + 10.0 * l1) / 18.0
    weighted_loss.backward()

    assert torch.allclose(out_p["loss"], weighted_loss, atol=1e-5, rtol=1e-5)
    for name, p in model.named_parameters():
        gp = m_packed.get_parameter(name).grad
        assert p.grad is not None and gp is not None
        assert torch.allclose(gp, p.grad, atol=1e-4, rtol=1e-4), f"Packed grad leak/mismatch in {name}"


def test_multimodal_packed_and_chunked_loss() -> None:
    dev = _device()
    cfg = get_preset_config("proxy_tiny", multimodal=True, use_hip_kernels=False, use_chunked_loss=True, loss_chunk_size=11)
    vcfg = cfg.vision_config
    assert vcfg is not None
    unit = vcfg.grid_unit_pixels

    model = Inkling2LoopForConditionalGeneration(cfg).to(dev)
    proc = Inkling2ImageProcessor(patch_size=vcfg.patch_size, spatial_merge_size=vcfg.spatial_merge_size)
    im1 = Image.new("RGB", (unit, unit), (100, 40, 200))
    im2 = Image.new("RGB", (unit * 2, unit), (30, 180, 90))
    vis1 = proc.preprocess(im1, dtype=torch.float32)
    vis2 = proc.preprocess(im2, dtype=torch.float32)
    n1, n2 = int(vis1["image_grid_thw"].prod(-1)), int(vis2["image_grid_thw"].prod(-1))

    seg1 = torch.cat([
        torch.tensor([1, 2], dtype=torch.long),
        torch.full((n1,), cfg.image_token_id, dtype=torch.long),
        torch.tensor([3, 4, 5], dtype=torch.long),
    ])
    seg2 = torch.cat([
        torch.tensor([6, 7], dtype=torch.long),
        torch.full((n2,), cfg.image_token_id, dtype=torch.long),
        torch.tensor([8, 9, 10], dtype=torch.long),
    ])

    vis_both = proc.preprocess([im1, im2], dtype=torch.float32)
    packed = torch.cat([seg1, seg2]).unsqueeze(0).to(dev)
    cu = torch.tensor([0, len(seg1), len(seg1) + len(seg2)], dtype=torch.long, device=dev)

    model.eval()
    with torch.no_grad():
        logits_2_unpacked = model(
            seg2.unsqueeze(0).to(dev),
            pixel_values=vis2["pixel_values"].to(dev),
            image_grid_thw=vis2["image_grid_thw"],
            return_logits=True,
        )["logits"][0]
        logits_packed = model(
            packed,
            pixel_values=vis_both["pixel_values"].to(dev),
            image_grid_thw=vis_both["image_grid_thw"],
            cu_seqlens=cu,
            return_logits=True,
        )["logits"][0, len(seg1) :]
    assert torch.allclose(logits_packed, logits_2_unpacked, atol=1e-4, rtol=1e-4)

    model.train()
    model.zero_grad(set_to_none=True)
    train_out = model(
        packed,
        pixel_values=vis_both["pixel_values"].to(dev),
        image_grid_thw=vis_both["image_grid_thw"],
        labels=packed,
        cu_seqlens=cu,
    )
    assert train_out["logits"] is None
    assert torch.isfinite(train_out["loss"])
    train_out["loss"].backward()


@pytest.mark.parametrize("passes", [1, 2, 3, 5])
def test_variable_loop_dynamic_pass_counts(passes: int) -> None:
    dev = _device()
    cfg_fixed = get_preset_config(
        "proxy_tiny", loop_num_passes=passes, is_varloop=True, use_hip_kernels=False
    )
    cfg_base = get_preset_config(
        "proxy_tiny", loop_num_passes=3, is_varloop=True, use_hip_kernels=False
    )
    torch.manual_seed(5)
    m_fixed = Inkling2LoopForCausalLM(cfg_fixed).to(dev)
    m_dyn = Inkling2LoopForCausalLM(cfg_base).to(dev)
    m_dyn.load_state_dict(m_fixed.state_dict())

    x = torch.randint(0, cfg_base.unpadded_vocab_size, (2, 16), device=dev)
    m_fixed.eval(); m_dyn.eval()
    with torch.no_grad():
        y_fixed = m_fixed(x)["logits"]
        y_dyn = m_dyn(x, num_loop_passes=passes)["logits"]
    assert torch.allclose(y_fixed, y_dyn, atol=1e-5, rtol=1e-5)

    m_fixed.train(); m_dyn.train()
    l_f = m_fixed(x, labels=x)["loss"]
    l_d = m_dyn(x, labels=x, num_loop_passes=passes)["loss"]
    l_f.backward(); l_d.backward()
    for name, p in m_fixed.named_parameters():
        gd = m_dyn.get_parameter(name).grad
        if p.grad is None:
            assert gd is None, f"Unexpected non-None grad in {name} at passes={passes}"
        else:
            assert gd is not None
            assert torch.allclose(p.grad, gd, atol=1e-4, rtol=1e-4)
