"""Unit tests for DSpark / MTP drafting, DFlare mixing, folded head parity, and training."""

from __future__ import annotations

import pytest
import torch

from inkling2_rocm.checkpoint import cast_model_mixed_precision
from inkling2_rocm.config import Inkling2DSparkConfig, get_preset_config
from inkling2_rocm.dspark import (
    DraftRMSNorm,
    Inkling2DSparkModel,
    apply_neox_rope,
    compute_neox_rope,
)
from inkling2_rocm.model import Inkling2LoopForCausalLM


def _device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def test_neox_rope_and_rms_norm_invariants() -> None:
    pos = torch.tensor([[0, 1, 7]], dtype=torch.long)
    cos, sin = compute_neox_rope(pos, head_dim=32, rope_theta=1e6)
    x = torch.randn(1, 3, 4, 32)
    rot = apply_neox_rope(x, cos, sin)
    # Pos 0 is the identity transform and norms are preserved across positions.
    assert torch.allclose(rot[:, 0], x[:, 0], atol=1e-6)
    assert torch.allclose(rot.norm(dim=-1), x.norm(dim=-1), atol=1e-5)

    norm = DraftRMSNorm(32, eps=1e-6)
    y = norm(x.to(torch.float32))
    assert torch.allclose(y.pow(2).mean(dim=-1), torch.ones(1, 3, 4), atol=1e-4)


def test_aux_hidden_state_tapping_and_loop_checkpointing() -> None:
    dev = _device()
    cfg = get_preset_config("proxy_tiny", use_hip_kernels=False, loop_checkpointing=False)
    cfg_ckpt = get_preset_config("proxy_tiny", use_hip_kernels=False, loop_checkpointing=True)
    assert cfg.total_effective_layers == 20
    taps = [3, 6, 10, 15, 20]

    torch.manual_seed(7)
    m_ref = Inkling2LoopForCausalLM(cfg).to(dev)
    m_ckpt = Inkling2LoopForCausalLM(cfg_ckpt).to(dev)
    m_ckpt.load_state_dict(m_ref.state_dict())

    x = torch.randint(0, cfg.unpadded_vocab_size, (2, 16), device=dev)
    out_ref = m_ref(x, labels=x, aux_layer_ids=taps)
    out_ckpt = m_ckpt(x, labels=x, aux_layer_ids=taps)
    assert len(out_ref["aux_hidden_states"]) == len(taps)

    for a, b in zip(out_ref["aux_hidden_states"], out_ckpt["aux_hidden_states"]):
        assert tuple(a.shape) == (2, 16, cfg.hidden_size)
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)

    loss_ref = out_ref["loss"] + sum(t.pow(2).mean() for t in out_ref["aux_hidden_states"])
    loss_ckpt = out_ckpt["loss"] + sum(t.pow(2).mean() for t in out_ckpt["aux_hidden_states"])
    loss_ref.backward()
    loss_ckpt.backward()

    for name, p in m_ref.named_parameters():
        g_ref = p.grad
        g_ckpt = m_ckpt.get_parameter(name).grad
        assert g_ref is not None and g_ckpt is not None
        assert torch.allclose(g_ref, g_ckpt, atol=1e-4, rtol=1e-4), f"Grad mismatch in {name}"


def test_dspark_folded_vs_unfolded_and_incremental_kv_parity() -> None:
    dev = _device()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    cfg = get_preset_config("proxy_tiny", use_hip_kernels=False, mtp=True)
    mtp_cfg = cfg.mtp_config
    assert isinstance(mtp_cfg, Inkling2DSparkConfig)

    torch.manual_seed(3)
    target = Inkling2LoopForCausalLM(cfg).to(dev)
    mtp = Inkling2DSparkModel(mtp_cfg).to(dev)
    if dtype == torch.bfloat16:
        cast_model_mixed_precision(target, dtype=torch.bfloat16)
        mtp = mtp.to(dtype=torch.bfloat16)
    target.eval()
    mtp.eval()
    mtp.markov_head.refresh_folded_weights(target.lm_head.weight)

    full_ids = torch.randint(0, cfg.unpadded_vocab_size, (1, 18), device=dev)
    anchor = torch.randint(0, cfg.unpadded_vocab_size, (1,), device=dev)
    with torch.no_grad():
        aux = target(full_ids, aux_layer_ids=mtp_cfg.target_layer_ids)["aux_hidden_states"]
        pos_full = torch.arange(18, device=dev).unsqueeze(0)
        cache_full = mtp.precompute_context_kv(aux, pos_full)

        # Compare precompute on full sequence against precompute(0..12) + append(12..18).
        cache_inc = mtp.precompute_context_kv([a[:, :12] for a in aux], pos_full[:, :12])
        mtp.append_context_kv(cache_inc, [a[:, 12:] for a in aux], pos_full[:, 12:])
        for (kf, vf), (ki, vi) in zip(cache_full.layer_kv, cache_inc.layer_kv):
            assert torch.allclose(kf, ki, atol=1e-5, rtol=1e-5)
            assert torch.allclose(vf, vi, atol=1e-5, rtol=1e-5)

        toks_folded, logits_folded = mtp.propose(
            anchor,
            18,
            cache_full,
            embed_tokens=target.model.embed_tokens,
            embed_norm=target.model.embed_tokens.embed_norm,
            lm_head_weight=target.lm_head.weight,
            temperature=0.0,
        )
        # Verify unfolded (training math) produces matching step logits when eval-folded cache is invalidated.
        mtp.markov_head.invalidate_folded_cache()
        toks_unfolded, logits_unfolded = mtp.propose(
            anchor,
            18,
            cache_inc,
            embed_tokens=target.model.embed_tokens,
            embed_norm=target.model.embed_tokens.embed_norm,
            lm_head_weight=target.lm_head.weight,
            temperature=0.0,
        )
    tol = 5e-2 if dtype == torch.bfloat16 else 1e-5
    assert torch.equal(toks_folded, toks_unfolded)
    assert (logits_folded.float() - logits_unfolded.float()).abs().max().item() < tol


def test_dspark_joint_training_gradients_and_convergence() -> None:
    dev = _device()
    cfg = get_preset_config("proxy_tiny", use_hip_kernels=False, mtp=True)
    mtp_cfg = cfg.mtp_config
    assert isinstance(mtp_cfg, Inkling2DSparkConfig)

    torch.manual_seed(19)
    target = Inkling2LoopForCausalLM(cfg).to(dev)
    mtp = Inkling2DSparkModel(mtp_cfg).to(dev)

    # Periodic deterministic pattern so both target LM and DSpark quickly learn future block tokens.
    pattern = torch.arange(100, 108, device=dev)
    batch = pattern.repeat(4).unsqueeze(0).expand(2, -1)  # [2, 32]
    opt = torch.optim.AdamW(list(target.parameters()) + list(mtp.parameters()), lr=5e-3)

    losses = []
    for step in range(4):
        opt.zero_grad(set_to_none=True)
        t_out = target(batch, labels=batch, aux_layer_ids=mtp_cfg.target_layer_ids)
        d_out = mtp.forward_train(
            batch,
            t_out["aux_hidden_states"],
            embed_tokens=target.model.embed_tokens,
            embed_norm=target.model.embed_tokens.embed_norm,
            lm_head_weight=target.lm_head.weight,
            labels=batch,
            max_blocks=4,
        )
        total = t_out["loss"] + 0.5 * d_out["loss"]
        total.backward()
        if step == 0:
            # All DSpark components (DFlare, ctx K/V, block attn, Markov head) must get grads.
            checked = 0
            for name, param in mtp.named_parameters():
                if name == "markov_head.markov_w1.weight":
                    assert param.grad is not None  # sparse lookup rows receive non-None grad
                    checked += 1
                else:
                    assert param.grad is not None and torch.isfinite(param.grad).all(), f"Missing/bad grad on {name}"
                    checked += 1
            assert checked == sum(1 for _ in mtp.parameters())
        opt.step()
        losses.append(d_out["loss"].item())

    assert losses[-1] < losses[0], f"Expected DSpark training loss drop, got {losses}"
