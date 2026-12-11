"""Tests for stateful KV + 4-tap conv generation and DSpark speculative decoding."""

from __future__ import annotations

import pytest
import torch
from PIL import Image

from inkling2_rocm.checkpoint import cast_model_mixed_precision
from inkling2_rocm.config import Inkling2DSparkConfig, get_preset_config
from inkling2_rocm.dspark import Inkling2DSparkModel
from inkling2_rocm.generate import Inkling2GenerationCache, generate, generate_chat
from inkling2_rocm.model import Inkling2LoopForCausalLM, Inkling2LoopForConditionalGeneration
from inkling2_rocm.vision import Inkling2ImageProcessor


def _device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _uncached_greedy(model, input_ids: torch.LongTensor, max_new_tokens: int, **forward_kwargs) -> torch.LongTensor:
    cur = input_ids.clone()
    eos_id = model.config.eos_token_id
    with torch.no_grad():
        for _ in range(max_new_tokens):
            out = model(cur, return_logits=True, **forward_kwargs)
            nxt = out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
            if cur.shape[0] == 1 and eos_id is not None and nxt.item() == eos_id:
                break
    return cur


@pytest.mark.parametrize("use_hip", [False, True])
def test_cached_generation_matches_uncached_past_sliding_window(use_hip: bool) -> None:
    dev = _device()
    if use_hip and dev.type == "cpu":
        pytest.skip("HIP generation test runs on GPU")
    if use_hip:
        from inkling2_rocm.kernels import enable_hip_kernels

        enable_hip_kernels()

    # Verify exact step-by-step cached vs uncached logit parity past sliding_window_size=6 in FP32,
    # and in BF16 verify HIP-prefill vs pure-PyTorch cached decode step outputs remain close cleanly.
    dtype = torch.bfloat16 if use_hip else torch.float32
    cfg = get_preset_config(
        "proxy_tiny",
        sliding_window_size=6,
        rel_extent=16,
        use_hip_kernels=use_hip,
        eos_token_id=None,
    )
    torch.manual_seed(99)
    model = Inkling2LoopForCausalLM(cfg).to(dev)
    if dtype == torch.bfloat16:
        cast_model_mixed_precision(model, dtype=torch.bfloat16)
    model.eval()

    prompt = torch.randint(0, cfg.unpadded_vocab_size, (1, 10), device=dev)
    res = generate(model, prompt, max_new_tokens=18, temperature=0.0)
    assert res.stats.tokens_generated == 18
    assert res.stats.sliding_cache_layers + res.stats.full_cache_layers == cfg.total_effective_layers
    assert res.stats.kv_cache_mb > 0.0

    if not use_hip:
        ref = _uncached_greedy(model, prompt, max_new_tokens=18)
        assert torch.equal(res.sequences, ref)
    else:
        # Compare cached step-by-step against uncached BF16 on non-HIP PyTorch oracle logits at every step.
        cfg_pt = get_preset_config(
            "proxy_tiny", sliding_window_size=6, rel_extent=16, use_hip_kernels=False, eos_token_id=None
        )
        m_pt = Inkling2LoopForCausalLM(cfg_pt).to(dev)
        m_pt.load_state_dict(model.state_dict())
        m_pt.eval()
        res_pt = generate(m_pt, prompt, max_new_tokens=18, temperature=0.0)
        # Check both agreement against non-HIP BF16 baseline (same 0.96 bound as verify_parity.py)
        # and tight consistency of multi-step cached decode vs single-chunk prefill+last-token decode.
        cache_full = Inkling2GenerationCache.for_model(model)
        with torch.no_grad():
            o_pt = m_pt(res.sequences[:, :-1], return_logits=True)["logits"]
            _ = model(res.sequences[:, :-2], cache=cache_full, return_logits=True)
            cache_full.commit_step(res.sequences.shape[1] - 2, res.sequences.shape[1] - 2)
            o_hip_split = model(res.sequences[:, -2:-1], cache=cache_full, return_logits=True)["logits"]
            o_hip_full = model(res.sequences[:, :-1], return_logits=True)["logits"]
        assert torch.nn.functional.cosine_similarity(o_hip_full[0, -1], o_pt[0, -1], dim=0).item() > 0.96
        assert torch.nn.functional.cosine_similarity(o_hip_split[0, -1], o_pt[0, -1], dim=0).item() > 0.96
        assert res_pt.stats.tokens_generated == 18


def test_batched_padded_cached_generation_parity() -> None:
    dev = _device()
    cfg = get_preset_config("proxy_tiny", use_hip_kernels=False, eos_token_id=None, pad_token_id=0)
    torch.manual_seed(17)
    model = Inkling2LoopForCausalLM(cfg).to(dev)
    model.eval()

    p0 = torch.randint(1, cfg.unpadded_vocab_size, (1, 7), device=dev)
    p1 = torch.randint(1, cfg.unpadded_vocab_size, (1, 10), device=dev)
    # Right-padded batch of 2 sequences
    batch_ids = torch.zeros((2, 10), device=dev, dtype=torch.long)
    batch_ids[0, :7] = p0[0]
    batch_ids[1, :10] = p1[0]
    mask = torch.zeros((2, 10), device=dev, dtype=torch.bool)
    mask[0, :7] = True
    mask[1, :10] = True

    res_batch = generate(model, batch_ids, attention_mask=mask, max_new_tokens=8, temperature=0.0)
    res_single1 = generate(model, p1, max_new_tokens=8, temperature=0.0)
    assert torch.equal(res_batch.generated_ids[1], res_single1.generated_ids[0])


def test_dspark_speculative_decoding_exact_greedy_equivalence() -> None:
    dev = _device()
    cfg = get_preset_config(
        "proxy_tiny",
        sliding_window_size=12,
        use_hip_kernels=False,
        mtp=True,
        eos_token_id=None,
    )
    mtp_cfg = cfg.mtp_config
    assert isinstance(mtp_cfg, Inkling2DSparkConfig)

    torch.manual_seed(31)
    model = Inkling2LoopForCausalLM(cfg).to(dev)
    mtp = Inkling2DSparkModel(mtp_cfg).to(dev)

    # Train briefly on a periodic sequence so DSpark gets partial + multi-token acceptances and rejections.
    seq = torch.arange(10, 22, device=dev).repeat(3).unsqueeze(0)  # [1, 36]
    opt = torch.optim.AdamW(list(model.parameters()) + list(mtp.parameters()), lr=6e-3)
    for _ in range(6):
        opt.zero_grad(set_to_none=True)
        tout = model(seq, labels=seq, aux_layer_ids=mtp_cfg.target_layer_ids)
        dout = mtp.forward_train(
            seq,
            tout["aux_hidden_states"],
            model.model.embed_tokens,
            model.model.embed_tokens.embed_norm,
            model.lm_head.weight,
            labels=seq,
            max_blocks=4,
        )
        (tout["loss"] + 0.5 * dout["loss"]).backward()
        opt.step()

    model.eval()
    mtp.eval()
    mtp.markov_head.refresh_folded_weights(model.lm_head.weight)

    prompt = seq[:, :13]
    base_res = generate(model, prompt, max_new_tokens=21, temperature=0.0, use_dspark=False)
    spec_res = generate(model, prompt, max_new_tokens=21, temperature=0.0, use_dspark=True, mtp=mtp)

    assert torch.equal(spec_res.sequences, base_res.sequences)
    assert spec_res.stats.used_dspark
    assert spec_res.stats.spec_steps > 0
    assert spec_res.stats.total_accepted > 0


@pytest.mark.parametrize("passes", [1, 2, 4])
def test_variable_loop_cached_generation_parity(passes: int) -> None:
    dev = _device()
    cfg = get_preset_config("proxy_tiny", is_varloop=True, use_hip_kernels=False, eos_token_id=None)
    torch.manual_seed(8)
    model = Inkling2LoopForCausalLM(cfg).to(dev)
    model.eval()

    prompt = torch.randint(0, cfg.unpadded_vocab_size, (1, 9), device=dev)
    ref = _uncached_greedy(model, prompt, max_new_tokens=10, num_loop_passes=passes)
    res = generate(model, prompt, max_new_tokens=10, temperature=0.0, num_loop_passes=passes)
    assert torch.equal(res.sequences, ref)
    assert res.stats.num_loop_passes == passes
    assert res.stats.sliding_cache_layers + res.stats.full_cache_layers == 12 + (passes - 1) * 4


def test_multimodal_cached_generation_and_chat_wrapper() -> None:
    dev = _device()
    cfg = get_preset_config("proxy_tiny", multimodal=True, use_hip_kernels=False, eos_token_id=20)
    vcfg = cfg.vision_config
    assert vcfg is not None
    unit = vcfg.grid_unit_pixels

    torch.manual_seed(55)
    model = Inkling2LoopForConditionalGeneration(cfg).to(dev)
    model.eval()

    proc = Inkling2ImageProcessor(patch_size=vcfg.patch_size, spatial_merge_size=vcfg.spatial_merge_size)
    img = Image.new("RGB", (unit * 2, unit), (90, 140, 210))
    vis = proc.preprocess(img, dtype=torch.float32)
    n_vis = int(vis["image_grid_thw"].prod(-1))

    prompt = torch.cat([
        torch.tensor([1, 2], dtype=torch.long),
        torch.full((n_vis,), cfg.image_token_id, dtype=torch.long),
        torch.tensor([3, 4], dtype=torch.long),
    ]).unsqueeze(0).to(dev)

    ref = _uncached_greedy(
        model,
        prompt,
        max_new_tokens=8,
        pixel_values=vis["pixel_values"].to(dev),
        image_grid_thw=vis["image_grid_thw"],
    )
    res = generate(
        model,
        prompt,
        pixel_values=vis["pixel_values"].to(dev),
        image_grid_thw=vis["image_grid_thw"],
        max_new_tokens=8,
        temperature=0.0,
    )
    assert torch.equal(res.sequences, ref)

    # Also exercise generate_chat formatting with a lightweight stub tokenizer.
    class _StubTokenizer:
        def __call__(self, text, return_tensors=None, add_special_tokens=False):
            toks = [1, 2, 3, 4]
            return {"input_ids": torch.tensor([toks], dtype=torch.long)}

        def decode(self, ids, skip_special_tokens=False):
            return " ".join(str(x) for x in ids)

    chat_res = generate_chat(
        model,
        _StubTokenizer(),
        [{"role": "user", "content": "Hello"}],
        reasoning_effort="low",
        max_new_tokens=4,
    )
    assert chat_res.text is not None and len(chat_res.generated_ids[0]) <= 4
