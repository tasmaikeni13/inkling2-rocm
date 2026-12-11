"""Unit tests for Inkling-2 dynamic-resolution vision preprocessing, ViT, and multimodal integration."""

from __future__ import annotations

import math

import pytest
import torch
from PIL import Image, ImageDraw

from inkling2_rocm.checkpoint import _map_vision_key, cast_model_mixed_precision
from inkling2_rocm.config import Inkling2LoopConfig, Inkling2VisionConfig, get_preset_config
from inkling2_rocm.lora import MULTIMODAL_LORA_TARGETS, apply_lora, merge_lora
from inkling2_rocm.model import Inkling2LoopForConditionalGeneration
from inkling2_rocm.vision import (
    IMAGE_TOKEN,
    IMAGE_TOKEN_ID,
    Inkling2ImageProcessor,
    Inkling2VisionModel,
    Inkling2VisionRotaryEmbedding,
    compute_vision_position_interpolation,
    expand_image_token_ids,
    expand_image_tokens,
    format_chat_prompt,
)


def _device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def test_image_processor_aspect_ratios_alpha_and_bounds() -> None:
    proc = Inkling2ImageProcessor()

    rgb_wide = Image.new("RGB", (137, 43), color=(10, 128, 240))
    out_w = proc.preprocess(rgb_wide)
    assert out_w["image_grid_thw"].tolist() == [[1, 2, 4]]
    assert tuple(out_w["pixel_values"].shape) == (8, 40, 40, 3)
    # Valid top-left vs bottom-right -1.0 pre-rescale padding -> (-1/255 - 0.5)/0.5
    assert torch.allclose(
        out_w["pixel_values"][0, 0, 0],
        torch.tensor([10.0 / 127.5 - 1.0, 128.0 / 127.5 - 1.0, 240.0 / 127.5 - 1.0]),
        atol=1e-6,
    )
    assert torch.allclose(
        out_w["pixel_values"][-1, -1, -1],
        torch.full((3,), -1.0 - 2.0 / 255.0),
        atol=1e-6,
    )

    # RGBA 8x8 checkerboard compositing (tiles at x=0 and x=8 use shades 204 and 153)
    rgba = Image.new("RGBA", (24, 16), (200, 100, 50, 128))
    out_rgba = proc.preprocess(rgba)
    assert out_rgba["image_grid_thw"].tolist() == [[1, 1, 1]]
    p_even = out_rgba["pixel_values"][0, 0, 0]
    p_odd = out_rgba["pixel_values"][0, 0, 8]
    assert not torch.allclose(p_even, p_odd)

    # Bounded downscaling preserves aspect ratio while fitting max_side
    huge = Image.new("RGB", (1600, 800), color=(30, 60, 90))
    out_bounded = proc.preprocess(huge, max_side=320)
    assert out_bounded["image_grid_thw"].tolist() == [[1, 4, 8]]


def test_chat_template_and_image_token_expansion() -> None:
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": Image.new("RGB", (40, 40))},
                {"type": "text", "text": "Count boxes."},
            ],
        },
        {"role": "assistant", "reasoning_content": "Step 1", "content": "One box."},
    ]
    rendered = format_chat_prompt(msgs, reasoning_effort="medium")
    assert "Thinking effort level: 0.7" in rendered
    assert "<|content_image|>" + IMAGE_TOKEN + "<|end_message|>" in rendered
    assert "<|content_thinking|>Step 1<|end_message|>" in rendered
    assert rendered.endswith("<|content_model_end_sampling|>")

    none_rendered = format_chat_prompt(msgs[:1], reasoning_effort="none")
    assert "Thinking effort level: 0<" in none_rendered

    with pytest.raises(ValueError, match="reasoning_effort"):
        format_chat_prompt(msgs[:1], reasoning_effort=1.5)

    expanded = expand_image_tokens(rendered, [[1, 2, 3]])
    assert expanded.count(IMAGE_TOKEN) == 6

    ids_exp = expand_image_token_ids([10, IMAGE_TOKEN_ID, 11, IMAGE_TOKEN_ID, 12], [[1, 2, 2], [1, 1, 3]])
    assert ids_exp.tolist() == [10, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 11, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 12]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_vision_encoder_multi_aspect_fwd_bwd_and_checkpointing(dtype: torch.dtype) -> None:
    dev = _device()
    if dtype == torch.bfloat16 and dev.type == "cpu":
        pytest.skip("BF16 ViT gradient test runs on GPU")

    vcfg = Inkling2VisionConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=3,
        num_attention_heads=4,
        patch_size=10,
        spatial_merge_size=2,
        posemb_grid_size=8,
        projection_hidden_dim=192,
        text_hidden_size=256,
    )
    proc = Inkling2ImageProcessor(patch_size=10, spatial_merge_size=2)
    imgs = [Image.effect_noise((65, 35), 20.0).convert("RGB"), Image.effect_noise((35, 75), 30.0).convert("RGB")]
    batch = proc.preprocess(imgs, dtype=dtype)
    pix = batch["pixel_values"].to(dev)
    grid = batch["image_grid_thw"].to(dev)

    torch.manual_seed(0)
    vit = Inkling2VisionModel(vcfg, layer_checkpointing=False).to(device=dev, dtype=dtype)
    vit_ckpt = Inkling2VisionModel(vcfg, layer_checkpointing=True).to(device=dev, dtype=dtype)
    vit_ckpt.load_state_dict(vit.state_dict())

    out = vit(pix, grid)
    out_ckpt = vit_ckpt(pix, grid)
    expected_tokens = int(grid.prod(-1).sum())
    assert tuple(out["pooler_output"].shape) == (expected_tokens, vcfg.text_hidden_size)
    assert torch.allclose(out["pooler_output"], out_ckpt["pooler_output"], atol=1e-4, rtol=1e-4)

    loss = out["pooler_output"].float().pow(2).mean()
    loss.backward()
    loss_ckpt = out_ckpt["pooler_output"].float().pow(2).mean()
    loss_ckpt.backward()

    for name, param in vit.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad in {name}"
        ref_grad = vit_ckpt.get_parameter(name).grad
        assert ref_grad is not None
        assert torch.allclose(param.grad.float(), ref_grad.float(), atol=5e-3, rtol=5e-3)


def test_vision_axial_rope_and_interpolation_invariants() -> None:
    vcfg = Inkling2VisionConfig(hidden_size=64, num_attention_heads=4)
    rope = Inkling2VisionRotaryEmbedding(vcfg)
    pos = torch.tensor([[0, 0], [1, 2], [2, 1]], dtype=torch.long)
    cos, sin = rope(torch.zeros(3, 64), pos)
    assert tuple(cos.shape) == (3, vcfg.head_dim)
    # (0, 0) class token sits at zero angle -> cos=1, sin=0
    assert torch.allclose(cos[0], torch.ones(vcfg.head_dim))
    assert torch.allclose(sin[0], torch.zeros(vcfg.head_dim))
    # First half encodes width (col), second half encodes height (row): sin[1] and sin[2] swap halves.
    half = vcfg.head_dim // 2
    assert torch.allclose(sin[1, :half], sin[2, half:])
    assert torch.allclose(sin[1, half:], sin[2, :half])

    idx, weights = compute_vision_position_interpolation(
        torch.tensor([[1, 4, 6]]), num_grid_per_side=32, spatial_merge_size=2
    )
    assert tuple(idx.shape) == (24, 4)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(24), atol=1e-6)


def test_proxy_multimodal_freeze_and_lora() -> None:
    dev = _device()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    cfg = get_preset_config("proxy_tiny", multimodal=True, use_hip_kernels=False)
    vcfg = cfg.vision_config
    assert vcfg is not None
    unit = vcfg.grid_unit_pixels

    model = Inkling2LoopForConditionalGeneration(cfg).to(device=dev)
    if dtype == torch.bfloat16:
        cast_model_mixed_precision(model, dtype=torch.bfloat16)
    img = Image.new("RGB", (unit * 2 + 3, unit + 5), color=(110, 150, 210))
    proc = Inkling2ImageProcessor(patch_size=vcfg.patch_size, spatial_merge_size=vcfg.spatial_merge_size)
    vis = proc.preprocess(img, dtype=dtype)
    n_vis = int(vis["image_grid_thw"].prod(-1).sum())

    prefix = torch.tensor([1, 2, 3], dtype=torch.long)
    img_slots = torch.full((n_vis,), cfg.image_token_id, dtype=torch.long)
    suffix = torch.tensor([4, 5, 6, 7], dtype=torch.long)
    input_ids = torch.cat([prefix, img_slots, suffix]).unsqueeze(0).to(dev)
    labels = input_ids.clone()
    labels[:, : 3 + n_vis] = -100

    # 1. Freeze vision backbone + decoder, train only projector
    model.configure_trainable_components(
        freeze_vision_tower=True, freeze_projector=False, freeze_decoder=True
    )
    model.zero_grad(set_to_none=True)
    out = model(
        input_ids=input_ids,
        pixel_values=vis["pixel_values"].to(dev),
        image_grid_thw=vis["image_grid_thw"],
        labels=labels,
    )
    assert out["loss"] is not None and torch.isfinite(out["loss"])
    out["loss"].backward()

    for name, p in model.named_parameters():
        if name.startswith("model.vision_tower.merger."):
            assert p.requires_grad and p.grad is not None
        else:
            assert not p.requires_grad and p.grad is None

    # 2. Apply multimodal LoRA + keep projector unfrozen + confirm optimizer step + FP32 merge parity
    summary = apply_lora(
        model,
        rank=4,
        alpha=8.0,
        target_suffixes=MULTIMODAL_LORA_TARGETS,
        freeze_base=True,
        unfreeze_prefixes=("model.vision_tower.merger.",),
    )
    assert summary.adapted_layers > 0
    assert summary.trainable_params > 0

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    loss0 = None
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        step_loss = model(
            input_ids=input_ids,
            pixel_values=vis["pixel_values"].to(dev),
            image_grid_thw=vis["image_grid_thw"],
            labels=labels,
        )["loss"]
        if loss0 is None:
            loss0 = step_loss.item()
        step_loss.backward()
        opt.step()
    assert step_loss.item() < loss0

    # End-to-end full-model merge parity (checked in FP32 so discrete top-K routing never flips on 1-ULP rounding)
    fp32_model = Inkling2LoopForConditionalGeneration(cfg).to(device=dev)
    apply_lora(
        fp32_model,
        rank=4,
        alpha=8.0,
        target_suffixes=MULTIMODAL_LORA_TARGETS,
        freeze_base=True,
        unfreeze_prefixes=("model.vision_tower.merger.",),
    )
    with torch.no_grad():
        for name, p in fp32_model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.02)
    fp32_model.eval()
    vis_fp32 = proc.preprocess(img, dtype=torch.float32)
    with torch.no_grad():
        before = fp32_model(
            input_ids=input_ids,
            pixel_values=vis_fp32["pixel_values"].to(dev),
            image_grid_thw=vis_fp32["image_grid_thw"],
        )["logits"].clone()
        merged_count = merge_lora(fp32_model)
        assert merged_count == summary.adapted_layers
        after = fp32_model(
            input_ids=input_ids,
            pixel_values=vis_fp32["pixel_values"].to(dev),
            image_grid_thw=vis_fp32["image_grid_thw"],
        )["logits"]
    assert torch.allclose(before, after, atol=1e-4, rtol=1e-4)


def test_checkpoint_vision_key_mapping() -> None:
    expected = {
        "model.visual.backbone.embeddings.class_embedding": "model.vision_tower.embeddings.class_embedding",
        "model.visual.backbone.embeddings.cls_position_embedding": "model.vision_tower.embeddings.cls_position_embedding",
        "model.visual.backbone.embeddings.patch_embedding.weight": "model.vision_tower.embeddings.patch_embedding.weight",
        "model.visual.backbone.embeddings.position_embedding": "model.vision_tower.embeddings.position_embedding.weight",
        "model.visual.backbone.ln_pre.weight": "model.vision_tower.pre_layernorm.weight",
        "model.visual.backbone.layers.4.ln_1.bias": "model.vision_tower.layers.4.layernorm_before.bias",
        "model.visual.backbone.layers.4.ln_2.weight": "model.vision_tower.layers.4.layernorm_after.weight",
        "model.visual.backbone.layers.4.ls_1.gamma": "model.vision_tower.layers.4.lambda_1",
        "model.visual.backbone.layers.4.ls_2.gamma": "model.vision_tower.layers.4.lambda_2",
        "model.visual.backbone.layers.4.mlp.c_fc.weight": "model.vision_tower.layers.4.mlp.fc1.weight",
        "model.visual.backbone.layers.4.mlp.c_proj.bias": "model.vision_tower.layers.4.mlp.fc2.bias",
        "model.visual.backbone.layers.4.self_attn.q_proj.weight": "model.vision_tower.layers.4.self_attn.q_proj.weight",
        "model.visual.proj_in.weight": "model.vision_tower.merger.linear_1.weight",
        "model.visual.proj_out.weight": "model.vision_tower.merger.linear_2.weight",
    }
    for src, tgt in expected.items():
        assert _map_vision_key(src) == tgt
    assert _map_vision_key("model.llm.norm.weight") is None
