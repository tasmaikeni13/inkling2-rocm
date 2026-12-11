"""Native multimodal vision pipeline for Inkling-2-Mini and dynamic-resolution training."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from .config import Inkling2VisionConfig

IMAGE_TOKEN = "<|unused_200054|>"
IMAGE_MARKER = "<|content_image|>"
IMAGE_TOKEN_ID = 200054
IMAGE_MARKER_ID = 200005

_EFFORT_MAP: dict[str, float] = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
}
_ROLE_TOKENS: dict[str, str] = {
    "user": "<|message_user|>",
    "assistant": "<|message_model|>",
    "system": "<|message_system|>",
    "tool": "<|message_tool|>",
}


def _resolve_reasoning_effort(reasoning_effort: str | float | int | None) -> float:
    if reasoning_effort is None:
        return 0.9
    if isinstance(reasoning_effort, str):
        key = reasoning_effort.strip()
        if key not in _EFFORT_MAP:
            raise ValueError(f"Unknown reasoning_effort: {reasoning_effort!r}")
        num = _EFFORT_MAP[key]
    else:
        num = float(reasoning_effort)
    if num < 0.0 or num > 0.99:
        raise ValueError(f"reasoning_effort must be in [0.0, 0.99], got {num}")
    return num


def _emit_thinking_effort(reasoning_effort: str | float | int | None) -> str:
    num = _resolve_reasoning_effort(reasoning_effort)
    num_str = "0" if num == 0.0 else str(num)
    return f"<|message_system|><|content_text|>Thinking effort level: {num_str}<|end_message|>"


def format_chat_prompt(
    messages: Sequence[dict[str, Any]],
    *,
    reasoning_effort: str | float | int | None = "high",
    tools: Sequence[dict[str, Any]] | None = None,
    image_token: str = IMAGE_TOKEN,
) -> str:
    """Format multi-turn text/image/tool conversations using the Inkling-2 chat template."""
    out: list[str] = []
    if tools:
        specs = []
        for tool in tools:
            fn = tool.get("function", tool)
            specs.append(
                {
                    "description": fn.get("description") or "",
                    "name": fn["name"],
                    "parameters": fn.get("parameters") or {},
                    "type": tool.get("type") or "function",
                }
            )
        out.append(
            "<|message_system|>tool_declare<|content_xml|>"
            + json.dumps(specs, sort_keys=True, separators=(",", ":"))
            + "<|end_message|>"
        )

    effort_emitted = False
    for message in messages:
        role = message["role"]
        if role not in _ROLE_TOKENS:
            raise ValueError(f"Unknown message role: {role!r}")
        if not effort_emitted and role != "system":
            out.append(_emit_thinking_effort(reasoning_effort))
            effort_emitted = True

        header = _ROLE_TOKENS[role]
        if role == "tool":
            if message.get("name"):
                header += str(message["name"])
            elif message.get("tool_call_id"):
                tc_id = message["tool_call_id"]
                for prev in messages:
                    if prev.get("role") == "assistant" and prev.get("tool_calls"):
                        for tc in prev["tool_calls"]:
                            if tc.get("id") == tc_id and tc.get("function", {}).get("name"):
                                header += str(tc["function"]["name"])
        elif role == "assistant" and message.get("name"):
            header += str(message["name"])

        parts_out: list[str] = []
        if role == "assistant" and message.get("reasoning_content"):
            parts_out.append(f"{header}<|content_thinking|>{message['reasoning_content']}<|end_message|>")

        content = message.get("content")
        has_rich_assistant = role == "assistant" and bool(
            message.get("tool_calls") or message.get("reasoning_content")
        )
        if isinstance(content, str):
            if content or not has_rich_assistant:
                parts_out.append(f"{header}<|content_text|>{content}<|end_message|>")
        elif content:
            for part in content:
                if isinstance(part, str):
                    parts_out.append(f"{header}<|content_text|>{part}<|end_message|>")
                else:
                    ptype = part.get("type")
                    if ptype is None or ptype in ("text", "input_text"):
                        text_part = part.get("text") if isinstance(part.get("text"), str) else ""
                        parts_out.append(f"{header}<|content_text|>{text_part}<|end_message|>")
                    elif ptype in ("image", "input_image", "image_url"):
                        if role not in ("user", "tool"):
                            raise ValueError("Image content is only supported for user and tool messages")
                        parts_out.append(f"{header}{IMAGE_MARKER}{image_token}<|end_message|>")
                    elif ptype in ("audio", "input_audio", "audio_url"):
                        raise ValueError("Inkling 2 does not accept audio input")
                    else:
                        raise ValueError(f"Unsupported content part type: {ptype!r}")

        if role == "assistant" and message.get("tool_calls"):
            for tc in message["tool_calls"]:
                fn = tc["function"]
                fn_name = fn.get("name")
                if not isinstance(fn_name, str):
                    raise ValueError("tool call function name must be a string")
                if message.get("name") and message["name"] != fn_name:
                    raise ValueError(f"assistant name {message['name']} does not match tool call {fn_name}")
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    raise ValueError("tool call arguments must be a mapping, not a JSON string")
                if not isinstance(args, dict):
                    raise ValueError("tool call arguments must be a mapping")
                args_json = "{" + ",".join(
                    f"{json.dumps(k)}:{json.dumps(v, separators=(',', ':'))}"
                    for k, v in sorted(args.items())
                ) + "}"
                parts_out.append(
                    f"<|message_model|>{fn_name}<|content_invoke_tool_json|>"
                    f"{{\"name\":{json.dumps(fn_name, separators=(',', ':'))},\"args\":{args_json}}}"
                    f"<|end_message|>"
                )

        if role == "assistant":
            parts_out.append("<|content_model_end_sampling|>")
        out.append("".join(parts_out))

    if not effort_emitted:
        out.append(_emit_thinking_effort(reasoning_effort))
    return "".join(out)


def extract_images_from_messages(messages: Sequence[dict[str, Any]]) -> list[Any]:
    """Collect image payloads in chat order from structured messages."""
    images: list[Any] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, (list, tuple)):
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype in ("image", "input_image", "image_url"):
                    img = part.get("image")
                    if img is None:
                        url_field = part.get("image_url")
                        img = url_field.get("url") if isinstance(url_field, dict) else url_field
                    if img is None:
                        raise ValueError("Image message part missing 'image' or 'image_url' field")
                    images.append(img)
    return images


def expand_image_tokens(
    text: str,
    image_grid_thw: torch.Tensor | Sequence[Sequence[int]],
    image_token: str = IMAGE_TOKEN,
) -> str:
    """Replace each image placeholder occurrence with `t * rows * cols` tokens."""
    grids = image_grid_thw.tolist() if isinstance(image_grid_thw, torch.Tensor) else list(image_grid_thw)
    count = text.count(image_token)
    if count != len(grids):
        raise ValueError(f"Expected {count} image grid entries to match {image_token!r}, got {len(grids)}")
    if count == 0:
        return text
    segments = text.split(image_token)
    rebuilt = [segments[0]]
    for idx, (t, rows, cols) in enumerate(grids):
        rebuilt.append(image_token * int(t * rows * cols))
        rebuilt.append(segments[idx + 1])
    return "".join(rebuilt)


def expand_image_token_ids(
    input_ids: Sequence[int] | torch.Tensor,
    image_grid_thw: torch.Tensor | Sequence[Sequence[int]],
    image_token_id: int = IMAGE_TOKEN_ID,
) -> torch.LongTensor:
    """Expand single `image_token_id` placeholders inside a 1D sequence into grid counts."""
    ids = input_ids.tolist() if isinstance(input_ids, torch.Tensor) else list(input_ids)
    grids = image_grid_thw.tolist() if isinstance(image_grid_thw, torch.Tensor) else list(image_grid_thw)
    expanded: list[int] = []
    grid_idx = 0
    for tok in ids:
        if tok == image_token_id:
            if grid_idx >= len(grids):
                raise ValueError("More image token IDs in input_ids than entries in image_grid_thw")
            t, rows, cols = grids[grid_idx]
            expanded.extend([image_token_id] * int(t * rows * cols))
            grid_idx += 1
        else:
            expanded.append(int(tok))
    if grid_idx != len(grids):
        raise ValueError(f"Unused image_grid_thw entries: consumed {grid_idx} of {len(grids)}")
    return torch.tensor(expanded, dtype=torch.long)


@dataclass
class ImagePreprocessOutput:
    """Dynamic-resolution vision inputs matching `Inkling2VisionModel.forward`."""

    pixel_values: torch.Tensor
    image_grid_thw: torch.LongTensor


class Inkling2ImageProcessor:
    """Dynamic-resolution Inkling-2 image processor with exact checkerboard alpha compositing.

    Matches Hugging Face `Inkling2ImageProcessor` byte-for-byte on raw images: RGBA images are
    composited onto an 8x8 gray checkerboard, padded bottom/right with `-1.0` on the `[0, 255]`
    scale to a multiple of `grid_unit = patch_size * spatial_merge_size`, rescaled by `1/255`,
    normalized with mean/std `0.5`, and tiled into `[total_tokens, grid_unit, grid_unit, 3]`.
    Optional `min_side`, `max_side`, or `max_pixels` enable aspect-preserving bounded resizing.
    """

    def __init__(
        self,
        patch_size: int = 20,
        spatial_merge_size: int = 2,
        image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        image_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
        rescale_factor: float = 1.0 / 255.0,
        min_side: int | None = None,
        max_side: int | None = None,
        max_pixels: int | None = None,
    ) -> None:
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.grid_unit = patch_size * spatial_merge_size
        self.image_mean = tuple(float(x) for x in image_mean)
        self.image_std = tuple(float(x) for x in image_std)
        self.rescale_factor = float(rescale_factor)
        self.min_side = min_side
        self.max_side = max_side
        self.max_pixels = max_pixels

    def _to_rgb_chw_uint8(self, image: Image.Image | np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(image, Image.Image):
            if image.has_transparency_data or image.mode in ("RGBA", "LA", "PA"):
                rgba_pil = image.convert("RGBA")
                arr = np.asarray(rgba_pil, dtype=np.uint8)
                t = torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()
            else:
                rgb_pil = image.convert("RGB")
                arr = np.asarray(rgb_pil, dtype=np.uint8)
                return torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()
        elif isinstance(image, np.ndarray):
            arr = np.ascontiguousarray(image)
            t = torch.from_numpy(arr)
            if t.ndim == 2:
                t = t.unsqueeze(0).expand(3, -1, -1).contiguous()
            elif t.ndim == 3 and t.shape[-1] in (1, 3, 4) and t.shape[0] not in (1, 3, 4):
                t = t.permute(2, 0, 1).contiguous()
        elif isinstance(image, torch.Tensor):
            t = image.detach()
            if t.ndim == 2:
                t = t.unsqueeze(0).expand(3, -1, -1).contiguous()
            elif t.ndim == 3 and t.shape[-1] in (1, 3, 4) and t.shape[0] not in (1, 3, 4):
                t = t.permute(2, 0, 1).contiguous()
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        if t.shape[0] == 1:
            return t.expand(3, -1, -1).contiguous()
        if t.shape[0] == 4:
            height, width = t.shape[1], t.shape[2]
            rows = torch.arange(height, device=t.device)[:, None] // 8
            cols = torch.arange(width, device=t.device)[None, :] // 8
            background = torch.where((rows + cols) % 2 == 0, 204, 153)
            rgba = t.to(torch.int32)
            alpha = rgba[3:4]
            return ((rgba[:3] * alpha + background * (255 - alpha) + 127) // 255).to(torch.uint8)
        if t.shape[0] != 3:
            raise ValueError(f"Expected 1, 3, or 4 image channels, got shape {tuple(t.shape)}")
        return t

    def _maybe_resize_bounds(
        self,
        img_chw: torch.Tensor,
        *,
        min_side: int | None,
        max_side: int | None,
        max_pixels: int | None,
    ) -> torch.Tensor:
        _, height, width = img_chw.shape
        scale = 1.0
        if min_side is not None and min(height, width) < min_side:
            scale = max(scale, float(min_side) / float(min(height, width)))
        if max_side is not None and max(height, width) * scale > max_side:
            scale = min(scale, float(max_side) / float(max(height, width)))
        if max_pixels is not None and (height * scale) * (width * scale) > max_pixels:
            scale = min(scale, math.sqrt(float(max_pixels) / float(height * width)))
        if abs(scale - 1.0) < 1e-6:
            return img_chw
        new_h = max(1, int(round(height * scale)))
        new_w = max(1, int(round(width * scale)))
        resized = F.interpolate(
            img_chw.unsqueeze(0).float(),
            size=(new_h, new_w),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        return resized.squeeze(0).clamp(0.0, 255.0)

    def preprocess(
        self,
        images: Image.Image | np.ndarray | torch.Tensor | Sequence[Any],
        *,
        min_side: int | None = None,
        max_side: int | None = None,
        max_pixels: int | None = None,
        dtype: torch.dtype = torch.float32,
        return_dict: bool = True,
    ) -> dict[str, torch.Tensor] | ImagePreprocessOutput:
        """Tile a single image or list of arbitrary-aspect-ratio images into Inkling-2 patches."""
        if isinstance(images, (Image.Image, np.ndarray, torch.Tensor)):
            image_list: list[Any] = [images]
        else:
            image_list = list(images)
        if not image_list:
            raise ValueError("images must be non-empty")

        eff_min = self.min_side if min_side is None else min_side
        eff_max = self.max_side if max_side is None else max_side
        eff_pixels = self.max_pixels if max_pixels is None else max_pixels

        patches_list: list[torch.Tensor] = []
        grid_thw_list: list[list[int]] = []
        unit = self.grid_unit
        mean = torch.tensor(self.image_mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(self.image_std, dtype=torch.float32).view(3, 1, 1)

        for raw_img in image_list:
            img = self._to_rgb_chw_uint8(raw_img)
            img = self._maybe_resize_bounds(
                img, min_side=eff_min, max_side=eff_max, max_pixels=eff_pixels
            ).float()
            channels, height, width = img.shape
            rows = math.ceil(height / unit)
            cols = math.ceil(width / unit)
            pad_h = rows * unit - height
            pad_w = cols * unit - width
            if pad_h > 0 or pad_w > 0:
                img = F.pad(img, (0, pad_w, 0, pad_h), value=-1.0)
            img = (img * self.rescale_factor - mean.to(img.device)) / std.to(img.device)
            tiled = img.reshape(channels, rows, unit, cols, unit).permute(1, 3, 2, 4, 0)
            patches_list.append(tiled.reshape(rows * cols, unit, unit, channels).to(dtype))
            grid_thw_list.append([1, rows, cols])

        pixel_values = torch.cat(patches_list, dim=0)
        image_grid_thw = torch.tensor(grid_thw_list, dtype=torch.long)
        if return_dict:
            return {"pixel_values": pixel_values, "image_grid_thw": image_grid_thw}
        return ImagePreprocessOutput(pixel_values=pixel_values, image_grid_thw=image_grid_thw)


class Inkling2MultimodalProcessor:
    """Combined chat template, dynamic image processor, and tokenizer helper."""

    def __init__(
        self,
        tokenizer: Any,
        image_processor: Inkling2ImageProcessor | None = None,
        image_token: str = IMAGE_TOKEN,
    ) -> None:
        self.tokenizer = tokenizer
        self.image_processor = image_processor or Inkling2ImageProcessor()
        self.image_token = image_token
        self.image_token_id = int(tokenizer.convert_tokens_to_ids(image_token))

    def prepare_messages(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        reasoning_effort: str | float | int | None = "high",
        tools: Sequence[dict[str, Any]] | None = None,
        images: Sequence[Any] | None = None,
        dtype: torch.dtype = torch.float32,
        return_tensors: str = "pt",
    ) -> dict[str, Any]:
        """Render chat prompt, preprocess extracted images, and expand image token slots."""
        prompt = format_chat_prompt(
            messages,
            reasoning_effort=reasoning_effort,
            tools=tools,
            image_token=self.image_token,
        )
        extracted = list(images) if images is not None else extract_images_from_messages(messages)
        if extracted:
            vision_inputs = self.image_processor.preprocess(extracted, dtype=dtype, return_dict=True)
            prompt = expand_image_tokens(prompt, vision_inputs["image_grid_thw"], image_token=self.image_token)
        else:
            vision_inputs = {}

        encoded = self.tokenizer(prompt, return_tensors=return_tensors, add_special_tokens=False)
        out: dict[str, Any] = dict(encoded)
        out.update(vision_inputs)
        return out


def _interp_axis_taps_and_weights(
    index: torch.Tensor,
    size: torch.Tensor,
    side: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinear half-pixel (`align_corners=False`, border clamping) 1D interpolation taps/weights."""
    src = (index.float() + 0.5) * float(side) / size.float() - 0.5
    floor = torch.floor(src)
    offsets = torch.arange(0, 2, device=index.device)
    taps = (floor.long()[:, None] + offsets).clamp(0, side - 1)
    weights = (1.0 - (src[:, None] - floor[:, None] - offsets).abs()).clamp(min=0.0)
    return taps, weights


def compute_vision_position_interpolation(
    patch_grid_thw: torch.Tensor,
    num_grid_per_side: int,
    spatial_merge_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute bilinear `[total_patches, 4]` gather indices/weights in spatial-merge-block order."""
    device = patch_grid_thw.device
    counts = patch_grid_thw[:, 0] * patch_grid_thw[:, 1] * patch_grid_thw[:, 2]
    heights = torch.repeat_interleave(patch_grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(patch_grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(int(counts.sum()), device=device) - starts) % (heights * widths)

    merge = spatial_merge_size
    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col

    h_taps, h_weights = _interp_axis_taps_and_weights(row, heights, num_grid_per_side)
    w_taps, w_weights = _interp_axis_taps_and_weights(col, widths, num_grid_per_side)
    indices = (h_taps[:, :, None] * num_grid_per_side + w_taps[:, None, :]).reshape(-1, 4)
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, 4)
    return indices, weights


def compute_vision_position_ids(
    patch_grid_thw: torch.Tensor,
    spatial_merge_size: int,
) -> torch.Tensor:
    """Compute `(row, col)` 0-indexed coordinates in `m x m` spatial-merge-block order."""
    device = patch_grid_thw.device
    coords: list[torch.Tensor] = []
    for t, h, w in patch_grid_thw.tolist():
        h_pos, w_pos = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        block_shape = (h // spatial_merge_size, spatial_merge_size, w // spatial_merge_size, spatial_merge_size)
        h_pos = h_pos.reshape(block_shape).transpose(1, 2).flatten()
        w_pos = w_pos.reshape(block_shape).transpose(1, 2).flatten()
        coords.append(torch.stack([h_pos, w_pos], dim=-1).repeat(t, 1))
    return torch.cat(coords, dim=0)


class Inkling2VisionRotaryEmbedding(nn.Module):
    """Axial 2D RoPE with width frequencies before height frequencies and pairwise interleaving."""

    def __init__(self, config: Inkling2VisionConfig) -> None:
        super().__init__()
        self.config = config
        self.rope_theta = float(config.rope_theta)
        self.spatial_dim = config.head_dim // 2

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.spatial_dim, 2, device=hidden_states.device, dtype=torch.float32)
                / self.spatial_dim
            )
        )
        freqs = position_ids[..., None].float() * inv_freq
        cos = freqs.cos()
        sin = freqs.sin()
        # Width first, height second, each repeated for interleaved (x1, x2) rotation pairs.
        cos_w, cos_h = cos[:, 1], cos[:, 0]
        sin_w, sin_h = sin[:, 1], sin[:, 0]
        cos_out = torch.cat([cos_w, cos_h], dim=-1).repeat_interleave(2, dim=-1)
        sin_out = torch.cat([sin_w, sin_h], dim=-1).repeat_interleave(2, dim=-1)
        return cos_out, sin_out


def rotate_pairwise(x: torch.Tensor) -> torch.Tensor:
    """Rotate interleaved channel pairs `(x1, x2)` to `(-x2, x1)`."""
    x_pair = x.view(*x.shape[:-1], -1, 2)
    x1, x2 = x_pair.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 2D axial rotary embeddings to `[N, H, D]` Q/K tensors in FP32."""
    orig_q_dtype, orig_k_dtype = q.dtype, k.dtype
    cos_u = cos.unsqueeze(-2).float()
    sin_u = sin.unsqueeze(-2).float()
    q_f, k_f = q.float(), k.float()
    q_out = (q_f * cos_u) + (rotate_pairwise(q_f) * sin_u)
    k_out = (k_f * cos_u) + (rotate_pairwise(k_f) * sin_u)
    return q_out.to(orig_q_dtype), k_out.to(orig_k_dtype)


class Inkling2VisionEmbeddings(nn.Module):
    """Native-resolution patching, interpolated 2D position embeddings, and `[CLS]` prepend."""

    def __init__(self, config: Inkling2VisionConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.merge_size = config.spatial_merge_size
        self.grid_size = config.posemb_grid_size
        self.patch_embedding = nn.Linear(
            config.num_channels * (config.patch_size**2), config.hidden_size, bias=False
        )
        self.position_embedding = nn.Embedding(config.posemb_grid_size**2, config.hidden_size)
        self.class_embedding = nn.Parameter(torch.zeros(config.hidden_size))
        self.cls_position_embedding = nn.Parameter(torch.zeros(config.hidden_size))

    def forward(
        self,
        pixel_values: torch.Tensor,
        patch_grid_thw: torch.Tensor,
        patch_index: torch.Tensor,
    ) -> torch.Tensor:
        merge, patch = self.merge_size, self.patch_size
        patches = pixel_values.reshape(-1, merge, patch, merge, patch, pixel_values.shape[-1]).transpose(2, 3)
        patch_embeddings = self.patch_embedding(patches.reshape(-1, self.patch_embedding.in_features))

        interp_indices, interp_weights = compute_vision_position_interpolation(
            patch_grid_thw,
            num_grid_per_side=self.grid_size,
            spatial_merge_size=merge,
        )
        interp_indices = interp_indices.to(pixel_values.device, non_blocking=True)
        interp_weights = interp_weights.to(pixel_values.device, non_blocking=True)
        pos_embeds = (self.position_embedding(interp_indices) * interp_weights[:, :, None]).sum(1)
        patch_embeddings = patch_embeddings + pos_embeds.to(patch_embeddings.dtype)

        cls_embed = (self.class_embedding + self.cls_position_embedding).to(patch_embeddings.dtype)
        embeddings = cls_embed.repeat(patch_embeddings.shape[0] + int(patch_grid_thw.shape[0]), 1)
        embeddings = embeddings.index_copy(0, patch_index, patch_embeddings)
        return embeddings


class Inkling2VisionAttention(nn.Module):
    """Bidirectional varlen self-attention across packed `[CLS + patches]` image sequences."""

    def __init__(self, config: Inkling2VisionConfig) -> None:
        super().__init__()
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout

        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[0]
        q = self.q_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)

        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        dropout_p = self.attention_dropout if self.training else 0.0

        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        if len(lengths) == 1:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=False, scale=self.scaling
            )
        else:
            q_splits = torch.split(q, lengths, dim=2)
            k_splits = torch.split(k, lengths, dim=2)
            v_splits = torch.split(v, lengths, dim=2)
            outs = [
                F.scaled_dot_product_attention(
                    qi, ki, vi, attn_mask=None, dropout_p=dropout_p, is_causal=False, scale=self.scaling
                )
                for qi, ki, vi in zip(q_splits, k_splits, v_splits)
            ]
            attn_out = torch.cat(outs, dim=2)

        attn_out = attn_out.squeeze(0).transpose(0, 1).contiguous().reshape(seq_len, self.embed_dim)
        return self.out_proj(attn_out)


class Inkling2VisionMLP(nn.Module):
    """Two-layer GELU MLP inside each ViT encoder block."""

    def __init__(self, config: Inkling2VisionConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.approximate = "tanh" if "tanh" in config.hidden_act else "none"

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(hidden_states), approximate=self.approximate))


class Inkling2VisionEncoderLayer(nn.Module):
    """Pre-LayerNorm ViT block with learned LayerScale parameters `lambda_1` and `lambda_2`."""

    def __init__(self, config: Inkling2VisionConfig) -> None:
        super().__init__()
        self.self_attn = Inkling2VisionAttention(config)
        self.mlp = Inkling2VisionMLP(config)
        self.layernorm_before = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layernorm_after = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.lambda_1 = nn.Parameter(config.layer_scale_init_value * torch.ones(config.hidden_size))
        self.lambda_2 = nn.Parameter(config.layer_scale_init_value * torch.ones(config.hidden_size))

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        attn_out = self.self_attn(
            self.layernorm_before(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
        )
        hidden_states = hidden_states + self.lambda_1 * attn_out
        mlp_out = self.mlp(self.layernorm_after(hidden_states))
        return hidden_states + self.lambda_2 * mlp_out


class Inkling2VisionMerger(nn.Module):
    """Parameter-free 2x2 merge consumer followed by a bias-free two-layer GELU projector."""

    def __init__(self, config: Inkling2VisionConfig) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(
            config.merged_hidden_size,
            config.projection_hidden_dim,
            bias=config.projector_bias,
        )
        self.linear_2 = nn.Linear(
            config.projection_hidden_dim,
            config.text_hidden_size,
            bias=config.projector_bias,
        )
        self.approximate = "tanh" if "tanh" in config.hidden_act else "none"

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.gelu(self.linear_1(image_features), approximate=self.approximate))


class Inkling2VisionModel(nn.Module):
    """Complete 23-layer dynamic-resolution ViT encoder + 2x2 spatial merger."""

    def __init__(self, config: Inkling2VisionConfig, layer_checkpointing: bool = False) -> None:
        super().__init__()
        self.config = config
        self.layer_checkpointing = layer_checkpointing
        self.embeddings = Inkling2VisionEmbeddings(config)
        self.pre_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.rotary_emb = Inkling2VisionRotaryEmbedding(config)
        self.layers = nn.ModuleList([Inkling2VisionEncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.merger = Inkling2VisionMerger(config)

    @property
    def dtype(self) -> torch.dtype:
        return self.embeddings.patch_embedding.weight.dtype

    def forward(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        merge = self.config.spatial_merge_size
        device = pixel_values.device
        grid_cpu = image_grid_thw.detach().cpu()
        patch_grid_thw = grid_cpu * torch.tensor([1, merge, merge], dtype=torch.long)
        patches_per_image = patch_grid_thw.prod(-1)
        num_patches = int(pixel_values.shape[0]) * (merge**2)
        if cu_seqlens is None:
            cu_seqlens = F.pad((patches_per_image + 1).cumsum(0), (1, 0)).to(dtype=torch.int32)

        image_ids = torch.arange(1, patch_grid_thw.shape[0] + 1)
        patch_index = torch.arange(num_patches) + torch.repeat_interleave(image_ids, patches_per_image)
        patch_index = patch_index.to(device=device, non_blocking=True)

        pixel_values = pixel_values.to(self.dtype)
        hidden_states = self.embeddings(pixel_values, patch_grid_thw, patch_index)
        hidden_states = self.pre_layernorm(hidden_states)

        rel_pos = compute_vision_position_ids(patch_grid_thw, merge).to(device=device, non_blocking=True)
        position_ids = rel_pos.new_zeros(hidden_states.shape[0], 2).index_copy(0, patch_index, rel_pos + 1)
        cos, sin = self.rotary_emb(hidden_states, position_ids)

        for layer in self.layers:
            if self.layer_checkpointing and self.training:
                hidden_states = torch_checkpoint(
                    lambda h, cu, c, s, l=layer: l(h, cu_seqlens=cu, position_embeddings=(c, s)),
                    hidden_states,
                    cu_seqlens,
                    cos,
                    sin,
                    use_reentrant=False,
                )
            else:
                hidden_states = layer(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=(cos, sin))

        patch_states = hidden_states[patch_index]
        merged = patch_states.reshape(-1, (merge**2) * hidden_states.shape[-1])
        pooler_output = self.merger(merged)
        return {
            "last_hidden_state": hidden_states,
            "pooler_output": pooler_output,
        }


__all__ = [
    "IMAGE_MARKER",
    "IMAGE_MARKER_ID",
    "IMAGE_TOKEN",
    "IMAGE_TOKEN_ID",
    "ImagePreprocessOutput",
    "Inkling2ImageProcessor",
    "Inkling2MultimodalProcessor",
    "Inkling2VisionAttention",
    "Inkling2VisionEmbeddings",
    "Inkling2VisionEncoderLayer",
    "Inkling2VisionMLP",
    "Inkling2VisionMerger",
    "Inkling2VisionModel",
    "Inkling2VisionRotaryEmbedding",
    "apply_rotary_pos_emb_vision",
    "compute_vision_position_ids",
    "compute_vision_position_interpolation",
    "expand_image_token_ids",
    "expand_image_tokens",
    "extract_images_from_messages",
    "format_chat_prompt",
    "rotate_pairwise",
]
