"""Checkpoint loader (NVFP4, MXFP8, BF16, FP32) and quantization aware training utilities."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from .config import Inkling2LoopConfig
from .dspark import Inkling2DSparkModel, load_dspark_model
from .model import (
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
    MoEExperts,
    get_hip_ops,
)


# Exact lookup table for OCP E2M1 4 bit floating point nibble codes 0..15.
# Codes 0..7 encode positive magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6};
# codes 8..15 mirror them with a negative sign bit.
E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

# Submodules retained in FP32 when casting the model to bfloat16.
# Small router gates, depthwise convolutions, and Attention Residual queries
# lose stability under low precision truncation, matching the official model.
FP32_PARAM_PATTERNS = (
    "e_score_correction_bias",
    "mlp.gate.weight",
    "post_attention_convolution",
    "post_mlp_convolution",
    "sconv.conv1d",
    "attention_input",
    "mlp_input",
    "final_input",
    "message_input",
    "message_gate_proj",
    "forget_gate_proj",
)


def cast_model_mixed_precision(model: nn.Module, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """Cast model parameters and buffers to `dtype` while leaving sensitive layers in FP32."""
    for name, param in model.named_parameters():
        target = torch.float32 if any(pat in name for pat in FP32_PARAM_PATTERNS) else dtype
        if param.dtype != target:
            param.data = param.data.to(target)
    for name, buf in model.named_buffers():
        target = torch.float32 if any(pat in name for pat in FP32_PARAM_PATTERNS) else dtype
        if buf.is_floating_point() and buf.dtype != target:
            buf.data = buf.data.to(target)
    return model


def _deinterleave_dim1(tensor: torch.Tensor) -> torch.Tensor:
    """Separate interleaved checkpoint `[gate_0, up_0, gate_1, up_1, ...]` rows into `[gate, up]`."""
    shape = list(tensor.shape)
    shape[1:2] = [shape[1] // 2, 2]
    return tensor.reshape(shape).transpose(1, 2).reshape(tensor.shape).contiguous()


def dequantize_nvfp4_experts(
    weight_u8: torch.Tensor,
    scale_fp8: torch.Tensor,
    amax: torch.Tensor,
    denominator: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    chunk_experts: int = 16,
    cast_scales_to_out_dtype: bool = False,
) -> torch.Tensor:
    """Reconstruct dense expert matrices from packed NVFP4 (E2M1) checkpoint tensors.

    NVFP4 stores two 4 bit weights per byte along the last dimension (`[E, R, C // 2]`),
    one OCP E4M3FN local scale per 16 elements (`[E, R, C // 16]`), and a per expert
    scalar multiplier `amax / denominator`. When custom HIP kernels are active on GPU
    and FP32 scale arithmetic is selected, decoding runs directly inside HIP.

    Args:
        weight_u8: Packed uint8 tensor of shape `[E, R, C // 2]`. Even columns live in
            the low 4 bits (`code & 0xF`) and odd columns live in the high 4 bits (`code >> 4`).
        scale_fp8: Local block scale tensor in `float8_e4m3fn` with shape `[E, R, C // 16]`.
        amax: Per expert FP32 magnitude factor `[E]`.
        denominator: Global scalar divisor (`6.0 * 448.0 = 2688.0`) in FP32.
        out_dtype: Destination floating point dtype for dense weights.
        chunk_experts: Number of experts unpacked per loop iteration to cap scratch memory.
        cast_scales_to_out_dtype: Cast scale tensors to `out_dtype` first when matching
            reference BF16 checkpoint loading order bit for bit.
    """
    device = weight_u8.device
    hip_ops = get_hip_ops()
    if (
        not cast_scales_to_out_dtype
        and out_dtype == torch.bfloat16
        and weight_u8.is_cuda
        and hip_ops is not None
        and hasattr(hip_ops, "nvfp4_dequantize")
    ):
        return hip_ops.nvfp4_dequantize(weight_u8, scale_fp8, amax, denominator)

    num_experts, rows, packed_cols = weight_u8.shape
    cols = packed_cols * 2
    output = torch.empty((num_experts, rows, cols), dtype=out_dtype, device=device)

    # Precompute a 256 entry pair lookup table mapping every packed byte to `[low, high]`.
    e2m1_lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)
    byte_vals = torch.arange(256, device=device)
    byte_lut = torch.stack((e2m1_lut[byte_vals & 0xF], e2m1_lut[byte_vals >> 4]), dim=-1)
    if cast_scales_to_out_dtype:
        amax = amax.to(out_dtype)
        denominator = denominator.to(out_dtype)
        scale_fp8 = scale_fp8.to(out_dtype)
    expert_factor = (amax.float() / denominator.float()).view(-1, 1, 1, 1)

    for start in range(0, num_experts, chunk_experts):
        sl = slice(start, start + chunk_experts)
        codes = weight_u8[sl].to(torch.int64)
        bscale = scale_fp8[sl].float()
        vals = byte_lut[codes].view(*bscale.shape, 16) * bscale.unsqueeze(-1)
        vals = vals * expert_factor[sl]
        output[sl] = vals.reshape(-1, rows, cols).to(out_dtype)
    return output


def dequantize_mxfp8_experts(
    weight_fp8: torch.Tensor,
    scale_ue8m0: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    chunk_experts: int = 16,
) -> torch.Tensor:
    """Dequantize MXFP8 expert weights stored as OCP E4M3 values plus UE8M0 power of two scales.

    Each group of 32 columns shares a single 8 bit biased exponent `E` representing `2^(E - 127)`.
    """
    device = weight_fp8.device
    num_experts, rows, cols = weight_fp8.shape
    output = torch.empty((num_experts, rows, cols), dtype=out_dtype, device=device)
    for start in range(0, num_experts, chunk_experts):
        sl = slice(start, start + chunk_experts)
        bscale = scale_ue8m0[sl].float()
        vals = weight_fp8[sl].float().view(*bscale.shape, 32)
        vals = vals * torch.exp2(bscale - 127.0).unsqueeze(-1)
        output[sl] = vals.reshape(-1, rows, cols).to(out_dtype)
    return output


def quantize_to_nvfp4(
    weight: torch.Tensor, group_size: int = 16, chunk_experts: int = 16
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a 3D expert tensor `[E, R, C]` into native packed NVFP4 components.

    Returns `(packed_u8, scale_fp8, amax, outer_scale_denominator)`. Each 16 element
    subgroup computes a local E4M3FN scale normalized by `(amax / 2688.0)`, then snaps
    every normalized weight to the nearest E2M1 representative before nibble packing.
    """
    assert weight.ndim == 3 and weight.shape[-1] % group_size == 0
    num_experts, rows, cols = weight.shape
    device = weight.device
    outer_denom = torch.tensor([6.0 * 448.0], dtype=torch.float32, device=device)
    amax = torch.empty((num_experts,), dtype=torch.float32, device=device)
    scale_fp8 = torch.empty((num_experts, rows, cols // group_size), dtype=torch.float8_e4m3fn, device=device)
    packed = torch.empty((num_experts, rows, cols // 2), dtype=torch.uint8, device=device)
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)

    for start in range(0, num_experts, chunk_experts):
        sl = slice(start, start + chunk_experts)
        w = weight[sl].float()
        c_amax = w.abs().amax(dim=(1, 2)).clamp(min=1e-12)
        amax[sl] = c_amax
        expert_scale = (c_amax / outer_denom).view(-1, 1, 1)

        w_blocks = w.view(-1, rows, cols // group_size, group_size)
        block_amax = w_blocks.abs().amax(dim=-1).clamp(min=1e-12)
        raw_bscale = (block_amax / (6.0 * expert_scale)).clamp(max=448.0)
        c_scale_fp8 = raw_bscale.to(torch.float8_e4m3fn)
        scale_fp8[sl] = c_scale_fp8
        bscale_f = c_scale_fp8.float().clamp(min=1e-12)

        normalized = w_blocks / (expert_scale.unsqueeze(-1) * bscale_f.unsqueeze(-1))
        codes = (normalized.unsqueeze(-1) - lut).abs().argmin(dim=-1).to(torch.uint8)
        codes_flat = codes.view(-1, rows, cols)
        packed[sl] = (codes_flat[..., 0::2] & 0x0F) | ((codes_flat[..., 1::2] & 0x0F) << 4)
    return packed, scale_fp8, amax, outer_denom


def nvfp4_fake_quant_ste(weight: torch.Tensor) -> torch.Tensor:
    """Apply NVFP4 quantization in the forward pass while passing gradients straight through.

    When running on ROCm GPU with HIP kernels enabled, uses the wavefront64 shuffle
    kernel instead of materializing intermediate quantized arrays.
    """
    hip_ops = get_hip_ops()
    if hip_ops is not None and hasattr(hip_ops, "nvfp4_ste_fake_quant") and weight.is_cuda:
        return hip_ops.nvfp4_ste_fake_quant(weight)
    with torch.no_grad():
        packed, scale_fp8, amax, denom = quantize_to_nvfp4(weight)
        dq = dequantize_nvfp4_experts(packed, scale_fp8, amax, denom, out_dtype=weight.dtype, chunk_experts=32)
    return weight + (dq - weight).detach()


def mxfp8_fake_quant_ste(weight: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Apply MXFP8 block 32 fake quantization in forward and pass gradients unchanged in backward."""
    hip_ops = get_hip_ops()
    if hip_ops is not None and hasattr(hip_ops, "mxfp8_ste_fake_quant") and weight.is_cuda and group_size == 32:
        return hip_ops.mxfp8_ste_fake_quant(weight)
    with torch.no_grad():
        num_experts, rows, cols = weight.shape
        w = weight.float().view(num_experts, rows, cols // group_size, group_size)
        block_amax = w.abs().amax(dim=-1).clamp(min=1e-12)
        exp = torch.ceil(torch.log2(block_amax / 448.0)).clamp(min=-127.0, max=127.0)
        scale_ue8m0 = (exp + 127.0).to(torch.uint8)
        scale_f = torch.exp2(scale_ue8m0.float() - 127.0).unsqueeze(-1)
        fp8 = (w / scale_f).to(torch.float8_e4m3fn)
        dq = (fp8.float() * scale_f).view(num_experts, rows, cols).to(weight.dtype)
    return weight + (dq - weight).detach()


class QATMoEExperts(MoEExperts):
    """Expert container that applies NVFP4 or MXFP8 STE fake quantization prior to GEMM dispatch."""

    def __init__(self, config: Inkling2LoopConfig, layer_idx: int, quant_format: str = "nvfp4") -> None:
        super().__init__(config, layer_idx=layer_idx)
        self.quant_format = quant_format

    def _get_effective_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.quant_format == "nvfp4":
            return nvfp4_fake_quant_ste(self.gate_up_proj), nvfp4_fake_quant_ste(self.down_proj)
        if self.quant_format == "mxfp8":
            return mxfp8_fake_quant_ste(self.gate_up_proj), mxfp8_fake_quant_ste(self.down_proj)
        return self.gate_up_proj, self.down_proj


def enable_qat(model: Inkling2LoopForCausalLM, qat_mode: str = "mixed") -> Inkling2LoopForCausalLM:
    """Wrap every layer's `MoEExperts` with STE fake quantization sharing the original weights.

    Under `mixed` mode, the first 5/6 of decoder layers (layers 0 to 19 out of 24) emulate
    NVFP4 and the remaining layers emulate MXFP8, mirroring the published checkpoint layout.
    """
    n_layers = model.config.num_hidden_layers
    nvfp4_cutoff = max(1, (n_layers * 5) // 6)
    for idx, layer in enumerate(model.model.layers):
        old: MoEExperts = layer.mlp.experts
        fmt = qat_mode
        if qat_mode == "mixed":
            fmt = "nvfp4" if idx < nvfp4_cutoff else "mxfp8"
        qat = QATMoEExperts(model.config, layer_idx=idx, quant_format=fmt).to(
            device=old.gate_up_proj.device, dtype=old.gate_up_proj.dtype
        )
        qat.gate_up_proj = old.gate_up_proj
        qat.down_proj = old.down_proj
        layer.mlp.experts = qat
    model.config.qat_mode = qat_mode
    return model


def resolve_checkpoint_dir(repo_or_path: str | Path, include_mtp: bool = False) -> Path:
    """Resolve a local directory or download weights from Hugging Face Hub."""
    p = Path(repo_or_path)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    ignore = ["*.yaml"] if include_mtp else ["mtp.safetensors", "*.yaml"]
    return Path(snapshot_download(str(repo_or_path), ignore_patterns=ignore))


def _map_non_expert_key(hf_key: str, text_prefix: str = "model") -> str | None:
    """Translate an official checkpoint key under `model.llm.` into decoder target space."""
    if not hf_key.startswith("model.llm."):
        return None

    k = hf_key[len("model.llm.") :]
    if k == "unembed.weight":
        return "lm_head.weight"
    if k == "embed.weight":
        return f"{text_prefix}.embed_tokens.weight"
    if k == "embed_norm.weight":
        return f"{text_prefix}.embed_tokens.embed_norm.weight"
    if k == "norm.weight":
        return f"{text_prefix}.norm.weight"
    if k == "attn_res.output_query":
        return f"{text_prefix}.final_input.query"

    # Official `attn_queries.{i}` weights feed layer i + 1 because layer 0 has no prior AttnRes state.
    m = re.match(r"^attn_res\.attn_queries\.(\d+)$", k)
    if m:
        return f"{text_prefix}.layers.{int(m.group(1)) + 1}.attention_input.query"

    m = re.match(r"^attn_res\.mlp_queries\.(\d+)$", k)
    if m:
        return f"{text_prefix}.layers.{m.group(1)}.mlp_input.query"

    if not k.startswith("layers."):
        return None

    # Rewrite per layer controller, router, attention, and short convolution paths.
    k = k.replace("controllers.attn.", "q_message_gate.")
    k = k.replace("controllers.k.", "k_message_gate.")
    k = k.replace("controllers.v.", "v_message_gate.")
    k = k.replace("controllers.mlp.", "mlp_message_gate.")
    k = k.replace("_message_gate.down_weight", "_message_gate.down_proj.weight")
    k = k.replace("_message_gate.gain_weight", "_message_gate.message_gate_proj.weight")
    k = k.replace("_message_gate.forget_weight", "_message_gate.forget_gate_proj.weight")

    k = k.replace("mlp.gate.bias", "mlp.gate.e_score_correction_bias")
    k = k.replace(".attn.", ".self_attn.")
    k = k.replace("self_attn.wq_du", "self_attn.q_proj.linear")
    k = k.replace("self_attn.wk_dv", "self_attn.k_proj.linear")
    k = k.replace("self_attn.wv_dv", "self_attn.v_proj.linear")
    k = k.replace("self_attn.k_sconv.", "self_attn.k_proj.sconv.")
    k = k.replace("self_attn.v_sconv.", "self_attn.v_proj.sconv.")
    k = k.replace("self_attn.rel_logits_proj.", "self_attn.relative_position_bias.")
    k = k.replace("self_attn.wr_du", "self_attn.relative_position_bias.linear")
    k = k.replace("self_attn.q_l2_clip.", "self_attn.q_proj.norm.")
    k = k.replace("self_attn.rel_l2_clip.", "self_attn.relative_position_bias.norm.")
    k = k.replace("self_attn.wo_ud", "self_attn.o_proj.linear")
    k = k.replace("self_attn.gate_attn", "self_attn.o_proj.gate_proj")
    k = k.replace("self_attn.attn_sink_proj", "self_attn.sink_proj")
    k = k.replace("attn_sconv.", "post_attention_convolution.")
    k = k.replace("mlp_sconv.", "post_mlp_convolution.")
    k = re.sub(r"(convolution|sconv)\.weight(?!_)", r"\1.conv1d.weight", k)
    k = re.sub(r"(convolution|sconv)\.static_w", r"\1.static_weight", k)
    k = re.sub(r"(convolution|sconv)\.weight_proj", r"\1.weight_proj.weight", k)
    k = k.replace("mlp_norm", "post_attention_layernorm")
    k = k.replace("attn_norm", "input_layernorm")
    k = re.sub(r"(q|k|v)_input_norm", r"\1_input_layernorm", k)
    return f"{text_prefix}.{k}"


def _map_vision_key(hf_key: str, vision_prefix: str = "model.vision_tower") -> str | None:
    """Translate an official checkpoint key under `model.visual.` into `Inkling2VisionModel`."""
    if not hf_key.startswith("model.visual."):
        return None
    k = hf_key[len("model.visual.") :]
    if k == "proj_in.weight" or k == "proj_in.bias":
        return f"{vision_prefix}.merger.linear_1.{k.split('.')[-1]}"
    if k == "proj_out.weight" or k == "proj_out.bias":
        return f"{vision_prefix}.merger.linear_2.{k.split('.')[-1]}"
    if k == "backbone.embeddings.position_embedding":
        return f"{vision_prefix}.embeddings.position_embedding.weight"
    if k.startswith("backbone.embeddings."):
        return f"{vision_prefix}.embeddings.{k[len('backbone.embeddings.'):]}"
    if k.startswith("backbone.ln_pre."):
        return f"{vision_prefix}.pre_layernorm.{k[len('backbone.ln_pre.'):]}"
    if k.startswith("backbone.layers."):
        rest = k[len("backbone.layers.") :]
        rest = rest.replace(".ln_1.", ".layernorm_before.")
        rest = rest.replace(".ln_2.", ".layernorm_after.")
        rest = re.sub(r"\.ls_1\.gamma$", ".lambda_1", rest)
        rest = re.sub(r"\.ls_2\.gamma$", ".lambda_2", rest)
        rest = rest.replace(".mlp.c_fc.", ".mlp.fc1.")
        rest = rest.replace(".mlp.c_proj.", ".mlp.fc2.")
        return f"{vision_prefix}.layers.{rest}"
    return None


def _load_inkling2_weights(
    model: nn.Module,
    ckpt_dir: Path,
    config: Inkling2LoopConfig,
    device: str | torch.device,
    dtype: torch.dtype,
    match_hf_dequant: bool,
    *,
    text_prefix: str,
    vision_prefix: str | None,
) -> None:
    param_and_buf: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        param_and_buf[name] = p
    for name, b in model.named_buffers():
        param_and_buf[name] = b

    safetensor_files = sorted(ckpt_dir.glob("model*.safetensors"))
    if not safetensor_files:
        raise FileNotFoundError(f"No model*.safetensors found in {ckpt_dir}")

    dequant_device = torch.device(device)
    loaded_targets: set[str] = set()

    for sf_path in safetensor_files:
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())

            # Step 1: Assemble cross pass message queries into [passes - 1, 4, hidden_size] ordering.
            q_key = "model.llm.middle_cycle_cross_pass_queries"
            kv_key = "model.llm.middle_cycle_cross_pass_kv_queries"
            if q_key in keys and kv_key in keys and f"{text_prefix}.message_input.query" in param_and_buf:
                queries = f.get_tensor(q_key).unflatten(0, (-1, 2))
                kv_queries = f.get_tensor(kv_key).unflatten(0, (-1, 2))
                merged = torch.cat([queries[:, :1], kv_queries, queries[:, 1:]], dim=1)
                tgt_key = f"{text_prefix}.message_input.query"
                tgt = param_and_buf[tgt_key]
                tgt.data.copy_(merged.to(device=dequant_device, dtype=tgt.dtype))
                loaded_targets.add(tgt_key)

            # Step 2: Unpack NVFP4, MXFP8, or dense BF16 expert projections and deinterleave w13 rows.
            for layer_idx in range(config.num_hidden_layers):
                prefix = f"model.llm.layers.{layer_idx}.mlp.experts"
                w13_k = f"{prefix}.w13_weight"
                w2_k = f"{prefix}.w2_weight"
                if w13_k in keys:
                    w13_raw = f.get_tensor(w13_k).to(dequant_device)
                    w13_scale_k = f"{prefix}.w13_weight_scale"
                    w13_amax_k = f"{prefix}.w13_weight_amax"
                    w13_den_k = f"{prefix}.w13_weight_outer_scale_denominator"
                    if w13_amax_k in keys:
                        w13_dq = dequantize_nvfp4_experts(
                            w13_raw,
                            f.get_tensor(w13_scale_k).to(dequant_device),
                            f.get_tensor(w13_amax_k).to(dequant_device),
                            f.get_tensor(w13_den_k).to(dequant_device),
                            out_dtype=dtype,
                            cast_scales_to_out_dtype=match_hf_dequant,
                        )
                    elif w13_scale_k in keys:
                        w13_dq = dequantize_mxfp8_experts(
                            w13_raw,
                            f.get_tensor(w13_scale_k).to(dequant_device),
                            out_dtype=dtype,
                        )
                    else:
                        w13_dq = w13_raw.to(dtype)
                    w13_dq = _deinterleave_dim1(w13_dq)
                    tgt_name = f"{text_prefix}.layers.{layer_idx}.mlp.experts.gate_up_proj"
                    param_and_buf[tgt_name].data.copy_(w13_dq)
                    loaded_targets.add(tgt_name)

                if w2_k in keys:
                    w2_raw = f.get_tensor(w2_k).to(dequant_device)
                    w2_scale_k = f"{prefix}.w2_weight_scale"
                    w2_amax_k = f"{prefix}.w2_weight_amax"
                    w2_den_k = f"{prefix}.w2_weight_outer_scale_denominator"
                    if w2_amax_k in keys:
                        w2_dq = dequantize_nvfp4_experts(
                            w2_raw,
                            f.get_tensor(w2_scale_k).to(dequant_device),
                            f.get_tensor(w2_amax_k).to(dequant_device),
                            f.get_tensor(w2_den_k).to(dequant_device),
                            out_dtype=dtype,
                            cast_scales_to_out_dtype=match_hf_dequant,
                        )
                    elif w2_scale_k in keys:
                        w2_dq = dequantize_mxfp8_experts(
                            w2_raw,
                            f.get_tensor(w2_scale_k).to(dequant_device),
                            out_dtype=dtype,
                        )
                    else:
                        w2_dq = w2_raw.to(dtype)
                    tgt_name = f"{text_prefix}.layers.{layer_idx}.mlp.experts.down_proj"
                    param_and_buf[tgt_name].data.copy_(w2_dq)
                    loaded_targets.add(tgt_name)

            # Step 3: Load remaining text + optional vision tensors.
            for hf_key in keys:
                if ".mlp.experts." in hf_key or "middle_cycle_cross_pass" in hf_key:
                    continue
                tgt_name = _map_non_expert_key(hf_key, text_prefix=text_prefix)
                if tgt_name is None and vision_prefix is not None:
                    tgt_name = _map_vision_key(hf_key, vision_prefix=vision_prefix)
                if tgt_name is None or tgt_name not in param_and_buf:
                    continue
                tensor = f.get_tensor(hf_key)
                if tgt_name == "lm_head.weight":
                    tensor = tensor[: config.unpadded_vocab_size].contiguous()
                tgt = param_and_buf[tgt_name]
                tgt.data.copy_(tensor.to(device=dequant_device, dtype=tgt.dtype))
                loaded_targets.add(tgt_name)

    missing = set(param_and_buf.keys()) - loaded_targets
    if missing:
        raise RuntimeError(f"Missing {len(missing)} parameters when loading checkpoint: {sorted(missing)[:10]}")


def load_inkling2_checkpoint(
    repo_or_path: str | Path = "thinkingmachines/Inkling-2-Mini",
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    match_hf_dequant: bool = False,
    load_mtp: bool = False,
    **config_overrides: Any,
) -> Inkling2LoopForCausalLM:
    """Load `thinkingmachines/Inkling-2-Mini` directly into `Inkling2LoopForCausalLM`."""
    ckpt_dir = resolve_checkpoint_dir(repo_or_path, include_mtp=load_mtp)
    config = Inkling2LoopConfig.from_hf_config(ckpt_dir / "config.json", **config_overrides)

    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(config)
    model = model.to_empty(device=device)
    cast_model_mixed_precision(model, dtype=dtype)
    _load_inkling2_weights(
        model,
        ckpt_dir,
        config,
        device=device,
        dtype=dtype,
        match_hf_dequant=match_hf_dequant,
        text_prefix="model",
        vision_prefix=None,
    )
    if load_mtp:
        model.mtp = load_dspark_model(
            ckpt_dir,
            config,
            lm_head_weight=model.lm_head.weight,
            device=device,
            dtype=dtype,
        )
    else:
        model.mtp = None
    return model


def load_inkling2_multimodal_checkpoint(
    repo_or_path: str | Path = "thinkingmachines/Inkling-2-Mini",
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    match_hf_dequant: bool = False,
    load_mtp: bool = False,
    **config_overrides: Any,
) -> Inkling2LoopForConditionalGeneration:
    """Load vision encoder, 2x2 merger projector, and decoder into `Inkling2LoopForConditionalGeneration`."""
    ckpt_dir = resolve_checkpoint_dir(repo_or_path, include_mtp=load_mtp)
    config = Inkling2LoopConfig.from_hf_config(ckpt_dir / "config.json", **config_overrides)

    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(config)
    model = model.to_empty(device=device)
    cast_model_mixed_precision(model, dtype=dtype)
    _load_inkling2_weights(
        model,
        ckpt_dir,
        config,
        device=device,
        dtype=dtype,
        match_hf_dequant=match_hf_dequant,
        text_prefix="model.language_model",
        vision_prefix="model.vision_tower",
    )
    model.configure_trainable_components()
    if load_mtp:
        model.mtp = load_dspark_model(
            ckpt_dir,
            config,
            lm_head_weight=model.lm_head.weight,
            device=device,
            dtype=dtype,
        )
    else:
        model.mtp = None
    return model
