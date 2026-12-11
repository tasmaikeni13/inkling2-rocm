"""Configuration schema and scale presets for Inkling-2-Mini looped MoE models."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Inkling2VisionConfig:
    """Configuration for the dynamic-resolution ViT encoder and 2x2 spatial merger."""

    hidden_size: int = 1024
    intermediate_size: int | None = None
    num_hidden_layers: int = 23
    num_attention_heads: int = 16
    num_channels: int = 3
    patch_size: int = 20
    spatial_merge_size: int = 2
    posemb_grid_size: int = 32
    projection_hidden_dim: int = 4096
    projector_bias: bool = False
    text_hidden_size: int = 2304
    layer_norm_eps: float = 1e-5
    layer_scale_init_value: float = 0.1
    mlp_ratio: float = 4.0
    hidden_act: str = "gelu"
    rope_theta: float = 10000.0
    rope_type: str = "axial"
    initializer_range: float = 0.02
    attention_dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.intermediate_size is None:
            self.intermediate_size = int(self.hidden_size * self.mlp_ratio)
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"vision hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        head_dim = self.hidden_size // self.num_attention_heads
        if head_dim % 4 != 0:
            raise ValueError(f"vision head_dim ({head_dim}) must be divisible by 4 for 2D axial RoPE")
        if self.patch_size <= 0 or self.spatial_merge_size <= 0 or self.posemb_grid_size <= 0:
            raise ValueError("patch_size, spatial_merge_size, and posemb_grid_size must be positive")
        if self.rope_type != "axial":
            raise ValueError(f"Unsupported vision rope_type '{self.rope_type}'; expected 'axial'")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def merged_hidden_size(self) -> int:
        return (self.spatial_merge_size**2) * self.hidden_size

    @property
    def grid_unit_pixels(self) -> int:
        return self.patch_size * self.spatial_merge_size

    @classmethod
    def from_hf_dict(cls, raw: dict[str, Any], text_hidden_size: int | None = None) -> "Inkling2VisionConfig":
        rope_params = raw.get("rope_parameters") or {}
        hidden_size = int(raw.get("hidden_size", 1024))
        mlp_ratio = float(raw.get("mlp_ratio", 4.0))
        intermediate = raw.get("intermediate_size")
        return cls(
            hidden_size=hidden_size,
            intermediate_size=int(intermediate) if intermediate is not None else int(hidden_size * mlp_ratio),
            num_hidden_layers=int(raw.get("num_hidden_layers", 23)),
            num_attention_heads=int(raw.get("num_attention_heads", 16)),
            num_channels=int(raw.get("num_channels", 3)),
            patch_size=int(raw.get("patch_size", raw.get("native_patch_size", 20))),
            spatial_merge_size=int(raw.get("spatial_merge_size", raw.get("adapter_merge_size", 2))),
            posemb_grid_size=int(raw.get("posemb_grid_size", 32)),
            projection_hidden_dim=int(raw.get("projection_hidden_dim", 4096)),
            projector_bias=bool(raw.get("projector_bias", False)),
            text_hidden_size=int(
                text_hidden_size if text_hidden_size is not None else raw.get("text_hidden_size", 2304)
            ),
            layer_norm_eps=float(raw.get("layer_norm_eps", 1e-5)),
            layer_scale_init_value=float(raw.get("layer_scale_init_value", 0.1)),
            mlp_ratio=mlp_ratio,
            hidden_act=str(raw.get("hidden_act", "gelu")),
            rope_theta=float(raw.get("rope_theta", rope_params.get("rope_theta", 10000.0))),
            rope_type=str(raw.get("rope_type", rope_params.get("rope_type", "axial"))),
            initializer_range=float(raw.get("initializer_range", 0.02)),
            attention_dropout=float(raw.get("attention_dropout", 0.0)),
        )

    @classmethod
    def for_text_config(cls, text_hidden_size: int, scale: str = "auto") -> "Inkling2VisionConfig":
        """Build a full or scaled-down vision encoder matching `text_hidden_size`."""
        if scale == "full" or (scale == "auto" and text_hidden_size >= 2304):
            return cls(text_hidden_size=text_hidden_size)
        if text_hidden_size <= 512:
            return cls(
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=3,
                num_attention_heads=4,
                patch_size=10,
                spatial_merge_size=2,
                posemb_grid_size=8,
                projection_hidden_dim=256,
                text_hidden_size=text_hidden_size,
            )
        if text_hidden_size <= 768:
            return cls(
                hidden_size=256,
                intermediate_size=512,
                num_hidden_layers=6,
                num_attention_heads=4,
                patch_size=14,
                spatial_merge_size=2,
                posemb_grid_size=16,
                projection_hidden_dim=512,
                text_hidden_size=text_hidden_size,
            )
        return cls(
            hidden_size=512,
            intermediate_size=1536,
            num_hidden_layers=8,
            num_attention_heads=8,
            patch_size=20,
            spatial_merge_size=2,
            posemb_grid_size=16,
            projection_hidden_dim=1024,
            text_hidden_size=text_hidden_size,
        )


@dataclass
class Inkling2DSparkConfig:
    """Configuration for the DSpark multi-token prediction (MTP) draft module."""

    hidden_size: int = 2304
    num_hidden_layers: int = 3
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 9216
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    local_layer_ids: list[int] = field(default_factory=lambda: [0, 2])
    sliding_window_size: int = 1024
    block_size: int = 8
    markov_rank: int = 256
    markov_head_type: str = "rnn_hidden"
    target_layer_ids: list[int] = field(default_factory=lambda: [5, 23, 41, 48])
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    final_logit_softcapping: float = 30.0
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        if self.block_size < 2:
            raise ValueError(f"block_size ({self.block_size}) must be >= 2")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("DSpark num_attention_heads must divide cleanly by num_key_value_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("DSpark head_dim must be even")
        if len(self.target_layer_ids) < 2:
            raise ValueError("DSpark target_layer_ids must have at least 2 tap points")

    @property
    def num_speculative_tokens(self) -> int:
        return self.block_size - 1

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_hf_dict(
        cls,
        raw: dict[str, Any],
        *,
        vocab_size: int = 201024,
        unpadded_vocab_size: int = 200058,
        final_logit_softcapping: float = 30.0,
    ) -> "Inkling2DSparkConfig":
        return cls(
            hidden_size=int(raw.get("hidden_size", 2304)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 3)),
            num_attention_heads=int(raw.get("num_attention_heads", 24)),
            num_key_value_heads=int(raw.get("num_key_value_heads", 8)),
            head_dim=int(raw.get("head_dim", 128)),
            intermediate_size=int(raw.get("intermediate_size", 9216)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 1048576)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 1000000.0)),
            local_layer_ids=list(raw.get("local_layer_ids", [0, 2])),
            sliding_window_size=int(raw.get("sliding_window_size", 1024)),
            block_size=int(raw.get("block_size", 8)),
            markov_rank=int(raw.get("markov_rank", 256)),
            markov_head_type=str(raw.get("markov_head_type", "rnn_hidden")),
            target_layer_ids=list(raw.get("target_layer_ids", [5, 23, 41, 48])),
            vocab_size=vocab_size,
            unpadded_vocab_size=unpadded_vocab_size,
            final_logit_softcapping=final_logit_softcapping,
        )

    @classmethod
    def for_text_config(
        cls,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        total_effective_layers: int,
        vocab_size: int,
        unpadded_vocab_size: int,
        sliding_window_size: int = 256,
        max_position_embeddings: int = 4096,
        block_size: int = 4,
    ) -> "Inkling2DSparkConfig":
        """Build a scaled-down DSpark draft config aligned with a proxy text decoder."""
        if total_effective_layers >= 48 and hidden_size >= 2304:
            return cls(
                vocab_size=vocab_size,
                unpadded_vocab_size=unpadded_vocab_size,
            )
        taps = sorted(
            {
                max(1, total_effective_layers // 5),
                max(2, total_effective_layers // 2),
                max(3, (4 * total_effective_layers) // 5),
                total_effective_layers,
            }
        )
        return cls(
            hidden_size=hidden_size,
            num_hidden_layers=2,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            intermediate_size=hidden_size * 2,
            max_position_embeddings=max_position_embeddings,
            local_layer_ids=[0],
            sliding_window_size=sliding_window_size,
            block_size=block_size,
            markov_rank=max(64, hidden_size // 4),
            target_layer_ids=taps,
            vocab_size=vocab_size,
            unpadded_vocab_size=unpadded_vocab_size,
        )


@dataclass
class Inkling2LoopConfig:
    """Architecture and training configuration for the Inkling-2-Mini text decoder.

    The default values match the released `thinkingmachines/Inkling-2-Mini`
    text decoder checkpoint (24 physical layers expanded to 48 effective layers
    through a 3 pass recurrent core). All structural dimensions can also be
    scaled down through `get_preset_config` for proxy pretraining or ablations
    on a single AMD Instinct MI300X GPU.
    """

    # Tokenizer embeddings and decoder width
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    hidden_size: int = 2304
    num_hidden_layers: int = 24

    # Global causal attention dimensions (Grouped Query Attention 3:1)
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128

    # Local sliding window attention dimensions
    swa_num_attention_heads: int = 24
    swa_num_key_value_heads: int = 8
    swa_head_dim: int = 128
    sliding_window_size: int = 1024

    # Conditioned relative position bias, context log scaling, and L2 clipping
    # Instead of RoPE, each token predicts a small conditioned bias vector per head
    # indexed by causal relative distance d = q minus k.
    d_rel: int = 16
    rel_extent: int = 1024
    log_scaling_n_floor: int = 8192
    log_scaling_alpha: float = 0.1
    qk_l2_clip_threshold: float = 16.0 * math.sqrt(2.0)  # ~22.627417
    rel_l2_clip_threshold: float = 8.0

    # Short causal depthwise convolution window and RMSNorm epsilon
    sconv_kernel_size: int = 4
    rms_norm_eps: float = 1e-6

    # Attention Residual block boundaries and hybrid layer schedule
    # Every `n_layers_per_attn_res_block` layers closes a summary block, and the
    # final layer of each block uses global causal attention (`hybrid`).
    n_layers_per_attn_res_block: int = 6
    local_layer_ids: list[int] | None = None
    layer_types: list[str] | None = None

    # Sparse Mixture of Experts dimensions and auxiliary loss free routing scale
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 1152
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    route_scale: float = 8.0
    scoring_func: str = "sigmoid"
    use_gate_bias: bool = True

    # Looped core boundaries, pass count, and cross pass message rank
    # Physical layers [loop_layer_index_start, loop_layer_index_end) run
    # `loop_num_passes` times, receiving gated depth attended messages from prior passes.
    loop_layer_index_start: int = 6
    loop_layer_index_end: int = 18
    loop_num_passes: int = 3
    loop_gate_rank: int = 64

    # Softcapped LM head, context window upper bound, and special tokens
    final_logit_softcapping: float = 30.0
    max_position_embeddings: int = 1048576
    eos_token_id: int = 200006
    pad_token_id: int | None = None
    initializer_range: float = 0.02

    # Multimodal vision tokens, optional ViT/MTP configuration, and selective freezing
    image_token_id: int = 200054
    image_marker_id: int = 200005
    vision_config: Inkling2VisionConfig | dict[str, Any] | None = None
    mtp_config: Inkling2DSparkConfig | dict[str, Any] | None = None
    freeze_vision_tower: bool = False
    freeze_projector: bool = False
    freeze_decoder: bool = False
    is_varloop: bool = False

    # Runtime execution controls for MI300X training and QAT emulation
    use_hip_kernels: bool = True
    loop_checkpointing: bool = False
    layer_checkpointing: bool = False
    use_chunked_loss: bool = True
    loss_chunk_size: int = 512
    moe_dispatch_mode: str = "grouped_mm"  # "grouped_mm", "sorted", or "reference"
    qat_mode: str | None = None  # None, "nvfp4", "mxfp8", or "mixed"

    extra: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.vision_config, dict):
            self.vision_config = Inkling2VisionConfig.from_hf_dict(
                self.vision_config, text_hidden_size=self.hidden_size
            )
        if isinstance(self.mtp_config, dict):
            self.mtp_config = Inkling2DSparkConfig.from_hf_dict(
                self.mtp_config,
                vocab_size=self.vocab_size,
                unpadded_vocab_size=self.unpadded_vocab_size,
                final_logit_softcapping=self.final_logit_softcapping,
            )
        # Derive layer attention types (sliding local vs global full) when omitted,
        # aligning global layers with Attention Residual block boundaries by default.
        if self.layer_types is None:
            if self.local_layer_ids is not None:
                local_set = set(self.local_layer_ids)
                self.layer_types = [
                    "hybrid_sliding" if i in local_set else "hybrid"
                    for i in range(self.num_hidden_layers)
                ]
            else:
                block = self.n_layers_per_attn_res_block
                self.layer_types = [
                    "hybrid" if (i + 1) % block == 0 else "hybrid_sliding"
                    for i in range(self.num_hidden_layers)
                ]
        if self.local_layer_ids is None:
            self.local_layer_ids = [
                i for i, lt in enumerate(self.layer_types) if lt == "hybrid_sliding"
            ]
        self.validate()

    def validate(self) -> None:
        """Check structural invariants before constructing layers."""
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"len(layer_types)={len(self.layer_types)} != num_hidden_layers={self.num_hidden_layers}"
            )
        if self.unpadded_vocab_size > self.vocab_size:
            raise ValueError(
                f"unpadded_vocab_size ({self.unpadded_vocab_size}) cannot exceed vocab_size ({self.vocab_size})"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.swa_num_attention_heads % self.swa_num_key_value_heads != 0:
            raise ValueError("swa_num_attention_heads must be divisible by swa_num_key_value_heads")
        if self.num_experts_per_tok > self.n_routed_experts:
            raise ValueError("num_experts_per_tok cannot exceed n_routed_experts")
        if self.loop_num_passes < 1:
            raise ValueError(f"loop_num_passes ({self.loop_num_passes}) must be >= 1")
        if self.loop_layer_index_end > self.num_hidden_layers:
            raise ValueError(
                f"loop_layer_index_end ({self.loop_layer_index_end}) > num_hidden_layers ({self.num_hidden_layers})"
            )
        if self.loop_layer_index_end <= self.loop_layer_index_start:
            raise ValueError("loop_layer_index_end must be > loop_layer_index_start")
        if self.vision_config is not None and self.vision_config.text_hidden_size != self.hidden_size:
            raise ValueError(
                f"vision_config.text_hidden_size ({self.vision_config.text_hidden_size}) "
                f"must equal text hidden_size ({self.hidden_size})"
            )
        if self.loop_num_passes > 1:
            # Looped passes exchange messages across Attention Residual block boundaries,
            # so both loop bounds must land cleanly on multiples of block size.
            if self.loop_layer_index_start <= 0:
                raise ValueError("loop_layer_index_start must be > 0 when loop_num_passes > 1")
            if self.loop_layer_index_start % self.n_layers_per_attn_res_block != 0:
                raise ValueError(
                    f"loop_layer_index_start ({self.loop_layer_index_start}) must be a multiple of "
                    f"n_layers_per_attn_res_block ({self.n_layers_per_attn_res_block})"
                )
            if self.loop_layer_index_end % self.n_layers_per_attn_res_block != 0:
                raise ValueError(
                    f"loop_layer_index_end ({self.loop_layer_index_end}) must be a multiple of "
                    f"n_layers_per_attn_res_block ({self.n_layers_per_attn_res_block})"
                )

    @property
    def num_loop_layers(self) -> int:
        """Number of physical layers inside the recurrent core."""
        return self.loop_layer_index_end - self.loop_layer_index_start

    @property
    def total_effective_layers(self) -> int:
        """Total decoder blocks executed per token across prefix, passes, and suffix."""
        return self.num_hidden_layers + (self.loop_num_passes - 1) * self.num_loop_layers

    def to_dict(self) -> dict[str, Any]:
        """Serialize config fields into a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_hf_config(cls, path_or_dict: str | Path | dict[str, Any], **overrides: Any) -> "Inkling2LoopConfig":
        """Parse an official Hugging Face `config.json` file or raw dictionary."""
        if isinstance(path_or_dict, (str, Path)):
            p = Path(path_or_dict)
            if p.is_dir():
                p = p / "config.json"
            with open(p, "r", encoding="utf-8") as f:
                raw = json.load(f)
        else:
            raw = dict(path_or_dict)

        # Multimodal checkpoints nest language hyperparameters under `text_config`.
        tc = raw.get("text_config", raw)
        loop_cfg = tc.get("loop_config", {})
        kwargs: dict[str, Any] = {
            "vocab_size": tc.get("vocab_size", 201024),
            "unpadded_vocab_size": tc.get("unpadded_vocab_size", 200058),
            "hidden_size": tc.get("hidden_size", 2304),
            "num_hidden_layers": tc.get("num_hidden_layers", 24),
            "num_attention_heads": tc.get("num_attention_heads", 24),
            "num_key_value_heads": tc.get("num_key_value_heads", 8),
            "head_dim": tc.get("head_dim", 128),
            "swa_num_attention_heads": tc.get("swa_num_attention_heads", 24),
            "swa_num_key_value_heads": tc.get("swa_num_key_value_heads", 8),
            "swa_head_dim": tc.get("swa_head_dim", 128),
            "sliding_window_size": tc.get("sliding_window_size", 1024),
            "d_rel": tc.get("d_rel", 16),
            "rel_extent": tc.get("rel_extent", 1024),
            "log_scaling_n_floor": tc.get("log_scaling_n_floor", 8192),
            "log_scaling_alpha": tc.get("log_scaling_alpha", 0.1),
            "qk_l2_clip_threshold": tc.get("qk_l2_clip_threshold", 16.0 * math.sqrt(2.0)),
            "rel_l2_clip_threshold": tc.get("rel_l2_clip_threshold", 8.0),
            "sconv_kernel_size": tc.get("sconv_kernel_size", tc.get("conv_kernel_size", 4)),
            "rms_norm_eps": tc.get("rms_norm_eps", 1e-6),
            "n_layers_per_attn_res_block": tc.get("n_layers_per_attn_res_block", 6),
            "local_layer_ids": tc.get("local_layer_ids"),
            "layer_types": tc.get("layer_types"),
            "n_routed_experts": tc.get("n_routed_experts", 128),
            "num_experts_per_tok": tc.get("num_experts_per_tok", 8),
            "moe_intermediate_size": tc.get("intermediate_size", tc.get("moe_intermediate_size", 1152)),
            "mlp_gate_softcap": tc.get("mlp_gate_softcap", 4.0),
            "mlp_up_softcap": tc.get("mlp_up_softcap", 25.0),
            "route_scale": tc.get("route_scale", 8.0),
            "scoring_func": tc.get("scoring_func", "sigmoid"),
            "use_gate_bias": tc.get("use_gate_bias", True),
            "loop_layer_index_start": loop_cfg.get("core_start", tc.get("loop_layer_index_start", 6)),
            "loop_layer_index_end": loop_cfg.get("core_end", tc.get("loop_layer_index_end", 18)),
            "loop_num_passes": loop_cfg.get("num_passes", tc.get("loop_num_passes", 3)),
            "loop_gate_rank": loop_cfg.get("gate_rank", tc.get("loop_gate_rank", 64)),
            "is_varloop": bool(loop_cfg.get("is_varloop", tc.get("is_varloop", False))),
            "final_logit_softcapping": tc.get("final_logit_softcapping", 30.0),
            "max_position_embeddings": tc.get("model_max_length", tc.get("max_position_embeddings", 1048576)),
            "eos_token_id": raw.get("eos_token_id", tc.get("eos_token_id", 200006)),
            "pad_token_id": tc.get("pad_token_id"),
            "image_token_id": int(raw.get("image_token_id", 200054)),
            "image_marker_id": int(raw.get("image_marker_id", 200005)),
        }
        if "vision_config" in raw and raw["vision_config"] is not None:
            kwargs["vision_config"] = Inkling2VisionConfig.from_hf_dict(
                raw["vision_config"], text_hidden_size=int(kwargs["hidden_size"])
            )
        if "mtp_config" in raw and raw["mtp_config"] is not None:
            kwargs["mtp_config"] = Inkling2DSparkConfig.from_hf_dict(
                raw["mtp_config"],
                vocab_size=int(kwargs["vocab_size"]),
                unpadded_vocab_size=int(kwargs["unpadded_vocab_size"]),
                final_logit_softcapping=float(kwargs["final_logit_softcapping"]),
            )
        kwargs.update(overrides)
        return cls(**kwargs)


def get_preset_config(
    name: str,
    multimodal: bool = False,
    mtp: bool = False,
    **overrides: Any,
) -> Inkling2LoopConfig:
    """Return a named configuration preset with optional field overrides."""
    presets: dict[str, dict[str, Any]] = {
        "inkling2_mini": {},
        "proxy_tiny": {
            "vocab_size": 50304,
            "unpadded_vocab_size": 50257,
            "hidden_size": 512,
            "num_hidden_layers": 12,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 64,
            "swa_num_attention_heads": 8,
            "swa_num_key_value_heads": 4,
            "swa_head_dim": 64,
            "sliding_window_size": 256,
            "d_rel": 8,
            "rel_extent": 256,
            "log_scaling_n_floor": 512,
            "n_layers_per_attn_res_block": 4,
            "n_routed_experts": 32,
            "num_experts_per_tok": 4,
            "moe_intermediate_size": 256,
            "loop_layer_index_start": 4,
            "loop_layer_index_end": 8,
            "loop_num_passes": 3,
            "loop_gate_rank": 32,
            "max_position_embeddings": 4096,
            "image_token_id": 50254,
            "image_marker_id": 50253,
        },
        "proxy_small": {
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "hidden_size": 768,
            "num_hidden_layers": 16,
            "num_attention_heads": 12,
            "num_key_value_heads": 4,
            "head_dim": 64,
            "swa_num_attention_heads": 12,
            "swa_num_key_value_heads": 4,
            "swa_head_dim": 64,
            "sliding_window_size": 512,
            "d_rel": 16,
            "rel_extent": 512,
            "log_scaling_n_floor": 1024,
            "n_layers_per_attn_res_block": 4,
            "n_routed_experts": 64,
            "num_experts_per_tok": 6,
            "moe_intermediate_size": 384,
            "loop_layer_index_start": 4,
            "loop_layer_index_end": 12,
            "loop_num_passes": 3,
            "loop_gate_rank": 48,
            "max_position_embeddings": 8192,
        },
        "proxy_medium": {
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "hidden_size": 1280,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "swa_num_attention_heads": 16,
            "swa_num_key_value_heads": 4,
            "swa_head_dim": 128,
            "sliding_window_size": 1024,
            "d_rel": 16,
            "rel_extent": 1024,
            "log_scaling_n_floor": 2048,
            "n_layers_per_attn_res_block": 6,
            "n_routed_experts": 64,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 640,
            "loop_layer_index_start": 6,
            "loop_layer_index_end": 18,
            "loop_num_passes": 3,
            "loop_gate_rank": 64,
            "max_position_embeddings": 16384,
        },
    }
    if name not in presets:
        raise ValueError(f"Unknown preset '{name}'. Available: {sorted(presets)}")
    cfg = dict(presets[name])
    cfg.update(overrides)
    if multimodal and cfg.get("vision_config") is None:
        hidden_size = int(cfg.get("hidden_size", 2304))
        cfg["vision_config"] = Inkling2VisionConfig.for_text_config(hidden_size)
    out = Inkling2LoopConfig(**cfg)
    if mtp and out.mtp_config is None:
        out.mtp_config = Inkling2DSparkConfig.for_text_config(
            hidden_size=out.hidden_size,
            num_attention_heads=out.num_attention_heads,
            num_key_value_heads=out.num_key_value_heads,
            head_dim=out.head_dim,
            total_effective_layers=out.total_effective_layers,
            vocab_size=out.vocab_size,
            unpadded_vocab_size=out.unpadded_vocab_size,
            sliding_window_size=out.sliding_window_size,
            max_position_embeddings=out.max_position_embeddings,
        )
    return out
