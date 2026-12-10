"""Configuration schema and scale presets for Inkling-2-Mini looped MoE models."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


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

    # Runtime execution controls for MI300X training and QAT emulation
    use_hip_kernels: bool = True
    loop_checkpointing: bool = False
    layer_checkpointing: bool = False
    moe_dispatch_mode: str = "grouped_mm"  # "grouped_mm", "sorted", or "reference"
    qat_mode: str | None = None  # None, "nvfp4", "mxfp8", or "mixed"

    extra: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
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
            "final_logit_softcapping": tc.get("final_logit_softcapping", 30.0),
            "max_position_embeddings": tc.get("model_max_length", tc.get("max_position_embeddings", 1048576)),
            "eos_token_id": raw.get("eos_token_id", tc.get("eos_token_id", 200006)),
            "pad_token_id": tc.get("pad_token_id"),
        }
        kwargs.update(overrides)
        return cls(**kwargs)


def get_preset_config(name: str, **overrides: Any) -> Inkling2LoopConfig:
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
    return Inkling2LoopConfig(**cfg)
