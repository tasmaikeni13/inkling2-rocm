"""Standalone PyTorch and custom AMD ROCm HIP (gfx942) package for Inkling-2-Mini.

Exports the configuration schema, preset constructors, base text decoder module,
and causal language modeling wrapper.
"""

from .config import Inkling2DSparkConfig, Inkling2LoopConfig, Inkling2VisionConfig, get_preset_config
from .dspark import DSparkKVCache, Inkling2DSparkModel, load_dspark_model
from .generate import (
    GenerationResult,
    GenerationStats,
    Inkling2GenerationCache,
    generate,
    generate_chat,
)
from .loss import softcapped_linear_cross_entropy
from .model import (
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopModel,
    Inkling2LoopTextModel,
)
from .vision import (
    Inkling2ImageProcessor,
    Inkling2MultimodalProcessor,
    Inkling2VisionModel,
)

__all__ = [
    "DSparkKVCache",
    "GenerationResult",
    "GenerationStats",
    "Inkling2DSparkConfig",
    "Inkling2DSparkModel",
    "Inkling2GenerationCache",
    "Inkling2ImageProcessor",
    "Inkling2LoopConfig",
    "Inkling2LoopForCausalLM",
    "Inkling2LoopForConditionalGeneration",
    "Inkling2LoopModel",
    "Inkling2LoopTextModel",
    "Inkling2MultimodalProcessor",
    "Inkling2VisionConfig",
    "Inkling2VisionModel",
    "generate",
    "generate_chat",
    "get_preset_config",
    "load_dspark_model",
    "softcapped_linear_cross_entropy",
]
