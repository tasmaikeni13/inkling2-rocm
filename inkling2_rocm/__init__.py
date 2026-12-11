"""Standalone PyTorch and custom AMD ROCm HIP (gfx942) package for Inkling-2-Mini.

Exports the configuration schema, preset constructors, base text decoder module,
and causal language modeling wrapper.
"""

from .config import Inkling2LoopConfig, Inkling2VisionConfig, get_preset_config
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
    "Inkling2ImageProcessor",
    "Inkling2LoopConfig",
    "Inkling2LoopForCausalLM",
    "Inkling2LoopForConditionalGeneration",
    "Inkling2LoopModel",
    "Inkling2LoopTextModel",
    "Inkling2MultimodalProcessor",
    "Inkling2VisionConfig",
    "Inkling2VisionModel",
    "get_preset_config",
]
