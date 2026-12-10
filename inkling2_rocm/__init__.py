"""Standalone PyTorch and custom AMD ROCm HIP (gfx942) package for Inkling-2-Mini.

Exports the configuration schema, preset constructors, base text decoder module,
and causal language modeling wrapper.
"""

from .config import Inkling2LoopConfig, get_preset_config
from .model import Inkling2LoopForCausalLM, Inkling2LoopTextModel

__all__ = [
    "Inkling2LoopConfig",
    "Inkling2LoopTextModel",
    "Inkling2LoopForCausalLM",
    "get_preset_config",
]
