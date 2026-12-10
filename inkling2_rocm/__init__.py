# Copyright 2026 Tasmai Keni
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Zero-Megatron PyTorch + AMD ROCm/HIP (gfx942) training ecosystem for Inkling-2-Mini."""

from .config import Inkling2LoopConfig, get_preset_config
from .model import Inkling2LoopForCausalLM, Inkling2LoopTextModel

__all__ = [
    "Inkling2LoopConfig",
    "Inkling2LoopTextModel",
    "Inkling2LoopForCausalLM",
    "get_preset_config",
]
