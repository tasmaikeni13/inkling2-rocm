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

"""Package setup for inkling2-rocm (set INKLING_BUILD_HIP=1 for AOT gfx942 extension)."""

from __future__ import annotations

import os
from pathlib import Path
from setuptools import setup


ext_modules = []
cmdclass = {}

if os.environ.get("INKLING_BUILD_HIP", "0") == "1":
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension
    from inkling2_rocm.kernels.build import get_hip_cflags, get_hip_ldflags

    csrc_dir = Path("inkling2_rocm/kernels/csrc")
    sources = sorted(str(p) for p in csrc_dir.glob("*.hip")) + sorted(str(p) for p in csrc_dir.glob("*.cpp"))
    build_dir = Path("build/hip_aot")
    ext_modules.append(
        CUDAExtension(
            name="inkling2_rocm._hip_kernels",
            sources=sources,
            extra_compile_args={"cxx": ["-O3"], "nvcc": get_hip_cflags()},
            extra_link_args=get_hip_ldflags(build_dir),
        )
    )
    cmdclass["build_ext"] = BuildExtension

setup(ext_modules=ext_modules, cmdclass=cmdclass)
