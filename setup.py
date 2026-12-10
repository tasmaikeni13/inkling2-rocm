"""Package setup for inkling2-rocm.

Standard editable installs (`pip install -e .`) leave compiled HIP kernels out of
the wheel so they compile lazily on first import into the user cache directory.
Set `INKLING_BUILD_HIP=1` when building a wheel that bundles prebuilt `gfx942`
machine code ahead of time.
"""

from __future__ import annotations

import os
from pathlib import Path
from setuptools import setup


ext_modules = []
cmdclass = {}

# Opt into ahead of time compilation only when explicitly requested via env var.
# This keeps plain editable installs fast and independent of system build tools.
if os.environ.get("INKLING_BUILD_HIP", "0") == "1":
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension
    from inkling2_rocm.kernels.build import get_hip_cflags, get_hip_ldflags

    # Collect both device kernels (.hip) and the PyTorch C++ pybind11 host glue (.cpp).
    csrc_dir = Path("inkling2_rocm/kernels/csrc")
    sources = sorted(str(p) for p in csrc_dir.glob("*.hip")) + sorted(str(p) for p in csrc_dir.glob("*.cpp"))
    build_dir = Path("build/hip_aot")

    # PyTorch names its GPU extension builder CUDAExtension even when targeting HIP under ROCm.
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
