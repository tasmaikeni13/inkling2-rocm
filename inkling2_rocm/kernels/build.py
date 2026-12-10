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

"""HIP C++ extension builder targeting AMD Instinct MI300X (gfx942)."""

from __future__ import annotations

import glob
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch


_CACHED_EXT: Any = None


def _find_rocm_bitcode_dir() -> str | None:
    candidates = []
    # 1. PyTorch bundled _rocm_sdk_core
    for sp in sys.path:
        if sp:
            candidates.extend(glob.glob(os.path.join(sp, "_rocm_sdk_core", "**", "bitcode"), recursive=True))
    # 2. System /opt/rocm
    rocm_home = os.environ.get("ROCM_PATH") or os.environ.get("ROCM_HOME") or "/opt/rocm"
    candidates.extend(glob.glob(os.path.join(rocm_home, "**", "bitcode"), recursive=True))
    for d in candidates:
        if os.path.isfile(os.path.join(d, "ockl.bc")):
            return d
    return None


def get_hip_cflags() -> list[str]:
    arch = os.environ.get("PYTORCH_ROCM_ARCH", "gfx942")
    flags = ["-O3", f"--offload-arch={arch}"]
    bc_dir = _find_rocm_bitcode_dir()
    if bc_dir is not None:
        flags.append(f"--rocm-device-lib-path={bc_dir}")
    return flags


def get_hip_ldflags(build_dir: Path) -> list[str]:
    """Ensure ``-lamdhip64`` resolves against PyTorch's bundled ``_rocm_sdk_core/lib/libamdhip64.so.*``."""
    flags: list[str] = []
    for sp in sys.path:
        if not sp:
            continue
        for libdir in glob.glob(os.path.join(sp, "_rocm_sdk_core", "lib")):
            if os.path.isfile(os.path.join(libdir, "libamdhip64.so")):
                return flags
            versioned = sorted(glob.glob(os.path.join(libdir, "libamdhip64.so.*")))
            if versioned:
                shim_dir = build_dir / "lib"
                shim_dir.mkdir(parents=True, exist_ok=True)
                shim = shim_dir / "libamdhip64.so"
                target = Path(versioned[0])
                if not shim.exists() or os.path.realpath(shim) != str(target.resolve()):
                    shim.unlink(missing_ok=True)
                    shim.symlink_to(target)
                flags.append(f"-L{shim_dir}")
                flags.append(f"-Wl,-rpath,{libdir}")
                return flags
    rocm_lib = os.path.join(os.environ.get("ROCM_PATH") or "/opt/rocm", "lib")
    if os.path.isdir(rocm_lib):
        flags.append(f"-L{rocm_lib}")
    return flags


def _stage_sources(csrc_dir: Path, stage_dir: Path) -> list[str]:
    """Stage csrc files into ``stage_dir`` so hipify intermediates never dirty the repo."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    expected = {p.name: p for p in csrc_dir.iterdir() if p.is_file() and p.suffix in {".hip", ".cpp", ".cuh", ".h"}}
    for existing in list(stage_dir.iterdir()):
        if existing.name not in expected and not existing.name.endswith("_hip.hip"):
            existing.unlink(missing_ok=True)
        elif existing.name.endswith("_hip.hip") and existing.name.replace("_hip.hip", ".hip") not in expected:
            existing.unlink(missing_ok=True)

    for name, src in expected.items():
        dst = stage_dir / name
        if (not dst.exists()) or (src.stat().st_mtime > dst.stat().st_mtime) or (src.stat().st_size != dst.stat().st_size):
            shutil.copy2(src, dst)

    sources = sorted(str(stage_dir / name) for name, p in expected.items() if p.suffix in {".hip", ".cpp"})
    return sources


def load_hip_extension(force_rebuild: bool = False, verbose: bool = False) -> Any:
    """JIT-compile (or load cached) gfx942 HIP C++ kernels."""
    global _CACHED_EXT
    if _CACHED_EXT is not None and not force_rebuild:
        return _CACHED_EXT

    # Ensure venv bin (e.g., ninja) is on PATH
    py_bin = str(Path(sys.executable).parent)
    if py_bin not in os.environ.get("PATH", "").split(":"):
        os.environ["PATH"] = py_bin + ":" + os.environ.get("PATH", "")
    os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx942")

    # Try pre-built AOT extension first if installed
    if not force_rebuild:
        try:
            import inkling2_rocm._hip_kernels as prebuilt

            _CACHED_EXT = prebuilt
            return _CACHED_EXT
        except ImportError:
            pass

    from torch.utils.cpp_extension import load

    csrc_dir = Path(__file__).resolve().parent / "csrc"
    if not any(csrc_dir.glob("*.hip")) and not any(csrc_dir.glob("*.cpp")):
        raise FileNotFoundError(f"No HIP/C++ sources found in {csrc_dir}")

    build_dir = Path.home() / ".cache" / "inkling2_rocm" / "hip_build"
    build_dir.mkdir(parents=True, exist_ok=True)
    sources = _stage_sources(csrc_dir, build_dir / "src")

    _CACHED_EXT = load(
        name="inkling2_rocm_hip_ext",
        sources=sources,
        extra_cuda_cflags=get_hip_cflags(),
        extra_cflags=["-O3"],
        extra_ldflags=get_hip_ldflags(build_dir),
        build_directory=str(build_dir),
        verbose=verbose,
    )
    return _CACHED_EXT
