"""NVCC toolchain configuration and NCCL / CUDA header & library discovery.

``<nccl_device.h>`` is header-only (single-pass ``nvcc``, no ``-rdc=true``, no
``nvlink``, no static device library), but requires NVCC (not NVRTC) with C++17
and the NCCL include directory. Disabling unused GIN sub-backends via
``-DNCCL_GIN_*_ENABLE=0`` lets NVCC dead-code-eliminate the runtime backend
switch inside ``ncclGinCallImpl``. Note that at least one GIN backend must
remain enabled in ``<nccl_device.h>`` so ``ncclGinCallImpl`` does not deduce
``void`` for non-template GIN helper definitions.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from tirx_distributed.common.cuda_codegen import register_cuda_header_tag

GinBackend = Literal["gdaki", "proxy", "gpi", "efa_gda"]

NCCL_DEVICE_HEADER_TAG = "nccl_device"
_NCCL_DEVICE_HEADER_SNIPPET = """\
#include <nccl.h>
#include <nccl_device.h>
"""

_GIN_BACKEND_MACROS: dict[str, str] = {
    "gdaki": "NCCL_GIN_GDAKI_ENABLE",
    "proxy": "NCCL_GIN_PROXY_ENABLE",
    "gpi": "NCCL_GIN_GPI_ENABLE",
    "efa_gda": "NCCL_GIN_EFA_GDA_ENABLE",
}


def _has_nccl_device_header(path: Path) -> bool:
    return (
        (path / "nccl.h").is_file()
        and (path / "nccl_device.h").is_file()
        and (path / "nccl_device" / "host.h").is_file()
    )


def _find_so_in_dir(lib_dir: Path, base_name: str, preferred_exact: Sequence[str]) -> Path | None:
    """Return the preferred shared library file inside ``lib_dir`` (if any)."""
    if not lib_dir.is_dir():
        return None
    for exact in preferred_exact:
        cand = lib_dir / exact
        if cand.exists():
            return cand
    matches = sorted(lib_dir.glob(f"{base_name}.so.*"))
    return matches[0] if matches else None


def _find_nccl_so_in_dir(lib_dir: Path) -> Path | None:
    return _find_so_in_dir(lib_dir, "libnccl", ("libnccl.so", "libnccl.so.2"))


def _find_cudart_so_in_dir(lib_dir: Path) -> Path | None:
    return _find_so_in_dir(
        lib_dir, "libcudart", ("libcudart.so", "libcudart.so.13", "libcudart.so.12")
    )


def _find_nccl_lib_dir_under_root(root: Path) -> Path | None:
    for rel in ("lib", "lib64", "lib/x86_64-linux-gnu", "lib/aarch64-linux-gnu"):
        cand = root / rel
        if _find_nccl_so_in_dir(cand) is not None:
            return cand
    return None


def _find_cudart_lib_dir_under_root(root: Path) -> Path | None:
    for rel in ("lib64", "lib", "lib/x86_64-linux-gnu", "lib/aarch64-linux-gnu"):
        cand = root / rel
        if _find_cudart_so_in_dir(cand) is not None:
            return cand
    return None


def _dedupe_paths(raw: Sequence[Path]) -> list[Path]:
    seen: set[Path] = set()
    roots: list[Path] = []
    for path in raw:
        if path not in seen:
            seen.add(path)
            roots.append(path)
    return roots


def _candidate_nccl_roots() -> list[Path]:
    """Ordered, deduplicated candidate prefixes for NCCL headers and shared libraries."""
    raw: list[Path] = []
    if env_home := os.environ.get("NCCL_HOME"):
        raw.append(Path(env_home).expanduser())

    try:
        import nvidia.nccl as _nv_nccl  # type: ignore[import-not-found]

        for entry in getattr(_nv_nccl, "__path__", ()):
            raw.append(Path(entry))
    except Exception:
        pass

    raw.append(Path(sys.prefix))
    raw.extend([Path("/usr/local"), Path("/usr")])
    return _dedupe_paths(raw)


def _candidate_cuda_roots() -> list[Path]:
    """Ordered, deduplicated candidate prefixes for CUDA headers and libcudart."""
    raw: list[Path] = []
    for var in ("CUDA_HOME", "CUDA_PATH"):
        if env_home := os.environ.get(var):
            raw.append(Path(env_home).expanduser())

    try:
        import nvidia.cuda_runtime as _nv_cudart  # type: ignore[import-not-found]

        for entry in getattr(_nv_cudart, "__path__", ()):
            raw.append(Path(entry))
    except Exception:
        pass

    raw.extend([Path("/usr/local/cuda"), Path(sys.prefix), Path("/usr/local"), Path("/usr")])
    return _dedupe_paths(raw)


def discover_nccl_paths(
    explicit_include: str | os.PathLike[str] | None = None,
    explicit_lib_dir: str | os.PathLike[str] | None = None,
) -> tuple[Path | None, Path | None]:
    """Locate matching ``(include_dir, lib_dir)`` for NCCL Device API.

    Prefers a paired ``(root/include, root/lib*)`` containing both
    ``nccl.h`` + ``nccl_device.h`` + ``nccl_device/host.h`` and ``libnccl.so*``
    so headers and shared library come from the same NCCL installation rather
    than mixing versions across pip/conda/system prefixes.
    """
    inc_dir: Path | None = None
    lib_dir: Path | None = None

    if explicit_include is not None:
        inc_dir = Path(explicit_include).expanduser()
    elif env_inc := os.environ.get("NCCL_INCLUDE_DIR"):
        cand = Path(env_inc).expanduser()
        if _has_nccl_device_header(cand):
            inc_dir = cand

    if explicit_lib_dir is not None:
        lib_dir = Path(explicit_lib_dir).expanduser()
    elif env_lib := os.environ.get("NCCL_LIB_DIR"):
        cand = Path(env_lib).expanduser()
        if _find_nccl_so_in_dir(cand) is not None:
            lib_dir = cand

    # If one side was explicitly pinned, prefer the sibling directory under the same prefix.
    if inc_dir is not None and lib_dir is None:
        lib_dir = _find_nccl_lib_dir_under_root(inc_dir.parent)
    if lib_dir is not None and inc_dir is None:
        sibling_inc = lib_dir.parent / "include"
        if _has_nccl_device_header(sibling_inc):
            inc_dir = sibling_inc

    if inc_dir is not None and lib_dir is not None:
        return inc_dir, lib_dir

    roots = _candidate_nccl_roots()

    # Pass 1: prefer a single prefix providing both headers and libnccl.so*.
    if inc_dir is None or lib_dir is None:
        for root in roots:
            r_inc = root / "include"
            r_lib = _find_nccl_lib_dir_under_root(root)
            if _has_nccl_device_header(r_inc) and r_lib is not None:
                if inc_dir is None:
                    inc_dir = r_inc
                if lib_dir is None:
                    lib_dir = r_lib
                return inc_dir, lib_dir

    # Pass 2: fallback to split include / lib prefixes.
    if inc_dir is None:
        for root in roots:
            r_inc = root / "include"
            if _has_nccl_device_header(r_inc):
                inc_dir = r_inc
                break
    if lib_dir is None:
        for root in roots:
            if (r_lib := _find_nccl_lib_dir_under_root(root)) is not None:
                lib_dir = r_lib
                break

    return inc_dir, lib_dir


def discover_cuda_paths(
    explicit_include: str | os.PathLike[str] | None = None,
    explicit_lib_dir: str | os.PathLike[str] | None = None,
) -> tuple[Path | None, Path | None]:
    """Locate matching ``(cuda_include_dir, cuda_lib_dir)`` across toolkit and pip wheels."""
    inc_dir: Path | None = Path(explicit_include).expanduser() if explicit_include is not None else None
    lib_dir: Path | None = Path(explicit_lib_dir).expanduser() if explicit_lib_dir is not None else None

    if inc_dir is not None and not inc_dir.is_dir():
        inc_dir = None
    if lib_dir is not None and not lib_dir.is_dir():
        lib_dir = None

    if inc_dir is not None and lib_dir is None:
        lib_dir = _find_cudart_lib_dir_under_root(inc_dir.parent)
    if lib_dir is not None and inc_dir is None:
        sibling = lib_dir.parent / "include"
        if (sibling / "cuda_runtime.h").is_file():
            inc_dir = sibling

    if inc_dir is not None and lib_dir is not None:
        return inc_dir, lib_dir

    roots = _candidate_cuda_roots()
    for root in roots:
        r_inc = root / "include"
        r_lib = _find_cudart_lib_dir_under_root(root)
        if (r_inc / "cuda_runtime.h").is_file() and r_lib is not None:
            return inc_dir or r_inc, lib_dir or r_lib

    if inc_dir is None:
        for root in roots:
            r_inc = root / "include"
            if (r_inc / "cuda_runtime.h").is_file():
                inc_dir = r_inc
                break
    if lib_dir is None:
        for root in roots:
            if (r_lib := _find_cudart_lib_dir_under_root(root)) is not None:
                lib_dir = r_lib
                break

    return inc_dir, lib_dir


def nccl_link_flag(lib_dir: Path | None) -> str:
    """Return the linker flag for NCCL (handles pip wheels shipping only ``libnccl.so.2``)."""
    if lib_dir is not None and lib_dir.is_dir():
        if (lib_dir / "libnccl.so").exists():
            return "-lnccl"
        if (so := _find_nccl_so_in_dir(lib_dir)) is not None:
            return f"-l:{so.name}"
    return "-lnccl"


def cudart_link_flag(lib_dir: Path | None) -> str:
    """Return the linker flag for CUDA runtime (handles wheel-only ``libcudart.so.12/13``)."""
    if lib_dir is not None and lib_dir.is_dir():
        if (lib_dir / "libcudart.so").exists():
            return "-lcudart"
        if (so := _find_cudart_so_in_dir(lib_dir)) is not None:
            return f"-l:{so.name}"
    return "-lcudart"


def backend_config(
    *,
    arch: str | None = None,
    nccl_include: str | os.PathLike[str] | None = None,
    gin_backends: Iterable[GinBackend] | None = ("gdaki",),
    std: str = "c++17",
    fast_math: bool = True,
    extra_nvcc: Sequence[str] = (),
    ptxas: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return a TVM ``backend_config`` dict ready for ``txl.device_entry`` or ``Target``.

    Parameters
    ----------
    gin_backends
        Non-empty iterable of GIN sub-backends to enable (``"gdaki"``,
        ``"proxy"``, ``"gpi"``, ``"efa_gda"``), or ``None`` to leave
        ``<nccl_device.h>`` defaults untouched. Passing an empty iterable is
        rejected because disabling all four ``NCCL_GIN_*_ENABLE`` macros makes
        ``ncclGinCallImpl`` deduce ``void`` and fails ``<nccl_device.h>``
        compilation even in LSA/Multimem-only kernels. For pure LSA/Multimem
        kernels, pass ``gin_backends=("proxy",)`` or ``gin_backends=None``.
    """
    enabled: set[str] | None = None
    if gin_backends is not None:
        enabled = set()
        for name in gin_backends:
            if name not in _GIN_BACKEND_MACROS:
                raise ValueError(
                    f"Unknown gin backend {name!r}; expected entries from {tuple(_GIN_BACKEND_MACROS)}"
                )
            enabled.add(name)
        if not enabled:
            raise ValueError(
                "gin_backends cannot be empty: disabling all NCCL_GIN_*_ENABLE macros breaks "
                "<nccl_device.h> compilation (ncclGinCallImpl deduces void). "
                "Pass gin_backends=('proxy',) or gin_backends=None for LSA/Multimem-only kernels."
            )

    nvcc_flags: list[str] = [f"--std={std}"]
    if fast_math:
        nvcc_flags.append("--use_fast_math")

    include_dir, _ = discover_nccl_paths(explicit_include=nccl_include)
    if include_dir is not None:
        nvcc_flags.append(f"-I{include_dir}")

    if enabled is not None:
        for name, macro in _GIN_BACKEND_MACROS.items():
            nvcc_flags.append(f"-D{macro}={1 if name in enabled else 0}")

    nvcc_flags.extend(str(flag) for flag in extra_nvcc)

    cuda_cfg: dict[str, Any] = {
        "compiler": "nvcc",
        "nvcc": nvcc_flags,
    }
    if arch is not None:
        cuda_cfg["arch"] = arch
    if ptxas is not None:
        cuda_cfg["ptxas"] = [str(x) for x in ptxas]

    return {"cuda": cuda_cfg}


def ensure_nccl_header_tag() -> None:
    """Register the top-of-file ``nccl_device`` CUDA header tag (works offline too)."""
    register_cuda_header_tag(
        NCCL_DEVICE_HEADER_TAG,
        _NCCL_DEVICE_HEADER_SNIPPET,
        position="top",
    )


ensure_nccl_header_tag()

__all__ = [
    "backend_config",
    "discover_nccl_paths",
]
