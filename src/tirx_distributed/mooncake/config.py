"""NVCC toolchain configuration and Mooncake PG header / library discovery.

Targets the experimental Mooncake Device API (``device_comm/mooncake_pg_device.cuh`` +
``libmooncake_pg.so``). Device kernels compile single-pass with NVCC C++17
against ``mooncake-pg/include`` and ``mooncake-transfer-engine/include``
(plus ``<nccl_device.h>`` when ``enable_nccl_device=True``).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from tirx_distributed.common.cuda_codegen import register_cuda_header_tag
from tirx_distributed.nccl.config import (
    GinBackend,
    _GIN_BACKEND_MACROS,
    discover_nccl_paths,
)

MOONCAKE_DEVICE_HEADER_TAG = "mooncake_pg_device"
_MOONCAKE_DEVICE_HEADER_SNIPPET = """\
#include <device_comm/mooncake_pg_device.cuh>
"""

_DEVICE_HEADER_REL = Path("device_comm") / "mooncake_pg_device.cuh"
_TE_HEADER_REL = Path("transport") / "device" / "device_ops.cuh"


def _has_pg_device_header(path: Path) -> bool:
    return (path / _DEVICE_HEADER_REL).is_file()


def _has_te_device_header(path: Path) -> bool:
    return (path / _TE_HEADER_REL).is_file()


def _find_pg_so_in_dir(lib_dir: Path) -> Path | None:
    if not lib_dir.is_dir():
        return None
    for name in ("libmooncake_pg.so", "libmooncake_pg.dylib"):
        cand = lib_dir / name
        if cand.is_file():
            return cand
    matches = sorted(lib_dir.glob("libmooncake_pg.so.*"))
    return matches[0] if matches else None


def _mooncake_package_dirs() -> list[Path]:
    """Return installed ``mooncake`` package directories without importing ``mooncake.pg``."""
    try:
        spec = importlib.util.find_spec("mooncake")
    except Exception:
        return []
    if spec is None:
        return []
    dirs: list[Path] = []
    if spec.submodule_search_locations:
        dirs.extend(Path(loc) for loc in spec.submodule_search_locations)
    elif spec.origin:
        dirs.append(Path(spec.origin).parent)
    return dirs


def _candidate_mooncake_roots(explicit_root: str | os.PathLike[str] | None) -> list[Path]:
    roots: list[Path] = []
    if explicit_root is not None:
        roots.append(Path(explicit_root).expanduser())
    if env_root := os.environ.get("MOONCAKE_ROOT"):
        roots.append(Path(env_root).expanduser())
    roots.extend(_mooncake_package_dirs())
    roots.extend([Path(sys.prefix), Path("/usr/local"), Path("/usr")])

    seen: set[str] = set()
    unique: list[Path] = []
    for r in roots:
        key = str(r)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def discover_mooncake_paths(
    *,
    explicit_root: str | os.PathLike[str] | None = None,
    explicit_pg_include: str | os.PathLike[str] | None = None,
    explicit_te_include: str | os.PathLike[str] | None = None,
    explicit_lib: str | os.PathLike[str] | None = None,
) -> tuple[Path | None, Path | None, Path | None]:
    """Locate ``(pg_include_dir, te_include_dir, libmooncake_pg_path)``.

    Any component may be overridden via explicit arguments or environment
    variables (``MOONCAKE_PG_INCLUDE_DIR``, ``MOONCAKE_TE_INCLUDE_DIR``,
    ``MOONCAKE_PG_LIB``, ``MOONCAKE_BUILD_DIR``, ``MOONCAKE_ROOT``).
    """
    pg_inc: Path | None = None
    te_inc: Path | None = None
    pg_lib: Path | None = None

    if explicit_pg_include is not None:
        cand = Path(explicit_pg_include).expanduser()
        if cand.is_dir():
            pg_inc = cand
    elif env_pg := os.environ.get("MOONCAKE_PG_INCLUDE_DIR"):
        cand = Path(env_pg).expanduser()
        if cand.is_dir():
            pg_inc = cand

    if explicit_te_include is not None:
        cand = Path(explicit_te_include).expanduser()
        if cand.is_dir():
            te_inc = cand
    elif env_te := os.environ.get("MOONCAKE_TE_INCLUDE_DIR"):
        cand = Path(env_te).expanduser()
        if cand.is_dir():
            te_inc = cand

    if explicit_lib is not None:
        cand = Path(explicit_lib).expanduser()
        if cand.is_file():
            pg_lib = cand
        elif cand.is_dir():
            pg_lib = _find_pg_so_in_dir(cand)
    elif env_lib := os.environ.get("MOONCAKE_PG_LIB"):
        cand = Path(env_lib).expanduser()
        if cand.is_file():
            pg_lib = cand
        elif cand.is_dir():
            pg_lib = _find_pg_so_in_dir(cand)

    roots = _candidate_mooncake_roots(explicit_root)

    if pg_inc is None:
        for root in roots:
            for cand in (root / "mooncake-pg" / "include", root / "include"):
                if _has_pg_device_header(cand):
                    pg_inc = cand
                    break
            if pg_inc is not None:
                break

    if te_inc is None:
        for root in roots:
            for cand in (root / "mooncake-transfer-engine" / "include", root / "include"):
                if _has_te_device_header(cand):
                    te_inc = cand
                    break
            if te_inc is not None:
                break

    if pg_lib is None:
        lib_dirs: list[Path] = []
        if env_build := os.environ.get("MOONCAKE_BUILD_DIR"):
            bdir = Path(env_build).expanduser()
            lib_dirs.extend([bdir / "mooncake-pg" / "src", bdir])
        for root in roots:
            lib_dirs.extend(
                [
                    root / "build" / "mooncake-pg" / "src",
                    root / "lib",
                    root / "lib64",
                    root,
                ]
            )
        for ldir in lib_dirs:
            found = _find_pg_so_in_dir(ldir)
            if found is not None:
                pg_lib = found
                break

    return pg_inc, te_inc, pg_lib


def backend_config(
    *,
    arch: str | None = None,
    mooncake_root: str | os.PathLike[str] | None = None,
    mooncake_pg_include: str | os.PathLike[str] | None = None,
    mooncake_te_include: str | os.PathLike[str] | None = None,
    enable_rdma: bool = True,
    enable_nccl_device: bool = False,
    nccl_include: str | os.PathLike[str] | None = None,
    gin_backends: Iterable[GinBackend] | None = ("gdaki",),
    std: str = "c++17",
    fast_math: bool = True,
    extra_nvcc: Sequence[str] = (),
    ptxas: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return a TVM ``backend_config`` dict for compiling ``D.mooncake`` kernels."""
    nvcc_flags: list[str] = [f"--std={std}", "-DUSE_CUDA=1"]
    if fast_math:
        nvcc_flags.append("--use_fast_math")
    if not enable_rdma:
        nvcc_flags.append("-DMOONCAKE_PG_DEVICE_DISABLE_RDMA=1")

    pg_inc, te_inc, _ = discover_mooncake_paths(
        explicit_root=mooncake_root,
        explicit_pg_include=mooncake_pg_include,
        explicit_te_include=mooncake_te_include,
    )
    if pg_inc is not None:
        nvcc_flags.append(f"-I{pg_inc}")
    if te_inc is not None and te_inc != pg_inc:
        nvcc_flags.append(f"-I{te_inc}")

    if enable_nccl_device:
        nvcc_flags.append("-DUSE_NCCL_DEVICE=1")
        n_inc, _ = discover_nccl_paths(explicit_include=nccl_include)
        if n_inc is not None:
            nvcc_flags.append(f"-I{n_inc}")
        if gin_backends is not None:
            enabled: set[str] = set()
            for name in gin_backends:
                if name not in _GIN_BACKEND_MACROS:
                    raise ValueError(
                        f"Unknown gin backend {name!r}; expected entries from {tuple(_GIN_BACKEND_MACROS)}"
                    )
                enabled.add(name)
            if not enabled:
                raise ValueError("gin_backends cannot be empty when enable_nccl_device=True")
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


def ensure_mooncake_header_tag() -> None:
    """Register the top-of-file ``mooncake_pg_device`` CUDA header tag."""
    register_cuda_header_tag(
        MOONCAKE_DEVICE_HEADER_TAG,
        _MOONCAKE_DEVICE_HEADER_SNIPPET,
        position="top",
    )


ensure_mooncake_header_tag()

__all__ = [
    "MOONCAKE_DEVICE_HEADER_TAG",
    "backend_config",
    "discover_mooncake_paths",
    "ensure_mooncake_header_tag",
]
