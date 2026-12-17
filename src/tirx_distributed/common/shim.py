"""Reusable on-demand C++ shared-library compiler & cache for thin host shims.

Communication libraries frequently evolve host C/C++ struct layouts across minor
versions (e.g. ``ncclDevCommRequirements_t`` across NCCL 2.29–2.32, verbs/mlx5
structs, vendor RDMA headers). Instead of maintaining fragile Python ``ctypes``
mirrors or requiring Cython/pybind11 wheels, each binding ships a tiny ~150-line
``shim.cpp`` with a stable ``extern "C"`` ABI and compiles it once on demand
against the host machine's own headers.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX
    _fcntl = None

_POINTER_MAX = (1 << (8 * ctypes.sizeof(ctypes.c_void_p))) - 1
_SHIM_CACHE_SCHEMA_VERSION = "v2"
_TRACKED_DEPENDENCY_HEADERS: tuple[str, ...] = (
    "nccl.h",
    "nccl_device.h",
    "nccl_device/host.h",
    "nccl_device/core.h",
    "nccl_device/comm.h",
    "nccl_device/net_device.h",
    "nccl_device/impl/comm__types.h",
    "nccl_device/impl/core__types.h",
    "nccl_device/impl/lsa_barrier__types.h",
    "nccl_device/impl/gin_barrier__types.h",
    "cuda_runtime.h",
    "cuda_runtime_api.h",
    "cuda.h",
)


class ShimBuildError(RuntimeError):
    """Raised when on-demand compilation of a host C++ shim fails."""


def checked_int(name: str, value: int, maximum: int, *, minimum: int = 0) -> int:
    """Check an integer before ctypes can silently narrow it."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}], got {value}")
    return value


def as_void_p(ptr: ctypes.c_void_p | int) -> ctypes.c_void_p:
    """Coerce an integer address or ``ctypes.c_void_p`` into ``ctypes.c_void_p``."""
    if isinstance(ptr, ctypes.c_void_p):
        return ptr
    return ctypes.c_void_p(as_ptr_int(ptr))


def as_ptr_int(ptr: ctypes.c_void_p | int) -> int:
    """Return the integer address of a native pointer."""
    if isinstance(ptr, ctypes.c_void_p):
        return int(ptr.value or 0)
    return checked_int("pointer address", ptr, _POINTER_MAX)


_LOADED_LIBS: dict[Path, ctypes.CDLL] = {}
_LOAD_LOCK = threading.Lock()


def default_cache_dir(cache_dir: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the on-disk shim cache directory."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    if env_dir := os.environ.get("TIRX_DISTRIBUTED_CACHE_DIR"):
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "tirx-distributed"


def find_cxx() -> str | None:
    """Honor the configured host compiler before probing the search path."""
    return os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")


def build_cpp_shim_command(
    *,
    source_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    include_dirs: Sequence[str | os.PathLike[str]] = (),
    lib_dirs: Sequence[str | os.PathLike[str]] = (),
    libs: Sequence[str] = (),
    extra_flags: Sequence[str] = (),
    cxx: str | None = None,
    std: str = "c++17",
) -> list[str]:
    """Build the C++ shared-library compile command (pure helper, offline testable)."""
    compiler = cxx or find_cxx() or "g++"
    cmd = [
        compiler,
        "-O2",
        "-shared",
        "-fPIC",
        f"-std={std}",
        str(source_path),
        "-o",
        str(output_path),
    ]
    for flag in extra_flags:
        cmd.append(str(flag))
    for inc in include_dirs:
        cmd.append(f"-I{inc}")
    for lib_dir in lib_dirs:
        cmd.extend([f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}"])
    for lib in libs:
        cmd.append(lib if str(lib).startswith("-l") else f"-l{lib}")
    return cmd


def _stat_fingerprint(path: Path) -> str | None:
    try:
        resolved = path.resolve()
        st = resolved.stat()
    except OSError:
        return None
    return f"{resolved}:{st.st_size}:{st.st_mtime_ns}"


def _dependency_fingerprints(
    probe_cmd: Sequence[str],
    include_dirs: Sequence[str | os.PathLike[str]],
    lib_dirs: Sequence[str | os.PathLike[str]],
) -> list[str]:
    fps: list[str] = [
        f"schema={_SHIM_CACHE_SCHEMA_VERSION}",
        f"plat={sys.platform}:{platform.machine()}:ptr={ctypes.sizeof(ctypes.c_void_p)}",
    ]
    if probe_cmd:
        compiler_bin = shutil.which(probe_cmd[0]) or probe_cmd[0]
        if (fp := _stat_fingerprint(Path(compiler_bin))) is not None:
            fps.append(f"cxx={fp}")
    for inc in include_dirs:
        inc_path = Path(inc)
        for rel in _TRACKED_DEPENDENCY_HEADERS:
            if (fp := _stat_fingerprint(inc_path / rel)) is not None:
                fps.append(f"hdr:{rel}={fp}")
    for lib_dir in lib_dirs:
        lib_path = Path(lib_dir)
        for pattern in ("libnccl.so*", "libcudart.so*"):
            for candidate in sorted(lib_path.glob(pattern)):
                if (fp := _stat_fingerprint(candidate)) is not None:
                    fps.append(f"lib:{candidate.name}={fp}")
    return fps


def compute_shim_cache_key(
    source_path: Path,
    probe_cmd: Sequence[str],
    *,
    include_dirs: Sequence[str | os.PathLike[str]] = (),
    lib_dirs: Sequence[str | os.PathLike[str]] = (),
    extra_fingerprint: Sequence[str] = (),
) -> str:
    """Return a deterministic 16-hex cache key covering source, flags, headers, and ABI."""
    src_bytes = source_path.read_bytes()
    meta = [
        *probe_cmd,
        *_dependency_fingerprints(probe_cmd, include_dirs, lib_dirs),
        *(str(item) for item in extra_fingerprint),
    ]
    payload = src_bytes + b"\0" + "\0".join(meta).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


@contextmanager
def _build_file_lock(lock_path: Path):
    if _fcntl is None:  # pragma: no cover
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+b") as lock_file:
        _fcntl.flock(lock_file.fileno(), _fcntl.LOCK_EX)
        try:
            yield
        finally:
            _fcntl.flock(lock_file.fileno(), _fcntl.LOCK_UN)


def compile_and_load_shim(
    *,
    name: str,
    source_path: str | os.PathLike[str],
    include_dirs: Sequence[str | os.PathLike[str]] = (),
    lib_dirs: Sequence[str | os.PathLike[str]] = (),
    libs: Sequence[str] = (),
    extra_flags: Sequence[str] = (),
    cxx: str | None = None,
    std: str = "c++17",
    cache_dir: str | os.PathLike[str] | None = None,
    bind_fn: Callable[[ctypes.CDLL], ctypes.CDLL] | None = None,
) -> ctypes.CDLL:
    """Compile ``source_path`` into a cached ``.so`` (locked + atomic rename) and load it."""
    src = Path(source_path).resolve()
    probe_cmd = build_cpp_shim_command(
        source_path=src,
        output_path=Path(f"lib{name}.so"),
        include_dirs=include_dirs,
        lib_dirs=lib_dirs,
        libs=libs,
        extra_flags=extra_flags,
        cxx=cxx,
        std=std,
    )
    digest = compute_shim_cache_key(
        src, probe_cmd, include_dirs=include_dirs, lib_dirs=lib_dirs
    )
    out_dir = default_cache_dir(cache_dir) / f"{name}_{digest}"
    so_path = out_dir / f"lib{name}.so"

    with _LOAD_LOCK:
        if so_path in _LOADED_LIBS:
            return _LOADED_LIBS[so_path]

        if not so_path.is_file():
            out_dir.mkdir(parents=True, exist_ok=True)
            with _build_file_lock(out_dir / f".{name}.lock"):
                if not so_path.is_file():
                    tmp_fd, tmp_name = tempfile.mkstemp(
                        dir=out_dir, prefix=f".tmp_{name}_", suffix=".so"
                    )
                    os.close(tmp_fd)
                    tmp_path = Path(tmp_name)
                    cmd = build_cpp_shim_command(
                        source_path=src,
                        output_path=tmp_path,
                        include_dirs=include_dirs,
                        lib_dirs=lib_dirs,
                        libs=libs,
                        extra_flags=extra_flags,
                        cxx=probe_cmd[0],
                        std=std,
                    )
                    try:
                        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    except OSError as exc:
                        tmp_path.unlink(missing_ok=True)
                        raise ShimBuildError(
                            f"Failed to invoke C++ compiler for host shim {name!r}: {exc}"
                        ) from exc
                    if proc.returncode != 0:
                        tmp_path.unlink(missing_ok=True)
                        raise ShimBuildError(
                            f"Failed to compile host shim {name!r}:\n"
                            f"  cmd: {' '.join(cmd)}\n"
                            f"  stderr:\n{proc.stderr}"
                        )
                    os.replace(tmp_path, so_path)

        try:
            lib = ctypes.CDLL(str(so_path))
        except OSError as exc:
            raise ShimBuildError(
                f"Compiled host shim {name!r} at {so_path}, but dlopen failed: {exc}"
            ) from exc
        if bind_fn is not None:
            lib = bind_fn(lib)
        _LOADED_LIBS[so_path] = lib
        return lib


__all__ = [
    "ShimBuildError",
    "as_ptr_int",
    "as_void_p",
    "build_cpp_shim_command",
    "compile_and_load_shim",
]
