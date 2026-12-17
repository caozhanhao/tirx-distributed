"""Thin host runtime & on-demand C++ shim wrapper for NCCL Device API.

Covers:
- LSA (NVLink / MNNVL) window registration & host peer pointer queries
- Multimem (NVLS hardware multicast) setup & multicast virtual address queries
- Hybrid / LSA / GIN barrier resource provisioning
- GIN (GPU-Initiated Networking) context / signal / counter provisioning
- Effective ``ncclDevComm`` introspection (``lsa_rank``, ``lsa_size``,
  ``gin_context_count``, ``gin_backend``) + ``ctx.require(...)`` /
  ``ctx.backend_config(...)`` resource & backend matching
- Zero-shim ``from_raw`` interop with externally managed ``ncclDevComm*`` / ``ncclWindow_t``
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tirx_distributed.common.dlpack import DLPackView, KDL_CUDA, dtype_itemsize
from tirx_distributed.common.shim import (
    ShimBuildError,
    as_ptr_int,
    as_void_p,
    build_cpp_shim_command,
    checked_int,
    compile_and_load_shim,
)

from .config import (
    GinBackend,
    backend_config as _nccl_backend_config,
    cudart_link_flag,
    discover_cuda_paths,
    discover_nccl_paths,
    nccl_link_flag,
)

GinConnectionType = Literal["none", "full", "rail", "custom_stride"]
GinType = Literal["auto", "none", "proxy", "gdaki", "gpi", "efa_gda"]
WindowFlag = Literal["default", "coll_symmetric", "strict_ordering", "gin_only"]

_NCCL_UNIQUE_ID_BYTES = 128
_INT32_MAX = (1 << 31) - 1
_SIZE_MAX = (1 << (ctypes.sizeof(ctypes.c_size_t) * 8)) - 1

# Values match nccl_device/core.h (ncclGinConnectionType_t, ncclGinType_t) and nccl.h (NCCL_WIN_*).
_GIN_CONNECTION_TYPE_MAP: dict[str, int] = {
    "none": 0,
    "full": 1,
    "rail": 2,
    "custom_stride": 3,
}

_GIN_TYPE_MAP: dict[str, int] = {
    "auto": 0,
    "none": 0,
    "proxy": 2,
    "gdaki": 3,
    "gpi": 4,
    "efa_gda": 5,
}

# Values match nccl_device/net_device.h (ncclNetDeviceType)
_GIN_NET_DEVICE_TYPE_TO_NAME: dict[int, GinBackend] = {
    2: "proxy",
    3: "gdaki",
    4: "gpi",
    5: "efa_gda",
}

_WINDOW_FLAGS_MAP: dict[str, int] = {
    "default": 0x00,
    "coll_symmetric": 0x01,
    "strict_ordering": 0x02,
    "gin_only": 0x04,
}


class NcclShimError(ShimBuildError):
    """Raised when an NCCL host API call or shim compilation fails."""


class _CTirxDistNcclDevCommConfig(ctypes.Structure):
    _fields_ = [
        ("lsa_multimem", ctypes.c_int32),
        ("barrier_count", ctypes.c_int32),
        ("lsa_barrier_count", ctypes.c_int32),
        ("rail_gin_barrier_count", ctypes.c_int32),
        ("world_gin_barrier_count", ctypes.c_int32),
        ("gin_force_enable", ctypes.c_int32),
        ("gin_context_count", ctypes.c_int32),
        ("gin_signal_count", ctypes.c_int32),
        ("gin_counter_count", ctypes.c_int32),
        ("gin_connection_type", ctypes.c_int32),
        ("gin_exclusive_contexts", ctypes.c_int32),
        ("gin_queue_depth", ctypes.c_int32),
        ("gin_type", ctypes.c_int32),
        ("gin_strong_signals_required", ctypes.c_int32),
        ("gin_va_signals_required", ctypes.c_int32),
        ("gin_custom_stride", ctypes.c_int32),
    ]


class _CTirxDistNcclProperties(ctypes.Structure):
    _fields_ = [
        ("rank", ctypes.c_int32),
        ("nranks", ctypes.c_int32),
        ("cuda_dev", ctypes.c_int32),
        ("device_api_support", ctypes.c_int32),
        ("multimem_support", ctypes.c_int32),
        ("gin_type", ctypes.c_int32),
        ("railed_gin_type", ctypes.c_int32),
        ("n_lsa_teams", ctypes.c_int32),
        ("dev_comm_runtime_size", ctypes.c_uint64),
    ]


class _CTirxDistNcclDevCommInfo(ctypes.Structure):
    _fields_ = [
        ("rank", ctypes.c_int32),
        ("nranks", ctypes.c_int32),
        ("lsa_rank", ctypes.c_int32),
        ("lsa_size", ctypes.c_int32),
        ("gin_context_count", ctypes.c_uint32),
        ("gin_signal_count", ctypes.c_int32),
        ("gin_counter_count", ctypes.c_int32),
        ("gin_backend_type", ctypes.c_int32),
        ("dev_comm_bytes", ctypes.c_uint64),
    ]


def _check_nonneg_int32(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value <= _INT32_MAX):
        raise ValueError(f"{name} must be an int in [0, {_INT32_MAX}], got {value!r}")


def _check_ranks(rank: int, nranks: int) -> None:
    checked_int("nranks", nranks, _INT32_MAX, minimum=1)
    checked_int("rank", rank, nranks - 1)


def _check_unique_id(unique_id: bytes) -> None:
    if not isinstance(unique_id, bytes):
        raise TypeError("unique_id must be bytes")
    if len(unique_id) != _NCCL_UNIQUE_ID_BYTES:
        raise ValueError(f"unique_id must be {_NCCL_UNIQUE_ID_BYTES} bytes, got {len(unique_id)}")


def _window_address(data_ptr: ctypes.c_void_p | int, nbytes: int) -> int:
    checked_int("nbytes", nbytes, _SIZE_MAX, minimum=1)
    return checked_int("data_ptr", as_ptr_int(data_ptr), _SIZE_MAX - nbytes + 1, minimum=1)


@dataclass(frozen=True)
class NcclDevCommConfig:
    """Host-side resource requirements for ``ncclDevCommCreate`` (LSA + Multimem + Barriers + GIN).

    For single-node LSA / Multimem kernels that do not use RDMA GIN, use
    :meth:`NcclDevCommConfig.lsa`. For RDMA GIN, use :meth:`NcclDevCommConfig.gin`.
    ``gin_force_enable`` defaults to ``False`` (deprecated in NCCL 2.32 because it
    silently overrides ``gin_connection_type`` to ``"full"``); express connectivity
    directly via ``gin_connection_type``. A proxy or auto-selected GIN backend
    may need a signal registration for GET visibility even when the caller
    requests zero. The runtime adds an indexed slot only if no GIN barrier
    already supplies the registration.
    """

    # LSA / Multimem / Barriers
    lsa_multimem: bool = False
    barrier_count: int = 0
    lsa_barrier_count: int = 0
    rail_gin_barrier_count: int = 0
    world_gin_barrier_count: int = 0

    # GIN
    gin_force_enable: bool = False
    gin_context_count: int = 4
    gin_signal_count: int = 16
    gin_counter_count: int = 16
    gin_connection_type: GinConnectionType = "full"
    gin_type: GinType = "gdaki"
    gin_exclusive_contexts: bool = False
    gin_queue_depth: int = 0
    gin_strong_signals_required: bool = True
    gin_va_signals_required: bool = True
    gin_custom_stride: int = 1

    def __post_init__(self) -> None:
        if self.gin_connection_type not in _GIN_CONNECTION_TYPE_MAP:
            raise ValueError(
                f"Invalid gin_connection_type={self.gin_connection_type!r}; "
                f"expected one of {tuple(_GIN_CONNECTION_TYPE_MAP)}"
            )
        if self.gin_type not in _GIN_TYPE_MAP:
            raise ValueError(
                f"Invalid gin_type={self.gin_type!r}; expected one of {tuple(_GIN_TYPE_MAP)}"
            )
        for field_name in (
            "barrier_count",
            "lsa_barrier_count",
            "rail_gin_barrier_count",
            "world_gin_barrier_count",
            "gin_context_count",
            "gin_signal_count",
            "gin_counter_count",
            "gin_queue_depth",
        ):
            _check_nonneg_int32(field_name, getattr(self, field_name))
        if (
            isinstance(self.gin_custom_stride, bool)
            or not isinstance(self.gin_custom_stride, int)
            or not (1 <= self.gin_custom_stride <= _INT32_MAX)
        ):
            raise ValueError(
                f"gin_custom_stride must be an int in [1, {_INT32_MAX}], got {self.gin_custom_stride!r}"
            )
        if self.gin_force_enable and self.gin_connection_type != "full":
            raise ValueError(
                "gin_force_enable=True silently overrides gin_connection_type to 'full' in NCCL; "
                "set gin_force_enable=False and use gin_connection_type directly."
            )
        if self.world_gin_barrier_count > 0 and self.gin_connection_type == "rail":
            raise ValueError(
                "world_gin_barrier_count > 0 is incompatible with gin_connection_type='rail'"
            )
        gin_requested = (
            self.gin_context_count > 0
            or self.barrier_count > 0
            or self.gin_signal_count > 0
            or self.gin_counter_count > 0
            or self.rail_gin_barrier_count > 0
            or self.world_gin_barrier_count > 0
        )
        if gin_requested and self.gin_connection_type == "none":
            raise ValueError(
                "GIN resources requested while gin_connection_type='none'; "
                "set gin_connection_type='full'/'rail'/'custom_stride' or use NcclDevCommConfig.lsa()"
            )

    @classmethod
    def lsa(cls, *, barriers: int = 0, multimem: bool = False) -> NcclDevCommConfig:
        """Preset for intra-domain NVLink / MNNVL LSA (+ optional NVLS multimem), GIN disabled."""
        return cls(
            lsa_multimem=multimem,
            lsa_barrier_count=barriers,
            gin_force_enable=False,
            gin_context_count=0,
            gin_signal_count=0,
            gin_counter_count=0,
            gin_connection_type="none",
            gin_type="none",
        )

    @classmethod
    def gin(
        cls,
        *,
        contexts: int = 4,
        signals: int = 16,
        counters: int = 16,
        connection_type: GinConnectionType = "full",
        gin_type: GinType = "gdaki",
        rail_barriers: int = 0,
        world_barriers: int = 0,
        hybrid_barriers: int = 0,
        lsa_barriers: int = 0,
        lsa_multimem: bool = False,
        **kwargs,
    ) -> NcclDevCommConfig:
        """Preset for RDMA GIN (optionally combined with LSA / hybrid barriers).

        Defaults ``gin_type="gdaki"`` to match ``D.nccl.backend_config()``'s
        default ``gin_backends=("gdaki",)`` so host and device GIN backends
        never silently mismatch.
        """
        return cls(
            lsa_multimem=lsa_multimem,
            barrier_count=hybrid_barriers,
            lsa_barrier_count=lsa_barriers,
            rail_gin_barrier_count=rail_barriers,
            world_gin_barrier_count=world_barriers,
            gin_force_enable=False,
            gin_context_count=contexts,
            gin_signal_count=signals,
            gin_counter_count=counters,
            gin_connection_type=connection_type,
            gin_type=gin_type,
            **kwargs,
        )

    def to_c_struct(self) -> _CTirxDistNcclDevCommConfig:
        return _CTirxDistNcclDevCommConfig(
            lsa_multimem=1 if self.lsa_multimem else 0,
            barrier_count=int(self.barrier_count),
            lsa_barrier_count=int(self.lsa_barrier_count),
            rail_gin_barrier_count=int(self.rail_gin_barrier_count),
            world_gin_barrier_count=int(self.world_gin_barrier_count),
            gin_force_enable=1 if self.gin_force_enable else 0,
            gin_context_count=int(self.gin_context_count),
            gin_signal_count=int(self.gin_signal_count),
            gin_counter_count=int(self.gin_counter_count),
            gin_connection_type=_GIN_CONNECTION_TYPE_MAP[self.gin_connection_type],
            gin_exclusive_contexts=1 if self.gin_exclusive_contexts else 0,
            gin_queue_depth=int(self.gin_queue_depth),
            gin_type=_GIN_TYPE_MAP[self.gin_type],
            gin_strong_signals_required=1 if self.gin_strong_signals_required else 0,
            gin_va_signals_required=1 if self.gin_va_signals_required else 0,
            gin_custom_stride=int(self.gin_custom_stride),
        )


@dataclass(frozen=True)
class NcclCommProperties:
    """Snapshot returned by ``ncclCommQueryProperties``."""

    rank: int
    nranks: int
    cuda_dev: int
    device_api_support: bool
    multimem_support: bool
    gin_type: int
    railed_gin_type: int
    n_lsa_teams: int
    dev_comm_runtime_size: int


def shim_source_path() -> Path:
    """Return the path to the bundled ``nccl_shim.cpp`` source file."""
    return Path(__file__).resolve().parent / "nccl_shim.cpp"


def _resolve_shim_dirs(
    *,
    nccl_include: str | os.PathLike[str] | None = None,
    nccl_lib_dir: str | os.PathLike[str] | None = None,
    cuda_include: str | os.PathLike[str] | None = None,
    cuda_lib_dir: str | os.PathLike[str] | None = None,
) -> tuple[list[Path], list[Path], tuple[str, str]]:
    inc_dirs: list[Path] = []
    lib_dirs: list[Path] = []
    n_inc, n_lib = discover_nccl_paths(nccl_include, nccl_lib_dir)
    if n_inc is not None:
        inc_dirs.append(n_inc)
    c_inc, c_lib = discover_cuda_paths(cuda_include, cuda_lib_dir)
    if c_inc is not None:
        inc_dirs.append(c_inc)
    if n_lib is not None:
        lib_dirs.append(n_lib)
    if c_lib is not None:
        lib_dirs.append(c_lib)
    return inc_dirs, lib_dirs, (nccl_link_flag(n_lib), cudart_link_flag(c_lib))


def build_shim_command(
    *,
    output_path: Path,
    cxx: str | None = None,
    nccl_include: str | os.PathLike[str] | None = None,
    nccl_lib_dir: str | os.PathLike[str] | None = None,
    cuda_include: str | os.PathLike[str] | None = None,
    cuda_lib_dir: str | os.PathLike[str] | None = None,
) -> list[str]:
    """Build the C++ compile command for ``nccl/nccl_shim.cpp`` (offline testable)."""
    inc_dirs, lib_dirs, libs = _resolve_shim_dirs(
        nccl_include=nccl_include,
        nccl_lib_dir=nccl_lib_dir,
        cuda_include=cuda_include,
        cuda_lib_dir=cuda_lib_dir,
    )
    return build_cpp_shim_command(
        source_path=shim_source_path(),
        output_path=output_path,
        include_dirs=inc_dirs,
        lib_dirs=lib_dirs,
        libs=libs,
        cxx=cxx,
    )


def _bind_shim_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_int32 = ctypes.c_int32
    c_uint64 = ctypes.c_uint64

    lib.tirx_dist_nccl_compile_version.argtypes = []
    lib.tirx_dist_nccl_compile_version.restype = c_int32

    lib.tirx_dist_nccl_version.argtypes = [ctypes.POINTER(c_int32)]
    lib.tirx_dist_nccl_version.restype = c_int

    lib.tirx_dist_nccl_error_string.argtypes = [c_int]
    lib.tirx_dist_nccl_error_string.restype = ctypes.c_char_p

    lib.tirx_dist_nccl_get_unique_id.argtypes = [ctypes.c_char_p]
    lib.tirx_dist_nccl_get_unique_id.restype = c_int

    lib.tirx_dist_nccl_comm_init_rank.argtypes = [
        ctypes.POINTER(c_void_p),
        c_int32,
        ctypes.c_char_p,
        c_int32,
    ]
    lib.tirx_dist_nccl_comm_init_rank.restype = c_int

    lib.tirx_dist_nccl_comm_destroy.argtypes = [c_void_p]
    lib.tirx_dist_nccl_comm_destroy.restype = c_int

    lib.tirx_dist_nccl_query_properties.argtypes = [
        c_void_p,
        ctypes.POINTER(_CTirxDistNcclProperties),
    ]
    lib.tirx_dist_nccl_query_properties.restype = c_int

    lib.tirx_dist_nccl_dev_comm_create.argtypes = [
        c_void_p,
        ctypes.POINTER(_CTirxDistNcclDevCommConfig),
        ctypes.POINTER(c_void_p),
        ctypes.POINTER(c_void_p),
        ctypes.POINTER(_CTirxDistNcclDevCommInfo),
    ]
    lib.tirx_dist_nccl_dev_comm_create.restype = c_int

    lib.tirx_dist_nccl_dev_comm_destroy.argtypes = [c_void_p, c_void_p, c_void_p]
    lib.tirx_dist_nccl_dev_comm_destroy.restype = c_int

    lib.tirx_dist_nccl_mem_alloc.argtypes = [ctypes.POINTER(c_void_p), c_uint64]
    lib.tirx_dist_nccl_mem_alloc.restype = c_int

    lib.tirx_dist_nccl_mem_free.argtypes = [c_void_p]
    lib.tirx_dist_nccl_mem_free.restype = c_int

    lib.tirx_dist_nccl_window_register.argtypes = [
        c_void_p,
        c_void_p,
        c_uint64,
        c_int32,
        ctypes.POINTER(c_void_p),
    ]
    lib.tirx_dist_nccl_window_register.restype = c_int

    lib.tirx_dist_nccl_window_deregister.argtypes = [c_void_p, c_void_p]
    lib.tirx_dist_nccl_window_deregister.restype = c_int

    lib.tirx_dist_nccl_get_lsa_device_pointer.argtypes = [
        c_void_p,
        c_uint64,
        c_int32,
        ctypes.POINTER(c_void_p),
    ]
    lib.tirx_dist_nccl_get_lsa_device_pointer.restype = c_int

    lib.tirx_dist_nccl_get_peer_device_pointer.argtypes = [
        c_void_p,
        c_uint64,
        c_int32,
        ctypes.POINTER(c_void_p),
    ]
    lib.tirx_dist_nccl_get_peer_device_pointer.restype = c_int

    lib.tirx_dist_nccl_get_lsa_multimem_device_pointer.argtypes = [
        c_void_p,
        c_uint64,
        ctypes.POINTER(c_void_p),
    ]
    lib.tirx_dist_nccl_get_lsa_multimem_device_pointer.restype = c_int
    return lib


def _requested_user_signals(config: NcclDevCommConfig) -> int:
    # Workaround for NCCL 2.32.7 proxy GET flush: ncclRmaIbProxyIFlush uses the
    # signal buffer's IB registration (signalsGinHandle) and dereferences NULL if
    # no signals were allocated. Reserve 1 indexed signal when proxy may be
    # selected (gin_type="proxy", or "auto"/"none" which lets NCCL pick) unless
    # a GIN barrier already allocates internal signals and registers that buffer.
    if (
        config.gin_connection_type != "none"
        and config.gin_type in ("proxy", "auto", "none")
        and not (
            config.barrier_count
            or config.world_gin_barrier_count
            or config.rail_gin_barrier_count
        )
    ):
        return max(1, config.gin_signal_count)
    return config.gin_signal_count


def load_shim(
    *,
    nccl_include: str | os.PathLike[str] | None = None,
    nccl_lib_dir: str | os.PathLike[str] | None = None,
    cuda_include: str | os.PathLike[str] | None = None,
    cuda_lib_dir: str | os.PathLike[str] | None = None,
    cxx: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
) -> tuple[ctypes.CDLL, Path | None]:
    """Compile (if not cached) and load ``libtirx_dist_nccl_shim.so``, returning ``(lib, nccl_include)``."""
    n_inc, n_lib = discover_nccl_paths(nccl_include, nccl_lib_dir)
    resolved_inc = n_inc.resolve() if n_inc is not None else None
    inc_dirs, lib_dirs, libs = _resolve_shim_dirs(
        nccl_include=resolved_inc,
        nccl_lib_dir=n_lib,
        cuda_include=cuda_include,
        cuda_lib_dir=cuda_lib_dir,
    )
    try:
        lib = compile_and_load_shim(
            name="tirx_dist_nccl_shim",
            source_path=shim_source_path(),
            include_dirs=inc_dirs,
            lib_dirs=lib_dirs,
            libs=libs,
            cxx=cxx,
            cache_dir=cache_dir,
            bind_fn=_bind_shim_signatures,
        )
    except ShimBuildError as exc:
        raise NcclShimError(str(exc)) from exc
    return lib, resolved_inc


def _check_nccl(lib: ctypes.CDLL, code: int, op: str) -> None:
    if code != 0:
        err_fn = getattr(lib, "tirx_dist_nccl_error_string", None)
        raw = err_fn(code) if callable(err_fn) else None
        msg = raw.decode("utf-8", errors="replace") if raw else f"ncclResult={code}"
        raise NcclShimError(f"{op} failed: {msg} (code={code})")


def _resolve_window_flags(flags: str | int) -> int:
    if isinstance(flags, int) and not isinstance(flags, bool):
        return checked_int("flags", flags, _INT32_MAX)
    if isinstance(flags, str):
        total = 0
        for part in flags.split("|"):
            key = part.strip()
            if not key:
                continue
            if key not in _WINDOW_FLAGS_MAP:
                raise ValueError(
                    f"Invalid window flag {key!r}; expected entries from {tuple(_WINDOW_FLAGS_MAP)}"
                )
            total |= _WINDOW_FLAGS_MAP[key]
        return total
    raise TypeError(f"flags must be str or int, got {type(flags).__name__}")


def _gin_connection_satisfies(available: str, required: str) -> bool:
    if required == "none":
        return True
    if available == "full":
        return required in ("full", "rail")
    return available == required


class NcclWindow:
    """Registered ``ncclWindow_t`` handle with host LSA/Peer/Multimem pointer queries."""

    def __init__(
        self,
        *,
        window_handle: ctypes.c_void_p | int,
        data_ptr: ctypes.c_void_p | int,
        nbytes: int,
        device_id: int = 0,
        _lib: ctypes.CDLL | None = None,
        _comm_ptr: ctypes.c_void_p | None = None,
        _owns_memory: bool = False,
        _owns_window: bool = False,
        _owner_ctx: NcclContext | None = None,
        _external_owner: Any = None,
    ) -> None:
        self._window_handle = as_void_p(window_handle)
        if not self._window_handle.value:
            raise ValueError("window_handle must be non-null")
        self._data_ptr = _window_address(data_ptr, nbytes)
        self._nbytes = nbytes
        self._device_id = checked_int("device_id", device_id, _INT32_MAX)
        self._lib = _lib
        self._comm_ptr = _comm_ptr
        self._owns_memory = _owns_memory
        self._owns_window = _owns_window
        self._owner_ctx = _owner_ctx
        self._external_owner = _external_owner
        self._peer_base_delta: int | None = None
        self._active_exports = 0
        self._state = "open"

    @classmethod
    def from_raw(
        cls,
        window_handle: ctypes.c_void_p | int,
        data_ptr: ctypes.c_void_p | int,
        nbytes: int,
        *,
        device_id: int = 0,
        owner: Any = None,
    ) -> NcclWindow:
        """Wrap an externally registered ``ncclWindow_t`` without owning it."""
        return cls(
            window_handle=window_handle,
            data_ptr=data_ptr,
            nbytes=nbytes,
            device_id=device_id,
            _owns_memory=False,
            _owns_window=False,
            _external_owner=owner,
        )

    def _ensure_open(self, action: str) -> None:
        if self._state != "open":
            raise NcclShimError(f"Cannot {action} on a {self._state} NcclWindow")

    def _acquire_export(self) -> None:
        self._ensure_open("export a DLPack tensor")
        self._active_exports += 1

    def _release_export(self) -> None:
        if self._active_exports > 0:
            self._active_exports -= 1

    @property
    def is_closed(self) -> bool:
        return self._state == "closed"

    @property
    def active_exports(self) -> int:
        return self._active_exports

    @property
    def device_handle(self) -> ctypes.c_void_p:
        self._ensure_open("access device_handle")
        return self._window_handle

    @property
    def device_handle_int(self) -> int:
        self._ensure_open("access device_handle_int")
        return as_ptr_int(self._window_handle)

    @property
    def data_ptr(self) -> int:
        self._ensure_open("access data_ptr")
        return self._data_ptr

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def device_id(self) -> int:
        return self._device_id

    def view(
        self,
        shape: Sequence[int],
        dtype: Any,
        *,
        byte_offset: int = 0,
        device_id: int | None = None,
    ) -> DLPackView:
        """Return a zero-copy DLPack view into this window (e.g. for ``torch.from_dlpack``).

        Accepts string dtypes (``"float32"``, ``"bfloat16"``, ...) or framework dtype
        objects (``torch.bfloat16``) without importing PyTorch.
        """
        self._ensure_open("create a DLPack view")
        checked_int("byte_offset", byte_offset, _SIZE_MAX)
        shape_tuple = tuple(checked_int("shape dimension", dim, (1 << 63) - 1) for dim in shape)
        numel = 1
        for dim in shape_tuple:
            numel *= dim
        req_bytes = numel * dtype_itemsize(dtype)
        if byte_offset + req_bytes > self._nbytes:
            raise ValueError(
                f"DLPack view [{byte_offset}..{byte_offset + req_bytes}) exceeds window nbytes={self._nbytes}"
            )
        if device_id is not None:
            checked_int("device_id", device_id, _INT32_MAX)
        return DLPackView(
            data_ptr=self._data_ptr + byte_offset,
            shape=shape_tuple,
            dtype=dtype,
            device_type=KDL_CUDA,
            device_id=self._device_id if device_id is None else device_id,
            owner=self,
            on_export_acquire=self._acquire_export,
            on_export_release=self._release_export,
            is_owner_alive=lambda: self._state == "open",
        )

    def __dlpack_device__(self) -> tuple[int, int]:
        return (KDL_CUDA, self._device_id)

    def __dlpack__(self, **kwargs):
        return self.view((self._nbytes,), "uint8").__dlpack__(**kwargs)

    def _validate_ptr_offset(self, offset: int) -> int:
        return checked_int("offset", offset, self._nbytes - 1)

    def lsa_ptr(self, lsa_rank: int, offset: int = 0) -> ctypes.c_void_p:
        """Host-side ``ncclGetLsaDevicePointer``: direct NVLink/MNNVL VA for ``lsa_rank``."""
        self._ensure_open("query lsa_ptr")
        if self._lib is None:
            raise NcclShimError("lsa_ptr() requires a shim-backed NcclWindow")
        limit = self._owner_ctx.lsa_size - 1 if self._owner_ctx is not None else _INT32_MAX
        checked_int("lsa_rank", lsa_rank, limit)
        off = self._validate_ptr_offset(offset)
        out = ctypes.c_void_p()
        _check_nccl(
            self._lib,
            self._lib.tirx_dist_nccl_get_lsa_device_pointer(
                self._window_handle, off, lsa_rank, ctypes.byref(out)
            ),
            "ncclGetLsaDevicePointer",
        )
        return out

    def _raw_peer_ptr(self, peer: int, off: int) -> ctypes.c_void_p:
        out = ctypes.c_void_p()
        _check_nccl(
            self._lib,
            self._lib.tirx_dist_nccl_get_peer_device_pointer(
                self._window_handle, off, peer, ctypes.byref(out)
            ),
            "ncclGetPeerDevicePointer",
        )
        return out

    def peer_ptr(self, peer: int, offset: int = 0) -> ctypes.c_void_p:
        """Return the direct VA for a world peer, or NULL if NCCL cannot map it.

        A physical P2P domain can span multiple logical LSA teams.
        """
        self._ensure_open("query peer_ptr")
        if self._lib is None:
            raise NcclShimError("peer_ptr() requires a shim-backed NcclWindow")
        ctx = self._owner_ctx
        checked_int("peer", peer, ctx.nranks - 1 if ctx is not None else _INT32_MAX)
        off = self._validate_ptr_offset(offset)
        out = self._raw_peer_ptr(peer, off)
        if out.value is None or ctx is None or ctx.lsa_size == ctx.nranks:
            return out

        # NCCL 2.32.7 applies team-relative peer deltas to the domain base in
        # ncclGetPeerDevicePointer. Measure the missing bias using two lookups
        # of the same local byte. This is zero on unaffected implementations.
        if self._peer_base_delta is None:
            local = self.lsa_ptr(ctx.lsa_rank, off)
            raw = out if peer == ctx.rank else self._raw_peer_ptr(ctx.rank, off)
            if local.value is None or raw.value is None:
                raise NcclShimError("Cannot resolve local NCCL window mapping for peer_ptr")
            self._peer_base_delta = local.value - raw.value
        return as_void_p(out.value + self._peer_base_delta)

    def multimem_ptr(self, offset: int = 0) -> ctypes.c_void_p:
        """Host-side ``ncclGetLsaMultimemDevicePointer``: NVLS multicast VA for ``T.ptx.multimem_ld_reduce``/``multimem_st``.

        Per NCCL semantics, returns a NULL ``c_void_p`` (``.value is None``) without
        raising when NVLS multicast is not supported by the topology.
        """
        self._ensure_open("query multimem_ptr")
        if self._lib is None:
            raise NcclShimError("multimem_ptr() requires a shim-backed NcclWindow")
        off = self._validate_ptr_offset(offset)
        out = ctypes.c_void_p()
        _check_nccl(
            self._lib,
            self._lib.tirx_dist_nccl_get_lsa_multimem_device_pointer(
                self._window_handle, off, ctypes.byref(out)
            ),
            "ncclGetLsaMultimemDevicePointer",
        )
        return out

    def close(self) -> None:
        """Once teardown starts, only cleanup may be retried, even if freeing memory fails."""
        if self.is_closed:
            return
        if self._active_exports > 0:
            raise NcclShimError(
                f"Cannot close NcclWindow while {self._active_exports} DLPack export(s) "
                "are still alive; release exported tensors before closing the window."
            )
        # A failed free leaves cleanup retryable, but the handle may already be gone.
        self._state = "closing"
        if self._lib is not None:
            if self._owns_window and self._comm_ptr is not None:
                _check_nccl(
                    self._lib,
                    self._lib.tirx_dist_nccl_window_deregister(
                        self._comm_ptr, self._window_handle
                    ),
                    "ncclCommWindowDeregister",
                )
                self._owns_window = False
            if self._owns_memory and self._data_ptr:
                _check_nccl(
                    self._lib,
                    self._lib.tirx_dist_nccl_mem_free(ctypes.c_void_p(self._data_ptr)),
                    "ncclMemFree",
                )
                self._owns_memory = False
        self._state = "closed"
        self._external_owner = None
        if self._owner_ctx is not None:
            self._owner_ctx._windows.discard(self)
            self._owner_ctx = None

    def __enter__(self) -> NcclWindow:
        self._ensure_open("enter")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class NcclContext:
    """Host owner for ``ncclComm_t`` + GPU-mirrored ``const ncclDevComm*`` (LSA/Multimem/Barrier/GIN)."""

    def __init__(
        self,
        *,
        gpu_dev_comm: ctypes.c_void_p | int,
        rank: int,
        nranks: int,
        dev_comm_bytes: int = 0,
        cuda_dev: int | None = None,
        config: NcclDevCommConfig | None = None,
        lsa_rank: int | None = None,
        lsa_size: int | None = None,
        gin_context_count: int = 0,
        gin_signal_count: int = 0,
        gin_counter_count: int = 0,
        gin_backend: GinBackend | None = None,
        _lib: ctypes.CDLL | None = None,
        _comm_ptr: ctypes.c_void_p | None = None,
        _host_dev_comm: ctypes.c_void_p | None = None,
        _owns_comm: bool = False,
        _owns_dev_comm: bool = False,
        _nccl_include: str | os.PathLike[str] | None = None,
    ) -> None:
        _check_ranks(rank, nranks)
        self._gpu_dev_comm = as_void_p(gpu_dev_comm)
        if not self._gpu_dev_comm.value:
            raise ValueError("gpu_dev_comm must be non-null")
        self.rank = rank
        self.nranks = nranks
        self.dev_comm_bytes = int(dev_comm_bytes)
        self.config = config
        self.lsa_size = checked_int(
            "lsa_size", nranks if lsa_size is None else lsa_size, nranks, minimum=1
        )
        self.lsa_rank = checked_int(
            "lsa_rank", rank if lsa_rank is None else lsa_rank, self.lsa_size - 1
        )
        self.gin_context_count = int(gin_context_count)
        # Raw NCCL pool includes private barrier slots; expose only the user-indexable prefix.
        self.gin_signal_pool_size = int(gin_signal_count)
        self.gin_signal_count = (
            min(self.gin_signal_pool_size, _requested_user_signals(config))
            if config is not None
            else 0
        )
        self.gin_counter_count = int(gin_counter_count)
        self.gin_backend = gin_backend
        self._cuda_dev = checked_int("cuda_dev", cuda_dev, _INT32_MAX) if cuda_dev is not None else None
        self._lib = _lib
        self._comm_ptr = _comm_ptr
        self._host_dev_comm = _host_dev_comm
        self._owns_comm = _owns_comm
        self._owns_dev_comm = _owns_dev_comm
        self._nccl_include = _nccl_include
        self._windows: set[NcclWindow] = set()
        self._closed = False

    @staticmethod
    def get_unique_id(**shim_kwargs) -> bytes:
        """Generate a 128-byte ``ncclUniqueId`` for out-of-band broadcast."""
        lib, _ = load_shim(**shim_kwargs)
        return NcclContext._get_unique_id(lib)

    @staticmethod
    def _get_unique_id(lib: ctypes.CDLL) -> bytes:
        buf = ctypes.create_string_buffer(_NCCL_UNIQUE_ID_BYTES)
        _check_nccl(lib, lib.tirx_dist_nccl_get_unique_id(buf), "ncclGetUniqueId")
        return buf.raw

    @classmethod
    def init_rank(
        cls,
        rank: int,
        nranks: int,
        unique_id: bytes,
        *,
        config: NcclDevCommConfig | None = None,
        **shim_kwargs,
    ) -> NcclContext:
        """Initialize ``ncclComm_t`` + ``ncclDevComm`` and upload the mirror to GPU."""
        _check_ranks(rank, nranks)
        _check_unique_id(unique_id)
        lib, include = load_shim(**shim_kwargs)
        return cls._init_rank(rank, nranks, unique_id, config or NcclDevCommConfig(), lib, include)

    @classmethod
    def _init_rank(
        cls,
        rank: int,
        nranks: int,
        unique_id: bytes,
        config: NcclDevCommConfig,
        lib: ctypes.CDLL,
        nccl_include: Path | None,
    ) -> NcclContext:
        comm_ptr = ctypes.c_void_p()
        _check_nccl(
            lib,
            lib.tirx_dist_nccl_comm_init_rank(ctypes.byref(comm_ptr), nranks, unique_id, rank),
            "ncclCommInitRank",
        )
        try:
            return cls._create_dev_comm(
                lib=lib,
                comm_ptr=comm_ptr,
                rank=rank,
                nranks=nranks,
                config=config,
                owns_comm=True,
                nccl_include=nccl_include,
            )
        except Exception:
            lib.tirx_dist_nccl_comm_destroy(comm_ptr)
            raise

    @classmethod
    def from_process_group(
        cls,
        group=None,
        *,
        config: NcclDevCommConfig | None = None,
        **shim_kwargs,
    ) -> NcclContext:
        """Bootstrap a dedicated ``NcclContext`` over an existing ``torch.distributed.ProcessGroup``.

        Exchange preflight status and the root's UID in one group collective.
        All ranks must participate. This covers setup errors before entering
        NCCL, not process loss or hangs inside native collectives.
        """
        import torch.distributed as dist

        if not dist.is_initialized():
            raise RuntimeError(
                "torch.distributed must be initialized before calling NcclContext.from_process_group"
            )
        rank = dist.get_rank(group)
        nranks = dist.get_world_size(group)
        _check_ranks(rank, nranks)
        local_error = None
        try:
            cfg = config or NcclDevCommConfig()
            cfg.to_c_struct()
            lib, include = load_shim(**shim_kwargs)
            uid = cls._get_unique_id(lib) if rank == 0 else None
            status = (None, uid)
        except Exception as exc:
            local_error = exc
            status = (f"{type(exc).__name__}: {exc}", None)

        results = [None] * nranks
        dist.all_gather_object(results, status, group=group)
        failures = [f"rank {i}: {err}" for i, (err, _) in enumerate(results) if err]
        if failures:
            raise NcclShimError("NCCL bootstrap failed: " + "; ".join(failures)) from local_error
        root_uid = results[0][1]
        _check_unique_id(root_uid)
        return cls._init_rank(rank, nranks, root_uid, cfg, lib, include)

    @classmethod
    def from_existing_comm(
        cls,
        comm_ptr: ctypes.c_void_p | int,
        *,
        rank: int,
        nranks: int,
        config: NcclDevCommConfig | None = None,
        **shim_kwargs,
    ) -> NcclContext:
        """Create a ``ncclDevComm`` atop an existing blocking ``ncclComm_t`` without owning it."""
        _check_ranks(rank, nranks)
        comm_ptr = as_void_p(comm_ptr)
        if not comm_ptr.value:
            raise ValueError("comm_ptr must be non-null")
        cfg = config or NcclDevCommConfig()
        lib, include = load_shim(**shim_kwargs)
        return cls._create_dev_comm(
            lib=lib,
            comm_ptr=comm_ptr,
            rank=rank,
            nranks=nranks,
            config=cfg,
            owns_comm=False,
            nccl_include=include,
        )

    @classmethod
    def from_raw(
        cls,
        gpu_dev_comm_ptr: ctypes.c_void_p | int,
        *,
        rank: int = 0,
        nranks: int = 1,
        cuda_dev: int = 0,
        lsa_rank: int | None = None,
        lsa_size: int | None = None,
        gin_backend: GinBackend | None = None,
    ) -> NcclContext:
        """Wrap an external GPU ``ncclDevComm*``. Resource validation via ``require()`` is unavailable."""
        return cls(
            gpu_dev_comm=gpu_dev_comm_ptr,
            rank=rank,
            nranks=nranks,
            cuda_dev=cuda_dev,
            lsa_rank=lsa_rank,
            lsa_size=lsa_size,
            gin_backend=gin_backend,
            _owns_comm=False,
            _owns_dev_comm=False,
        )

    @classmethod
    def _create_dev_comm(
        cls,
        *,
        lib: ctypes.CDLL,
        comm_ptr: ctypes.c_void_p,
        rank: int,
        nranks: int,
        config: NcclDevCommConfig,
        owns_comm: bool,
        nccl_include: str | os.PathLike[str] | None = None,
    ) -> NcclContext:
        c_cfg = config.to_c_struct()
        c_cfg.gin_signal_count = _requested_user_signals(config)
        host_buf = ctypes.c_void_p()
        gpu_buf = ctypes.c_void_p()
        info = _CTirxDistNcclDevCommInfo()
        _check_nccl(
            lib,
            lib.tirx_dist_nccl_dev_comm_create(
                comm_ptr,
                ctypes.byref(c_cfg),
                ctypes.byref(host_buf),
                ctypes.byref(gpu_buf),
                ctypes.byref(info),
            ),
            "ncclDevCommCreate",
        )
        effective_backend = _GIN_NET_DEVICE_TYPE_TO_NAME.get(int(info.gin_backend_type))
        try:
            return cls(
                gpu_dev_comm=gpu_buf,
                rank=rank,
                nranks=nranks,
                dev_comm_bytes=int(info.dev_comm_bytes),
                config=config,
                lsa_rank=int(info.lsa_rank),
                lsa_size=int(info.lsa_size) if info.lsa_size > 0 else int(nranks),
                gin_context_count=int(info.gin_context_count),
                gin_signal_count=info.gin_signal_count,
                gin_counter_count=int(info.gin_counter_count),
                gin_backend=effective_backend,
                _lib=lib,
                _comm_ptr=comm_ptr,
                _host_dev_comm=host_buf,
                _owns_comm=owns_comm,
                _owns_dev_comm=True,
                _nccl_include=nccl_include,
            )
        except Exception:
            lib.tirx_dist_nccl_dev_comm_destroy(comm_ptr, host_buf, gpu_buf)
            raise

    def _ensure_open(self, action: str) -> None:
        if self._closed:
            raise NcclShimError(f"Cannot {action} on a closed NcclContext")

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def device_ptr(self) -> ctypes.c_void_p:
        self._ensure_open("access device_ptr")
        return self._gpu_dev_comm

    @property
    def device_ptr_int(self) -> int:
        self._ensure_open("access device_ptr_int")
        return as_ptr_int(self._gpu_dev_comm)

    @property
    def comm_ptr(self) -> ctypes.c_void_p | None:
        return None if self._closed else self._comm_ptr

    @property
    def cuda_dev(self) -> int:
        self._ensure_open("access cuda_dev")
        if self._cuda_dev is None:
            if self._lib is not None and self._comm_ptr is not None:
                self._cuda_dev = checked_int("cuda_dev", self.query_properties().cuda_dev, _INT32_MAX)
            else:
                self._cuda_dev = 0
        return self._cuda_dev

    def shim_versions(self) -> tuple[int, int]:
        """Return ``(compile_time_nccl_version, runtime_nccl_version)`` from the loaded shim."""
        self._ensure_open("query shim_versions")
        if self._lib is None:
            raise NcclShimError("shim_versions() requires a shim-backed NcclContext")
        compile_ver = int(self._lib.tirx_dist_nccl_compile_version())
        runtime_ver = ctypes.c_int32(0)
        _check_nccl(
            self._lib,
            self._lib.tirx_dist_nccl_version(ctypes.byref(runtime_ver)),
            "ncclGetVersion",
        )
        return compile_ver, int(runtime_ver.value)

    def require(self, required: NcclDevCommConfig) -> None:
        """Verify this context's allocated resources satisfy ``required``.

        Called by operators sharing an existing ``NcclContext`` so under-provisioned
        barriers, signals, counters, contexts, multimem, or mismatched GIN backends
        fail fast on the host instead of indexing out of bounds on the GPU.
        """
        self._ensure_open("validate resource requirements")
        if self.config is None:
            raise NcclShimError("Cannot validate resources without a config (from_raw context)")
        cfg = self.config
        errors: list[str] = []
        if required.lsa_multimem and not cfg.lsa_multimem:
            errors.append("lsa_multimem=True required, but context was created with lsa_multimem=False")
        for field_name in (
            "barrier_count",
            "lsa_barrier_count",
            "rail_gin_barrier_count",
            "world_gin_barrier_count",
        ):
            req_val = getattr(required, field_name)
            have_val = getattr(cfg, field_name)
            if req_val > have_val:
                errors.append(f"{field_name}>={req_val} required, context has {have_val}")
        if not _gin_connection_satisfies(cfg.gin_connection_type, required.gin_connection_type):
            errors.append(
                f"gin_connection_type={required.gin_connection_type!r} required, "
                f"context has {cfg.gin_connection_type!r}"
            )
        elif (
            required.gin_connection_type == "custom_stride"
            and cfg.gin_custom_stride != required.gin_custom_stride
        ):
            errors.append(
                f"gin_custom_stride={required.gin_custom_stride} required, "
                f"context has {cfg.gin_custom_stride}"
            )
        if required.gin_connection_type != "none":
            for field_name in ("gin_context_count", "gin_signal_count", "gin_counter_count"):
                req_val = getattr(required, field_name)
                have_val = getattr(self, field_name)
                if req_val > have_val:
                    errors.append(f"{field_name}>={req_val} required, context has effective {have_val}")
            if required.gin_exclusive_contexts and not cfg.gin_exclusive_contexts:
                errors.append("gin_exclusive_contexts=True required by operator")
            if required.gin_strong_signals_required and not cfg.gin_strong_signals_required:
                errors.append("gin_strong_signals_required=True required by operator")
            if required.gin_va_signals_required and not cfg.gin_va_signals_required:
                errors.append("gin_va_signals_required=True required by operator")
            if (
                required.gin_type not in ("auto", "none")
                and self.gin_backend != required.gin_type
            ):
                errors.append(
                    f"gin_type={required.gin_type!r} required, "
                    f"context effective backend is {self.gin_backend!r}"
                )
        if errors:
            raise ValueError(
                "NcclContext does not satisfy operator requirements:\n  - " + "\n  - ".join(errors)
            )

    def backend_config(
        self,
        *,
        arch: str | None = None,
        nccl_include: str | os.PathLike[str] | None = None,
        gin_backends: Iterable[GinBackend] | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Build a TVM ``backend_config`` whose device GIN macros match this context."""
        self._ensure_open("build backend_config")
        if gin_backends is None:
            resolved_backends: tuple[GinBackend, ...] = (
                (self.gin_backend,) if self.gin_backend is not None else ("proxy",)
            )
        else:
            resolved_backends = tuple(gin_backends)
            if self.gin_backend is not None and self.gin_backend not in resolved_backends:
                raise ValueError(
                    f"Device gin_backends={resolved_backends!r} excludes this context's "
                    f"effective host GIN backend {self.gin_backend!r}"
                )
        return _nccl_backend_config(
            arch=arch,
            nccl_include=nccl_include if nccl_include is not None else self._nccl_include,
            gin_backends=resolved_backends,
            **kwargs,
        )

    def query_properties(self) -> NcclCommProperties:
        self._ensure_open("query_properties")
        if self._lib is None or self._comm_ptr is None:
            raise NcclShimError("query_properties() requires a live ncclComm_t handle")
        props = _CTirxDistNcclProperties()
        _check_nccl(
            self._lib,
            self._lib.tirx_dist_nccl_query_properties(self._comm_ptr, ctypes.byref(props)),
            "ncclCommQueryProperties",
        )
        return NcclCommProperties(
            rank=props.rank,
            nranks=props.nranks,
            cuda_dev=props.cuda_dev,
            device_api_support=bool(props.device_api_support),
            multimem_support=bool(props.multimem_support),
            gin_type=props.gin_type,
            railed_gin_type=props.railed_gin_type,
            n_lsa_teams=props.n_lsa_teams,
            dev_comm_runtime_size=int(props.dev_comm_runtime_size),
        )

    def alloc_window(self, nbytes: int, *, flags: WindowFlag | str | int = "default") -> NcclWindow:
        """Allocate symmetric memory via ``ncclMemAlloc`` and register it as a window."""
        self._ensure_open("alloc_window")
        if self._lib is None or self._comm_ptr is None:
            raise NcclShimError("alloc_window() requires a live ncclComm_t handle")
        checked_int("nbytes", nbytes, _SIZE_MAX, minimum=1)
        win_flags = _resolve_window_flags(flags)
        # Resolve cuda_dev upfront so a query failure never leaks an allocated/registered window.
        dev_id = self.cuda_dev
        ptr = ctypes.c_void_p()
        _check_nccl(
            self._lib,
            self._lib.tirx_dist_nccl_mem_alloc(ctypes.byref(ptr), nbytes),
            "ncclMemAlloc",
        )
        try:
            address = _window_address(ptr, nbytes)
            return self._register_window(address, nbytes, win_flags, dev_id, owns_memory=True)
        except Exception:
            self._lib.tirx_dist_nccl_mem_free(ptr)
            raise

    def register_window(
        self,
        data_ptr: ctypes.c_void_p | int,
        nbytes: int,
        *,
        flags: WindowFlag | str | int = "default",
        owner: Any = None,
    ) -> NcclWindow:
        """Register an existing GPU allocation (e.g. ``tensor.data_ptr()``) as an NCCL window.

        Note: NCCL symmetric window registration requires cuMem VMM-backed memory
        (such as ``ncclMemAlloc``) with 4096-byte alignment unless registered with
        ``flags="gin_only"``. Pass ``owner`` (e.g. the backing ``torch.Tensor``)
        to keep the allocation alive until the window is closed.
        """
        self._ensure_open("register_window")
        if self._lib is None or self._comm_ptr is None:
            raise NcclShimError("register_window() requires a live ncclComm_t handle")
        address = _window_address(data_ptr, nbytes)
        win_flags = _resolve_window_flags(flags)
        return self._register_window(address, nbytes, win_flags, self.cuda_dev, owner=owner)

    def _register_window(
        self,
        address: int,
        nbytes: int,
        win_flags: int,
        dev_id: int,
        *,
        owns_memory: bool = False,
        owner: Any = None,
    ) -> NcclWindow:
        win = ctypes.c_void_p()
        _check_nccl(
            self._lib,
            self._lib.tirx_dist_nccl_window_register(
                self._comm_ptr,
                as_void_p(address),
                nbytes,
                win_flags,
                ctypes.byref(win),
            ),
            "ncclCommWindowRegister",
        )
        window = NcclWindow(
            window_handle=win,
            data_ptr=address,
            nbytes=nbytes,
            device_id=dev_id,
            _lib=self._lib,
            _comm_ptr=self._comm_ptr,
            _owns_memory=owns_memory,
            _owns_window=True,
            _owner_ctx=self,
            _external_owner=owner,
        )
        self._windows.add(window)
        return window

    def close(self) -> None:
        if self._closed:
            return
        # Deregister/free all still-open windows before destroying dev_comm / comm.
        # If any window cannot close (e.g. live DLPack export or deregister error),
        # keep dev_comm / comm alive and surface the error rather than creating a UAF.
        first_err: Exception | None = None
        for win in list(self._windows):
            try:
                win.close()
            except Exception as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err
        self._windows.clear()

        if self._lib is not None:
            if self._owns_dev_comm:
                rc = self._lib.tirx_dist_nccl_dev_comm_destroy(
                    self._comm_ptr, self._host_dev_comm, self._gpu_dev_comm
                )
                self._owns_dev_comm = False
                self._host_dev_comm = None
                try:
                    _check_nccl(self._lib, rc, "ncclDevCommDestroy")
                except Exception as exc:
                    first_err = exc
            if self._owns_comm and self._comm_ptr is not None:
                rc = self._lib.tirx_dist_nccl_comm_destroy(self._comm_ptr)
                self._owns_comm = False
                self._comm_ptr = None
                try:
                    _check_nccl(self._lib, rc, "ncclCommDestroy")
                except Exception as exc:
                    if first_err is None:
                        first_err = exc
        self._closed = True
        if first_err is not None:
            raise first_err

    def __enter__(self) -> NcclContext:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "NcclCommProperties",
    "NcclContext",
    "NcclDevCommConfig",
    "NcclShimError",
    "NcclWindow",
]
