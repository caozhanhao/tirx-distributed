"""Thin host runtime binding directly to ``libmooncake_pg.so`` C ABI.

Calls the stable C APIs in ``mooncake_pg.h`` and ``device_comm/mooncake_pg_device.h``
via ``ctypes``—no host C++ shim compilation required. Supports:
- Standalone elastic bootstrap (:meth:`MooncakeContext.connect`, including
  late-joining extension/replacement ranks) as well as PyTorch ProcessGroup
  bootstrap (:meth:`MooncakeContext.from_process_group`)
- Elastic membership & fault recovery control plane (``active_ranks``,
  ``peer_state``, ``activate_ranks``, ``deactivate_ranks``, ``join``,
  ``sync_after_failure``, ``epoch``)
- Zero-copy DLPack windows backed by DTS ``RegionSlice`` allocations
"""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tirx_distributed.common.dlpack import DLPackView, KDL_CUDA, dtype_itemsize
from tirx_distributed.common.shim import as_ptr_int, as_void_p

from .config import (
    backend_config as _mooncake_backend_config,
    discover_mooncake_paths,
)

MOONCAKE_PG_MAX_RANKS = 64
MOONCAKE_PG_MAX_ERROR_STRING = 256
MOONCAKE_PG_DEVICE_API_VERSION = 1

_MOONCAKE_PG_COMM_CONFIG_MAGIC = 0x20B6DE6B
_MOONCAKE_PG_COMM_CONFIG_VERSION = 1
_MOONCAKE_PG_CONFIG_UNDEF_INT = -(1 << 31)
_MOONCAKE_PG_DEVICE_GPU = 1
_MOONCAKE_PG_ID_RESOLVE_CREATE_OR_ATTACH = 0
_MOONCAKE_PG_ID_RESOLVE_ATTACH_OR_EXTEND = 1
_MOONCAKE_PG_GPU_COLLECTIVE_BACKEND_NEW = 1
_COORDINATOR_ADDR_BUF_SIZE = 256

# Proposal statuses (match mooncakePgProposalStatus_t in mooncake_pg.h)
PROPOSAL_REJECTED = 0
PROPOSAL_APPLIED = 1
PROPOSAL_APPLIED_WITH_DROPPED_RANKS = 2

# Sync-after-failure statuses (match mooncakePgSyncAfterFailureStatus_t in mooncake_pg.h)
SYNC_RECONCILED = 0
SYNC_NO_PENDING = 1
SYNC_REJECTED = 2

# Data-plane link evidence types (match mooncakePgLinkEvent_t in mooncake_pg_device.h)
LINK_EVENT_NONE = 0
LINK_EVENT_SUCCESS = 1
LINK_EVENT_FAILURE = 2

LinkEventKind = Literal["none", "success", "failure"]

_LINK_EVENT_MAP: dict[str, int] = {
    "none": LINK_EVENT_NONE,
    "success": LINK_EVENT_SUCCESS,
    "failure": LINK_EVENT_FAILURE,
}


class MooncakeRuntimeError(RuntimeError):
    """Raised when a ``libmooncake_pg.so`` host C API call fails."""


class _CMooncakePgCommConfig(ctypes.Structure):
    _fields_ = [
        ("structSize", ctypes.c_size_t),
        ("magic", ctypes.c_uint),
        ("version", ctypes.c_uint),
        ("groupId", ctypes.c_char_p),
        ("rank", ctypes.c_int),
        ("size", ctypes.c_int),
        ("maxGroupSize", ctypes.c_int),
        ("globalRanks", ctypes.POINTER(ctypes.c_int32)),
        ("globalRankCount", ctypes.c_size_t),
        ("deviceType", ctypes.c_int),
        ("deviceIndex", ctypes.c_int),
        ("idResolvePolicy", ctypes.c_int),
        ("autoDeactivateOnFailure", ctypes.c_int),
        ("autoSyncOnFailure", ctypes.c_int),
        ("activeRanksMirror", ctypes.POINTER(ctypes.c_int32)),
        ("activeRanksMirrorCount", ctypes.c_size_t),
        ("activeRanksMirrorIsDevice", ctypes.c_int),
        ("activeRanksMirrorDeviceIndex", ctypes.c_int),
        ("preferredGpuCollectiveBackend", ctypes.c_int),
    ]


class _CMooncakePgProposalResponse(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int),
        ("newEpoch", ctypes.c_uint64),
        ("droppedRankCount", ctypes.c_size_t),
        ("droppedRanks", ctypes.c_int32 * MOONCAKE_PG_MAX_RANKS),
        ("rejectReason", ctypes.c_char * MOONCAKE_PG_MAX_ERROR_STRING),
    ]


class _CMooncakePgSyncAfterFailureResponse(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int),
        ("rejectReason", ctypes.c_char * MOONCAKE_PG_MAX_ERROR_STRING),
    ]


class _CMooncakePgDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("structSize", ctypes.c_size_t),
        ("version", ctypes.c_uint32),
        ("rank", ctypes.c_int32),
        ("maxWorldSize", ctypes.c_int32),
        ("deviceIndex", ctypes.c_int32),
        ("maxTransferLanes", ctypes.c_uint32),
        ("clockRateKhz", ctypes.c_int32),
        ("peerAccessibleBase", ctypes.c_uint64),
        ("peerAccessibleSize", ctypes.c_uint64),
    ]


class _CMooncakePgDeviceRouteInfo(ctypes.Structure):
    _fields_ = [
        ("structSize", ctypes.c_size_t),
        ("reachable", ctypes.c_int32),
        ("directlyAddressable", ctypes.c_int32),
        ("nativeAtomics", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class MooncakeDeviceInfo:
    """Host snapshot of Mooncake DTS backing region and world geometry."""

    version: int
    rank: int
    max_world_size: int
    device_index: int
    max_transfer_lanes: int
    clock_rate_khz: int
    peer_accessible_base: int
    peer_accessible_size: int


@dataclass(frozen=True)
class MooncakeRouteInfo:
    """Published DTS route capabilities for one peer GlobalRank."""

    reachable: bool
    directly_addressable: bool
    native_atomics: bool


@dataclass(frozen=True)
class MooncakeProposalResponse:
    """Result of ``activate_ranks`` or ``deactivate_ranks``."""

    status: int
    new_epoch: int
    dropped_ranks: tuple[int, ...]
    reject_reason: str

    @property
    def applied(self) -> bool:
        return self.status in (PROPOSAL_APPLIED, PROPOSAL_APPLIED_WITH_DROPPED_RANKS)


@dataclass(frozen=True)
class MooncakeSyncAfterFailureResponse:
    """Result of ``sync_after_failure``."""

    status: int
    reject_reason: str


def _configure_lib_prototypes(lib: Any) -> None:
    if not isinstance(lib, ctypes.CDLL):
        return

    def _set(name: str, argtypes: list[Any], restype: Any) -> None:
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = restype

    _set("mooncakePgGetErrorString", [ctypes.c_int], ctypes.c_char_p)
    _set("mooncakePgGetLastError", [], ctypes.c_char_p)

    _set("mooncakePgContextCreate", [ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int)
    _set("mooncakePgContextInitialize", [ctypes.c_void_p, ctypes.c_int, ctypes.c_int], ctypes.c_int)
    _set(
        "mooncakePgContextLaunchCoordinator",
        [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t],
        ctypes.c_int,
    )
    _set("mooncakePgContextConnectCoordinator", [ctypes.c_void_p, ctypes.c_char_p], ctypes.c_int)
    _set("mooncakePgContextSetHostIp", [ctypes.c_void_p, ctypes.c_char_p], ctypes.c_int)
    _set(
        "mooncakePgContextSetDeviceFilter",
        [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t],
        ctypes.c_int,
    )
    _set("mooncakePgContextDestroy", [ctypes.c_void_p], ctypes.c_int)

    _set(
        "mooncakePgCommCreate",
        [
            ctypes.c_void_p,
            ctypes.POINTER(_CMooncakePgCommConfig),
            ctypes.POINTER(ctypes.c_void_p),
        ],
        ctypes.c_int,
    )
    _set("mooncakePgCommDestroy", [ctypes.c_void_p], ctypes.c_int)
    _set("mooncakePgCommGetRank", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)], ctypes.c_int)
    _set("mooncakePgCommGetSize", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)], ctypes.c_int)
    _set(
        "mooncakePgCommGetMaxGroupSize",
        [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)],
        ctypes.c_int,
    )
    _set(
        "mooncakePgCommGetActiveRanks",
        [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t],
        ctypes.c_int,
    )
    _set(
        "mooncakePgCommGetPeerState",
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int32),
        ],
        ctypes.c_int,
    )
    _set(
        "mooncakePgCommActivateRanks",
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.POINTER(_CMooncakePgProposalResponse),
        ],
        ctypes.c_int,
    )
    _set(
        "mooncakePgCommDeactivateRanks",
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.POINTER(_CMooncakePgProposalResponse),
        ],
        ctypes.c_int,
    )
    _set("mooncakePgCommJoin", [ctypes.c_void_p], ctypes.c_int)
    _set(
        "mooncakePgCommSyncAfterFailure",
        [ctypes.c_void_p, ctypes.POINTER(_CMooncakePgSyncAfterFailureResponse)],
        ctypes.c_int,
    )
    _set(
        "mooncakePgCommGetEpoch",
        [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)],
        ctypes.c_int,
    )

    _set(
        "mooncakePgDeviceGetHandle",
        [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
        ctypes.c_int,
    )
    _set(
        "mooncakePgDeviceGetInfo",
        [ctypes.c_void_p, ctypes.POINTER(_CMooncakePgDeviceInfo)],
        ctypes.c_int,
    )
    _set(
        "mooncakePgDeviceGetRouteInfo",
        [ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(_CMooncakePgDeviceRouteInfo)],
        ctypes.c_int,
    )
    _set(
        "mooncakePgDeviceAllocRegion",
        [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        ],
        ctypes.c_int,
    )
    _set(
        "mooncakePgDeviceSliceInfo",
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ],
        ctypes.c_int,
    )
    _set("mooncakePgDeviceFreeRegion", [ctypes.c_void_p], ctypes.c_int)
    _set(
        "mooncakePgDevicePushLinkEvents",
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
        ],
        ctypes.c_int,
    )


def load_mooncake_pg_lib(
    *,
    mooncake_root: str | os.PathLike[str] | None = None,
    lib_path: str | os.PathLike[str] | None = None,
) -> ctypes.CDLL:
    """Locate and load ``libmooncake_pg.so`` (with C ABI prototype bindings)."""
    _, _, found = discover_mooncake_paths(
        explicit_root=mooncake_root,
        explicit_lib=lib_path,
    )
    if found is not None:
        target = str(found)
    elif lib_path is None and not os.environ.get("MOONCAKE_PG_LIB"):
        target = "libmooncake_pg.so"
    else:
        raise MooncakeRuntimeError(
            "Could not locate libmooncake_pg.so; pass lib_path=... or set "
            "MOONCAKE_PG_LIB / MOONCAKE_BUILD_DIR / MOONCAKE_ROOT."
        )
    try:
        lib = ctypes.CDLL(target, mode=ctypes.RTLD_GLOBAL)
    except OSError as exc:
        if found is None:
            raise MooncakeRuntimeError(
                "Could not locate libmooncake_pg.so; pass lib_path=... or set "
                f"MOONCAKE_PG_LIB / MOONCAKE_BUILD_DIR / MOONCAKE_ROOT ({exc})."
            ) from exc
        raise MooncakeRuntimeError(f"Failed to load {found}: {exc}") from exc
    _configure_lib_prototypes(lib)
    if getattr(lib, "mooncakePgDeviceGetHandle", None) is None:
        raise MooncakeRuntimeError(
            f"{target} does not export mooncakePgDeviceGetHandle; build Mooncake PG "
            "with device_comm/mooncake_pg_device.cpp and USE_CUDA=ON."
        )
    return lib


def _check_pg(lib: Any, code: int, op: str) -> None:
    if code == 0:
        return
    last_fn = getattr(lib, "mooncakePgGetLastError", None)
    err_fn = getattr(lib, "mooncakePgGetErrorString", None)
    detail = ""
    if callable(last_fn):
        raw = last_fn()
        if raw:
            detail = raw.decode("utf-8", errors="replace")
    if not detail and callable(err_fn):
        raw = err_fn(code)
        if raw:
            detail = raw.decode("utf-8", errors="replace")
    suffix = f": {detail}" if detail else ""
    raise MooncakeRuntimeError(f"{op} failed (code={code}){suffix}")


def _decode_proposal(raw: _CMooncakePgProposalResponse) -> MooncakeProposalResponse:
    count = min(int(raw.droppedRankCount), MOONCAKE_PG_MAX_RANKS)
    dropped = tuple(int(raw.droppedRanks[i]) for i in range(count))
    reason = raw.rejectReason.decode("utf-8", errors="replace")
    return MooncakeProposalResponse(
        status=int(raw.status),
        new_epoch=int(raw.newEpoch),
        dropped_ranks=dropped,
        reject_reason=reason,
    )


class MooncakeWindow:
    """Sub-allocated DTS region slice with zero-copy DLPack export and lease tracking."""

    def __init__(
        self,
        *,
        data_ptr: ctypes.c_void_p | int,
        region_offset: int,
        nbytes: int,
        device_id: int = 0,
        is_local_staging: bool = False,
        _slice_handle: ctypes.c_void_p | None = None,
        _lib: Any = None,
        _owner_ctx: MooncakeContext | None = None,
    ) -> None:
        self._data_ptr = as_ptr_int(data_ptr)
        self._region_offset = int(region_offset)
        self._nbytes = int(nbytes)
        self._device_id = int(device_id)
        self._is_local_staging = bool(is_local_staging)
        self._slice_handle = _slice_handle
        self._lib = _lib
        self._owner_ctx = _owner_ctx
        self._active_exports = 0
        self._closed = False

    def _ensure_open(self, action: str) -> None:
        if self._closed:
            raise MooncakeRuntimeError(f"Cannot {action} on a closed MooncakeWindow")

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def data_ptr(self) -> int:
        self._ensure_open("access data_ptr")
        return self._data_ptr

    @property
    def data_void_p(self) -> ctypes.c_void_p:
        self._ensure_open("access data_void_p")
        return ctypes.c_void_p(self._data_ptr)

    @property
    def region_offset(self) -> int:
        """Byte offset within the DTS backing region (pass to ``D.mooncake.put/signal/remote_ptr``)."""
        self._ensure_open("access region_offset")
        return self._region_offset

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def device_id(self) -> int:
        return self._device_id

    @property
    def is_local_staging(self) -> bool:
        return self._is_local_staging

    @property
    def active_exports(self) -> int:
        return self._active_exports

    def _acquire_export_lease(self) -> None:
        if self._closed:
            raise BufferError("Cannot export DLPack tensor from a closed MooncakeWindow")
        self._active_exports += 1

    def _release_export_lease(self) -> None:
        if self._active_exports > 0:
            self._active_exports -= 1

    def view(
        self,
        shape: Sequence[int],
        dtype: Any,
        *,
        byte_offset: int = 0,
    ) -> DLPackView:
        """Return a zero-copy ``DLPackView`` over this slice (``torch.from_dlpack(win.view(...))``)."""
        self._ensure_open("create DLPack view")
        if isinstance(byte_offset, bool) or not isinstance(byte_offset, int):
            raise TypeError(f"byte_offset must be int, got {type(byte_offset).__name__}")
        if byte_offset < 0:
            raise ValueError(f"byte_offset must be non-negative, got {byte_offset}")
        shape_tuple = tuple(int(dim) for dim in shape)
        numel = 1
        for dim in shape_tuple:
            if dim < 0:
                raise ValueError(f"shape dimensions must be non-negative, got {shape_tuple}")
            numel *= dim
        itemsize = dtype_itemsize(dtype)
        required = byte_offset + numel * itemsize
        if required > self._nbytes:
            raise ValueError(
                f"Requested view (byte_offset={byte_offset} + {numel}*{itemsize}={numel * itemsize}B) "
                f"exceeds window nbytes={self._nbytes}"
            )
        return DLPackView(
            data_ptr=self._data_ptr + byte_offset,
            shape=shape_tuple,
            dtype=dtype,
            device_type=KDL_CUDA,
            device_id=self._device_id,
            owner=self,
            on_export_acquire=self._acquire_export_lease,
            on_export_release=self._release_export_lease,
            is_owner_alive=lambda: not self._closed,
        )

    def close(self) -> None:
        if self._closed:
            return
        if self._active_exports > 0:
            raise MooncakeRuntimeError(
                f"Cannot close MooncakeWindow while {self._active_exports} DLPack view(s) are still alive; "
                "delete exported tensors first."
            )
        if self._lib is not None and self._slice_handle is not None:
            handle = self._slice_handle
            self._slice_handle = None
            _check_pg(
                self._lib,
                self._lib.mooncakePgDeviceFreeRegion(handle),
                "mooncakePgDeviceFreeRegion",
            )
        self._closed = True
        if self._owner_ctx is not None:
            self._owner_ctx._windows.discard(self)
            self._owner_ctx = None

    def __enter__(self) -> MooncakeWindow:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class MooncakeContext:
    """Host owner for a Mooncake PG DTS context (``DeviceTransferHandle*`` + elastic membership)."""

    def __init__(
        self,
        *,
        device_handle: ctypes.c_void_p | int,
        rank: int,
        nranks: int,
        max_group_size: int | None = None,
        device_index: int = 0,
        max_transfer_lanes: int = 32,
        clock_rate_khz: int = 0,
        peer_accessible_base: int = 0,
        peer_accessible_size: int = 0,
        coordinator_addr: str | None = None,
        _lib: Any = None,
        _pg_ctx: ctypes.c_void_p | None = None,
        _pg_comm: ctypes.c_void_p | None = None,
        _owns_ctx: bool = False,
        _mooncake_root: str | os.PathLike[str] | None = None,
    ) -> None:
        self._device_handle = as_void_p(device_handle)
        self.rank = int(rank)
        self.nranks = int(nranks)
        self.max_group_size = int(max_group_size if max_group_size is not None else nranks)
        self.device_index = int(device_index)
        self.max_transfer_lanes = int(max_transfer_lanes)
        self.clock_rate_khz = int(clock_rate_khz)
        self.peer_accessible_base = int(peer_accessible_base)
        self.peer_accessible_size = int(peer_accessible_size)
        self.coordinator_addr = coordinator_addr
        self._lib = _lib
        self._pg_ctx = _pg_ctx
        self._pg_comm = _pg_comm
        self._owns_ctx = bool(_owns_ctx)
        self._mooncake_root = _mooncake_root
        self._windows: set[MooncakeWindow] = set()
        self._closed = False

    @classmethod
    def from_raw(
        cls,
        device_handle: ctypes.c_void_p | int,
        *,
        rank: int = 0,
        nranks: int = 1,
        max_group_size: int | None = None,
        device_index: int = 0,
        max_transfer_lanes: int = 32,
        clock_rate_khz: int = 0,
        peer_accessible_base: int = 0,
        peer_accessible_size: int = 0,
        mooncake_root: str | os.PathLike[str] | None = None,
    ) -> MooncakeContext:
        """Wrap an externally owned ``const mooncake::DeviceTransferHandle*`` (no ``libmooncake_pg.so`` needed)."""
        return cls(
            device_handle=device_handle,
            rank=rank,
            nranks=nranks,
            max_group_size=max_group_size,
            device_index=device_index,
            max_transfer_lanes=max_transfer_lanes,
            clock_rate_khz=clock_rate_khz,
            peer_accessible_base=peer_accessible_base,
            peer_accessible_size=peer_accessible_size,
            _owns_ctx=False,
            _mooncake_root=mooncake_root,
        )

    @classmethod
    def from_existing(
        cls,
        pg_context: ctypes.c_void_p | int,
        *,
        pg_comm: ctypes.c_void_p | int | None = None,
        nranks: int | None = None,
        max_group_size: int | None = None,
        coordinator_addr: str | None = None,
        mooncake_root: str | os.PathLike[str] | None = None,
        lib_path: str | os.PathLike[str] | None = None,
        _lib: Any = None,
    ) -> MooncakeContext:
        """Borrow an existing ``mooncakePgContext_t`` (and optional ``mooncakePgComm_t``).

        Reuses the process's already-initialized Mooncake PG control plane
        (Coordinator, AgentHost, TransferEngine, and DeviceTransferService)
        without launching a new Coordinator or tearing down the borrowed
        handles on :meth:`close`. Windows allocated via :meth:`alloc_window`
        are still tracked and freed on close.
        """
        ctx_int = as_ptr_int(pg_context)
        if ctx_int == 0:
            raise ValueError("pg_context must be a non-null mooncakePgContext_t pointer")
        comm_int = as_ptr_int(pg_comm) if pg_comm is not None else 0

        lib = (
            _lib
            if _lib is not None
            else load_mooncake_pg_lib(mooncake_root=mooncake_root, lib_path=lib_path)
        )
        if _lib is not None:
            _configure_lib_prototypes(lib)

        pg_ctx = ctypes.c_void_p(ctx_int)
        comm_ptr = ctypes.c_void_p(comm_int) if comm_int != 0 else None

        dev_handle = ctypes.c_void_p()
        _check_pg(
            lib,
            lib.mooncakePgDeviceGetHandle(pg_ctx, ctypes.byref(dev_handle)),
            "mooncakePgDeviceGetHandle",
        )
        info = _CMooncakePgDeviceInfo()
        info.structSize = ctypes.sizeof(_CMooncakePgDeviceInfo)
        _check_pg(
            lib,
            lib.mooncakePgDeviceGetInfo(pg_ctx, ctypes.byref(info)),
            "mooncakePgDeviceGetInfo",
        )

        resolved_nranks = nranks
        resolved_max_size = max_group_size
        if comm_ptr is not None:
            if resolved_nranks is None and getattr(lib, "mooncakePgCommGetSize", None) is not None:
                c_size = ctypes.c_int(0)
                _check_pg(
                    lib,
                    lib.mooncakePgCommGetSize(comm_ptr, ctypes.byref(c_size)),
                    "mooncakePgCommGetSize",
                )
                resolved_nranks = int(c_size.value)
            if (
                resolved_max_size is None
                and getattr(lib, "mooncakePgCommGetMaxGroupSize", None) is not None
            ):
                c_max = ctypes.c_int(0)
                _check_pg(
                    lib,
                    lib.mooncakePgCommGetMaxGroupSize(comm_ptr, ctypes.byref(c_max)),
                    "mooncakePgCommGetMaxGroupSize",
                )
                resolved_max_size = int(c_max.value)

        if resolved_max_size is None:
            resolved_max_size = int(info.maxWorldSize)
        if resolved_nranks is None:
            resolved_nranks = resolved_max_size

        return cls(
            device_handle=dev_handle,
            rank=int(info.rank),
            nranks=int(resolved_nranks),
            max_group_size=int(resolved_max_size),
            device_index=int(info.deviceIndex),
            max_transfer_lanes=int(info.maxTransferLanes),
            clock_rate_khz=int(info.clockRateKhz),
            peer_accessible_base=int(info.peerAccessibleBase),
            peer_accessible_size=int(info.peerAccessibleSize),
            coordinator_addr=coordinator_addr,
            _lib=lib,
            _pg_ctx=pg_ctx,
            _pg_comm=comm_ptr,
            _owns_ctx=False,
            _mooncake_root=mooncake_root,
        )

    @classmethod
    def connect(
        cls,
        *,
        rank: int,
        nranks: int,
        max_group_size: int | None = None,
        coordinator_addr: str | None = None,
        on_coordinator_ready: Any = None,
        is_extension: bool = False,
        group_id: str = "tirx_mooncake",
        host_ip: str | None = None,
        device_filter: Sequence[str] | None = None,
        device_index: int | None = None,
        auto_deactivate_on_failure: bool = False,
        auto_sync_on_failure: bool = False,
        mooncake_root: str | os.PathLike[str] | None = None,
        lib_path: str | os.PathLike[str] | None = None,
        _lib: Any = None,
    ) -> MooncakeContext:
        """Create a ``MooncakeContext`` directly over ``libmooncake_pg.so`` C ABI.

        Supports elastic scale-up and live replacement without requiring
        ``torch.distributed``:

        - Rank 0 may omit ``coordinator_addr`` to host the in-process
          Coordinator; pass ``on_coordinator_ready(addr)`` to publish the
          listening address to peers before ``mooncakePgCommCreate`` runs.
        - Pass ``max_group_size > nranks`` to reserve extension rank slots.
        - Late-joining or replacement ranks pass ``is_extension=True`` and then
          call :meth:`join` while existing members call :meth:`activate_ranks`.
        """
        max_size = int(max_group_size if max_group_size is not None else nranks)
        if nranks <= 0 or max_size < nranks or max_size > MOONCAKE_PG_MAX_RANKS:
            raise ValueError(
                f"Invalid nranks={nranks}, max_group_size={max_size} "
                f"(must satisfy 1 <= nranks <= max_group_size <= {MOONCAKE_PG_MAX_RANKS})"
            )
        if not (0 <= rank < max_size):
            raise ValueError(f"rank={rank} out of range [0, {max_size})")

        lib = (
            _lib
            if _lib is not None
            else load_mooncake_pg_lib(mooncake_root=mooncake_root, lib_path=lib_path)
        )
        if _lib is not None:
            _configure_lib_prototypes(lib)

        dev_idx = int(device_index) if device_index is not None else _MOONCAKE_PG_CONFIG_UNDEF_INT

        pg_ctx = ctypes.c_void_p()
        pg_comm = ctypes.c_void_p()
        _check_pg(lib, lib.mooncakePgContextCreate(ctypes.byref(pg_ctx)), "mooncakePgContextCreate")
        try:
            if host_ip:
                _check_pg(
                    lib,
                    lib.mooncakePgContextSetHostIp(pg_ctx, host_ip.encode("utf-8")),
                    "mooncakePgContextSetHostIp",
                )
            if device_filter:
                encoded = [s.encode("utf-8") for s in device_filter]
                arr = (ctypes.c_char_p * len(encoded))(*encoded)
                _check_pg(
                    lib,
                    lib.mooncakePgContextSetDeviceFilter(pg_ctx, arr, len(encoded)),
                    "mooncakePgContextSetDeviceFilter",
                )

            _check_pg(
                lib,
                lib.mooncakePgContextInitialize(pg_ctx, int(rank), int(max_size)),
                "mooncakePgContextInitialize",
            )

            resolved_coord = coordinator_addr
            if resolved_coord is None:
                if rank != 0:
                    raise ValueError("Non-zero ranks must provide coordinator_addr")
                buf = ctypes.create_string_buffer(_COORDINATOR_ADDR_BUF_SIZE)
                _check_pg(
                    lib,
                    lib.mooncakePgContextLaunchCoordinator(
                        pg_ctx, buf, _COORDINATOR_ADDR_BUF_SIZE
                    ),
                    "mooncakePgContextLaunchCoordinator",
                )
                resolved_coord = buf.value.decode("utf-8")
                if not resolved_coord:
                    raise MooncakeRuntimeError("mooncakePgContextLaunchCoordinator returned empty address")
                if callable(on_coordinator_ready):
                    on_coordinator_ready(resolved_coord)

            _check_pg(
                lib,
                lib.mooncakePgContextConnectCoordinator(pg_ctx, resolved_coord.encode("utf-8")),
                "mooncakePgContextConnectCoordinator",
            )

            comm_size = int(max_size if is_extension else nranks)
            global_ranks = (ctypes.c_int32 * comm_size)(*range(comm_size))
            group_id_bytes = group_id.encode("utf-8")
            comm_cfg = _CMooncakePgCommConfig(
                structSize=ctypes.sizeof(_CMooncakePgCommConfig),
                magic=_MOONCAKE_PG_COMM_CONFIG_MAGIC,
                version=_MOONCAKE_PG_COMM_CONFIG_VERSION,
                groupId=group_id_bytes,
                rank=int(rank),
                size=comm_size,
                maxGroupSize=int(max_size),
                globalRanks=global_ranks,
                globalRankCount=comm_size,
                deviceType=_MOONCAKE_PG_DEVICE_GPU,
                deviceIndex=dev_idx,
                idResolvePolicy=(
                    _MOONCAKE_PG_ID_RESOLVE_ATTACH_OR_EXTEND
                    if is_extension
                    else _MOONCAKE_PG_ID_RESOLVE_CREATE_OR_ATTACH
                ),
                autoDeactivateOnFailure=1 if auto_deactivate_on_failure else 0,
                autoSyncOnFailure=1 if auto_sync_on_failure else 0,
                activeRanksMirror=None,
                activeRanksMirrorCount=0,
                activeRanksMirrorIsDevice=0,
                activeRanksMirrorDeviceIndex=_MOONCAKE_PG_CONFIG_UNDEF_INT,
                preferredGpuCollectiveBackend=_MOONCAKE_PG_GPU_COLLECTIVE_BACKEND_NEW,
            )
            _check_pg(
                lib,
                lib.mooncakePgCommCreate(pg_ctx, ctypes.byref(comm_cfg), ctypes.byref(pg_comm)),
                "mooncakePgCommCreate",
            )

            dev_handle = ctypes.c_void_p()
            _check_pg(
                lib,
                lib.mooncakePgDeviceGetHandle(pg_ctx, ctypes.byref(dev_handle)),
                "mooncakePgDeviceGetHandle",
            )
            info = _CMooncakePgDeviceInfo()
            info.structSize = ctypes.sizeof(_CMooncakePgDeviceInfo)
            _check_pg(
                lib,
                lib.mooncakePgDeviceGetInfo(pg_ctx, ctypes.byref(info)),
                "mooncakePgDeviceGetInfo",
            )
        except Exception:
            if pg_comm.value:
                lib.mooncakePgCommDestroy(pg_comm)
            if pg_ctx.value:
                lib.mooncakePgContextDestroy(pg_ctx)
            raise

        return cls(
            device_handle=dev_handle,
            rank=int(info.rank),
            nranks=int(nranks),
            max_group_size=int(max_size),
            device_index=int(info.deviceIndex),
            max_transfer_lanes=int(info.maxTransferLanes),
            clock_rate_khz=int(info.clockRateKhz),
            peer_accessible_base=int(info.peerAccessibleBase),
            peer_accessible_size=int(info.peerAccessibleSize),
            coordinator_addr=resolved_coord,
            _lib=lib,
            _pg_ctx=pg_ctx,
            _pg_comm=pg_comm,
            _owns_ctx=True,
            _mooncake_root=mooncake_root,
        )

    @classmethod
    def from_process_group(
        cls,
        group=None,
        *,
        coordinator_addr: str | None = None,
        max_group_size: int | None = None,
        host_ip: str | None = None,
        device_filter: Sequence[str] | None = None,
        group_id: str = "tirx_mooncake",
        mooncake_root: str | os.PathLike[str] | None = None,
        lib_path: str | os.PathLike[str] | None = None,
        _lib: Any = None,
    ) -> MooncakeContext:
        """Obtain a ``MooncakeContext`` from an existing ``torch.distributed.ProcessGroup``.

        - If ``group`` already uses the ``mooncake`` PyTorch backend (``mooncake.pg``),
          reuses the process's existing ``mooncakePgContext_t`` / ``mooncakePgComm_t``
          control plane and DTS without launching a second Coordinator.
        - Otherwise, bootstraps a standalone Mooncake PG context. Pass
          ``coordinator_addr`` to attach to an already-running external Coordinator;
          when omitted, rank 0 launches an in-process Coordinator and broadcasts its
          address over ``group``.
        """
        import torch
        import torch.distributed as dist

        if not dist.is_initialized():
            raise RuntimeError(
                "torch.distributed must be initialized before calling MooncakeContext.from_process_group"
            )

        rank = dist.get_rank(group)
        nranks = dist.get_world_size(group)
        pg_obj = group if group is not None else getattr(getattr(dist, "group", None), "WORLD", None)

        backend_name = ""
        get_backend_fn = getattr(dist, "get_backend", None)
        if callable(get_backend_fn):
            try:
                backend_name = str(get_backend_fn(group)).lower()
            except Exception:
                backend_name = ""
        is_mooncake_backend = "mooncake" in backend_name

        # Reuse an already-initialized process-wide Mooncake PG control plane
        # when `group` belongs to `mooncake.pg` (never force-import `mooncake.pg`
        # to avoid triggering a Torch JIT build on gloo/nccl jobs).
        pg_mod = sys.modules.get("mooncake.pg")
        if pg_mod is not None:
            get_ctx_ptr = getattr(pg_mod, "get_context_ptr", None)
            get_comm_ptr = getattr(pg_mod, "get_comm_ptr", None)
            existing_ctx = int(get_ctx_ptr()) if callable(get_ctx_ptr) else 0
            existing_comm = 0
            if existing_ctx != 0 and callable(get_comm_ptr) and pg_obj is not None:
                try:
                    existing_comm = int(get_comm_ptr(pg_obj))
                except TypeError:
                    existing_comm = 0
            if existing_ctx != 0 and (existing_comm != 0 or is_mooncake_backend):
                resolved_lib_path = lib_path
                if resolved_lib_path is None and _lib is None:
                    mod_file = getattr(pg_mod, "__file__", None)
                    if mod_file:
                        sibling = Path(mod_file).with_name("libmooncake_pg.so")
                        if sibling.is_file():
                            resolved_lib_path = sibling
                return cls.from_existing(
                    existing_ctx,
                    pg_comm=existing_comm if existing_comm != 0 else None,
                    nranks=nranks,
                    max_group_size=max_group_size,
                    coordinator_addr=coordinator_addr,
                    mooncake_root=mooncake_root,
                    lib_path=resolved_lib_path,
                    _lib=_lib,
                )

        if is_mooncake_backend:
            raise MooncakeRuntimeError(
                "ProcessGroup already uses the 'mooncake' backend, but mooncake.pg does not "
                "expose an initialized context via get_context_ptr()/get_comm_ptr(). Rebuild "
                "mooncake.pg from a compatible branch or call MooncakeContext.from_existing()."
            )

        src = dist.get_global_rank(group, 0) if group is not None else 0
        device_index = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0

        if coordinator_addr is not None:
            return cls.connect(
                rank=rank,
                nranks=nranks,
                max_group_size=max_group_size,
                coordinator_addr=coordinator_addr,
                group_id=group_id,
                host_ip=host_ip,
                device_filter=device_filter,
                device_index=device_index,
                mooncake_root=mooncake_root,
                lib_path=lib_path,
                _lib=_lib,
            )

        if rank == 0:
            def _bcast_addr(addr: str) -> None:
                dist.broadcast_object_list([addr], src=src, group=group)

            return cls.connect(
                rank=rank,
                nranks=nranks,
                max_group_size=max_group_size,
                coordinator_addr=None,
                on_coordinator_ready=_bcast_addr,
                group_id=group_id,
                host_ip=host_ip,
                device_filter=device_filter,
                device_index=device_index,
                mooncake_root=mooncake_root,
                lib_path=lib_path,
                _lib=_lib,
            )

        addr_box = [""]
        dist.broadcast_object_list(addr_box, src=src, group=group)
        coord_addr = addr_box[0]
        if not coord_addr:
            raise MooncakeRuntimeError("Coordinator broadcast returned empty address")
        return cls.connect(
            rank=rank,
            nranks=nranks,
            max_group_size=max_group_size,
            coordinator_addr=coord_addr,
            group_id=group_id,
            host_ip=host_ip,
            device_filter=device_filter,
            device_index=device_index,
            mooncake_root=mooncake_root,
            lib_path=lib_path,
            _lib=_lib,
        )

    def _ensure_open(self, action: str) -> None:
        if self._closed:
            raise MooncakeRuntimeError(f"Cannot {action} on a closed MooncakeContext")

    def _require_comm(self, action: str) -> tuple[Any, ctypes.c_void_p]:
        self._ensure_open(action)
        if self._lib is None or self._pg_comm is None:
            raise MooncakeRuntimeError(f"{action} requires a live Mooncake PG communicator")
        return self._lib, self._pg_comm

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def device_handle(self) -> ctypes.c_void_p:
        """GPU pointer ``const mooncake::DeviceTransferHandle*`` to pass into TIRx kernels."""
        self._ensure_open("access device_handle")
        return self._device_handle

    @property
    def device_handle_int(self) -> int:
        self._ensure_open("access device_handle_int")
        return as_ptr_int(self._device_handle)

    def ms_to_ticks(self, ms: float) -> int:
        """Convert milliseconds to approximate GPU ``clock64()`` ticks for device timeouts."""
        if ms <= 0:
            return 0
        khz = self.clock_rate_khz if self.clock_rate_khz > 0 else 1_500_000
        return max(1, int(ms * khz))

    def route_info(self, peer: int) -> MooncakeRouteInfo:
        """Query published DTS route capabilities to ``peer``."""
        self._ensure_open("query route_info")
        if self._lib is None or self._pg_ctx is None:
            raise MooncakeRuntimeError("route_info() requires a live Mooncake PG context")
        info = _CMooncakePgDeviceRouteInfo()
        info.structSize = ctypes.sizeof(_CMooncakePgDeviceRouteInfo)
        _check_pg(
            self._lib,
            self._lib.mooncakePgDeviceGetRouteInfo(self._pg_ctx, int(peer), ctypes.byref(info)),
            "mooncakePgDeviceGetRouteInfo",
        )
        return MooncakeRouteInfo(
            reachable=bool(info.reachable),
            directly_addressable=bool(info.directlyAddressable),
            native_atomics=bool(info.nativeAtomics),
        )

    def push_link_events(
        self,
        events: Mapping[int, LinkEventKind | int] | Sequence[tuple[int, LinkEventKind | int]],
    ) -> None:
        """Push data-plane positive and/or negative link evidence to the control plane.

        ``events`` maps peer ``GlobalRank`` to ``"success"`` / ``"failure"`` / ``"none"``
        (or ``LINK_EVENT_SUCCESS`` / ``LINK_EVENT_FAILURE`` / ``LINK_EVENT_NONE``).
        """
        self._ensure_open("push_link_events")
        if self._lib is None or self._pg_ctx is None:
            raise MooncakeRuntimeError("push_link_events() requires a live Mooncake PG context")
        items = list(events.items()) if isinstance(events, Mapping) else list(events)
        if not items:
            return
        peers: list[int] = []
        codes: list[int] = []
        for peer, ev in items:
            if isinstance(ev, str):
                code = _LINK_EVENT_MAP.get(ev)
                if code is None:
                    raise ValueError(
                        f"Invalid link event {ev!r}; expected one of {tuple(_LINK_EVENT_MAP)}"
                    )
            elif isinstance(ev, int) and not isinstance(ev, bool) and ev in (0, 1, 2):
                code = ev
            else:
                raise ValueError(
                    f"Invalid link event {ev!r}; expected one of {tuple(_LINK_EVENT_MAP)} or 0/1/2"
                )
            peers.append(int(peer))
            codes.append(code)
        n = len(peers)
        peer_arr = (ctypes.c_int32 * n)(*peers)
        event_arr = (ctypes.c_int32 * n)(*codes)
        _check_pg(
            self._lib,
            self._lib.mooncakePgDevicePushLinkEvents(self._pg_ctx, peer_arr, event_arr, n),
            "mooncakePgDevicePushLinkEvents",
        )

    # -----------------------------------------------------------------------
    # Elastic membership & fault recovery C API wrappers (mooncake_pg.h)
    # -----------------------------------------------------------------------

    def active_ranks(self) -> list[bool]:
        """Return boolean active-rank mask of length ``max_group_size``."""
        lib, comm = self._require_comm("active_ranks")
        out = (ctypes.c_int32 * self.max_group_size)()
        _check_pg(
            lib,
            lib.mooncakePgCommGetActiveRanks(comm, out, self.max_group_size),
            "mooncakePgCommGetActiveRanks",
        )
        return [bool(out[i]) for i in range(self.max_group_size)]

    def peer_state(self, ranks: Sequence[int]) -> list[bool]:
        """Return whether each rank in ``ranks`` is connected and locally activatable."""
        lib, comm = self._require_comm("peer_state")
        rlist = [int(r) for r in ranks]
        in_arr = (ctypes.c_int32 * len(rlist))(*rlist)
        out_arr = (ctypes.c_int32 * len(rlist))()
        _check_pg(
            lib,
            lib.mooncakePgCommGetPeerState(comm, in_arr, len(rlist), out_arr),
            "mooncakePgCommGetPeerState",
        )
        return [bool(out_arr[i]) for i in range(len(rlist))]

    def activate_ranks(self, ranks: Sequence[int]) -> MooncakeProposalResponse:
        """Propose activating newly joined or replacement ranks into the group view."""
        lib, comm = self._require_comm("activate_ranks")
        rlist = [int(r) for r in ranks]
        in_arr = (ctypes.c_int32 * len(rlist))(*rlist)
        resp = _CMooncakePgProposalResponse()
        _check_pg(
            lib,
            lib.mooncakePgCommActivateRanks(comm, in_arr, len(rlist), ctypes.byref(resp)),
            "mooncakePgCommActivateRanks",
        )
        return _decode_proposal(resp)

    def deactivate_ranks(self, ranks: Sequence[int]) -> MooncakeProposalResponse:
        """Propose removing failed or departing ranks from the group view."""
        lib, comm = self._require_comm("deactivate_ranks")
        rlist = [int(r) for r in ranks]
        in_arr = (ctypes.c_int32 * len(rlist))(*rlist)
        resp = _CMooncakePgProposalResponse()
        _check_pg(
            lib,
            lib.mooncakePgCommDeactivateRanks(comm, in_arr, len(rlist), ctypes.byref(resp)),
            "mooncakePgCommDeactivateRanks",
        )
        return _decode_proposal(resp)

    def join(self) -> None:
        """Complete elastic join for a rank opened with ``is_extension=True``."""
        lib, comm = self._require_comm("join")
        _check_pg(lib, lib.mooncakePgCommJoin(comm), "mooncakePgCommJoin")

    def sync_after_failure(self) -> MooncakeSyncAfterFailureResponse:
        """Wait for coordinator failure reconciliation and apply the authoritative view."""
        lib, comm = self._require_comm("sync_after_failure")
        resp = _CMooncakePgSyncAfterFailureResponse()
        _check_pg(
            lib,
            lib.mooncakePgCommSyncAfterFailure(comm, ctypes.byref(resp)),
            "mooncakePgCommSyncAfterFailure",
        )
        return MooncakeSyncAfterFailureResponse(
            status=int(resp.status),
            reject_reason=resp.rejectReason.decode("utf-8", errors="replace"),
        )

    def epoch(self) -> int:
        """Return the current authoritative group view epoch."""
        lib, comm = self._require_comm("epoch")
        val = ctypes.c_uint64(0)
        _check_pg(lib, lib.mooncakePgCommGetEpoch(comm, ctypes.byref(val)), "mooncakePgCommGetEpoch")
        return int(val.value)

    # -----------------------------------------------------------------------
    # DTS Window sub-allocation & compilation helpers
    # -----------------------------------------------------------------------

    def _alloc_region(self, nbytes: int, *, alignment: int, is_local_staging: bool) -> MooncakeWindow:
        self._ensure_open("allocate DTS window")
        if self._lib is None or self._pg_ctx is None:
            raise MooncakeRuntimeError("alloc_window() requires a live Mooncake PG context")
        if nbytes <= 0:
            raise ValueError(f"nbytes must be positive, got {nbytes}")
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"alignment must be a positive power of two, got {alignment}")
        slice_handle = ctypes.c_void_p()
        _check_pg(
            self._lib,
            self._lib.mooncakePgDeviceAllocRegion(
                self._pg_ctx,
                int(nbytes),
                int(alignment),
                1 if is_local_staging else 0,
                ctypes.byref(slice_handle),
            ),
            "mooncakePgDeviceAllocRegion",
        )
        addr = ctypes.c_void_p()
        offset = ctypes.c_uint64(0)
        size = ctypes.c_uint64(0)
        try:
            _check_pg(
                self._lib,
                self._lib.mooncakePgDeviceSliceInfo(
                    slice_handle,
                    ctypes.byref(addr),
                    ctypes.byref(offset),
                    ctypes.byref(size),
                ),
                "mooncakePgDeviceSliceInfo",
            )
        except Exception:
            self._lib.mooncakePgDeviceFreeRegion(slice_handle)
            raise
        win = MooncakeWindow(
            data_ptr=addr,
            region_offset=int(offset.value),
            nbytes=int(size.value),
            device_id=self.device_index,
            is_local_staging=is_local_staging,
            _slice_handle=slice_handle,
            _lib=self._lib,
            _owner_ctx=self,
        )
        self._windows.add(win)
        return win

    def alloc_window(self, nbytes: int, *, alignment: int = 256) -> MooncakeWindow:
        """Allocate a slice from DTS's ``peer_accessible_region`` (remotely reachable by all peers)."""
        return self._alloc_region(nbytes, alignment=alignment, is_local_staging=False)

    def alloc_staging(self, nbytes: int, *, alignment: int = 256) -> MooncakeWindow:
        """Allocate a source-only slice from DTS's ``local_staging_region``."""
        return self._alloc_region(nbytes, alignment=alignment, is_local_staging=True)

    def backend_config(
        self,
        *,
        arch: str | None = None,
        mooncake_root: str | os.PathLike[str] | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Build a TVM ``backend_config`` matching this Mooncake checkout."""
        self._ensure_open("build backend_config")
        return _mooncake_backend_config(
            arch=arch,
            mooncake_root=mooncake_root if mooncake_root is not None else self._mooncake_root,
            **kwargs,
        )

    def close(self) -> None:
        if self._closed:
            return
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

        if self._lib is not None and self._owns_ctx:
            if self._pg_comm is not None and self._pg_comm.value:
                comm = self._pg_comm
                self._pg_comm = None
                try:
                    _check_pg(self._lib, self._lib.mooncakePgCommDestroy(comm), "mooncakePgCommDestroy")
                except Exception as exc:
                    if first_err is None:
                        first_err = exc
            if self._pg_ctx is not None and self._pg_ctx.value:
                ctx = self._pg_ctx
                self._pg_ctx = None
                try:
                    _check_pg(
                        self._lib,
                        self._lib.mooncakePgContextDestroy(ctx),
                        "mooncakePgContextDestroy",
                    )
                except Exception as exc:
                    if first_err is None:
                        first_err = exc
        else:
            self._pg_comm = None
            self._pg_ctx = None
        self._closed = True
        if first_err is not None:
            raise first_err

    def __enter__(self) -> MooncakeContext:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "LINK_EVENT_FAILURE",
    "LINK_EVENT_NONE",
    "LINK_EVENT_SUCCESS",
    "LinkEventKind",
    "MOONCAKE_PG_DEVICE_API_VERSION",
    "MOONCAKE_PG_MAX_RANKS",
    "PROPOSAL_APPLIED",
    "PROPOSAL_APPLIED_WITH_DROPPED_RANKS",
    "PROPOSAL_REJECTED",
    "SYNC_NO_PENDING",
    "SYNC_RECONCILED",
    "SYNC_REJECTED",
    "MooncakeContext",
    "MooncakeDeviceInfo",
    "MooncakeProposalResponse",
    "MooncakeRouteInfo",
    "MooncakeRuntimeError",
    "MooncakeSyncAfterFailureResponse",
    "MooncakeWindow",
    "load_mooncake_pg_lib",
]
