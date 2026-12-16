"""Zero-dependency DLPack export for raw GPU device buffers.

Implements the standard DLPack ``DLManagedTensor`` C ABI (``dlpack.h``) and
Python ``__dlpack__`` / ``__dlpack_device__`` protocol without depending on
PyTorch or ``python3-dev``.

To make capsule destruction and consumer tensor deletion safe under every
CPython corner case (consumer rejecting a capsule while an exception is already
pending in C, C++ background-thread deleters without the GIL, interpreter
shutdown), capsule creation and destruction run through a tiny header-free
``dlpack_shim.cpp`` compiled on demand via :mod:`tirx_distributed.common.shim`.
"""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .shim import ShimBuildError, compile_and_load_shim

# DLDeviceType enum values from dlpack.h
KDL_CPU = 1
KDL_CUDA = 2
KDL_CUDA_HOST = 3
KDL_ROCM = 10

# DLDataTypeCode enum values from dlpack.h
KDL_INT = 0
KDL_UINT = 1
KDL_FLOAT = 2
KDL_OPAQUE_HANDLE = 3
KDL_BFLOAT = 4
KDL_COMPLEX = 5
KDL_BOOL = 6

_INT64_MAX = (1 << 63) - 1
_ADDRESS_LIMIT = 1 << (ctypes.sizeof(ctypes.c_void_p) * 8)

# Canonical dtype name -> (DLDataTypeCode, bits, lanes) per dlpack.h
# Note: per DLPack spec (and NumPy/PyTorch), complex64 is (kDLComplex, 64, 1)
# and complex128 is (kDLComplex, 128, 1) — ``bits`` is total element width.
DLPACK_DTYPE_MAP: dict[str, tuple[int, int, int]] = {
    "bool": (KDL_BOOL, 8, 1),
    "int8": (KDL_INT, 8, 1),
    "int16": (KDL_INT, 16, 1),
    "int32": (KDL_INT, 32, 1),
    "int64": (KDL_INT, 64, 1),
    "uint8": (KDL_UINT, 8, 1),
    "uint16": (KDL_UINT, 16, 1),
    "uint32": (KDL_UINT, 32, 1),
    "uint64": (KDL_UINT, 64, 1),
    "float16": (KDL_FLOAT, 16, 1),
    "bfloat16": (KDL_BFLOAT, 16, 1),
    "float32": (KDL_FLOAT, 32, 1),
    "float64": (KDL_FLOAT, 64, 1),
    "complex64": (KDL_COMPLEX, 64, 1),
    "complex128": (KDL_COMPLEX, 128, 1),
}

_DTYPE_ALIASES: dict[str, str] = {
    "fp16": "float16",
    "half": "float16",
    "bf16": "bfloat16",
    "fp32": "float32",
    "float": "float32",
    "fp64": "float64",
    "double": "float64",
    "i8": "int8",
    "i16": "int16",
    "i32": "int32",
    "int": "int32",
    "i64": "int64",
    "long": "int64",
    "u8": "uint8",
    "u16": "uint16",
    "u32": "uint32",
    "u64": "uint64",
}


class DLDevice(ctypes.Structure):
    _fields_ = [
        ("device_type", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
    ]


class DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


_DELETER_FUNC_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class DLManagedTensor(ctypes.Structure):
    _fields_ = [
        ("dl_tensor", DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", _DELETER_FUNC_TYPE),
    ]


class _CTirxDistPyApi(ctypes.Structure):
    _fields_ = [
        ("Py_IncRef", ctypes.c_void_p),
        ("Py_DecRef", ctypes.c_void_p),
        ("Py_IsInitialized", ctypes.c_void_p),
        ("PyGILState_Ensure", ctypes.c_void_p),
        ("PyGILState_Release", ctypes.c_void_p),
        ("PyErr_Fetch", ctypes.c_void_p),
        ("PyErr_Restore", ctypes.c_void_p),
        ("PyCapsule_New", ctypes.c_void_p),
        ("PyCapsule_IsValid", ctypes.c_void_p),
        ("PyCapsule_GetPointer", ctypes.c_void_p),
    ]


# Track active DLPack exports (live capsules + consumed tensors awaiting deleter)
# for leak visibility while the C trampoline owns the strong PyObject* reference.
_LIVE_EXPORTS: dict[int, bool] = {}
_LIVE_EXPORTS_LOCK = threading.Lock()
_pyapi = ctypes.pythonapi


class _ExportLease:
    """Lifetime guard held by an exported DLPack tensor until its deleter runs."""

    __slots__ = ("_key", "_on_release", "_released")

    def __init__(self, key: int, on_release: Callable[[], None] | None) -> None:
        self._key = key
        self._on_release = on_release
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        with _LIVE_EXPORTS_LOCK:
            _LIVE_EXPORTS.pop(self._key, None)
        if self._on_release is not None:
            self._on_release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


# Native C trampoline (exception-safe, GIL-safe, shutdown-safe)
_NATIVE_CREATE_CAPSULE = None
_NATIVE_INIT_LOCK = threading.Lock()


def _pyapi_sym_addr(name: str) -> int:
    fn = getattr(_pyapi, name)
    addr = ctypes.cast(fn, ctypes.c_void_p).value
    if not addr:
        raise RuntimeError(f"CPython C-API symbol {name!r} resolved to NULL")
    return int(addr)


def _bind_dlpack_shim(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.tirx_dist_dlpack_init.argtypes = [ctypes.POINTER(_CTirxDistPyApi)]
    lib.tirx_dist_dlpack_init.restype = ctypes.c_int
    api = _CTirxDistPyApi(
        Py_IncRef=_pyapi_sym_addr("Py_IncRef"),
        Py_DecRef=_pyapi_sym_addr("Py_DecRef"),
        Py_IsInitialized=_pyapi_sym_addr("Py_IsInitialized"),
        PyGILState_Ensure=_pyapi_sym_addr("PyGILState_Ensure"),
        PyGILState_Release=_pyapi_sym_addr("PyGILState_Release"),
        PyErr_Fetch=_pyapi_sym_addr("PyErr_Fetch"),
        PyErr_Restore=_pyapi_sym_addr("PyErr_Restore"),
        PyCapsule_New=_pyapi_sym_addr("PyCapsule_New"),
        PyCapsule_IsValid=_pyapi_sym_addr("PyCapsule_IsValid"),
        PyCapsule_GetPointer=_pyapi_sym_addr("PyCapsule_GetPointer"),
    )
    rc = lib.tirx_dist_dlpack_init(ctypes.byref(api))
    if rc != 0:
        raise ShimBuildError(f"tirx_dist_dlpack_init failed with code {rc}")
    return lib


def _get_native_create_capsule():
    global _NATIVE_CREATE_CAPSULE
    if _NATIVE_CREATE_CAPSULE is not None:
        return _NATIVE_CREATE_CAPSULE
    with _NATIVE_INIT_LOCK:
        if _NATIVE_CREATE_CAPSULE is not None:
            return _NATIVE_CREATE_CAPSULE
        src = Path(__file__).resolve().parent / "dlpack_shim.cpp"
        if not src.is_file():
            raise ShimBuildError(f"Bundled DLPack trampoline source not found: {src}")
        lib = compile_and_load_shim(
            name="tirx_dist_dlpack_shim",
            source_path=src,
            bind_fn=_bind_dlpack_shim,
        )
        _NATIVE_CREATE_CAPSULE = ctypes.PYFUNCTYPE(
            ctypes.py_object, ctypes.c_void_p, ctypes.py_object
        )(("tirx_dist_dlpack_create_capsule", lib))
        return _NATIVE_CREATE_CAPSULE


def normalize_dlpack_dtype(dtype: Any) -> tuple[str, tuple[int, int, int]]:
    """Normalize a string or framework dtype (e.g. ``torch.bfloat16``) without importing torch."""
    if isinstance(dtype, str):
        raw = dtype.strip().lower()
    else:
        raw = str(dtype).strip().lower()
    if raw.startswith("torch."):
        raw = raw[len("torch.") :]
    canonical = _DTYPE_ALIASES.get(raw, raw)
    if canonical not in DLPACK_DTYPE_MAP:
        raise ValueError(
            f"Unsupported DLPack dtype {dtype!r}; supported: {tuple(DLPACK_DTYPE_MAP)}"
        )
    return canonical, DLPACK_DTYPE_MAP[canonical]


def dtype_itemsize(dtype: Any) -> int:
    """Return element size in bytes for a DLPack-supported dtype."""
    _, (_code, bits, lanes) = normalize_dlpack_dtype(dtype)
    return (bits * lanes + 7) // 8


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    running = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = running
        running *= shape[i]
    return tuple(strides)


class DLPackView:
    """Zero-copy typed view over a raw device buffer implementing ``__dlpack__``.

    Pass directly to ``torch.from_dlpack(view)``, ``tvm_ffi``, CuTe DSL, or CuPy.
    Holds a strong reference and export lease on ``owner`` for as long as any
    exported tensor remains alive.

    Stream contract: ``DLPackView`` does not synchronize cross-stream events on
    behalf of the caller; producers and consumers of a shared communication
    window must execute on a single serialized stream or insert explicit CUDA
    events around window handoffs.
    """

    def __init__(
        self,
        *,
        data_ptr: int,
        shape: Sequence[int],
        dtype: Any,
        device_type: int = KDL_CUDA,
        device_id: int = 0,
        owner: Any = None,
        on_export_acquire: Callable[[], None] | None = None,
        on_export_release: Callable[[], None] | None = None,
        is_owner_alive: Callable[[], bool] | None = None,
    ) -> None:
        shape_tuple = tuple(int(dim) for dim in shape)
        if any(dim < 0 for dim in shape_tuple):
            raise ValueError(f"shape dimensions must be non-negative, got {shape_tuple}")
        if data_ptr < 0:
            raise ValueError(f"data_ptr must be non-negative, got {data_ptr}")
        canonical_dtype, (code, bits, lanes) = normalize_dlpack_dtype(dtype)

        numel = 1
        for dim in shape_tuple:
            numel *= dim
        itemsize = (bits * lanes + 7) // 8
        if numel > 0 and data_ptr == 0:
            raise ValueError("data_ptr must be non-zero for a non-empty DLPackView")

        # ctypes silently truncates oversized integers when building a DLTensor.
        strides = _contiguous_strides(shape_tuple)
        if any(dim > _INT64_MAX for dim in shape_tuple):
            raise OverflowError("DLPack shape dimension exceeds int64")
        if any(stride > _INT64_MAX for stride in strides):
            raise OverflowError("DLPack stride exceeds int64")
        if data_ptr >= _ADDRESS_LIMIT or data_ptr + numel * itemsize > _ADDRESS_LIMIT:
            raise OverflowError("DLPack buffer exceeds the pointer address space")

        self.data_ptr = int(data_ptr)
        self.shape = shape_tuple
        self.strides = strides
        self.dtype = canonical_dtype
        self.itemsize = itemsize
        self.numel = numel
        self.nbytes = numel * itemsize
        self.device_type = int(device_type)
        self.device_id = int(device_id)
        self._dl_dtype = (code, bits, lanes)
        self._owner = owner
        self._on_export_acquire = on_export_acquire
        self._on_export_release = on_export_release
        self._is_owner_alive = is_owner_alive

    def _ensure_owner_alive(self) -> None:
        if self._is_owner_alive is not None:
            if not self._is_owner_alive():
                raise BufferError("Cannot export DLPack capsule from a closed backing buffer")
        elif self._owner is not None and getattr(self._owner, "is_closed", False):
            raise BufferError("Cannot export DLPack capsule from a closed backing buffer")

    def __dlpack_device__(self) -> tuple[int, int]:
        return (self.device_type, self.device_id)

    def __dlpack__(
        self,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ):
        del stream, max_version
        self._ensure_owner_alive()
        if copy is True:
            raise BufferError("DLPackView is zero-copy only (copy=True is not supported)")
        if dl_device is not None and tuple(dl_device) != (self.device_type, self.device_id):
            raise BufferError(
                f"DLPackView resides on {(self.device_type, self.device_id)}, "
                f"cannot export to requested dl_device={dl_device}"
            )

        ndim = len(self.shape)
        if ndim > 0:
            shape_arr = (ctypes.c_int64 * ndim)(*self.shape)
            strides_arr = (ctypes.c_int64 * ndim)(*self.strides)
            shape_ptr = ctypes.cast(shape_arr, ctypes.POINTER(ctypes.c_int64))
            strides_ptr = ctypes.cast(strides_arr, ctypes.POINTER(ctypes.c_int64))
        else:
            shape_arr = None
            strides_arr = None
            shape_ptr = ctypes.POINTER(ctypes.c_int64)()
            strides_ptr = ctypes.POINTER(ctypes.c_int64)()

        code, bits, lanes = self._dl_dtype
        managed = DLManagedTensor()
        managed.dl_tensor.data = ctypes.c_void_p(self.data_ptr if self.numel > 0 else 0)
        managed.dl_tensor.device = DLDevice(self.device_type, self.device_id)
        managed.dl_tensor.ndim = ndim
        managed.dl_tensor.dtype = DLDataType(code, bits, lanes)
        managed.dl_tensor.shape = shape_ptr
        managed.dl_tensor.strides = strides_ptr
        managed.dl_tensor.byte_offset = 0

        native_create = _get_native_create_capsule()
        key = ctypes.addressof(managed)
        if self._on_export_acquire is not None:
            self._on_export_acquire()
        lease = _ExportLease(key, self._on_export_release)
        bundle = (managed, shape_arr, strides_arr, self._owner, lease)

        with _LIVE_EXPORTS_LOCK:
            _LIVE_EXPORTS[key] = True
        try:
            return native_create(ctypes.c_void_p(key), bundle)
        except Exception:
            lease.release()
            raise


__all__ = [
    "DLPackView",
    "KDL_CPU",
    "KDL_CUDA",
    "KDL_ROCM",
    "dtype_itemsize",
]
