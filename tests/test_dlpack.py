"""DLPack ABI and lifetime tests. Synthetic device addresses are never dereferenced."""

import ctypes
import gc
import threading
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from unittest import mock

if __package__:
    from ._support import D, native_cache
else:
    from _support import D, native_cache

from tirx_distributed.common import dlpack as dl
from tirx_distributed.nccl import NcclShimError, NcclWindow


# The capsule doesn't copy its name. Keep this bytes object alive beyond all tests.
USED = b"used_dltensor"
_get = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p)(
    ("PyCapsule_GetPointer", ctypes.pythonapi)
)
_rename = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.py_object, ctypes.c_char_p)(
    ("PyCapsule_SetName", ctypes.pythonapi)
)


class TestView(unittest.TestCase):
    def test_dtype_code_bits_lanes_and_aliases(self):
        expected = {"bool": (6, 8, 1), "bfloat16": (4, 16, 1)}
        for kind, code, sizes in (("int", 0, (8, 16, 32, 64)), ("uint", 1, (8, 16, 32, 64)),
                                  ("float", 2, (16, 32, 64)), ("complex", 5, (64, 128))):
            for bits in sizes:
                expected[kind + str(bits)] = (code, bits, 1)
        aliases = {"fp16": "float16", "half": "float16", "bf16": "bfloat16",
                   "fp32": "float32", "float": "float32", "fp64": "float64",
                   "double": "float64", "int": "int32", "long": "int64"}
        for bits in (8, 16, 32, 64):
            aliases[f"i{bits}"] = f"int{bits}"
            aliases[f"u{bits}"] = f"uint{bits}"
        self.assertEqual(dl.DLPACK_DTYPE_MAP, expected)
        self.assertEqual(dl._DTYPE_ALIASES, aliases)
        for name, canonical in {**aliases, **{key: key for key in expected}}.items():
            for spelling in (name, f"  TORCH.{name.upper()}  "):
                with self.subTest(spelling=spelling):
                    abi = expected[canonical]
                    self.assertEqual(dl.normalize_dlpack_dtype(spelling), (canonical, abi))
                    self.assertEqual(dl.dtype_itemsize(spelling), abi[1] // 8)
                    # numpy.dtype and torch.dtype objects are consumed through str().
                    obj = mock.MagicMock()
                    obj.__str__.return_value = spelling.strip().lower()
                    self.assertEqual(dl.normalize_dlpack_dtype(obj), (canonical, abi))

    def test_unsupported_dtype_spellings_do_not_silently_coerce(self):
        for value in ("numpy.float32", "numpy.int64", "float8", "float8_e4m3fn",
                      "torch.float8_e5m2", "complex32", "int4", "", None, object()):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Unsupported DLPack"):
                dl.dtype_itemsize(value)

    def test_layout_and_empty_shapes(self):
        for shape, strides, count in (((), (), 1), ((7,), (1,), 7), ((2, 3, 5), (15, 5, 1), 30),
                                      ((4, 0, 7), (0, 7, 1), 0), ((0,), (1,), 0)):
            with self.subTest(shape=shape):
                self.assertEqual(dl._contiguous_strides(shape), strides)
                v = dl.DLPackView(data_ptr=32 if count else 0, dtype="complex128", shape=shape)
                self.assertEqual((v.shape, v.strides, v.numel, v.nbytes),
                                 (shape, strides, count, 16 * count))

    def test_window_bounds_exact_end_and_overflow(self):
        with NcclWindow.from_raw(1, 0x1000, 64, device_id=7) as win:
            v = win.view((2, 3), "float64", byte_offset=16, device_id=0)
            self.assertEqual((v.data_ptr, v.nbytes, v.__dlpack_device__()), (0x1010, 48, (2, 0)))
            self.assertEqual(win.view((), "float32", byte_offset=60).numel, 1)
            self.assertEqual(win.view((0,), "uint8", byte_offset=64).nbytes, 0)
            for shape, off, end in (((2, 3), 17, 65), ((0,), 65, 65), ((), 57, 65),
                                    ((2**62, 2), 0, 2**66)):
                with self.assertRaises(ValueError) as err:
                    win.view(shape, "float64", byte_offset=off)
                self.assertEqual(str(err.exception),
                                 f"DLPack view [{off}..{end}) exceeds window nbytes=64")
            with self.assertRaisesRegex(ValueError, "byte_offset"):
                win.view((1,), "u8", byte_offset=-1)
            with self.assertRaisesRegex(ValueError, "shape"):
                win.view((-2, -3), "u8")

    def test_reject_truncation_at_native_abi(self):
        limit = 1 << (8 * ctypes.sizeof(ctypes.c_void_p))
        for shape, address, msg in (((1 << 63,), 1, "shape"), ((0, 2, 1 << 62), 0, "stride"),
                                    ((1,), limit, "pointer"), ((2,), limit - 1, "pointer")):
            with self.subTest(shape=shape, address=address), self.assertRaisesRegex(OverflowError, msg):
                dl.DLPackView(data_ptr=address, dtype="u8", shape=shape)
        self.assertEqual(dl.DLPackView(data_ptr=limit - 1, dtype="u8", shape=()).nbytes, 1)

    def test_invalid_pointer_shape_and_unsupported_custom_strides(self):
        for shape, addr in (((), 0), ((1,), 0), ((0,), -1), ((0, -1), 256)):
            with self.assertRaises(ValueError):
                dl.DLPackView(data_ptr=addr, shape=shape, dtype="i32")
        # Both constructors expose contiguous layouts only.
        with NcclWindow.from_raw(1, 0x1000, 64) as win:
            for strides in ((4, 1), (-2, 1)):
                with self.assertRaisesRegex(TypeError, "strides"):
                    win.view((2, 2), "int32", strides=strides)
                with self.assertRaisesRegex(TypeError, "strides"):
                    dl.DLPackView(data_ptr=1, shape=(2, 2), dtype="int32", strides=strides)

    def test_invalid_exports_never_acquire_or_compile(self):
        win = NcclWindow.from_raw(1, 0x1234, 32, device_id=1)
        v = win.view((1,), "fp16")
        with mock.patch.object(dl, "_get_native_create_capsule") as factory:
            for options in (dict(copy=True), dict(dl_device=(2, 0)), dict(dl_device=(1, 1))):
                with self.assertRaises(BufferError):
                    v.__dlpack__(**options)
            win.close()
            win.close()
            with self.assertRaises(BufferError):
                v.__dlpack__()
            with self.assertRaises(BufferError):
                dl.DLPackView(data_ptr=1, dtype="u8", shape=(), owner=win).__dlpack__()
            for access in (lambda: win.view((), "i8"), win.__dlpack__, lambda: win.data_ptr,
                           lambda: win.device_handle, lambda: win.device_handle_int,
                           lambda: win.lsa_ptr(0), lambda: win.peer_ptr(0), win.multimem_ptr):
                with self.assertRaisesRegex(NcclShimError, "closed"):
                    access()
            factory.assert_not_called()
        self.assertEqual(win.active_exports, 0)

    def test_capsule_creation_failure_rolls_back_lease_once(self):
        acquire, release = mock.Mock(), mock.Mock()
        v = dl.DLPackView(data_ptr=32, shape=(), dtype="i64",
                          on_export_acquire=acquire, on_export_release=release)
        before = set(dl._LIVE_EXPORTS)
        fail = mock.Mock(side_effect=MemoryError("capsule"))
        with mock.patch.object(dl, "_get_native_create_capsule", return_value=fail):
            with self.assertRaisesRegex(MemoryError, "capsule"):
                v.__dlpack__()
        gc.collect()
        acquire.assert_called_once_with()
        release.assert_called_once_with()
        self.assertEqual(set(dl._LIVE_EXPORTS), before)


class TestNativeCapsules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.cache = stack.enter_context(native_cache())

    def setUp(self):
        gc.collect()
        self.before = set(dl._LIVE_EXPORTS)
        self.prototype = ctypes.pythonapi.PyCapsule_New.argtypes

    def tearDown(self):
        gc.collect()
        self.assertEqual(set(dl._LIVE_EXPORTS), self.before)
        self.assertEqual(ctypes.pythonapi.PyCapsule_New.argtypes, self.prototype)

    def test_all_dtype_metadata_and_scalar_null_shape(self):
        with NcclWindow.from_raw(4, 0x1000, 4096, device_id=2) as win:
            for dtype, abi in dl.DLPACK_DTYPE_MAP.items():
                for shape in ((), (0,), (7,), (2, 3, 4)):
                    with self.subTest(dtype=dtype, shape=shape):
                        v = win.view(shape, dtype, byte_offset=32)
                        cap = v.__dlpack__(copy=False, stream=1, max_version=(1, 0), dl_device=(2, 2))
                        try:
                            managed = dl.DLManagedTensor.from_address(_get(cap, b"dltensor"))
                            t = managed.dl_tensor
                            self.assertEqual((t.data, t.byte_offset), (0x1020 if v.numel else None, 0))
                            self.assertEqual((t.device.device_type, t.device.device_id), (2, 2))
                            self.assertEqual((t.dtype.code, t.dtype.bits, t.dtype.lanes), abi)
                            self.assertEqual(t.ndim, len(shape))
                            self.assertTrue(managed.manager_ctx and managed.deleter)
                            if shape:
                                self.assertEqual(tuple(t.shape[:t.ndim]), shape)
                                self.assertEqual(tuple(t.strides[:t.ndim]), v.strides)
                            else:
                                self.assertFalse(t.shape or t.strides)
                        finally:
                            del cap
        self.assertEqual(len(list(self.cache.rglob("libtirx_dist_dlpack_shim.so"))), 1)

    def test_consumed_and_unconsumed_leases_pin_owner_independently(self):
        win = NcclWindow.from_raw(3, 0x1000, 128)
        ref = weakref.ref(win)
        a, b = win.view((4,), "fp32"), win.view((2, 3), "i32", byte_offset=32)
        unused = [a.__dlpack__(), b.__dlpack__(), win.__dlpack__()]
        consumed = a.__dlpack__()
        ptr = _get(consumed, b"dltensor")
        self.assertEqual(_rename(consumed, USED), 0)
        try:
            del consumed, a, b
            gc.collect()
            self.assertEqual(win.active_exports, 4)
            self.assertEqual(len(set(dl._LIVE_EXPORTS) - self.before), 4)
            unused.pop()
            gc.collect()
            self.assertEqual(win.active_exports, 3)
            unused.clear()
            gc.collect()
            with self.assertRaisesRegex(NcclShimError, "1 DLPack"):
                win.close()
            del win
            gc.collect()
            self.assertIsNotNone(ref())
        finally:
            dl.DLManagedTensor.from_address(ptr).deleter(ptr)
        gc.collect()
        self.assertIsNone(ref())

    def test_optional_numpy_dtype_objects_and_zero_copy_consumer(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("optional NumPy consumer unavailable")
        if not hasattr(np, "from_dlpack"):
            self.skipTest("NumPy lacks from_dlpack")
        # Exercise the actual CPU consumer with real storage. NumPy releases
        # its imported tensor through the same C deleter used by CUDA consumers.
        for dtype in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
                      "float16", "float32", "float64", "complex64", "complex128"):
            with self.subTest(dtype=dtype):
                data = np.arange(24).reshape(2, 3, 4).astype(dtype)
                view = dl.DLPackView(data_ptr=data.ctypes.data, shape=data.shape, dtype=data.dtype,
                                     device_type=dl.KDL_CPU, owner=data)
                result = np.from_dlpack(view)
                try:
                    self.assertEqual(result.dtype, data.dtype)
                    self.assertTrue(np.shares_memory(result, data))
                    data[1, 2, 3] = 77
                    np.testing.assert_array_equal(result, data)
                finally:
                    del result

    def test_concurrent_native_export_and_deletion(self):
        workers = 8
        win = NcclWindow.from_raw(1, 0x1000, 2048)
        start = threading.Barrier(workers, timeout=30)

        def consume(i):
            view = win.view((2, 3), "int64", byte_offset=i * 64)
            start.wait()
            for j in range(100):
                cap = view.__dlpack__()
                ptr = _get(cap, b"dltensor")
                self.assertEqual(dl.DLManagedTensor.from_address(ptr).dl_tensor.data, view.data_ptr)
                if j % 2:
                    self.assertEqual(_rename(cap, USED), 0)
                    del cap
                    # CFUNCTYPE releases the GIL. The C trampoline must reacquire it.
                    dl.DLManagedTensor.from_address(ptr).deleter(ptr)
                else:
                    del cap

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(consume, range(workers)))
        gc.collect()
        self.assertEqual(win.active_exports, 0)
        win.close()

    def test_foreign_cpp_consumer_threads_release_without_python_thread_state(self):
        # Unlike ThreadPoolExecutor these threads have never called CPython.
        src = self.cache / "consumer.cpp"
        src.write_text("""
#include <thread>
struct TirxDistDLManagedTensor;
using Drop = void (*)(TirxDistDLManagedTensor*);
extern "C" void release_batch(Drop drop, TirxDistDLManagedTensor** items, int count) {
  auto consume = [=](int lane) {
    for (int i = lane; i < count; i += 2) drop(items[i]);
  };
  std::thread a(consume, 0), b(consume, 1);
  a.join();
  b.join();
}
""")
        lib = D.common.compile_and_load_shim(name="consumer", source_path=src, extra_flags=["-pthread"])
        lib.release_batch.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        lib.release_batch.restype = None
        with NcclWindow.from_raw(1, 0x2000, 64) as win:
            caps = [win.__dlpack__() for _ in range(64)]
            addresses = (ctypes.c_void_p * len(caps))(*(_get(c, b"dltensor") for c in caps))
            deleter = dl.DLManagedTensor.from_address(addresses[0]).deleter
            self.assertEqual(win.active_exports, len(caps))
            for cap in caps:
                _rename(cap, USED)
            del caps, cap
            # CDLL releases the GIL while the two native threads join.
            lib.release_batch(deleter, addresses, len(addresses))
            self.assertEqual(win.active_exports, 0)
