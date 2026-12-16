"""Exercise real context/window ownership and rollback against an in-memory shim."""

import ctypes as ct
import gc
import re
import sys
import types
import unittest
import weakref
from contextlib import ExitStack
from dataclasses import replace
from unittest import mock

if __package__:
    from ._support import D, native_cache
else:
    from _support import D, native_cache

from tirx_distributed.nccl import runtime as rt

Context = rt.NcclContext
Config = rt.NcclDevCommConfig
Error = rt.NcclShimError
UID = bytes(range(128))  # Includes a leading NUL.


class Shim:
    """Expose exactly the symbols declared by the binding. Model ctypes out parameters."""

    def __init__(self):
        self.calls = []
        self.fail = {}
        self.backend = 2
        self.next_ptr = 0x1000
        self.peer_bias = 0
        self.flags = []
        self.lib = rt._bind_shim_signatures(mock.Mock())
        for name in re.findall(r"\b(tirx_dist_nccl_\w+)\(", rt.shim_source_path().read_text()):
            fn = getattr(self.lib, name)
            op = name[len("tirx_dist_nccl_"):]
            fn.side_effect = lambda *args, op=op: self.call(op, *args)

    def call(self, op, *args):
        if op == "error_string":
            return b"test failure"
        if op == "compile_version":
            return 23203
        self.calls.append((op, *(a.value if isinstance(a, ct.c_void_p) else a for a in args)))
        if op in self.fail:
            return self.fail[op]
        if op == "get_unique_id":
            args[0].raw = UID
        elif op == "comm_init_rank":
            args[0]._obj.value = 11
        elif op == "dev_comm_create":
            _, cfg, host, device, info = args
            host._obj.value, device._obj.value = 22, 33
            self.cfg = cfg._obj
            info._obj.lsa_rank, info._obj.lsa_size = 1, 2
            info._obj.gin_context_count = 2
            info._obj.gin_signal_count = 8
            info._obj.gin_counter_count = 3
            info._obj.gin_backend_type = self.backend
            info._obj.dev_comm_bytes = 1024
        elif op == "query_properties":
            p = args[1]._obj
            p.rank, p.nranks, p.cuda_dev = 3, 4, 7
            p.device_api_support, p.multimem_support = 1, 0
            p.gin_type, p.railed_gin_type, p.n_lsa_teams = 2, 3, 2
            p.dev_comm_runtime_size = 2**33
        elif op == "version":
            args[0]._obj.value = 23207
        elif op == "mem_alloc":
            self.next_ptr += 0x1000
            args[0]._obj.value = self.next_ptr
        elif op == "window_register":
            self.flags.append(args[3])
            args[-1]._obj.value = args[1].value + 1
        elif op.startswith("get_"):
            win, off, *tail = args
            if tail[0] != 99:
                # Rank 3 has LSA rank 1. The second team starts at domain slot 2.
                slot = tail[0] if len(tail) == 2 else 0
                if op == "get_lsa_device_pointer":
                    slot += 2
                bias = self.peer_bias if op == "get_peer_device_pointer" else 0
                tail[-1]._obj.value = win.value + off + slot * 128 - bias
        elif op not in ("mem_free", "window_deregister", "dev_comm_destroy", "comm_destroy"):
            raise AssertionError(op)
        return 0

    @property
    def ops(self):
        return [row[0] for row in self.calls]


class TestHostRuntime(unittest.TestCase):
    def setUp(self):
        self.shim = Shim()
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.load = stack.enter_context(mock.patch.object(rt, "load_shim", return_value=self.shim.lib))
        self.stack = stack

    def context(self, **kwargs):
        ctx = Context.init_rank(3, 4, UID, **kwargs)
        self.addCleanup(ctx.close)
        return ctx

    def test_uid_comm_effective_info_versions_and_cached_device(self):
        self.assertEqual(Context.get_unique_id(cxx="compiler"), UID)
        self.load.assert_called_once_with(cxx="compiler")
        ctx = self.context(config=Config.gin(gin_type="proxy"), nccl_include="/paired/include")
        self.assertEqual(self.shim.calls[1][2:], (4, UID, 3))
        self.assertEqual(self.shim.cfg.gin_type, 2)
        self.assertEqual((ctx.comm_ptr.value, ctx.device_ptr_int, ctx.device_ptr.value), (11, 33, 33))
        self.assertEqual((ctx.rank, ctx.nranks, ctx.lsa_rank, ctx.lsa_size), (3, 4, 1, 2))
        self.assertEqual((ctx.gin_context_count, ctx.gin_signal_count, ctx.gin_counter_count,
                          ctx.gin_backend, ctx.dev_comm_bytes), (2, 8, 3, "proxy", 1024))
        self.assertEqual(ctx.shim_versions(), (23203, 23207))
        self.assertEqual([ctx.cuda_dev, ctx.cuda_dev], [7, 7])
        self.assertEqual(self.shim.ops.count("query_properties"), 1)
        props = ctx.query_properties()
        self.assertEqual(props, rt.NcclCommProperties(3, 4, 7, True, False, 2, 3, 2, 2**33))
        self.assertIs(props.multimem_support, False)
        self.assertIs(props.device_api_support, True)
        self.assertIn("-I/paired/include", ctx.backend_config()["cuda"]["nvcc"])
        flags = ctx.backend_config(nccl_include="/new", gin_backends=("gdaki", "proxy"))["cuda"]["nvcc"]
        self.assertIn("-I/new", flags)
        self.assertIn("-DNCCL_GIN_PROXY_ENABLE=1", flags)
        self.assertIn("-DNCCL_GIN_GDAKI_ENABLE=1", flags)

    def test_existing_comm_backend_selection_and_ownership(self):
        for n, backend in ((0, None), (2, "proxy"), (3, "gdaki"), (4, "gpi"), (5, "efa_gda")):
            self.shim.backend = n
            with Context.from_existing_comm(55, rank=3, nranks=4) as ctx:
                self.assertEqual(ctx.gin_backend, backend)
                flags = ctx.backend_config()["cuda"]["nvcc"]
                self.assertIn(f"-DNCCL_GIN_{(backend or 'proxy').upper()}_ENABLE=1", flags)
            self.assertEqual(self.shim.calls[-1], ("dev_comm_destroy", 55, 22, 33))
        self.assertNotIn("comm_destroy", self.shim.ops)

    def test_proxy_get_reserves_signal_only_when_missing(self):
        for cfg, expected in (
            (Config.gin(gin_type="proxy", signals=0), 1),
            (Config.gin(gin_type="auto", signals=0), 1),
            (Config.gin(gin_type="none", signals=0), 1),
            (Config.gin(gin_type="proxy", signals=0, lsa_barriers=2), 1),
            (Config.gin(gin_type="proxy", signals=7), 7),
            (Config.gin(gin_type="gdaki", signals=0), 0),
            (Config.gin(gin_type="proxy", signals=0, world_barriers=1), 0),
            (Config.gin(gin_type="proxy", signals=0, rail_barriers=1), 0),
            (Config.gin(gin_type="proxy", signals=0, hybrid_barriers=1), 0),
            (Config.lsa(), 0),
        ):
            with self.subTest(cfg=cfg), self.context(config=cfg) as ctx:
                self.assertEqual(self.shim.cfg.gin_signal_count, expected)
                self.assertEqual(ctx.config.to_c_struct().gin_signal_count, cfg.gin_signal_count)

    def test_tracking_explicit_reverse_teardown_and_external_owner(self):
        ctx = self.context()
        owner = mock.Mock()
        ref = weakref.ref(owner)
        with ExitStack() as stack:
            a = stack.enter_context(ctx.alloc_window(32))
            b = stack.enter_context(ctx.register_window(1234, 16, flags="gin_only", owner=owner))
            c = stack.enter_context(ctx.alloc_window(64, flags="coll_symmetric|strict_ordering"))
            del owner
            gc.collect()
            self.assertIsNotNone(ref())
            self.assertEqual(ctx._windows, {a, b, c})
            self.assertEqual((a.device_id, b.nbytes, c.data_ptr), (7, 16, 0x3000))
            self.assertEqual(self.shim.flags, [0, 4, 3])
            self.shim.calls.clear()
        self.assertFalse(ctx._windows)
        gc.collect()
        self.assertIsNone(ref())
        ctx.close()
        for resource in (a, b, c, ctx):
            resource.close()
            self.assertTrue(resource.is_closed)
        self.assertEqual(self.shim.calls, [
            ("window_deregister", 11, 0x3001), ("mem_free", 0x3000),
            ("window_deregister", 11, 1235),
            ("window_deregister", 11, 0x2001), ("mem_free", 0x2000),
            ("dev_comm_destroy", 11, 22, 33), ("comm_destroy", 11),
        ])

    def test_implicit_close_drains_all_windows_before_comm(self):
        ctx = self.context()
        windows = [ctx.alloc_window(8) for _ in range(4)]
        windows[1].close()
        self.shim.calls.clear()
        ctx.close()
        self.assertTrue(all(w.is_closed for w in windows))
        self.assertFalse(ctx._windows)
        # Context tracks a set, so only the dependency order is guaranteed here.
        self.assertEqual(self.shim.ops, ["window_deregister", "mem_free"] * 3 +
                         ["dev_comm_destroy", "comm_destroy"])
        self.assertCountEqual([c[1] for c in self.shim.calls[1:6:2]], [0x2000, 0x4000, 0x5000])

    def test_lease_blocks_context_destroy_until_retry(self):
        self.stack.enter_context(native_cache())
        ctx = self.context()
        held, other = ctx.alloc_window(64), ctx.alloc_window(64)
        cap = held.__dlpack__()
        try:
            with self.assertRaisesRegex(Error, "DLPack"):
                ctx.close()
            self.assertTrue(other.is_closed)
            self.assertFalse(ctx.is_closed)
            self.assertEqual(ctx._windows, {held})
            self.assertNotIn("dev_comm_destroy", self.shim.ops)
        finally:
            del cap
            gc.collect()
        ctx.close()
        self.assertEqual(self.shim.ops[-4:], ["window_deregister", "mem_free",
                                             "dev_comm_destroy", "comm_destroy"])

    def test_pointer_offsets_null_non_lsa_and_validation(self):
        with self.context().alloc_window(32) as win:
            h = win.device_handle_int
            self.assertEqual(win.peer_ptr(1, 31).value, h + 128 + 31)
            self.assertEqual(win.lsa_ptr(0, 4).value, h + 256 + 4)
            self.assertEqual(win.multimem_ptr(7).value, h + 7)
            self.assertIsNone(win.peer_ptr(99).value)
            for fn in (lambda off: win.peer_ptr(1, off), lambda off: win.lsa_ptr(0, off),
                       win.multimem_ptr):
                for off, error in ((True, TypeError), (0.5, TypeError), (-1, ValueError), (32, ValueError)):
                    with self.assertRaises(error):
                        fn(off)

    def test_peer_mapping_with_and_without_nccl_2327_domain_base_bias(self):
        ctx = self.context()
        for bias in (0, 2 * 128):
            self.shim.peer_bias = bias
            with self.subTest(bias=bias), ctx.alloc_window(64) as win:
                base = win.device_handle_int
                self.assertIsNone(win.peer_ptr(99).value)
                self.shim.calls.clear()
                # First lookup is a non-self peer at a nonzero offset. The
                # correction must also hold at offset 0 and outside the team.
                self.assertEqual(win.peer_ptr(2, 4).value, base + 256 + 4)
                self.assertEqual(win.peer_ptr(3, 0).value, base + 384)
                self.assertEqual(win.peer_ptr(0, 63).value, base + 63)
                self.assertIsNone(win.peer_ptr(99).value)
                self.assertEqual(self.shim.ops.count("get_lsa_device_pointer"), 1)
                self.assertEqual(self.shim.ops.count("get_peer_device_pointer"), 5)
                self.assertEqual(win.peer_ptr(2, 8).value, win.lsa_ptr(0, 8).value)

    def test_preflight_before_any_allocation(self):
        ctx = self.context()
        self.shim.calls.clear()
        for fn in (ctx.alloc_window, lambda n, **kw: ctx.register_window(0x100, n, **kw)):
            for n in (-1, 0):
                with self.assertRaises(ValueError):
                    fn(n)
            for flag, error in (("bad", ValueError), ("default|bad", ValueError),
                                (True, TypeError), (None, TypeError)):
                with self.assertRaises(error):
                    fn(16, flags=flag)
        self.assertEqual(self.shim.calls, [])
        self.assertEqual(rt._resolve_window_flags(" | default | gin_only | gin_only "), 4)
        self.assertEqual(rt._resolve_window_flags(123), 123)
        self.shim.fail["query_properties"] = 5
        with self.assertRaisesRegex(Error, "ncclCommQueryProperties"):
            ctx.alloc_window(32)
        self.assertEqual(self.shim.ops, ["query_properties"])

    def test_error_paths_never_free_unowned_memory(self):
        ctx = self.context()
        self.shim.fail["mem_alloc"] = 2
        with self.assertRaisesRegex(Error, "ncclMemAlloc"):
            ctx.alloc_window(16)
        self.assertNotIn("window_register", self.shim.ops)
        self.shim.fail = {"window_register": 3}
        with self.assertRaisesRegex(Error, "ncclCommWindowRegister.*code=3"):
            ctx.alloc_window(16)
        self.assertEqual(self.shim.calls[-1], ("mem_free", 0x2000))
        with self.assertRaisesRegex(Error, "ncclCommWindowRegister"):
            ctx.register_window(0x9000, 16)
        self.assertEqual(self.shim.ops.count("mem_free"), 1)
        self.assertFalse(ctx._windows)

    def test_uid_length_and_initialization_rollback(self):
        for size in (0, 127, 129):
            with self.assertRaisesRegex(ValueError, "128 bytes"):
                Context.init_rank(0, 2, bytes(size))
        self.load.assert_not_called()
        for op, fn, name in (
            ("get_unique_id", Context.get_unique_id, "ncclGetUniqueId"),
            ("comm_init_rank", self.context, "ncclCommInitRank"),
            ("dev_comm_create", self.context, "ncclDevCommCreate"),
        ):
            self.shim.fail = {op: 7}
            with self.assertRaisesRegex(Error, name + " failed: test failure .*code=7"):
                fn()
        self.assertEqual(self.shim.ops, ["get_unique_id", "comm_init_rank", "comm_init_rank",
                                         "dev_comm_create", "comm_destroy"])
        with self.assertRaises(Error):
            Context.from_existing_comm(100, rank=1, nranks=4)
        self.assertEqual(self.shim.ops.count("comm_destroy"), 1)

    def test_retry_partial_window_close(self):
        ctx = self.context()
        win = ctx.alloc_window(16)
        self.shim.calls.clear()
        for op, error in (("window_deregister", "ncclCommWindowDeregister"), ("mem_free", "ncclMemFree")):
            self.shim.fail = {op: 4}
            with self.assertRaisesRegex(Error, error):
                ctx.close()
            self.assertFalse(ctx.is_closed or win.is_closed)
            self.assertIn(win, ctx._windows)
            self.assertNotIn("comm_destroy", self.shim.ops)
        self.shim.fail.clear()
        ctx.close()
        self.assertEqual(self.shim.ops, ["window_deregister"] * 2 + ["mem_free"] * 2 +
                         ["dev_comm_destroy", "comm_destroy"])

    def test_destroy_reports_first_error_and_is_terminal(self):
        for ops, message in (({"dev_comm_destroy": 3, "comm_destroy": 5}, "ncclDevCommDestroy"),
                             ({"comm_destroy": 5}, "ncclCommDestroy")):
            ctx = self.context()
            self.shim.fail = ops
            self.shim.calls.clear()
            with self.assertRaisesRegex(Error, message):
                ctx.close()
            ctx.close()
            self.assertTrue(ctx.is_closed)
            self.assertEqual(self.shim.ops, ["dev_comm_destroy", "comm_destroy"])

    def test_pointer_and_version_errors_include_native_operation(self):
        ctx = self.context()
        w = ctx.alloc_window(16)
        for op, call, name in (
            ("version", ctx.shim_versions, "ncclGetVersion"),
            ("get_lsa_device_pointer", lambda: w.lsa_ptr(0), "ncclGetLsaDevicePointer"),
            ("get_peer_device_pointer", lambda: w.peer_ptr(0), "ncclGetPeerDevicePointer"),
            ("get_lsa_multimem_device_pointer", w.multimem_ptr, "ncclGetLsaMultimemDevicePointer"),
        ):
            self.shim.fail = {op: 8}
            with self.assertRaisesRegex(Error, name + ".*code=8"):
                call()
        with self.assertRaisesRegex(Error, "ncclResult=9"):
            rt._check_nccl(object(), 9, "missing")

    def test_require_checks_effective_counts_feature_flags_and_connection(self):
        cfg = Config.gin(gin_type="proxy", gin_strong_signals_required=False,
                         gin_va_signals_required=False)
        ctx = self.context(config=cfg)
        minimum = replace(cfg, gin_context_count=2, gin_signal_count=8, gin_counter_count=3)
        ctx.require(replace(minimum, gin_connection_type="rail", gin_type="auto"))
        ctx.require(Config.lsa())
        for key, value in dict(gin_context_count=3, gin_signal_count=9, gin_counter_count=4,
                               gin_strong_signals_required=True, gin_va_signals_required=True,
                               gin_type="gdaki", gin_connection_type="custom_stride",
                               lsa_multimem=True, barrier_count=1, world_gin_barrier_count=1,
                               rail_gin_barrier_count=1, lsa_barrier_count=1).items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                ctx.require(replace(minimum, **{key: value}))

    def test_raw_handles_and_closed_guards(self):
        with Context.from_raw(99, rank=1, nranks=3, cuda_dev=4) as ctx:
            self.assertEqual((ctx.lsa_rank, ctx.lsa_size, ctx.cuda_dev), (1, 3, 4))
            ctx.require(Config.gin())
            calls = (ctx.query_properties, ctx.shim_versions, lambda: ctx.alloc_window(1),
                     lambda: ctx.register_window(1, 2))
            for call in calls:
                with self.assertRaises(Error):
                    call()
            with rt.NcclWindow.from_raw(11, 12, 13) as w:
                for call in (lambda: w.peer_ptr(0), lambda: w.lsa_ptr(0), w.multimem_ptr):
                    with self.assertRaisesRegex(Error, "shim-backed"):
                        call()
        self.assertIsNone(ctx.comm_ptr)
        for call in (*calls, lambda: ctx.device_ptr, lambda: ctx.device_ptr_int, lambda: ctx.cuda_dev,
                     ctx.backend_config, lambda: ctx.require(Config.lsa())):
            with self.assertRaisesRegex(Error, "closed"):
                call()
        self.load.assert_not_called()


class TestBootstrap(unittest.TestCase):
    def setUp(self):
        dist = self.dist = mock.Mock()
        torch = types.ModuleType("torch")
        torch.distributed = dist
        dist.get_world_size.return_value = 4
        dist.get_global_rank.return_value = 17
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(sys.modules, {"torch": torch, "torch.distributed": dist}))
        self.load = stack.enter_context(mock.patch.object(rt, "load_shim"))
        self.uid = stack.enter_context(mock.patch.object(Context, "get_unique_id", return_value=UID))
        self.init = stack.enter_context(mock.patch.object(Context, "init_rank"))

    def test_root_and_non_root_default_and_subgroup(self):
        for group in (None, object()):
            for rank in (0, 2):
                self.uid.reset_mock()
                self.init.reset_mock()
                self.load.reset_mock()
                self.dist.get_rank.return_value = rank

                def broadcast(box, src, group):
                    self.assertEqual(src, 0 if group is None else 17)
                    self.assertEqual(box, [UID if rank == 0 else b""])
                    self.load.assert_called_once_with(cxx="compiler")
                    box[0] = UID

                self.dist.broadcast_object_list.side_effect = broadcast
                cfg = Config.lsa()
                out = Context.from_process_group(group, config=cfg, cxx="compiler")
                self.assertIs(out, self.init.return_value)
                self.assertEqual(self.uid.call_count, int(rank == 0))
                self.init.assert_called_once_with(rank, 4, UID, config=cfg, cxx="compiler")
                self.assertIs(self.dist.broadcast_object_list.call_args.kwargs["group"], group)

    def test_uninitialized_or_preflight_failure_precedes_broadcast(self):
        self.dist.is_initialized.return_value = False
        with self.assertRaisesRegex(RuntimeError, "initialized"):
            Context.from_process_group()
        self.load.assert_not_called()
        self.dist.is_initialized.return_value = True
        cfg = mock.Mock()
        cfg.to_c_struct.side_effect = ValueError("config")
        with self.assertRaisesRegex(ValueError, "config"):
            Context.from_process_group(config=cfg)
        self.load.assert_not_called()
        self.load.side_effect = Error("build")
        with self.assertRaisesRegex(Error, "build"):
            Context.from_process_group()
        self.dist.broadcast_object_list.assert_not_called()
        self.init.assert_not_called()
        self.uid.assert_not_called()


class TestShimBinding(unittest.TestCase):
    def test_compile_error_wrapped_with_cause(self):
        error = D.common.ShimBuildError("no compiler")
        with mock.patch.object(rt, "compile_and_load_shim", side_effect=error):
            with self.assertRaisesRegex(Error, "no compiler") as caught:
                rt.load_shim()
        self.assertIs(caught.exception.__cause__, error)

    def test_ctypes_layout_matches_bundled_c_structs(self):
        source = rt.shim_source_path().read_text()
        for struct in (rt._CTirxDistNcclProperties, rt._CTirxDistNcclDevCommInfo,
                       rt._CTirxDistNcclDevCommConfig):
            name = struct.__name__[2:]
            body = source.split("typedef struct " + name + " {")[1].split("}")[0]
            types_by_name = dict(int32_t=ct.c_int32, uint32_t=ct.c_uint32, uint64_t=ct.c_uint64)
            expected = [(key, types_by_name[ty]) for ty, key in re.findall(r"(\w+_t) (\w+);", body)]
            self.assertEqual(struct._fields_, expected)
