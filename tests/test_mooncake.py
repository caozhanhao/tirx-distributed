"""Offline tests for ``D.mooncake`` (config, codegen, C ABI host runtime, elastic APIs)."""

from __future__ import annotations

import contextlib
import ctypes
import importlib.machinery
import io
import os
import sys
import tempfile
import threading
import typing
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

if __package__:
    from ._support import D
else:
    from _support import D

from tirx_distributed.common.cuda_codegen import build_cuda_header
from tirx_distributed.mooncake import config as mc_config, ops as mc_ops, runtime as mc_runtime


class _FakePgLib:
    """In-memory mock of ``libmooncake_pg.so`` C ABI (``mooncake_pg.h`` + ``mooncake_pg_device.h``)."""

    def __init__(self, *, fail_op: str | None = None, direct: bool = True) -> None:
        self.fail_op = fail_op
        self.direct = direct
        self.rank = 0
        self.version = mc_runtime.MOONCAKE_PG_DEVICE_API_VERSION
        self.calls: list[tuple[str, tuple]] = []
        self.next_slice_id = 100
        self.next_offset = 4096
        self.slices: dict[int, tuple[int, int, int]] = {}
        self.freed_slices: list[int] = []
        self.destroyed_comms: list[int] = []
        self.destroyed_ctxs: list[int] = []
        self.last_error = b""
        self.active = [1, 1, 0]
        self.peer_ready = [1, 1, 1]
        self.epoch_val = 1

    def _maybe_fail(self, op: str) -> int:
        if self.fail_op == op:
            self.last_error = f"injected failure in {op}".encode("utf-8")
            return 9
        return 0

    def mooncakePgGetLastError(self) -> bytes:
        return self.last_error

    def mooncakePgGetErrorString(self, code: int) -> bytes:
        return f"err={code}".encode("utf-8")

    def mooncakePgContextCreate(self, out_ctx) -> int:
        self.calls.append(("ContextCreate", ()))
        rc = self._maybe_fail("ContextCreate")
        if rc == 0:
            out_ctx._obj.value = 0x1001
        return rc

    def mooncakePgContextSetHostIp(self, ctx, ip) -> int:
        self.calls.append(("SetHostIp", (ctx.value, ip)))
        return self._maybe_fail("SetHostIp")

    def mooncakePgContextSetDeviceFilter(self, ctx, arr, count) -> int:
        self.calls.append(("SetDeviceFilter", (ctx.value, count)))
        return self._maybe_fail("SetDeviceFilter")

    def mooncakePgContextInitialize(self, ctx, rank, world_size) -> int:
        self.calls.append(("ContextInitialize", (ctx.value, rank, world_size)))
        self.rank = rank
        return self._maybe_fail("ContextInitialize")

    def mooncakePgContextLaunchCoordinator(self, ctx, buf, buf_size) -> int:
        self.calls.append(("LaunchCoordinator", (ctx.value, buf_size)))
        rc = self._maybe_fail("LaunchCoordinator")
        if rc == 0:
            buf.value = b"127.0.0.1:45678"
        return rc

    def mooncakePgContextConnectCoordinator(self, ctx, addr) -> int:
        self.calls.append(("ConnectCoordinator", (ctx.value, addr)))
        return self._maybe_fail("ConnectCoordinator")

    def mooncakePgCommCreate(self, ctx, cfg_ptr, out_comm) -> int:
        cfg = cfg_ptr._obj
        self.calls.append(
            (
                "CommCreate",
                (
                    ctx.value,
                    cfg.rank,
                    cfg.size,
                    cfg.maxGroupSize,
                    cfg.idResolvePolicy,
                    cfg.preferredGpuCollectiveBackend,
                ),
            )
        )
        rc = self._maybe_fail("CommCreate")
        if rc == 0:
            out_comm._obj.value = 0x2002
        return rc

    def mooncakePgCommGetSize(self, comm, out_size) -> int:
        self.calls.append(("CommGetSize", (comm.value,)))
        rc = self._maybe_fail("CommGetSize")
        if rc == 0:
            out_size._obj.value = 2
        return rc

    def mooncakePgCommGetMaxGroupSize(self, comm, out_max) -> int:
        self.calls.append(("CommGetMaxGroupSize", (comm.value,)))
        rc = self._maybe_fail("CommGetMaxGroupSize")
        if rc == 0:
            out_max._obj.value = 3
        return rc

    def mooncakePgCommGetActiveRanks(self, comm, out_arr, count) -> int:
        self.calls.append(("GetActiveRanks", (comm.value, count)))
        rc = self._maybe_fail("GetActiveRanks")
        if rc == 0:
            for i in range(count):
                out_arr[i] = self.active[i] if i < len(self.active) else 0
        return rc

    def mooncakePgCommGetPeerState(self, comm, in_arr, count, out_arr) -> int:
        ranks = tuple(in_arr[i] for i in range(count))
        self.calls.append(("GetPeerState", (comm.value, ranks)))
        rc = self._maybe_fail("GetPeerState")
        if rc == 0:
            for i, r in enumerate(ranks):
                out_arr[i] = self.peer_ready[r] if r < len(self.peer_ready) else 0
        return rc

    def mooncakePgCommActivateRanks(self, comm, in_arr, count, resp_ptr) -> int:
        ranks = tuple(in_arr[i] for i in range(count))
        self.calls.append(("ActivateRanks", (comm.value, ranks)))
        rc = self._maybe_fail("ActivateRanks")
        if rc == 0:
            for r in ranks:
                if r < len(self.active):
                    self.active[r] = 1
            self.epoch_val += 1
            resp = resp_ptr._obj
            resp.status = mc_runtime.PROPOSAL_APPLIED
            resp.newEpoch = self.epoch_val
            resp.droppedRankCount = 0
        return rc

    def mooncakePgCommDeactivateRanks(self, comm, in_arr, count, resp_ptr) -> int:
        ranks = tuple(in_arr[i] for i in range(count))
        self.calls.append(("DeactivateRanks", (comm.value, ranks)))
        rc = self._maybe_fail("DeactivateRanks")
        if rc == 0:
            for r in ranks:
                if r < len(self.active):
                    self.active[r] = 0
            self.epoch_val += 1
            resp = resp_ptr._obj
            resp.status = mc_runtime.PROPOSAL_APPLIED
            resp.newEpoch = self.epoch_val
            resp.droppedRankCount = 0
        return rc

    def mooncakePgCommJoin(self, comm) -> int:
        self.calls.append(("Join", (comm.value,)))
        return self._maybe_fail("Join")

    def mooncakePgCommSyncAfterFailure(self, comm, resp_ptr) -> int:
        self.calls.append(("SyncAfterFailure", (comm.value,)))
        rc = self._maybe_fail("SyncAfterFailure")
        if rc == 0:
            resp_ptr._obj.status = mc_runtime.SYNC_RECONCILED
        return rc

    def mooncakePgCommGetEpoch(self, comm, out_epoch) -> int:
        self.calls.append(("GetEpoch", (comm.value,)))
        rc = self._maybe_fail("GetEpoch")
        if rc == 0:
            out_epoch._obj.value = self.epoch_val
        return rc

    def mooncakePgDeviceGetHandle(self, ctx, out_handle) -> int:
        self.calls.append(("DeviceGetHandle", (ctx.value,)))
        rc = self._maybe_fail("DeviceGetHandle")
        if rc == 0:
            out_handle._obj.value = 0xDEAD_BEEF_0000
        return rc

    def mooncakePgDeviceGetInfo(self, ctx, out_info) -> int:
        self.calls.append(("DeviceGetInfo", (ctx.value,)))
        rc = self._maybe_fail("DeviceGetInfo")
        if rc == 0:
            info = out_info._obj
            info.version = self.version
            info.rank = self.rank
            info.maxWorldSize = 3
            info.deviceIndex = 3
            info.maxTransferLanes = 32
            info.clockRateKhz = 1_980_000
            info.peerAccessibleBase = 0x7000_0000_0000
            info.peerAccessibleSize = 96 * 1024 * 1024
        return rc

    def mooncakePgDeviceGetRouteInfo(self, ctx, peer, out_info) -> int:
        self.calls.append(("GetRouteInfo", (ctx.value, peer)))
        rc = self._maybe_fail("GetRouteInfo")
        if rc == 0:
            info = out_info._obj
            info.reachable = 1
            info.directlyAddressable = 1 if self.direct else 0
            info.nativeAtomics = 1 if self.direct else 0
        return rc

    def mooncakePgDeviceAllocRegion(self, ctx, size, alignment, is_staging, out_slice) -> int:
        self.calls.append(("AllocRegion", (ctx.value, size, alignment, is_staging)))
        rc = self._maybe_fail("AllocRegion")
        if rc == 0:
            sid = self.next_slice_id
            self.next_slice_id += 1
            off = self.next_offset
            self.next_offset += ((size + alignment - 1) // alignment) * alignment
            base = 0x7100_0000_0000 if is_staging else 0x7000_0000_0000
            self.slices[sid] = (base + off, off, size)
            out_slice._obj.value = sid
        return rc

    def mooncakePgDeviceSliceInfo(self, slice_handle, out_addr, out_off, out_size) -> int:
        sid = slice_handle.value
        self.calls.append(("SliceInfo", (sid,)))
        rc = self._maybe_fail("SliceInfo")
        if rc == 0:
            addr, off, size = self.slices[sid]
            out_addr._obj.value = addr
            out_off._obj.value = off
            out_size._obj.value = size
        return rc

    def mooncakePgDeviceFreeRegion(self, slice_handle) -> int:
        sid = slice_handle.value
        self.calls.append(("FreeRegion", (sid,)))
        rc = self._maybe_fail("FreeRegion")
        if rc == 0:
            self.freed_slices.append(sid)
        return rc

    def mooncakePgDevicePushLinkEvents(self, ctx, peers_arr, events_arr, count) -> int:
        pairs = tuple((int(peers_arr[i]), int(events_arr[i])) for i in range(count))
        self.calls.append(("PushLinkEvents", (ctx.value, pairs)))
        return self._maybe_fail("PushLinkEvents")

    def mooncakePgCommDestroy(self, comm) -> int:
        self.calls.append(("CommDestroy", (comm.value,)))
        rc = self._maybe_fail("CommDestroy")
        if rc == 0:
            self.destroyed_comms.append(comm.value)
        return rc

    def mooncakePgContextDestroy(self, ctx) -> int:
        self.calls.append(("ContextDestroy", (ctx.value,)))
        rc = self._maybe_fail("ContextDestroy")
        if rc == 0:
            self.destroyed_ctxs.append(ctx.value)
        return rc


class TestMooncakeConfig(unittest.TestCase):
    def test_discover_paths_and_backend_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pg_inc = root / "mooncake-pg" / "include"
            te_inc = root / "mooncake-transfer-engine" / "include"
            lib_dir = root / "build" / "mooncake-pg" / "src"
            (pg_inc / "device_comm").mkdir(parents=True)
            (pg_inc / "device_comm" / "mooncake_pg_device.cuh").write_text("// device api\n")
            (te_inc / "transport" / "device").mkdir(parents=True)
            (te_inc / "transport" / "device" / "device_ops.cuh").write_text("// ops\n")
            lib_dir.mkdir(parents=True)
            lib_so = lib_dir / "libmooncake_pg.so"
            lib_so.write_text("")

            clean_env = {k: v for k, v in os.environ.items() if not k.startswith("MOONCAKE_")}
            with mock.patch.dict(os.environ, clean_env, clear=True):
                found_pg, found_te, found_lib = mc_config.discover_mooncake_paths(
                    explicit_root=root
                )
                self.assertEqual(found_pg, pg_inc)
                self.assertEqual(found_te, te_inc)
                self.assertEqual(found_lib, lib_so)

                for arg, env in (
                    ("mooncake_pg_include", "MOONCAKE_PG_INCLUDE_DIR"),
                    ("mooncake_te_include", "MOONCAKE_TE_INCLUDE_DIR"),
                ):
                    with self.subTest(arg=arg), self.assertRaises(FileNotFoundError):
                        mc_config.backend_config(mooncake_root=root, **{arg: root})
                    with mock.patch.dict(os.environ, {env: str(root / "missing")}):
                        with self.subTest(env=env), self.assertRaises(FileNotFoundError):
                            mc_config.backend_config(mooncake_root=root)

                cfg = mc_config.backend_config(
                    arch="sm_90a",
                    mooncake_root=root,
                    enable_rdma=False,
                )
            self.assertEqual(cfg["cuda"]["compiler"], "nvcc")
            self.assertEqual(cfg["cuda"]["arch"], "sm_90a")
            flags = cfg["cuda"]["nvcc"]
            self.assertIn("--std=c++17", flags)
            self.assertIn("-DUSE_CUDA=1", flags)
            self.assertIn("-DMOONCAKE_PG_DEVICE_DISABLE_RDMA=1", flags)
            self.assertIn(f"-I{pg_inc}", flags)
            self.assertIn(f"-I{te_inc}", flags)

    def test_discover_install_prefix_dedups_includes_and_never_guesses_home(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prefix = base / "prefix"
            inc = prefix / "include"
            lib_dir = prefix / "lib"
            (inc / "device_comm").mkdir(parents=True)
            (inc / "device_comm" / "mooncake_pg_device.cuh").write_text("// device api\n")
            (inc / "transport" / "device").mkdir(parents=True)
            (inc / "transport" / "device" / "device_ops.cuh").write_text("// ops\n")
            lib_dir.mkdir(parents=True)
            lib_so = lib_dir / "libmooncake_pg.so"
            lib_so.write_text("")

            clean_env = {k: v for k, v in os.environ.items() if not k.startswith("MOONCAKE_")}
            with mock.patch.dict(os.environ, clean_env, clear=True):
                found_pg, found_te, found_lib = mc_config.discover_mooncake_paths(
                    explicit_root=prefix
                )
                self.assertEqual(found_pg, inc)
                self.assertEqual(found_te, inc)
                self.assertEqual(found_lib, lib_so)

                cfg = mc_config.backend_config(mooncake_root=prefix)
                self.assertEqual(cfg["cuda"]["nvcc"].count(f"-I{inc}"), 1)

                # Even if ~/Mooncake exists, it is never blindly picked up.
                fake_home = base / "home"
                mc_home = fake_home / "Mooncake"
                (mc_home / "mooncake-pg" / "include" / "device_comm").mkdir(parents=True)
                (
                    mc_home / "mooncake-pg" / "include" / "device_comm" / "mooncake_pg_device.cuh"
                ).write_text("// stale home\n")
                with (
                    mock.patch.object(Path, "home", return_value=fake_home),
                    mock.patch.object(mc_config, "_mooncake_package_dirs", return_value=[]),
                    mock.patch.object(sys, "prefix", str(base / "empty_prefix")),
                    mock.patch.object(mc_config, "_SYSTEM_ROOTS", ()),
                ):
                    pg_inc, te_inc, pg_lib = mc_config.discover_mooncake_paths()
                    self.assertNotEqual(pg_inc, mc_home / "mooncake-pg" / "include")
                    self.assertIsNone(pg_lib)
                    self.assertNotEqual(te_inc, mc_home / "mooncake-transfer-engine" / "include")

    def test_discover_mooncake_package_dir_and_ld_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp) / "site-packages" / "mooncake"
            pkg_dir.mkdir(parents=True)
            pkg_so = pkg_dir / "libmooncake_pg.so"
            pkg_so.write_text("")
            fake_spec = importlib.machinery.ModuleSpec(
                "mooncake", loader=None, is_package=True
            )
            fake_spec.submodule_search_locations = [str(pkg_dir)]

            clean_env = {k: v for k, v in os.environ.items() if not k.startswith("MOONCAKE_")}
            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch("importlib.util.find_spec", return_value=fake_spec),
                mock.patch("ctypes.CDLL", side_effect=AssertionError("Unexpected loader fallback")),
            ):
                _, _, found_lib = mc_config.discover_mooncake_paths()
                self.assertEqual(found_lib, pkg_so)
                missing = Path(tmp) / "missing.so"
                with self.assertRaisesRegex(mc_runtime.MooncakeRuntimeError, "missing.so"):
                    mc_runtime.load_mooncake_pg_lib(lib_path=missing)
                with mock.patch.dict(os.environ, MOONCAKE_PG_LIB=str(missing)):
                    with self.assertRaisesRegex(mc_runtime.MooncakeRuntimeError, "missing.so"):
                        mc_runtime.load_mooncake_pg_lib()
                    self.assertEqual(mc_config.discover_mooncake_paths(explicit_lib=pkg_dir)[2], pkg_so)

            # When discover finds nothing and no explicit lib_path/MOONCAKE_PG_LIB is set,
            # load_mooncake_pg_lib falls back to the dynamic linker ("libmooncake_pg.so").
            fake_cdll = mock.MagicMock()
            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch.object(mc_config, "_mooncake_package_dirs", return_value=[]),
                mock.patch.object(mc_config, "_SYSTEM_ROOTS", ()),
                mock.patch.object(sys, "prefix", tmp),
                mock.patch.object(mc_runtime, "_configure_lib_prototypes"),
                mock.patch("ctypes.CDLL", return_value=fake_cdll) as cdll_mock,
            ):
                loaded = mc_runtime.load_mooncake_pg_lib()
                self.assertIs(loaded, fake_cdll)
                self.assertEqual(cdll_mock.call_args.args[0], "libmooncake_pg.so")

    def test_nccl_device_default_leaves_gin_backends_unrestricted(self) -> None:
        flags = mc_config.backend_config(enable_nccl_device=True)["cuda"]["nvcc"]
        self.assertIn("-DUSE_NCCL_DEVICE=1", flags)
        self.assertFalse(any(f.startswith("-DNCCL_GIN_") for f in flags))
        flags = mc_config.backend_config(enable_nccl_device=True, gin_backends=("gdaki",))["cuda"]["nvcc"]
        self.assertIn("-DNCCL_GIN_GDAKI_ENABLE=1", flags)
        self.assertIn("-DNCCL_GIN_PROXY_ENABLE=0", flags)

    def test_nccl_device_option_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                mc_config.backend_config(enable_nccl_device=True, nccl_include=tmp)
            with mock.patch.dict(os.environ, NCCL_INCLUDE_DIR=tmp):
                with self.assertRaises(FileNotFoundError):
                    mc_config.backend_config(enable_nccl_device=True)
        with self.assertRaises(ValueError):
            mc_config.backend_config(enable_nccl_device=True, gin_backends=())
        with self.assertRaises(ValueError):
            mc_config.backend_config(enable_nccl_device=True, gin_backends=("bogus",))  # type: ignore[arg-type]


class TestMooncakeCodegen(unittest.TestCase):
    def test_all_helpers_unique_names_and_thread_level_contract(self) -> None:
        helpers = [
            mc_ops.codegen_local_ptr(),
            mc_ops.codegen_remote_ptr(),
            mc_ops.codegen_route_type(),
            mc_ops.codegen_is_direct(),
            mc_ops.codegen_wait_ticket(),
            mc_ops.codegen_read_signal(),
            mc_ops.codegen_wait_signal(),
        ]
        for action in ("none", "add", "set"):
            for wait in (False, True):
                helpers.append(mc_ops.codegen_put(signal_action=action, wait=wait))
            helpers.append(mc_ops.codegen_put_async(signal_action=action))
        for action in ("add", "set"):
            for wait in (False, True):
                helpers.append(mc_ops.codegen_signal(action=action, wait=wait))

        names = [h.helper_name for h in helpers]
        self.assertEqual(len(names), len(set(names)), "Duplicate helper names emitted")
        for h in helpers:
            self.assertIn(mc_config.MOONCAKE_DEVICE_HEADER_TAG, h.header_tags)
            self.assertIn("mooncake::device_api::", h.body)
            self.assertNotIn("exp", h.body)
            self.assertNotIn("__syncthreads", h.body)
            self.assertNotIn("block.sync", h.body)
            self.assertNotIn("__shared__", h.body)

        preamble = build_cuda_header([mc_config.MOONCAKE_DEVICE_HEADER_TAG], "// base\n")
        self.assertIn("#include <device_comm/mooncake_pg_device.cuh>", preamble)
        self.assertLess(
            preamble.index("mooncake_pg_device.cuh"),
            preamble.index("// base"),
        )

    def test_put_strips_unused_signal_args(self) -> None:
        h_none = mc_ops.codegen_put(signal_action="none", wait=False)
        self.assertEqual(h_none.arg_indices, (0, 1, 2, 3, 4, 5, 8))
        self.assertNotIn("signal_offset", h_none.c_signature)
        self.assertIn("SignalAction{}", h_none.body)
        self.assertIn("ticket.submitResult()", h_none.body)

        h_add = mc_ops.codegen_put(signal_action="add", wait=True)
        self.assertEqual(h_add.arg_indices, (0, 1, 2, 3, 4, 5, 6, 7, 8))
        self.assertIn("makeSignalAction(1, signal_offset, signal_value)", h_add.body)
        self.assertIn("ticket.wait()", h_add.body)

        h_async = mc_ops.codegen_put_async(signal_action="set")
        self.assertEqual(h_async.arg_indices, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9))
        self.assertIn("storeTicket(ticket_ptr, ticket)", h_async.body)

    def test_example_modules_import_from_backend_subdirs(self) -> None:
        import importlib
        import importlib.util

        repo_root = Path(__file__).resolve().parent.parent
        rel_paths = (
            "examples/nccl/alltoall_hybrid.py",
            "examples/nccl/allreduce_rmsnorm_multimem.py",
            "examples/nccl/allreduce_lsa_txl.py",
            "examples/mooncake/alltoall.py",
            "examples/mooncake/allreduce_elastic.py",
            "examples/mooncake/moe_ep_elastic.py",
        )
        added = str(repo_root) not in sys.path
        if added:
            sys.path.insert(0, str(repo_root))
        try:
            for rel in rel_paths:
                path = repo_root / rel
                self.assertTrue(path.is_file(), f"Missing example {rel}")
                mod_name = rel[:-3].replace("/", ".")
                mod = importlib.import_module(mod_name)
                self.assertTrue(callable(getattr(mod, "build_kernel", None)), rel)
                self.assertTrue(callable(getattr(mod, "main", None)), rel)
                # Also verify direct-script loading (no package context).
                orig_path = list(sys.path)
                try:
                    spec = importlib.util.spec_from_file_location("_direct_example_check", path)
                    assert spec is not None and spec.loader is not None
                    direct_mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(direct_mod)
                    self.assertTrue(callable(getattr(direct_mod, "build_kernel", None)), rel)
                finally:
                    sys.path[:] = orig_path
        finally:
            if added and str(repo_root) in sys.path:
                sys.path.remove(str(repo_root))

    def test_invalid_signal_actions_rejected(self) -> None:
        with self.assertRaises(ValueError):
            mc_ops.codegen_put(signal_action="inc")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mc_ops.codegen_signal(action="none")  # type: ignore[arg-type]

    def test_alltoall_lane_limit(self) -> None:
        from examples.mooncake import alltoall

        for lanes in (0, 33):
            with self.assertRaisesRegex(ValueError, "transfer_lanes"):
                alltoall.build_kernel(transfer_lanes=lanes)

    def test_elastic_examples_validate_phase3a_fault_detection(self) -> None:
        from examples.mooncake import allreduce_elastic as ar, moe_ep_elastic as ep

        mask = [1, 1, 1]
        valid_cases = (
            ([0, 0, 0], [0, D.mooncake.SIGNAL_TIMED_OUT, 0]),
            ([0, D.mooncake.TRANSFER_ROUTE_UNAVAILABLE, 0], [0, 0, 0]),
            ([0, D.mooncake.TRANSFER_TIMED_OUT, 0], [0, 0, 0]),
            ([0, D.mooncake.TRANSFER_FAILED, 0], [0, 0, 0]),
        )
        invalid_cases = (
            ([0, 0, 0], [0, 0, 0]),
            ([0, 0, 0], [0, D.mooncake.SIGNAL_TIMED_OUT, D.mooncake.SIGNAL_TIMED_OUT]),
            ([0, 0, D.mooncake.TRANSFER_FAILED], [0, D.mooncake.SIGNAL_TIMED_OUT, 0]),
            ([0, 99, 0], [0, 0, 0]),
            ([0, D.mooncake.TRANSFER_FAILED, 0], [0, D.mooncake.SIGNAL_TIMED_OUT, 0]),
            ([0, 0, 0], [0, 99, 0]),
        )
        with mock.patch.object(ep, "_make_local_batch", return_value=(None, None, None)):
            for run, args in (
                (ar._WorkerSession.run_expect_timeout, dict(value=1.0)),
                (ep._EpWorkerSession.run_dispatch_expect_timeout,
                 dict(routing=ep.ROUTING_3_RANKS, batch_id=3)),
            ):
                with self.subTest(example=run.__module__):
                    for put, wait in valid_cases:
                        session = SimpleNamespace(
                            rank=0,
                            _launch=lambda p=put, w=wait, **kw: ((p, w), None, mask),
                            _launch_dispatch=lambda p=put, w=wait, **kw: ((p, w), mask, None, None, None),
                        )
                        with contextlib.redirect_stdout(io.StringIO()):
                            self.assertEqual(run(session, dead_rank=1, **args), ([0, 1, 0], mask))
                    for put, wait in invalid_cases:
                        session = SimpleNamespace(
                            rank=0,
                            _launch=lambda p=put, w=wait, **kw: ((p, w), None, mask),
                            _launch_dispatch=lambda p=put, w=wait, **kw: ((p, w), mask, None, None, None),
                        )
                        with self.assertRaisesRegex(RuntimeError, "failed_peers"):
                            run(session, dead_rank=1, **args)

    def test_type_hints_resolve(self) -> None:
        if sys.version_info < (3, 10):
            self.skipTest("PEP 604 union evaluation in get_type_hints requires Python 3.10+")
        for obj in (
            D.mooncake.backend_config,
            D.mooncake.put,
            D.mooncake.put_async,
            D.mooncake.signal,
            D.mooncake.MooncakeContext.connect,
            D.mooncake.MooncakeContext.from_existing,
            D.mooncake.MooncakeContext.from_process_group,
            D.mooncake.MooncakeContext.alloc_window,
            D.mooncake.MooncakeContext.route_info,
            D.mooncake.MooncakeContext.push_link_events,
            D.mooncake.MooncakeContext.activate_ranks,
            D.mooncake.MooncakeContext.deactivate_ranks,
            D.mooncake.MooncakeContext.sync_after_failure,
        ):
            hints = typing.get_type_hints(obj)
            self.assertTrue(hints)


class TestMooncakeHostRuntime(unittest.TestCase):
    def test_invalid_context_arguments_and_pointers(self) -> None:
        ctx = D.mooncake.MooncakeContext
        lib = _FakePgLib()
        for rank, size, limit in (
            (-1, 2, 2), (2, 2, 3), (1 << 32, 2, 2), (0, 0, 2),
            (0, 1 << 32, None), (0, 2, 1), (0, 2, 65), (0, 2, 1 << 32),
        ):
            with self.subTest(rank=rank, size=size, limit=limit), self.assertRaises(ValueError):
                ctx.connect(rank=rank, nranks=size, max_group_size=limit, _lib=lib)
        with self.assertRaises(TypeError):
            ctx.connect(rank=False, nranks=2, _lib=lib)
        for ptr in (0, ctypes.c_void_p(), -1, 1 << 64):
            with self.subTest(ptr=ptr):
                with self.assertRaises(ValueError):
                    ctx.from_raw(ptr)
                with self.assertRaises(ValueError):
                    ctx.from_existing(1, pg_comm=ptr, _lib=lib)
                with self.assertRaises(ValueError):
                    D.mooncake.MooncakeWindow(data_ptr=ptr, region_offset=0, nbytes=8)
        with self.assertRaises(ValueError):
            D.mooncake.MooncakeWindow(data_ptr=(1 << 64) - 1, region_offset=0, nbytes=2)
        self.assertFalse(lib.calls)

    def test_invalid_peers_events_and_window_bounds(self) -> None:
        lib = _FakePgLib()
        with D.mooncake.MooncakeContext.connect(rank=0, nranks=2, _lib=lib) as ctx:
            win = ctx.alloc_window(16)
            for peer in (-1, 2, 1 << 32):
                with self.subTest(peer=peer):
                    with self.assertRaises(ValueError):
                        ctx.route_info(peer)
                    with self.assertRaises(ValueError):
                        ctx.push_link_events({peer: "success"})
                    for op in (ctx.peer_state, ctx.activate_ranks, ctx.deactivate_ranks):
                        with self.assertRaises(ValueError):
                            op([peer])
            for value in (-1, 1 << 64):
                with self.assertRaises(ValueError):
                    ctx.push_link_events({1: value})
                with self.assertRaises(ValueError):
                    ctx.alloc_window(value)
                with self.assertRaises(ValueError):
                    ctx.alloc_staging(1, alignment=value)
                with self.assertRaises(ValueError):
                    win.view((1,), "int32", byte_offset=value)
            with self.assertRaises(TypeError):
                ctx.push_link_events({1: True})
            with self.assertRaises(TypeError):
                win.view((1,), "int32", byte_offset=0.5)
            with self.assertRaises(ValueError):
                win.view((1,), "int32", byte_offset=13)
            with self.assertRaises(ValueError):
                ctx.alloc_window(16, alignment=3)

    def test_device_api_version_mismatch_rolls_back_owned_handles_only(self) -> None:
        lib = _FakePgLib()
        lib.version += 1
        with self.assertRaisesRegex(mc_runtime.MooncakeRuntimeError, "version"):
            D.mooncake.MooncakeContext.from_existing(0x1001, _lib=lib)
        self.assertFalse(lib.destroyed_ctxs)
        with self.assertRaisesRegex(mc_runtime.MooncakeRuntimeError, "version"):
            D.mooncake.MooncakeContext.connect(rank=0, nranks=2, _lib=lib)
        self.assertEqual(lib.destroyed_comms, [0x2002])
        self.assertEqual(lib.destroyed_ctxs, [0x1001])

    def test_close_with_live_export_blocks_new_views_until_retry(self) -> None:
        lib = _FakePgLib()
        ctx = D.mooncake.MooncakeContext.connect(rank=0, nranks=2, _lib=lib)
        win = ctx.alloc_window(16)
        view = win.view((4,), "int32")
        win._acquire_export_lease()
        with self.assertRaisesRegex(mc_runtime.MooncakeRuntimeError, "DLPack"):
            ctx.close()
        self.assertFalse(lib.destroyed_comms or lib.destroyed_ctxs)
        with self.assertRaisesRegex(mc_runtime.MooncakeRuntimeError, "closing"):
            win.view((4,), "int32")
        with self.assertRaises(BufferError):
            view.__dlpack__()
        win._release_export_lease()
        ctx.close()
        self.assertTrue(ctx.is_closed and win.is_closed)

    def test_close_retries_only_unreleased_handles(self) -> None:
        for failure in ("FreeRegion", "CommDestroy", "ContextDestroy"):
            with self.subTest(failure=failure):
                lib = _FakePgLib(fail_op=failure)
                ctx = D.mooncake.MooncakeContext.connect(rank=0, nranks=2, _lib=lib)
                win = ctx.alloc_window(16)
                with self.assertRaisesRegex(mc_runtime.MooncakeRuntimeError, failure):
                    ctx.close()
                self.assertFalse(ctx.is_closed)
                with self.assertRaisesRegex(mc_runtime.MooncakeRuntimeError, "closing"):
                    ctx.active_ranks()
                with self.assertRaisesRegex(mc_runtime.MooncakeRuntimeError, "closing"):
                    _ = ctx.device_handle
                self.assertEqual(lib.destroyed_ctxs, [])
                lib.fail_op = None
                ctx.close()
                ctx.close()
                self.assertTrue(ctx.is_closed and win.is_closed)
                self.assertEqual(lib.freed_slices, [100])
                self.assertEqual(lib.destroyed_comms, [0x2002])
                self.assertEqual(lib.destroyed_ctxs, [0x1001])

    def test_raw_context_and_window_lease_guards(self) -> None:
        ctx = D.mooncake.MooncakeContext.from_raw(
            0x123456, rank=1, nranks=4, device_index=2, clock_rate_khz=1_500_000
        )
        self.assertEqual(ctx.device_handle_int, 0x123456)
        self.assertEqual((ctx.rank, ctx.nranks, ctx.device_index), (1, 4, 2))
        self.assertEqual(ctx.ms_to_ticks(10), 15_000_000)
        self.assertEqual(ctx.ms_to_ticks(0), 0)
        ctx.close()
        self.assertTrue(ctx.is_closed)
        with self.assertRaises(D.mooncake.MooncakeRuntimeError):
            _ = ctx.device_handle

        win = D.mooncake.MooncakeWindow(
            data_ptr=0x7000_1000, region_offset=4096, nbytes=1024, device_id=0
        )
        view = win.view((16, 16), "float32")
        self.assertEqual(view.shape, (16, 16))
        win._acquire_export_lease()
        with self.assertRaisesRegex(D.mooncake.MooncakeRuntimeError, "1 DLPack"):
            win.close()
        win._release_export_lease()
        win.close()
        self.assertTrue(win.is_closed)
        with self.assertRaises(BufferError):
            win._acquire_export_lease()

    def test_standalone_connect_and_elastic_lifecycle(self) -> None:
        fake_lib = _FakePgLib(direct=True)
        published: list[str] = []
        with D.mooncake.MooncakeContext.connect(
            rank=0,
            nranks=2,
            max_group_size=3,
            on_coordinator_ready=published.append,
            host_ip="127.0.0.1",
            device_filter=["mlx5_1"],
            _lib=fake_lib,
        ) as ctx:
            self.assertEqual(published, ["127.0.0.1:45678"])
            self.assertEqual(ctx.coordinator_addr, "127.0.0.1:45678")
            self.assertEqual(ctx.clock_rate_khz, 1_980_000)
            self.assertEqual(ctx.ms_to_ticks(1000), 1_980_000_000)
            self.assertEqual(ctx.active_ranks(), [True, True, False])
            self.assertEqual(ctx.peer_state([2]), [True])
            self.assertEqual(ctx.epoch(), 1)

            # Scale up rank 2
            act = ctx.activate_ranks([2])
            self.assertTrue(act.applied)
            self.assertEqual(act.new_epoch, 2)
            self.assertEqual(ctx.active_ranks(), [True, True, True])

            # Fault reporting (positive + negative evidence) & recovery + deactivate rank 1
            ctx.push_link_events({1: "failure", 2: "success"})
            ctx.push_link_events([(1, D.mooncake.LINK_EVENT_FAILURE), (2, D.mooncake.LINK_EVENT_SUCCESS)])
            with self.assertRaises(ValueError):
                ctx.push_link_events({1: "unknown"})  # type: ignore[dict-item]
            with self.assertRaises(ValueError):
                ctx.push_link_events({1: 99})
            push_calls = [c for c in fake_lib.calls if c[0] == "PushLinkEvents"]
            self.assertEqual(
                push_calls,
                [
                    ("PushLinkEvents", (0x1001, ((1, 2), (2, 1)))),
                    ("PushLinkEvents", (0x1001, ((1, 2), (2, 1)))),
                ],
            )
            sync_resp = ctx.sync_after_failure()
            self.assertEqual(sync_resp.status, D.mooncake.SYNC_RECONCILED)
            deact = ctx.deactivate_ranks([1])
            self.assertTrue(deact.applied)
            self.assertEqual(ctx.active_ranks(), [True, False, True])

            w1 = ctx.alloc_window(4096)
            w2 = ctx.alloc_staging(2048)
            self.assertFalse(w1.is_local_staging)
            self.assertTrue(w2.is_local_staging)

        self.assertEqual(len(fake_lib.freed_slices), 2)
        self.assertEqual(fake_lib.destroyed_comms, [0x2002])
        self.assertEqual(fake_lib.destroyed_ctxs, [0x1001])

    def test_extension_join(self) -> None:
        ext_lib = _FakePgLib(direct=False)
        with D.mooncake.MooncakeContext.connect(
            rank=2,
            nranks=3,
            max_group_size=3,
            coordinator_addr="127.0.0.1:45678",
            is_extension=True,
            _lib=ext_lib,
        ) as ext_ctx:
            # Extension ranks use AttachOrExtend (1) and join dynamically.
            comm_call = [c for c in ext_lib.calls if c[0] == "CommCreate"][0]
            self.assertEqual(comm_call[1][4], mc_runtime._MOONCAKE_PG_ID_RESOLVE_ATTACH_OR_EXTEND)
            ext_ctx.join()
            self.assertTrue(any(c[0] == "Join" for c in ext_lib.calls))
            rinfo = ext_ctx.route_info(0)
            self.assertTrue(rinfo.reachable and not rinfo.directly_addressable)

    def test_process_group_coordinates_bootstrap_errors_and_address(self) -> None:
        # Exercise both sides of the rendezvous, including the healthy peer of a failing rank.
        def gather(results, local, *, group):
            reports[group.rank] = local
            barrier.wait(timeout=5)
            results[:] = reports

        dist = SimpleNamespace(
            is_initialized=lambda: True, get_backend=lambda group: "gloo",
            get_rank=lambda group: group.rank, get_world_size=lambda group: 2,
            get_global_rank=lambda group, i: i, all_gather_object=gather,
        )
        torch = SimpleNamespace(
            distributed=dist, cuda=SimpleNamespace(is_available=lambda: True, current_device=lambda: 3)
        )

        def bootstrap(rank):
            kwargs = {"_lib": libs[rank]}
            if rank == 1 and failure == "missing.so":
                kwargs = {"lib_path": Path(tmp) / failure}
            with D.mooncake.MooncakeContext.from_process_group(SimpleNamespace(rank=rank), **kwargs) as ctx:
                return ctx.rank, ctx.coordinator_addr

        with (
            mock.patch.dict(sys.modules, {"torch": torch, "torch.distributed": dist, "mooncake.pg": None}),
            tempfile.TemporaryDirectory() as tmp,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            for failed_rank, failure in (
                (0, None), (0, "LaunchCoordinator"), (1, "ContextInitialize"), (1, "missing.so"),
            ):
                with self.subTest(failure=failure):
                    reports = [None, None]
                    barrier = threading.Barrier(2)
                    libs = [_FakePgLib(), _FakePgLib()]
                    libs[failed_rank].fail_op = failure
                    tasks = [pool.submit(bootstrap, rank) for rank in range(2)]
                    for rank, task in enumerate(tasks):
                        if failure:
                            message = f"rank {failed_rank}.*{failure}"
                            with self.assertRaisesRegex(mc_runtime.MooncakeRuntimeError, message):
                                task.result()
                            self.assertNotIn("CommCreate", [op for op, _ in libs[rank].calls])
                        else:
                            self.assertEqual(task.result(), (rank, "127.0.0.1:45678"))
                        if rank != 1 or failure != "missing.so":
                            self.assertEqual(libs[rank].destroyed_ctxs, [0x1001])

    def test_borrowed_group_identity_library_and_lifetime(self) -> None:
        class Group:
            pass

        dist = SimpleNamespace(
            is_initialized=lambda: True, get_backend=lambda group: "mooncake",
            get_rank=lambda group: 0, get_world_size=lambda group: 2,
            get_global_rank=lambda group, i: i,
        )
        pg = SimpleNamespace(get_context_ptr=lambda: 0x1001, get_comm_ptr=lambda group: 0x2002)
        modules = {"torch": SimpleNamespace(distributed=dist), "torch.distributed": dist, "mooncake.pg": pg}
        group = Group()
        lib = _FakePgLib()
        borrow = D.mooncake.MooncakeContext.from_process_group
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, modules):
            pg.__file__ = str(Path(tmp) / "pg.py")
            sibling = Path(tmp) / "libmooncake_pg.so"
            other = Path(tmp) / "other.so"
            sibling.touch()
            other.touch()
            with self.assertRaisesRegex(mc_runtime.MooncakeRuntimeError, "conflicts"):
                borrow(group, _lib=lib, lib_path=other)
            with mock.patch.dict(os.environ, MOONCAKE_PG_LIB=str(other)):
                with self.assertRaisesRegex(mc_runtime.MooncakeRuntimeError, "conflicts"):
                    borrow(group, _lib=lib)
            with mock.patch.object(dist, "get_global_rank", lambda group, i: 2 * i):
                with self.assertRaisesRegex(ValueError, "identity"):
                    borrow(group, _lib=lib, lib_path=sibling)
            lib.rank = 1
            with self.assertRaisesRegex(mc_runtime.MooncakeRuntimeError, "group rank"):
                borrow(group, _lib=lib, lib_path=sibling)
            lib.rank = 0
            owner = weakref.ref(group)
            ctx = borrow(group, _lib=lib, lib_path=sibling)
            del group
            self.assertIsNotNone(owner())
            self.assertEqual(ctx.epoch(), 1)
            ctx.close()
            self.assertIsNone(owner())
            self.assertFalse(lib.destroyed_comms or lib.destroyed_ctxs)

    def test_from_existing_and_process_group_control_plane_reuse(self) -> None:
        # 1. Direct borrowing via MooncakeContext.from_existing
        lib = _FakePgLib(direct=True)
        with self.assertRaises(ValueError):
            D.mooncake.MooncakeContext.from_existing(0, _lib=lib)

        with D.mooncake.MooncakeContext.from_existing(0x1001, pg_comm=0x2002, _lib=lib) as ctx:
            self.assertEqual(ctx.device_handle_int, 0xDEAD_BEEF_0000)
            self.assertEqual((ctx.rank, ctx.nranks, ctx.max_group_size), (0, 2, 3))
            self.assertEqual(ctx.active_ranks(), [True, True, False])
            self.assertTrue(ctx.route_info(1).directly_addressable)
            _w = ctx.alloc_window(4096)

        op_names = [c[0] for c in lib.calls]
        for forbidden in (
            "ContextCreate",
            "ContextInitialize",
            "LaunchCoordinator",
            "ConnectCoordinator",
            "CommCreate",
        ):
            self.assertNotIn(forbidden, op_names)
        self.assertEqual(len(lib.freed_slices), 1)
        self.assertEqual(lib.destroyed_comms, [])
        self.assertEqual(lib.destroyed_ctxs, [])

        # 2. Automatic reuse in from_process_group when group uses mooncake backend
        reuse_lib = _FakePgLib(direct=True)
        fake_group = object()
        fake_dist = mock.MagicMock()
        fake_dist.is_initialized.return_value = True
        fake_dist.get_rank.return_value = 0
        fake_dist.get_world_size.return_value = 2
        fake_dist.get_backend.return_value = "mooncake"
        fake_dist.group.WORLD = fake_group
        fake_torch = mock.MagicMock()
        fake_torch.distributed = fake_dist
        fake_pg_mod = mock.MagicMock()
        fake_pg_mod.get_context_ptr.return_value = 0x1001
        fake_pg_mod.get_comm_ptr.side_effect = lambda pg: 0x2002 if pg is fake_group else 0

        with mock.patch.dict(
            sys.modules,
            {"torch": fake_torch, "torch.distributed": fake_dist, "mooncake.pg": fake_pg_mod},
        ):
            with D.mooncake.MooncakeContext.from_process_group(_lib=reuse_lib) as ctx:
                self.assertEqual(ctx.device_handle_int, 0xDEAD_BEEF_0000)
                self.assertEqual(ctx.active_ranks(), [True, True, False])
                _w = ctx.alloc_window(2048)

        self.assertNotIn("LaunchCoordinator", [c[0] for c in reuse_lib.calls])
        self.assertNotIn("ContextCreate", [c[0] for c in reuse_lib.calls])
        self.assertEqual(len(reuse_lib.freed_slices), 1)
        self.assertEqual(reuse_lib.destroyed_comms, [])
        self.assertEqual(reuse_lib.destroyed_ctxs, [])

        # 3. Mooncake backend without get_context_ptr fails cleanly instead of launching a 2nd coordinator
        legacy_pg_mod = object()
        with mock.patch.dict(
            sys.modules,
            {"torch": fake_torch, "torch.distributed": fake_dist, "mooncake.pg": legacy_pg_mod},
        ):
            with self.assertRaisesRegex(D.mooncake.MooncakeRuntimeError, "get_context_ptr"):
                D.mooncake.MooncakeContext.from_process_group(_lib=_FakePgLib())

        # 4. Non-mooncake ProcessGroup with explicit external coordinator_addr skips LaunchCoordinator
        ext_coord_lib = _FakePgLib(direct=True)
        fake_dist.get_backend.return_value = "gloo"
        fake_dist.get_global_rank.return_value = 0
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.current_device.return_value = 0
        with mock.patch.dict(
            sys.modules,
            {"torch": fake_torch, "torch.distributed": fake_dist},
        ):
            with D.mooncake.MooncakeContext.from_process_group(
                coordinator_addr="192.0.2.1:45678",
                _lib=ext_coord_lib,
            ) as ctx:
                self.assertEqual(ctx.coordinator_addr, "192.0.2.1:45678")

        self.assertNotIn("LaunchCoordinator", [c[0] for c in ext_coord_lib.calls])
        self.assertIn(("ConnectCoordinator", (0x1001, b"192.0.2.1:45678")), ext_coord_lib.calls)
        fake_dist.all_gather_object.assert_not_called()

    def test_bootstrap_rollback_on_device_handle_failure(self) -> None:
        fake_lib = _FakePgLib(fail_op="DeviceGetHandle")
        with self.assertRaisesRegex(D.mooncake.MooncakeRuntimeError, "DeviceGetHandle"):
            D.mooncake.MooncakeContext.connect(rank=0, nranks=2, _lib=fake_lib)

        self.assertEqual(fake_lib.destroyed_comms, [0x2002])
        self.assertEqual(fake_lib.destroyed_ctxs, [0x1001])


if __name__ == "__main__":
    unittest.main()
