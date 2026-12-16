"""Offline unit tests for ``tirx-distributed`` (no ``tvm_tirx`` or GPU required)."""

from __future__ import annotations

import ctypes
import re
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

if __package__:
    from ._support import D, native_cache
else:
    from _support import D, native_cache
from tirx_distributed.nccl import barrier as nccl_bar
from tirx_distributed.nccl import ptr as nccl_ptr
from tirx_distributed.nccl.config import (
    backend_config,
    cudart_link_flag,
    discover_nccl_paths,
    nccl_link_flag,
)
from tirx_distributed.nccl.gin import codegen as gin_cg
from tirx_distributed.nccl.gin.spec import (
    PUT_VALUE_DTYPE_TO_C,
    REMOTE_ACTION_KINDS,
    normalize_opt_flags,
)
from tirx_distributed.nccl.runtime import (
    _GIN_CONNECTION_TYPE_MAP,
    _GIN_TYPE_MAP,
    _WINDOW_FLAGS_MAP,
    NcclContext,
    NcclDevCommConfig,
    NcclShimError,
    NcclWindow,
    build_shim_command,
    shim_source_path,
)
from tirx_distributed.common.cuda_codegen import build_cuda_header, register_cuda_header_tag
from tirx_distributed.common.ir import parse_type_str
from tirx_distributed.common.shim import (
    as_ptr_int,
    as_void_p,
    build_cpp_shim_command,
    compute_shim_cache_key,
)
from tirx_distributed.nccl.gin.spec import validate_bits


class TestNcclGinCodegen(unittest.TestCase):
    def test_put_default_strips_unused_signal_and_counter_params(self):
        helper = gin_cg.codegen_gin_put()
        self.assertEqual(helper.arg_indices, (0, 1, 2, 3, 4, 5, 6, 7))
        self.assertNotIn("signal_id", helper.c_signature)
        self.assertNotIn("signal_win", helper.c_signature)
        self.assertNotIn("counter_id", helper.c_signature)
        self.assertIn("ncclTeamWorld(comm)", helper.body)
        self.assertIn("NCCL_GIN_RESOURCE_SHARING_GPU", helper.body)
        self.assertIn("ncclCoopThread{}", helper.body)
        self.assertIn("ncclGin_None{}", helper.body)
        self.assertIn("ncclGinOptFlagsDefault", helper.body)
        # Default "device" omits trailing SegmentType arg for NCCL 2.30 compat.
        self.assertNotIn("ncclGin_SegmentDevice", helper.body)
        self.assertEqual(helper.header_tags, ("nccl_device",))
        self.assertIn("__forceinline__ __device__ void ", helper.source_code)

    def test_put_all_remote_and_local_actions_have_unique_names(self):
        seen_names: set[str] = set()
        for remote in REMOTE_ACTION_KINDS:
            for local in ("none", "weak_counter_inc"):
                helper = gin_cg.codegen_gin_put(
                    team="rail",
                    coop="warp",
                    sharing="cta",
                    remote_action=remote,
                    local_action=local,
                    opt_flags=("aggregate_requests", "may_skip_credit_check"),
                    segment="mixed",
                )
                self.assertNotIn(helper.helper_name, seen_names)
                seen_names.add(helper.helper_name)
                self.assertIn("ncclTeamRail(comm)", helper.body)
                self.assertIn("ncclCoopWarp{}", helper.body)
                self.assertIn("NCCL_GIN_RESOURCE_SHARING_CTA", helper.body)
                self.assertIn(
                    "(ncclGinOptFlagsAggregateRequests | ncclGinOptFlagsMaySkipCreditCheck)",
                    helper.body,
                )
                self.assertIn("ncclGin_SegmentMixed{}", helper.body)
                c_params = [
                    p.strip() for p in helper.c_signature.strip("()").split(",") if p.strip()
                ]
                self.assertEqual(len(c_params), len(helper.arg_indices))

    def test_put_opt_flag_order_canonicalize_and_reject_unprefixed_actions(self):
        h1 = gin_cg.codegen_gin_put(
            remote_action="strong_signal_inc",
            local_action="weak_counter_inc",
            opt_flags=("may_skip_credit_check", "aggregate_requests"),
        )
        h2 = gin_cg.codegen_gin_put(
            remote_action="strong_signal_inc",
            local_action="weak_counter_inc",
            opt_flags="aggregate_requests|may_skip_credit_check",
        )
        self.assertEqual(h1, h2)
        self.assertIn("ncclGin_StrongSignalInc{static_cast<ncclGinSignal_t>(signal_id)}", h1.body)
        self.assertIn("ncclGin_WeakCounterInc{static_cast<ncclGinCounter_t>(counter_id)}", h1.body)
        with self.assertRaises(ValueError):
            gin_cg.codegen_gin_put(remote_action="signal_inc")
        with self.assertRaises(ValueError):
            gin_cg.codegen_gin_put(local_action="counter_inc")

    def test_put_va_signal_add_body_and_indices(self):
        helper = gin_cg.codegen_gin_put(
            remote_action="strong_va_signal_add",
            local_action="weak_counter_inc",
        )
        self.assertEqual(helper.arg_indices, (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12))
        self.assertIn("ncclGin_StrongVASignalAdd{", helper.body)
        self.assertIn("const void* signal_win", helper.c_signature)
        self.assertIn("uint64_t signal_offset", helper.c_signature)
        self.assertIn("uint64_t signal_value", helper.c_signature)
        self.assertIn("uint32_t counter_id", helper.c_signature)

    def test_put_value_all_scalar_dtypes(self):
        for dtype, c_ty in PUT_VALUE_DTYPE_TO_C.items():
            helper = gin_cg.codegen_gin_put_value(
                value_dtype=dtype,
                team="rail",
                remote_action="weak_signal_inc",
            )
            self.assertEqual(helper.arg_indices, (0, 1, 2, 3, 4, 5, 6))
            self.assertIn(f"{c_ty} value", helper.c_signature)
            self.assertIn("gin.putValue(", helper.body)
            self.assertIn("ncclGin_WeakSignalInc{", helper.body)

    def test_get_order_matches_nccl_gin_h(self):
        helper = gin_cg.codegen_gin_get(
            team="world", coop="cta", sharing="thread", segment="host_numa"
        )
        self.assertIn(
            "const void* remote_win, uint64_t remote_offset, "
            "const void* local_win, uint64_t local_offset",
            helper.c_signature,
        )
        self.assertIn("gin.get(", helper.body)
        self.assertIn("ncclCoopCta{}", helper.body)
        self.assertIn("NCCL_GIN_RESOURCE_SHARING_THREAD", helper.body)
        self.assertIn("ncclGin_SegmentHostNuma{}", helper.body)

    def test_signal_rejects_none_and_emits_va(self):
        with self.assertRaises(ValueError):
            gin_cg.codegen_gin_signal(remote_action="none")
        helper = gin_cg.codegen_gin_signal(remote_action="weak_va_signal_inc", team="rail")
        self.assertEqual(helper.arg_indices, (0, 1, 2, 4, 5))
        self.assertIn("gin.signal(", helper.body)
        self.assertIn("ncclGin_WeakVASignalInc{", helper.body)

    def test_flush_and_async_request_helpers(self):
        h_void = gin_cg.codegen_gin_flush(coop="warp", sharing="cta", memory_order="acq_rel")
        self.assertEqual(h_void.return_type, "void")
        self.assertIn(
            "gin.flush(ncclCoopWarp{}, (comm.ginNetDeviceTypes[gin.connectionId] == "
            "NCCL_NET_DEVICE_GIN_PROXY ? cuda::memory_order_seq_cst : cuda::memory_order_acq_rel));",
            h_void.body,
        )

        h_to = gin_cg.codegen_gin_flush(coop="thread", memory_order="acquire", with_timeout=True)
        self.assertEqual(h_to.return_type, "int32_t")
        self.assertEqual(parse_type_str(h_to.return_type), ("int32", 0))
        self.assertIn("timeout_cycles", h_to.body)

        h_fa = gin_cg.codegen_gin_flush_async(
            team="rail", coop="thread", opt_flags="aggregate_requests"
        )
        self.assertIn("gin.flushAsync(", h_fa.body)
        self.assertIn("reinterpret_cast<ncclGinRequest_t*>(req_ptr)", h_fa.body)

        h_w = gin_cg.codegen_gin_wait_request(coop="warp", memory_order="acquire", with_timeout=False)
        self.assertEqual(h_w.return_type, "void")
        self.assertIn("gin.wait(\n      *reinterpret_cast<ncclGinRequest_t*>(req_ptr)", h_w.body)

        h_wto = gin_cg.codegen_gin_wait_request(
            coop="thread", memory_order="relaxed", with_timeout=True
        )
        self.assertEqual(h_wto.return_type, "int32_t")
        self.assertIn("timeout_cycles", h_wto.body)

    def test_signal_shadow_and_counter_helpers(self):
        h_idx = gin_cg.codegen_gin_wait_signal(
            signal_kind="indexed", bits=32, with_timeout=False
        )
        self.assertEqual(h_idx.arg_indices, (0, 3, 1, 2))
        self.assertIn(
            "gin.waitSignal(ncclCoopThread{}, static_cast<ncclGinSignal_t>(signal_id), "
            "least, 32, cuda::memory_order_acquire);",
            h_idx.body,
        )

        h_va_to = gin_cg.codegen_gin_wait_signal(
            signal_kind="va", coop="cta", bits=64, with_timeout=True
        )
        self.assertEqual(h_va_to.arg_indices, (0, 5, 6, 1, 2, 3))
        self.assertEqual(h_va_to.return_type, "int32_t")
        self.assertIn("reinterpret_cast<ncclWindow_t>(const_cast<void*>(signal_win))", h_va_to.body)

        h_read_idx = gin_cg.codegen_gin_read_signal(signal_kind="indexed", bits=48)
        self.assertEqual(h_read_idx.arg_indices, (0, 2, 1))
        self.assertEqual(h_read_idx.return_type, "uint64_t")

        h_read_va = gin_cg.codegen_gin_read_signal(signal_kind="va")
        self.assertEqual(h_read_va.arg_indices, (0, 3, 4, 1))
        self.assertIn("return gin.readSignal(\n      reinterpret_cast<ncclWindow_t>", h_read_va.body)

        h_rst_idx = gin_cg.codegen_gin_reset_signal(signal_kind="indexed")
        self.assertIn("gin.resetSignal(static_cast<ncclGinSignal_t>(signal_id));", h_rst_idx.body)
        h_rst_va = gin_cg.codegen_gin_reset_signal(signal_kind="va")
        self.assertIn("gin.resetSignal(\n      reinterpret_cast<ncclWindow_t>", h_rst_va.body)

        h_ms = gin_cg.codegen_gin_wait_signal_meet_shadow(coop="warp", bits=64)
        self.assertIn("gin.waitSignalMeetShadow(ncclCoopWarp{}", h_ms.body)
        h_inc = gin_cg.codegen_gin_increase_signal_shadow(sharing="cta")
        self.assertIn("gin.increaseSignalShadow(static_cast<ncclGinSignal_t>(signal_id), delta);", h_inc.body)

        h_wc = gin_cg.codegen_gin_wait_counter(coop="thread", bits=56, with_timeout=True)
        self.assertEqual(h_wc.return_type, "int32_t")
        h_rc = gin_cg.codegen_gin_read_counter(bits=56)
        self.assertEqual(h_rc.return_type, "uint64_t")
        h_rstc = gin_cg.codegen_gin_reset_counter()
        self.assertIn("gin.resetCounter(static_cast<ncclGinCounter_t>(counter_id));", h_rstc.body)

        with self.assertRaises(ValueError):
            gin_cg.codegen_gin_wait_counter(bits=64)
        with self.assertRaises(ValueError):
            gin_cg.codegen_gin_read_counter(bits=57)
        # Atomic loads forbid release and acq_rel memory orders.
        for bad_ord in ("release", "acq_rel"):
            with self.assertRaises(ValueError):
                gin_cg.codegen_gin_wait_signal(memory_order=bad_ord)
            with self.assertRaises(ValueError):
                gin_cg.codegen_gin_read_signal(memory_order=bad_ord)
            with self.assertRaises(ValueError):
                gin_cg.codegen_gin_wait_signal_meet_shadow(memory_order=bad_ord)
            with self.assertRaises(ValueError):
                gin_cg.codegen_gin_wait_counter(memory_order=bad_ord)
            with self.assertRaises(ValueError):
                gin_cg.codegen_gin_read_counter(memory_order=bad_ord)


class TestCommonAndRuntime(unittest.TestCase):
    def test_parse_type_str_covers_cpp_and_tirx_scalars_and_pointers(self):
        self.assertEqual(parse_type_str("void"), ("void", 0))
        self.assertEqual(parse_type_str("int32"), ("int32", 0))
        self.assertEqual(parse_type_str("int32_t"), ("int32", 0))
        self.assertEqual(parse_type_str("uint64_t"), ("uint64", 0))
        self.assertEqual(parse_type_str("unsigned long long"), ("uint64", 0))
        self.assertEqual(parse_type_str("float"), ("float32", 0))
        self.assertEqual(parse_type_str("float4"), ("float32x4", 0))
        self.assertEqual(parse_type_str("__nv_bfloat16"), ("bfloat16", 0))
        self.assertEqual(parse_type_str("void*"), ("void", 1))
        self.assertEqual(parse_type_str("const void *"), ("void", 1))
        self.assertEqual(parse_type_str("const uint32_t * const"), ("uint32", 1))
        self.assertEqual(parse_type_str("uint32_t*const"), ("uint32", 1))
        self.assertEqual(parse_type_str("float**"), ("float32", 2))
        for bad in ("", "   ", "*", "const*", "int32 * x"):
            with self.assertRaises(ValueError):
                parse_type_str(bad)

    @mock.patch.dict(D.common.cuda_codegen._CUSTOM_HEADER_TAGS)
    def test_nccl_headers_precede_tvm_define_uint_and_compose_with_other_libs(self):
        fake_tvm_header = "#include <cstdint>\n#define uint unsigned int\n"
        register_cuda_header_tag("_test_ibgda_header", "#include <my_ibgda.cuh>\n", position="top")
        header = build_cuda_header(
            ["nccl_device", "_test_ibgda_header", "nccl_device"],
            fake_tvm_header,
        )
        header_reversed = build_cuda_header(
            ["_test_ibgda_header", "nccl_device"],
            fake_tvm_header,
        )
        # Header order must be deterministic regardless of C++ unordered_set tag order.
        self.assertEqual(header, header_reversed)
        self.assertEqual(header.count("#include <nccl_device.h>"), 1)
        self.assertEqual(header.count("#include <my_ibgda.cuh>"), 1)
        self.assertLess(header.index("#include <nccl.h>"), header.index("#include <nccl_device.h>"))
        self.assertLess(header.index("#include <nccl_device.h>"), header.index("#define uint unsigned int"))
        self.assertLess(header.index("#include <my_ibgda.cuh>"), header.index("#define uint unsigned int"))

    def test_shim_build_command_and_cache_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "dummy.cpp"
            src.write_text("extern \"C\" int ok() { return 0; }\n")
            cmd1 = build_cpp_shim_command(
                source_path=src,
                output_path=Path(tmp) / "libdummy.so",
                include_dirs=["/opt/foo/include"],
                lib_dirs=["/opt/foo/lib"],
                libs=["foo", "cudart"],
                cxx="g++",
            )
            self.assertIn("-shared", cmd1)
            self.assertIn("-std=c++17", cmd1)
            self.assertIn("-I/opt/foo/include", cmd1)
            self.assertIn("-L/opt/foo/lib", cmd1)
            self.assertIn("-lfoo", cmd1)

            k1 = compute_shim_cache_key(src, cmd1)
            k2 = compute_shim_cache_key(src, cmd1)
            self.assertEqual(k1, k2)
            src.write_text("extern \"C\" int ok() { return 1; }\n")
            self.assertNotEqual(k1, compute_shim_cache_key(src, cmd1))

            # Tracked dependency header updates at the same include path must invalidate cache.
            inc_dir = Path(tmp) / "inc"
            inc_dir.mkdir()
            (inc_dir / "nccl.h").write_text("#define NCCL_VERSION_CODE 23203\n")
            kh1 = compute_shim_cache_key(src, cmd1, include_dirs=[inc_dir])
            (inc_dir / "nccl.h").write_text("#define NCCL_VERSION_CODE 23204 // upgraded\n")
            kh2 = compute_shim_cache_key(src, cmd1, include_dirs=[inc_dir])
            self.assertNotEqual(kh1, kh2)

    def test_nccl_backend_config_and_validation(self):
        cfg = backend_config(
            arch="sm_90a",
            nccl_include="/opt/nccl/include",
            gin_backends=("gdaki",),
        )
        cuda = cfg["cuda"]
        self.assertEqual(cuda["compiler"], "nvcc")
        self.assertEqual(cuda["arch"], "sm_90a")
        self.assertIn("--std=c++17", cuda["nvcc"])
        self.assertIn("-I/opt/nccl/include", cuda["nvcc"])
        self.assertIn("-DNCCL_GIN_GDAKI_ENABLE=1", cuda["nvcc"])
        self.assertIn("-DNCCL_GIN_PROXY_ENABLE=0", cuda["nvcc"])

        # Empty gin_backends=() breaks <nccl_device.h> compilation (ncclGinCallImpl deduces void).
        with self.assertRaises(ValueError):
            backend_config(arch="sm_90a", gin_backends=())

        # Pure LSA / Multimem kernels use gin_backends=("proxy",) or None (NCCL defaults).
        lsa_proxy = backend_config(arch="sm_90a", gin_backends=("proxy",))
        self.assertIn("-DNCCL_GIN_PROXY_ENABLE=1", lsa_proxy["cuda"]["nvcc"])
        self.assertIn("-DNCCL_GIN_GDAKI_ENABLE=0", lsa_proxy["cuda"]["nvcc"])

        lsa_default = backend_config(arch="sm_90a", gin_backends=None)
        self.assertFalse(any("NCCL_GIN_" in f for f in lsa_default["cuda"]["nvcc"]))

        with self.assertRaises(ValueError):
            backend_config(gin_backends=("bogus",))
        with self.assertRaises(ValueError):
            normalize_opt_flags("unknown_flag")
        with self.assertRaises(ValueError):
            validate_bits(0)

    @mock.patch.dict("os.environ", {}, clear=True)
    def test_nccl_paired_discovery_and_soname_link_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root_old = Path(tmp) / "old_sys"
            (root_old / "include").mkdir(parents=True)
            (root_old / "lib").mkdir(parents=True)
            (root_old / "lib" / "libnccl.so.2").write_bytes(b"")

            root_wheel = Path(tmp) / "wheel_nccl"
            (root_wheel / "include" / "nccl_device").mkdir(parents=True)
            (root_wheel / "include" / "nccl.h").write_text("// ok\n")
            (root_wheel / "include" / "nccl_device.h").write_text("// ok\n")
            (root_wheel / "include" / "nccl_device" / "host.h").write_text("// ok\n")
            (root_wheel / "lib").mkdir(parents=True)
            (root_wheel / "lib" / "libnccl.so.2").write_bytes(b"")
            (root_wheel / "lib" / "libcudart.so.12").write_bytes(b"")

            # Paired pass prefers root_wheel (has complete headers + .so) over root_old (lib only).
            with mock.patch("tirx_distributed.nccl.config._candidate_nccl_roots", return_value=[root_old, root_wheel]):
                inc, lib = discover_nccl_paths()
            self.assertEqual(inc, root_wheel / "include")
            self.assertEqual(lib, root_wheel / "lib")

            # Wheel with only versioned SONAME uses -l:<soname> (not broken -lnccl / -lcudart).
            self.assertEqual(nccl_link_flag(root_wheel / "lib"), "-l:libnccl.so.2")
            self.assertEqual(cudart_link_flag(root_wheel / "lib"), "-l:libcudart.so.12")
            cmd = build_shim_command(
                output_path=Path(tmp) / "libshim.so",
                nccl_include=root_wheel / "include",
                cxx="g++",
            )
            self.assertIn(f"-L{root_wheel / 'lib'}", cmd)
            self.assertIn("-l:libnccl.so.2", cmd)

            # Once libnccl.so symlink exists, standard -lnccl is used.
            (root_wheel / "lib" / "libnccl.so").write_bytes(b"")
            self.assertEqual(nccl_link_flag(root_wheel / "lib"), "-lnccl")

    @mock.patch("tirx_distributed.nccl.runtime.discover_cuda_paths", return_value=(None, None))
    def test_nccl_runtime_handles_and_shim_exports(self, _cuda_paths):
        self.assertEqual(as_ptr_int(as_void_p(0x1234)), 0x1234)
        ctx = NcclContext.from_raw(ctypes.c_void_p(0x4000), rank=1, nranks=4)
        win = NcclWindow.from_raw(0x5000, 0x6000, 8192)
        self.assertEqual(ctx.device_ptr_int, 0x4000)
        self.assertEqual(win.device_handle_int, 0x5000)
        self.assertEqual(win.data_ptr, 0x6000)
        self.assertEqual(win.nbytes, 8192)

        c_cfg = NcclDevCommConfig(
            lsa_multimem=True,
            barrier_count=4,
            lsa_barrier_count=2,
            rail_gin_barrier_count=1,
            world_gin_barrier_count=0,
            gin_connection_type="rail",
            gin_type="gdaki",
            gin_signal_count=32,
        ).to_c_struct()
        self.assertEqual(c_cfg.lsa_multimem, 1)
        self.assertEqual(c_cfg.barrier_count, 4)
        self.assertEqual(c_cfg.lsa_barrier_count, 2)
        self.assertEqual(c_cfg.rail_gin_barrier_count, 1)
        self.assertEqual(c_cfg.world_gin_barrier_count, 0)
        self.assertEqual(c_cfg.gin_force_enable, 0)
        self.assertEqual(c_cfg.gin_connection_type, _GIN_CONNECTION_TYPE_MAP["rail"])
        self.assertEqual(c_cfg.gin_type, _GIN_TYPE_MAP["gdaki"])
        self.assertEqual(c_cfg.gin_signal_count, 32)
        self.assertEqual(_WINDOW_FLAGS_MAP["gin_only"], 0x04)

        # Invalid NCCL config combinations fail fast before collective calls.
        with self.assertRaises(ValueError):
            NcclDevCommConfig(gin_force_enable=True, gin_connection_type="rail")
        with self.assertRaises(ValueError):
            NcclDevCommConfig(world_gin_barrier_count=1, gin_connection_type="rail")
        with self.assertRaises(ValueError):
            NcclDevCommConfig(gin_connection_type="none", gin_context_count=2)
        with self.assertRaises(ValueError):
            NcclDevCommConfig.lsa(barriers=-1)

        cmd = build_shim_command(
            output_path=Path("/tmp/test_shim.so"),
            cxx="g++",
            nccl_include="/opt/nccl/include",
            nccl_lib_dir="/opt/nccl/lib",
        )
        self.assertIn("-lnccl", cmd)
        self.assertIn("-lcudart", cmd)

        shim_src = shim_source_path().read_text()
        for sym in (
            "tirx_dist_nccl_compile_version",
            "tirx_dist_nccl_version",
            "tirx_dist_nccl_error_string",
            "tirx_dist_nccl_get_unique_id",
            "tirx_dist_nccl_comm_init_rank",
            "tirx_dist_nccl_comm_destroy",
            "tirx_dist_nccl_query_properties",
            "tirx_dist_nccl_dev_comm_create",
            "tirx_dist_nccl_dev_comm_destroy",
            "tirx_dist_nccl_mem_alloc",
            "tirx_dist_nccl_mem_free",
            "tirx_dist_nccl_window_register",
            "tirx_dist_nccl_window_deregister",
            "tirx_dist_nccl_get_lsa_device_pointer",
            "tirx_dist_nccl_get_peer_device_pointer",
            "tirx_dist_nccl_get_lsa_multimem_device_pointer",
        ):
            self.assertRegex(shim_src, rf"\b{re.escape(sym)}\s*\(")

    def test_ptr_lookup_and_barrier_codegen(self):
        # Pointer lookups return void* (ir.PtrType("void")) for direct use with T.ptx.
        h_loc = nccl_ptr.codegen_get_local_ptr()
        h_lsa = nccl_ptr.codegen_get_lsa_ptr()
        h_peer = nccl_ptr.codegen_get_peer_ptr()
        h_mm = nccl_ptr.codegen_get_lsa_multimem_ptr()
        for h, fn_name in [
            (h_loc, "ncclGetLocalPointer("),
            (h_lsa, "ncclGetLsaPointer("),
            (h_peer, "ncclGetPeerPointer("),
            (h_mm, "ncclGetLsaMultimemPointer("),
        ]:
            self.assertEqual(h.return_type, "void*")
            self.assertEqual(parse_type_str(h.return_type), ("void", 1))
            self.assertIn(fn_name, h.body)
            self.assertEqual(h.header_tags, ("nccl_device",))

        # LSA barrier (void + timeout, unicast + multimem)
        b_lsa = nccl_bar.codegen_lsa_barrier_sync(coop="cta", multimem=True, memory_order="acq_rel")
        self.assertEqual(b_lsa.return_type, "void")
        self.assertIn("ncclLsaBarrierSession<decltype(coop)> bar(coop, comm, ncclTeamTagLsa{}, index, true);", b_lsa.body)
        b_lsa_to = nccl_bar.codegen_lsa_barrier_sync(coop="warp", multimem=False, with_timeout=True)
        self.assertEqual(b_lsa_to.return_type, "int32_t")
        self.assertIn("timeout_cycles", b_lsa_to.body)

        # GIN barrier (single context vs all_contexts, rail vs world, fence flags)
        b_gin_all = nccl_bar.codegen_gin_barrier_sync(
            team="world", coop="cta", all_contexts=True, fence=("put", "get")
        )
        self.assertEqual(b_gin_all.arg_indices, (0, 1))
        self.assertNotIn("context_id", b_gin_all.c_signature)
        self.assertIn("ncclGinAllContexts(comm)", b_gin_all.body)
        self.assertIn("ncclTeamTagWorld{}", b_gin_all.body)
        self.assertIn("(ncclGinFenceLevel::Get | ncclGinFenceLevel::Put)", b_gin_all.body)

        b_gin_ctx = nccl_bar.codegen_gin_barrier_sync(
            team="rail", coop="warp", all_contexts=False, sharing="cta", fence="put", with_timeout=True
        )
        self.assertEqual(b_gin_ctx.arg_indices, (0, 1, 2, 3))
        self.assertEqual(b_gin_ctx.return_type, "int32_t")
        self.assertIn("NCCL_GIN_RESOURCE_SHARING_CTA", b_gin_ctx.body)
        self.assertIn("ncclGinFenceLevel::Put", b_gin_ctx.body)

        # Hybrid barrier (world, rail, lsa)
        b_world = nccl_bar.codegen_hybrid_barrier_sync(
            team="world", coop="cta", multimem=True, fence="put|get"
        )
        self.assertEqual(b_world.arg_indices, (0, 1, 2))
        self.assertIn("ncclBarrierSession<decltype(coop)> bar(coop, ncclTeamTagWorld{}, gin, index, true);", b_world.body)

        b_rail = nccl_bar.codegen_hybrid_barrier_sync(
            team="rail", coop="cta", fence="none", with_timeout=True
        )
        self.assertEqual(b_rail.arg_indices, (0, 1, 2, 3))
        self.assertIn("ncclBarrierSession<decltype(coop)> bar(coop, ncclTeamTagRail{}, gin, index);", b_rail.body)
        self.assertIn("ncclGinFenceLevel::None", b_rail.body)

        b_lsa_hyb = nccl_bar.codegen_hybrid_barrier_sync(team="lsa", coop="cta", multimem=True)
        self.assertEqual(b_lsa_hyb.arg_indices, (0, 1))
        self.assertNotIn("context_id", b_lsa_hyb.c_signature)
        self.assertIn("ncclBarrierSession<decltype(coop)> bar(coop, ncclTeamTagLsa{}, comm, index, true);", b_lsa_hyb.body)

        with self.assertRaises(ValueError):
            nccl_bar.codegen_hybrid_barrier_sync(team="rail", multimem=True)
        with self.assertRaises(ValueError):
            nccl_bar.normalize_fence("invalid")

    def test_top_level_namespace_is_lean(self):
        self.assertTrue(hasattr(D, "nccl"))
        self.assertTrue(hasattr(D.nccl, "gin"))
        self.assertTrue(hasattr(D, "common"))
        # Verify no premature portable abstraction or custom compile wrapper leaked in.
        for removed in ("put", "get", "Channel", "lower", "compile", "BackendPlugin"):
            self.assertFalse(hasattr(D, removed), f"unexpected top-level attr: {removed}")
        self.assertFalse(hasattr(D.nccl, "Gin"))

    def test_from_process_group_bootstraps_unique_id_and_examples_import(self):
        import sys
        import types

        fake_uid = b"U" * 128
        captured = {}

        fake_dist = types.ModuleType("torch.distributed")
        fake_dist.is_initialized = lambda: True
        fake_dist.get_rank = lambda group=None: 0
        fake_dist.get_world_size = lambda group=None: 4
        fake_dist.get_global_rank = lambda group, grank: grank

        def _fake_bcast(obj_list, src=0, group=None):
            captured["bcast_src"] = src
            captured["bcast_group"] = group
            captured["bcast_uid"] = obj_list[0]

        fake_dist.broadcast_object_list = _fake_bcast
        fake_torch = types.ModuleType("torch")
        fake_torch.distributed = fake_dist

        sentinel_ctx = object()
        cfg = NcclDevCommConfig.lsa(barriers=8)

        with ExitStack() as stack:
            stack.enter_context(mock.patch.dict(sys.modules, {"torch": fake_torch, "torch.distributed": fake_dist}))
            mock_load = stack.enter_context(mock.patch("tirx_distributed.nccl.runtime.load_shim"))
            stack.enter_context(mock.patch.object(NcclContext, "get_unique_id", return_value=fake_uid))
            mock_init = stack.enter_context(mock.patch.object(NcclContext, "init_rank", return_value=sentinel_ctx))
            res = NcclContext.from_process_group("my_pg", config=cfg)

        mock_load.assert_called_once()
        self.assertIs(res, sentinel_ctx)
        self.assertEqual(captured["bcast_src"], 0)
        self.assertEqual(captured["bcast_group"], "my_pg")
        self.assertEqual(captured["bcast_uid"], fake_uid)
        mock_init.assert_called_once_with(0, 4, fake_uid, config=cfg)

        # Ensure all example scripts import cleanly offline, expose build_kernel + main,
        # and do not use broken PTX multimem dot syntax or empty gin_backends=().
        repo_root = str(Path(__file__).resolve().parent.parent)
        for ex_file in (Path(repo_root) / "examples").rglob("*.py"):
            src_text = ex_file.read_text(encoding="utf-8")
            self.assertNotIn("txl.ptx.multimem.", src_text, f"Broken PTX multimem syntax in {ex_file.name}")
            self.assertNotIn("T.ptx.multimem.", src_text, f"Broken PTX multimem syntax in {ex_file.name}")
            self.assertNotIn("gin_backends=()", src_text, f"Broken empty gin_backends in {ex_file.name}")
        added = repo_root not in sys.path
        if added:
            sys.path.insert(0, repo_root)
        try:
            from examples._common import detect_cuda_arch, torch_dist
            from examples.allreduce_rmsnorm_multimem import (
                build_kernel as build_ar_rms,
                main as main_ar_rms,
            )
            from examples.alltoall_hybrid import (
                build_kernel as build_hybrid,
                main as main_hybrid,
            )
            from examples.allreduce_lsa_txl import (
                build_kernel as build_ar_txl,
                main as main_ar_txl,
            )

            self.assertTrue(callable(torch_dist))
            self.assertTrue(callable(detect_cuda_arch))
            for builder, entry in (
                (build_ar_rms, main_ar_rms),
                (build_hybrid, main_hybrid),
                (build_ar_txl, main_ar_txl),
            ):
                self.assertTrue(callable(builder))
                self.assertTrue(callable(entry))
        finally:
            if added:
                sys.path.remove(repo_root)

    def test_dlpack_abi_and_window_view_lifecycle(self):
        import gc

        from tirx_distributed.common import dlpack as dl

        # Verify exact 64-bit LP64 C ABI sizes against dlpack.h.
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual(ctypes.sizeof(dl.DLDevice), 8)
            self.assertEqual(ctypes.sizeof(dl.DLDataType), 4)
            self.assertEqual(ctypes.sizeof(dl.DLTensor), 48)
            self.assertEqual(ctypes.sizeof(dl.DLManagedTensor), 64)

        # Verify complex64/complex128 follow DLPack spec: (kDLComplex, 64/128, lanes=1).
        self.assertEqual(dl.DLPACK_DTYPE_MAP["complex64"], (dl.KDL_COMPLEX, 64, 1))
        self.assertEqual(dl.DLPACK_DTYPE_MAP["complex128"], (dl.KDL_COMPLEX, 128, 1))
        self.assertEqual(dl.dtype_itemsize("complex64"), 8)
        self.assertEqual(dl.dtype_itemsize("complex128"), 16)

        # Verify using dlpack never mutates shared ctypes.pythonapi.PyCapsule_New.
        pycapsule_new_argtypes_before = ctypes.pythonapi.PyCapsule_New.argtypes

        win = NcclWindow.from_raw(0x5000, 0x100000, 4096, device_id=3)
        self.assertEqual(win.device_id, 3)
        self.assertEqual(win.__dlpack_device__(), (dl.KDL_CUDA, 3))

        # Framework-agnostic dtype normalization (including torch.* repr strings).
        view = win.view((16, 32), "torch.bfloat16", byte_offset=64)
        self.assertEqual(view.data_ptr, 0x100000 + 64)
        self.assertEqual(view.shape, (16, 32))
        self.assertEqual(view.strides, (32, 1))
        self.assertEqual(view.dtype, "bfloat16")
        self.assertEqual(view.nbytes, 16 * 32 * 2)
        self.assertEqual(view.__dlpack_device__(), (dl.KDL_CUDA, 3))

        # Validation errors.
        with self.assertRaises(ValueError):
            win.view((4096,), "float32")  # exceeds nbytes=4096
        with self.assertRaises(BufferError):
            view.__dlpack__(copy=True)
        with self.assertRaises(BufferError):
            view.__dlpack__(dl_device=(dl.KDL_CPU, 0))

        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(native_cache())
        # Private function objects, so tests never mutate tvm_ffi's ctypes prototypes.
        pyapi = ctypes.PyDLL(None)
        pyapi.PyCapsule_IsValid.argtypes = [ctypes.py_object, ctypes.c_char_p]
        pyapi.PyCapsule_IsValid.restype = ctypes.c_int
        pyapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        pyapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
        pyapi.PyCapsule_SetName.argtypes = [ctypes.py_object, ctypes.c_char_p]
        pyapi.PyCapsule_SetName.restype = ctypes.c_int

        # Case A: Unconsumed capsule frees its registry entry when GC'd.
        before = len(dl._LIVE_EXPORTS)
        cap_unused = view.__dlpack__()
        self.assertEqual(ctypes.pythonapi.PyCapsule_New.argtypes, pycapsule_new_argtypes_before)
        self.assertEqual(len(dl._LIVE_EXPORTS), before + 1)
        self.assertEqual(pyapi.PyCapsule_IsValid(cap_unused, b"dltensor"), 1)
        del cap_unused
        gc.collect()
        self.assertEqual(len(dl._LIVE_EXPORTS), before)

        # Case B: Consumed capsule ("used_dltensor") stays alive until consumer invokes deleter,
        # and prevents closing the backing NcclWindow prematurely.
        cap_used = view.__dlpack__()
        ptr = pyapi.PyCapsule_GetPointer(cap_used, b"dltensor")
        self.assertNotEqual(ptr, 0)
        used_name = b"used_dltensor"
        self.assertEqual(pyapi.PyCapsule_SetName(cap_used, used_name), 0)

        managed = dl.DLManagedTensor.from_address(ptr)
        self.assertEqual(managed.dl_tensor.data, 0x100000 + 64)
        self.assertEqual(managed.dl_tensor.device.device_type, dl.KDL_CUDA)
        self.assertEqual(managed.dl_tensor.device.device_id, 3)
        self.assertEqual(managed.dl_tensor.ndim, 2)
        self.assertEqual(managed.dl_tensor.dtype.code, dl.KDL_BFLOAT)
        self.assertEqual(managed.dl_tensor.dtype.bits, 16)
        self.assertEqual(managed.dl_tensor.dtype.lanes, 1)
        self.assertEqual(managed.dl_tensor.shape[0], 16)
        self.assertEqual(managed.dl_tensor.shape[1], 32)
        self.assertEqual(managed.dl_tensor.strides[0], 32)
        self.assertEqual(managed.dl_tensor.strides[1], 1)
        self.assertEqual(managed.dl_tensor.byte_offset, 0)

        del cap_used
        gc.collect()
        # Still alive because consumer owns deletion now, and window cannot close yet.
        self.assertEqual(len(dl._LIVE_EXPORTS), before + 1)
        self.assertEqual(win.active_exports, 1)
        with self.assertRaises(NcclShimError):
            win.close()
        managed.deleter(ptr)
        gc.collect()
        self.assertEqual(len(dl._LIVE_EXPORTS), before)
        self.assertEqual(win.active_exports, 0)

        # Raw window __dlpack__ exports a 1-D uint8 byte view.
        raw_cap = win.__dlpack__()
        raw_ptr = pyapi.PyCapsule_GetPointer(raw_cap, b"dltensor")
        raw_managed = dl.DLManagedTensor.from_address(raw_ptr)
        self.assertEqual(raw_managed.dl_tensor.ndim, 1)
        self.assertEqual(raw_managed.dl_tensor.shape[0], 4096)
        self.assertEqual(raw_managed.dl_tensor.dtype.code, dl.KDL_UINT)
        self.assertEqual(raw_managed.dl_tensor.dtype.bits, 8)
        del raw_cap
        gc.collect()
        self.assertEqual(len(dl._LIVE_EXPORTS), before)

        # Case C: Consumer rejecting capsule with pending CPython exception preserves exception & frees lease.
        import shutil
        import subprocess

        if shutil.which("cc") is not None:
            with tempfile.TemporaryDirectory() as tmp:
                c_src = Path(tmp) / "reject.c"
                so_out = Path(tmp) / "reject.so"
                c_src.write_text(
                    "typedef void* (*call_fn)(void*, void*);\n"
                    "typedef void (*dec_fn)(void*);\n"
                    "typedef void (*set_fn)(void*, const char*);\n"
                    "void* sim_reject(void* m, void* args, void* exc, call_fn c, set_fn s, dec_fn d) {\n"
                    "  void* cap = c(m, args);\n"
                    "  if (!cap) return (void*)0;\n"
                    "  s(exc, \"rejected dtype\");\n"
                    "  d(cap);\n"
                    "  return (void*)0;\n"
                    "}\n",
                    encoding="utf-8",
                )
                subprocess.check_call(["cc", "-shared", "-fPIC", str(c_src), "-o", str(so_out)])
                rlib = ctypes.CDLL(str(so_out))
                sim_reject = ctypes.PYFUNCTYPE(
                    ctypes.py_object,
                    ctypes.py_object,
                    ctypes.py_object,
                    ctypes.py_object,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                )(("sim_reject", rlib))
                call_obj = ctypes.cast(ctypes.pythonapi.PyObject_CallObject, ctypes.c_void_p).value
                set_err = ctypes.cast(ctypes.pythonapi.PyErr_SetString, ctypes.c_void_p).value
                decref = ctypes.cast(ctypes.pythonapi.Py_DecRef, ctypes.c_void_p).value
                with self.assertRaisesRegex(BufferError, "rejected dtype"):
                    sim_reject(view.__dlpack__, (), BufferError, call_obj, set_err, decref)
                gc.collect()
                self.assertEqual(len(dl._LIVE_EXPORTS), before)
                self.assertEqual(win.active_exports, 0)

        win.close()
        with self.assertRaises(NcclShimError):
            win.view((4,), "float32")
        # Stale DLPackView created before close() must NOT re-export after close().
        with self.assertRaises(BufferError):
            view.__dlpack__()
        with self.assertRaises(NcclShimError):
            _ = win.device_handle
        with self.assertRaises(NcclShimError):
            _ = win.data_ptr

    def test_config_presets_and_context_window_teardown_order(self):
        lsa = NcclDevCommConfig.lsa(barriers=16, multimem=True)
        self.assertTrue(lsa.lsa_multimem)
        self.assertEqual(lsa.lsa_barrier_count, 16)
        self.assertFalse(lsa.gin_force_enable)
        self.assertEqual(lsa.gin_connection_type, "none")
        self.assertEqual(lsa.gin_context_count, 0)

        gin = NcclDevCommConfig.gin(contexts=4, signals=8, world_barriers=4)
        self.assertFalse(gin.gin_force_enable)
        self.assertEqual(gin.gin_type, "gdaki")
        self.assertEqual(gin.gin_context_count, 4)
        self.assertEqual(gin.gin_signal_count, 8)
        self.assertEqual(gin.world_gin_barrier_count, 4)
        self.assertEqual(gin.gin_connection_type, "full")

        # Verify NcclContext.require() and backend_config() enforce resource/backend contracts.
        ctx_check = NcclContext(
            gpu_dev_comm=0x100,
            rank=0,
            nranks=2,
            config=gin,
            gin_context_count=2,
            gin_signal_count=8,
            gin_counter_count=16,
            gin_backend="gdaki",
        )
        ctx_check.require(NcclDevCommConfig.gin(contexts=2, signals=8, world_barriers=4, gin_type="gdaki"))
        with self.assertRaises(ValueError):
            ctx_check.require(NcclDevCommConfig.gin(contexts=4, signals=8, world_barriers=4))
        with self.assertRaises(ValueError):
            ctx_check.require(NcclDevCommConfig.lsa(barriers=1, multimem=True))
        with self.assertRaises(ValueError):
            ctx_check.backend_config(gin_backends=("proxy",))
        bcfg_auto = ctx_check.backend_config(arch="sm_90a")
        self.assertIn("-DNCCL_GIN_GDAKI_ENABLE=1", bcfg_auto["cuda"]["nvcc"])
        self.assertIn("-DNCCL_GIN_PROXY_ENABLE=0", bcfg_auto["cuda"]["nvcc"])

        # Verify ctx.close() deregisters/frees owned windows BEFORE destroying dev_comm & comm,
        # and does not double-close windows that were already closed early.
        events: list[str] = []

        class _FakeLib:
            def tirx_dist_nccl_window_deregister(self, comm, win):
                events.append(f"dereg:{win.value}")
                return 0

            def tirx_dist_nccl_mem_free(self, ptr):
                events.append(f"free:{ptr.value}")
                return 0

            def tirx_dist_nccl_dev_comm_destroy(self, comm, host, gpu):
                events.append("dev_comm_destroy")
                return 0

            def tirx_dist_nccl_comm_destroy(self, comm):
                events.append("comm_destroy")
                return 0

        fake_lib = _FakeLib()
        ctx = NcclContext(
            gpu_dev_comm=0x100,
            rank=0,
            nranks=2,
            _lib=fake_lib,
            _comm_ptr=ctypes.c_void_p(0x200),
            _host_dev_comm=ctypes.c_void_p(0x300),
            _owns_comm=True,
            _owns_dev_comm=True,
        )
        w1 = NcclWindow(
            window_handle=0xA1,
            data_ptr=0xB1,
            nbytes=64,
            _lib=fake_lib,
            _comm_ptr=ctx.comm_ptr,
            _owns_memory=True,
            _owns_window=True,
            _owner_ctx=ctx,
        )
        w2 = NcclWindow(
            window_handle=0xA2,
            data_ptr=0xB2,
            nbytes=64,
            _lib=fake_lib,
            _comm_ptr=ctx.comm_ptr,
            _owns_memory=True,
            _owns_window=True,
            _owner_ctx=ctx,
        )
        ctx._windows.update({w1, w2})

        w1.close()
        self.assertNotIn(w1, ctx._windows)
        self.assertEqual(events, [f"dereg:{0xA1}", f"free:{0xB1}"])

        ctx.close()
        with self.assertRaises(NcclShimError):
            _ = ctx.device_ptr
        self.assertEqual(
            events,
            [
                f"dereg:{0xA1}",
                f"free:{0xB1}",
                f"dereg:{0xA2}",
                f"free:{0xB2}",
                "dev_comm_destroy",
                "comm_destroy",
            ],
        )

        # Verify deregister failure aborts before mem_free and raises NcclShimError.
        class _FailDeregLib(_FakeLib):
            def tirx_dist_nccl_window_deregister(self, comm, win):
                events.append(f"fail_dereg:{win.value}")
                return 3

        fail_lib = _FailDeregLib()
        w_fail = NcclWindow(
            window_handle=0xC1,
            data_ptr=0xD1,
            nbytes=64,
            _lib=fail_lib,
            _comm_ptr=ctypes.c_void_p(0x200),
            _owns_memory=True,
            _owns_window=True,
        )
        with self.assertRaises(NcclShimError):
            w_fail.close()
        self.assertFalse(w_fail.is_closed)
        self.assertNotIn(f"free:{0xD1}", events)
        # Offset bounds check on host pointer queries.
        with self.assertRaises(ValueError):
            w_fail.lsa_ptr(0, offset=-1)
        with self.assertRaises(ValueError):
            w_fail.lsa_ptr(0, offset=64)
        # Disarm before GC so __del__ stays silent.
        w_fail._owns_window = False
        w_fail._owns_memory = False
        w_fail.close()


if __name__ == "__main__":
    unittest.main()
