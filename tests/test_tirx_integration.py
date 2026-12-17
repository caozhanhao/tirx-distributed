"""Real TIRx IR and CUDA source generation, with no NVCC or device execution.

Keep eager annotations for the tirx-lite kernel.
"""

import os
import re
import sys
import unittest
from collections import Counter
from unittest import mock

if __package__:
    from ._support import D, ROOT
    from . import test_gpu_barriers as barriers
    from . import test_gpu_gin_advanced as advanced
    from . import test_gpu_gin_smoke as smoke
    from . import test_gpu_lsa_dlpack as lsa
else:
    from _support import D, ROOT
    import test_gpu_barriers as barriers
    import test_gpu_gin_advanced as advanced
    import test_gpu_gin_smoke as smoke
    import test_gpu_lsa_dlpack as lsa

from tirx_distributed.nccl import ptr

PTR = set(ptr.NCCL_PTR_OP_NAMES)
OPS = PTR | set(D.nccl.gin.NCCL_GIN_OP_NAMES) | set(D.nccl.barrier.NCCL_BARRIER_OP_NAMES)


def _helper_stem(op):
    """Map IR names to the corresponding overloaded CUDA helper families."""
    name = op[len("dist.nccl."):]
    if op in PTR:
        return name
    if name.startswith("barrier."):
        return name[len("barrier."):].replace("sync", "barrier")
    op_name = name[len("gin."):].removesuffix("_timeout")
    stem = {
        "wait_signal_meet_shadow": "wait_sig_shadow",
        "increase_signal_shadow": "inc_sig_shadow",
        "wait_request": "wait_req",
        "wait_counter": "wait_ctr",
        "read_counter": "read_ctr",
        "reset_counter": "reset_ctr",
        "wait_signal": "wait_sig",
        "read_signal": "read_sig",
        "reset_signal": "reset_sig",
    }.get(op_name, op_name)
    return "gin_" + stem + ("_timeout" if name.endswith("_timeout") else "")


def _extra_specializations(cfg):
    """Alternate segment tags are for source checks only. GPU fixtures use device memory."""
    from tvm_tirx.script import tirx as T

    @T.function
    def segments(ctx: T.Ptr("void"), dst: T.Ptr("void"), src: T.Ptr("void"),
                 sig: T.Ptr("void"), peer: T.int32, size: T.int64):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32), backend_config=cfg)
        if T.cuda.thread_idx("x") == 0:
            n = T.cast(size, "uint64")
            D.nccl.gin.put(ctx, peer, dst, 64, src, 128, n, segment="mixed",
                           remote_action="strong_va_signal_add", signal_win=sig,
                           signal_offset=192, signal_value=11, local_action="weak_counter_inc",
                           counter_id=3, given_release="block", required_release="system",
                           opt_flags="may_skip_credit_check|aggregate_requests")
            D.nccl.gin.put(ctx, peer, dst, 512, src, 256, n, segment="host_numa",
                           remote_action="strong_signal_inc", signal_id=1, opt_flags="default")
            D.nccl.gin.wait_counter(ctx, 3, 1)
            D.nccl.gin.get(ctx, peer, src, 128, dst, 64, n, segment="mixed")
            D.nccl.gin.get(ctx, peer, src, 256, dst, 512, n, segment="host_numa")
            D.nccl.gin.put_value(ctx, peer, dst, 0, T.cast(peer, "int8"))
            D.nccl.gin.put_value(ctx, peer, dst, 8, T.cast(peer, "uint8"))
            D.nccl.gin.put_value(ctx, peer, dst, 16, T.cast(peer, "int16"))
            D.nccl.gin.put_value(ctx, peer, dst, 24, T.cast(peer, "uint16"),
                                 remote_action="weak_va_signal_inc", signal_win=sig, signal_offset=64)
            D.nccl.gin.flush(ctx)
        D.nccl.barrier.sync(ctx, 0, team="world", multimem=True, fence="get|put")

    return segments


def _collision_kernel(first, second):
    from tvm_tirx.script import tirx as T

    @T.function
    def same_name(x: T.int32):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
        T.cuda.func_call("test_helper", x, first)
        T.cuda.func_call("test_helper", x, second)

    return same_name


@unittest.skipUnless(D.has_tvm_tirx(), "requires tvm_tirx")
class TestTirxIntegration(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.dict(os.environ, TVM_TIRX_COMPILE_FORCE_FALLBACK="1")
        patch.start()
        self.addCleanup(patch.stop)
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
            self.addCleanup(sys.path.remove, str(ROOT))

    def source(self, fn):
        import tvm_tirx

        target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_90a"})
        mod = tvm_tirx.compile(fn, target=target)
        return mod.mod.imports[0].inspect_source("cuda")

    def check_cuda(self, fn):
        script = fn.script()
        ir_calls = re.findall(r"\b(dist\.nccl\.[\w.]+)\(", script)
        self.assertTrue(ir_calls, script)
        self.assertLessEqual(set(ir_calls), OPS)
        src = self.source(fn)
        for header in ("#include <nccl.h>", "#include <nccl_device.h>"):
            self.assertEqual(src.count(header), 1)
            self.assertLess(src.index(header), src.index("#define uint unsigned int"))
        self.assertLess(src.index("#include <nccl.h>"), src.index("#include <nccl_device.h>"))
        helpers, sep, kernels = src.partition('extern "C" __global__')
        self.assertTrue(sep)
        definitions = re.findall(r"__device__\s+\S+\s+(tirx_dist_nccl_\w+)\(", helpers)
        calls = re.findall(r"\b(tirx_dist_nccl_\w+)\(", kernels)
        self.assertTrue(definitions)
        self.assertCountEqual(definitions, set(calls), "each called helper must be defined once")
        # Prefer the longest match, e.g. flush_async before flush, and
        # wait_sig_timeout before wait_sig. A swapped helper must fail even
        # if the number of declarations and calls is unchanged.
        stems = sorted(((_helper_stem(op), op) for op in OPS), key=lambda x: -len(x[0]))
        lowered = []
        for name in calls:
            stem = name[len("tirx_dist_nccl_"):]
            lowered.append(next((op for key, op in stems
                                 if stem == key or stem.startswith(key + "_")), name))
        self.assertCountEqual(lowered, ir_calls)
        self.assertNotIn("dist.nccl.", kernels)
        # PackArgs cannot marshal a uint64 scalar. uint64 inside helpers is fine.
        for line in kernels.splitlines():
            if "__launch_bounds__(" in line:
                self.assertNotRegex(line, r"\buint64_t\s+\w+")
        return set(ir_calls), src, Counter(calls)

    def test_nccl_ops_and_codegen_registered(self):
        import tvm_tirx
        from tvm_tirx.backend.cuda.codegen.registry import CODEGEN_REGISTRY

        before = {key: CODEGEN_REGISTRY[key] for key in OPS}
        D.nccl.gin.register_nccl_gin()
        ptr.register_nccl_ptrs()
        D.nccl.barrier.register_nccl_barriers()
        names = set(tvm_tirx.ir.Op.list_op_names())
        self.assertEqual({n for n in names if n.startswith("dist.nccl.")}, OPS)
        self.assertEqual(len(OPS), 29)
        for name in sorted(OPS):
            with self.subTest(op=name):
                self.assertIs(before[name], CODEGEN_REGISTRY[name])
                effect = tvm_tirx.ir.CallEffectKind.Pure if name in PTR else tvm_tirx.ir.CallEffectKind.Opaque
                self.assertEqual(tvm_tirx.ir.Op.get(name).get_attr("TCallEffectKind"), effect.value)

    def test_backend_config_arch_validation_and_toolchain_merge(self):
        from tvm_tirx.backend.cuda.backend_config import resolve_backend_config

        for bad in ("", "90a", "sm_bad", "compute_90", "sm_90a -rdc=true"):
            with self.subTest(arch=bad), self.assertRaisesRegex(ValueError, "arch"):
                resolve_backend_config(D.nccl.backend_config(arch=bad)["cuda"])
        cfg = D.nccl.backend_config(arch="sm_90a", extra_nvcc=("-lineinfo",), ptxas=("-v",))
        resolved = resolve_backend_config(cfg["cuda"])
        for key, value in cfg["cuda"].items():
            self.assertEqual(resolved[key], value)

    def test_script_function_contains_first_class_gin_ops(self):
        from tvm_tirx.script import tirx as T

        @T.function
        def script_gin(ctx: T.Ptr("void"), dst: T.Ptr("void"), src: T.Ptr("void"),
                       peer: T.int32, nbytes: T.int64, out: T.Tensor((2,), "int32")):
            T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
            if T.cuda.thread_idx("x") == 0:
                D.nccl.gin.put(ctx, peer, dst, 64, src, 128, T.cast(nbytes, "uint64"),
                               team="rail", sharing="cta", remote_action="strong_signal_inc", signal_id=0)
                D.nccl.gin.flush(ctx, sharing="cta")
                D.nccl.gin.wait_signal(ctx, 1, signal_id=0, sharing="cta")
                seen = D.nccl.gin.read_signal(ctx, signal_id=0)
                out[0] = T.cast(seen, "int32")
                out[1] = T.cast(seen + 1, "int32")

        names, src, calls = self.check_cuda(script_gin)
        self.assertEqual(names, {f"dist.nccl.gin.{s}" for s in ("put", "flush", "wait_signal", "read_signal")})
        self.assertEqual(calls["tirx_dist_nccl_gin_read_sig_indexed_gpu_b64_acq"], 1)
        self.assertIn("gin_put_rail_thread_cta_strong_signal_inc", src)

    def test_real_codegen_deduplicates_or_rejects_conflicting_helpers(self):
        helper = D.common.CudaHelper("test_helper", "(int x)", "  (void)x;")
        src = self.source(_collision_kernel(helper.source_code, helper.source_code))
        self.assertEqual(src.count(helper.source_code.strip()), 1)
        self.assertEqual(src.count("test_helper("), 3)
        for signature, body in (("(int x)", "  (void)(x+1);"), ("(long x)", helper.body)):
            other = D.common.CudaHelper("test_helper", signature, body)
            with self.subTest(signature=signature):
                fn = _collision_kernel(helper.source_code, other.source_code)
                with self.assertRaisesRegex(Exception, "test_helper.*different code"):
                    self.source(fn)

    def test_gpu_corpus_emits_every_registered_operation(self):
        # Compile exactly what torchrun launches, including the LSA=2 and LSA=3
        # specializations. Also compile alternate segments without executing them.
        sources = []
        for backend in ("gdaki", "proxy"):
            cfg = D.nccl.backend_config(arch="sm_90a", gin_backends=(backend,))
            cases = [
                (smoke.indexed_kernel, ()), (smoke.epoch_kernel, ()), (smoke.signal_kernel, ()),
                (advanced.va_kernel, ()), (advanced.values_kernel, ()), (advanced.async_kernel, ()),
                (advanced.batch_kernel, ()), (advanced.two_context_kernel, ()),
                (advanced.all_context_fence_kernel, ()),
                (barriers.fence_kernel, ()), (barriers.pull_kernel, ()), (barriers.rail_kernel, ()),
                *((barriers.hybrid_kernel, (team,)) for team in ("world", "rail", "lsa")),
                (lsa.local_kernel, ()), (lsa.lsa_kernel, (2,)), (lsa.lsa_kernel, (3,)),
                (lsa.multicast_kernel, ()), (_extra_specializations, ()),
            ]
            backend_ops = set()
            for build, args in cases:
                with self.subTest(backend=backend, kernel=build.__name__, args=args):
                    if build is _extra_specializations:
                        self.assertEqual(backend_ops, OPS, "the GPU kernels alone must cover all ops")
                    names, src, calls = self.check_cuda(build(cfg, *args))
                    backend_ops.update(names)
                    sources.append(src)
                    if build is advanced.async_kernel:
                        self.assertEqual(calls["tirx_dist_nccl_gin_flush_async_world_thread_gpu_def"], 2)
                        self.assertIn("uint64_t req_ptr[2]", src)
                    if build is barriers.fence_kernel:
                        self.assertNotIn("gin.flush(", src)
                        self.assertNotIn("gin.waitSignal(", src)
                        for level in ("None", "Put", "Get"):
                            self.assertIn("ncclGinFenceLevel::" + level, src)
                    if build is _extra_specializations:
                        self.assertIn("ncclGin_SegmentMixed{}", src)
                        self.assertIn("ncclGin_SegmentHostNuma{}", src)
                        self.assertRegex(src, r"gin_get_world_thread_gpu_def_mix\(ctx, peer, src, [^,]+, dst,")
                        self.assertIn("ncclGin_WeakCounterInc", src)
                        self.assertIn("ncclGin_StrongVASignalAdd", src)
                    if build is lsa.multicast_kernel:
                        self.assertIn("multimem.ld_reduce.relaxed.sys.global.add.v4.f32", src)
                        self.assertIn("multimem.st.relaxed.sys.global.v4.f32", src)
            self.assertEqual(backend_ops, OPS)
        combined = "\n".join(sources)
        for dtype in D.nccl.gin.spec.PUT_VALUE_DTYPE_TO_C:
            self.assertIn(f"gin_put_value_{dtype}_", combined)
        for action in D.nccl.gin.spec.REMOTE_ACTION_KINDS:
            self.assertIn(f"_{action}_", combined)
        for fragment in ("ncclGinAllContexts(comm)", "ncclGinOptFlagsAggregateRequests",
                         "ncclGinOptFlagsMaySkipCreditCheck", "gin_wait_sig_timeout_va_",
                         "gin_reset_sig_va_", "gin_read_sig_va_", "gin.waitSignalMeetShadow("):
            self.assertIn(fragment, combined)

    def test_all_script_example_kernels_build_and_emit_cuda_source(self):
        from examples.mooncake.allreduce_elastic import build_kernel as mc_allreduce_elastic
        from examples.mooncake.alltoall import build_kernel as mc_alltoall
        from examples.mooncake.moe_ep_elastic import build_kernel as mc_moe_ep_elastic
        from examples.nccl.allreduce_rmsnorm_multimem import build_kernel as rmsnorm
        from examples.nccl.alltoall_hybrid import build_kernel as hybrid

        _, src, _ = self.check_cuda(rmsnorm(hidden_size=256, num_ctas=2, block_size=64))
        self.assertIn("multimem.ld_reduce.relaxed.sys.global.add.v4.f32", src)
        self.assertIn("multimem.st.relaxed.sys.global.v4.f32", src)
        _, src, _ = self.check_cuda(hybrid(num_ctas=2, block_size=64))
        self.assertIn("gin.put(", src)
        self.assertIn("gin.waitSignal(", src)
        self.assertIn("ncclBarrierSession<", src)

        for label, fn in (
            ("mc_alltoall", mc_alltoall()),
            ("mc_allreduce_elastic", mc_allreduce_elastic()),
            *zip(("mc_ep_dispatch", "mc_ep_combine"), mc_moe_ep_elastic()),
        ):
            with self.subTest(kernel=label):
                mc_src = self.source(fn)
                self.assertIn("#include <device_comm/mooncake_pg_device.cuh>", mc_src)
                self.assertIn("tirx_dist_mc_put_sync_", mc_src)
                self.assertIn("tirx_dist_mc_wait_signal(", mc_src)
                self.assertNotIn("dist.mooncake.", mc_src)

    def test_script_example_shape_guards(self):
        from examples.nccl.allreduce_rmsnorm_multimem import build_kernel

        for kw in (dict(hidden_size=0), dict(hidden_size=65), dict(hidden_size=16384),
                   dict(block_size=16), dict(block_size=96), dict(block_size=2048)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                build_kernel(**kw)

    def check_txl(self, kernel):
        from tirx_kernels.tirx_lite.low_level_ir import check_low_level_ir

        report = check_low_level_ir(kernel.func)
        self.assertTrue(report.ok, report.summary())
        return self.check_cuda(kernel.func)

    def test_txl_kernel_passes_low_level_ir_contract(self):
        try:
            import tirx_kernels.tirx_lite as txl
        except ImportError:
            self.skipTest("tirx_kernels not installed")

        @txl.kernel()
        def txl_gin_kernel(ctx: txl.Ptr("void"), win: txl.Ptr("void"), peer: "int32", nbytes: "int64"):
            txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
            with txl.if_(txl.thread_id() == 0), txl.then_():
                D.nccl.gin.put(ctx, peer, win, 0, win, 0, txl.cast(nbytes, "uint64"),
                               team="rail", sharing="cta", remote_action="strong_signal_inc", signal_id=0)
                D.nccl.gin.flush(ctx, sharing="cta")

        _, src, _ = self.check_txl(txl_gin_kernel)
        self.assertIn("ncclTeamRail(comm)", src)
        self.assertIn("gin.flush(", src)

    def test_txl_example_kernel_traces_and_passes_low_level_ir(self):
        try:
            import tirx_kernels.tirx_lite  # noqa: F401
        except ImportError:
            self.skipTest("tirx_kernels not installed")
        from examples.nccl.allreduce_lsa_txl import build_kernel

        for n in (2, 3):
            with self.subTest(lsa_size=n):
                _, src, calls = self.check_txl(build_kernel(lsa_size=n, num_ctas=2, block_size=64))
                self.assertEqual(calls["tirx_dist_nccl_get_lsa_ptr"], n - 1)
                self.assertIn("ld.global.v4.f32", src)
                self.assertIn("st.global.v4.f32", src)
        for key in ("lsa_size", "num_ctas", "block_size"):
            with self.assertRaises(ValueError):
                build_kernel(**{key: 0})


if __name__ == "__main__":
    unittest.main()
