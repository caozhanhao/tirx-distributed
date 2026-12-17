"""Pure IR conversion, CUDA lowering hooks and the host library cache."""

import ctypes
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import permutations
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest import mock

if __package__:
    from ._support import CXX, D
else:
    from _support import CXX, D

from tirx_distributed.common import cuda_codegen as cg
from tirx_distributed.common import ir, shim
from tirx_distributed.nccl.config import NCCL_DEVICE_HEADER_TAG


class TestIR(unittest.TestCase):
    def test_every_cpp_spelling_and_qualified_indirection(self):
        spellings = {
            "void": "void", "bool": "bool", "int8": "int8_t|signed char",
            "uint8": "uint8_t|unsigned char", "int16": "int16_t|short|signed short",
            "uint16": "uint16_t|unsigned short", "int32": "int32_t|int|signed int",
            "uint32": "uint32_t|unsigned int|unsigned",
            "int64": "int64_t|long long|signed long long|intptr_t|ptrdiff_t",
            "uint64": "uint64_t|unsigned long long|size_t|uintptr_t",
            "float16": "half|__half", "bfloat16": "nv_bfloat16|__nv_bfloat16",
            "float32": "float", "float64": "double", "float32x2": "float2",
            "float32x4": "float4", "int32x2": "int2", "int32x4": "int4",
            "uint32x2": "uint2", "uint32x4": "uint4", "uint64x2": "ulonglong2",
        }
        aliases = {s: ty for ty, group in spellings.items() for s in group.split("|")}
        self.assertEqual(aliases, ir._CPP_TO_TIRX_DTYPE)
        for base, ty in list(aliases.items()) + [(t, t) for t in (*spellings, "float32x8", "Foo")]:
            spaced = base.replace(" ", " \t ")
            for depth, raw in enumerate((
                f" const {spaced} volatile ", f"{base}*__restrict__",
                f"volatile {base}*const *restrict", f"const {base} **volatile * const",
            )):
                with self.subTest(raw=raw):
                    self.assertEqual(ir.parse_type_str(raw), (ty, depth))

    def test_invalid_types(self):
        for raw in (None, 0, True, b"int", [], "", " \t", "**", "const", "volatile *",
                    "restrict const", "*unsigned", "x * y", "int *const p", "int** p*"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                ir.parse_type_str(raw)

    def test_get_attr_scalar_unwrap_and_missing(self):
        wrapped = SimpleNamespace(value=0)
        for attrs in ({"x": wrapped}, SimpleNamespace(x=wrapped),
                      SimpleNamespace(get={"x": wrapped}.get)):
            self.assertEqual(ir.get_attr(attrs, "x", 9), 0)
            self.assertEqual(ir.get_attr(attrs, "y", 9), 9)
        self.assertIs(ir.get_attr(None, "x", wrapped), wrapped)
        for val in ("", 1, 2.5, False, None, object()):
            self.assertIs(ir.get_attr({"x": val}, "x", 9), val)

    def test_optional_import_failure_even_with_real_modules_preloaded(self):
        for missing in ("tvm_tirx", "tvm_ffi"):
            modules = {"tvm_tirx": object(), "tvm_ffi": object(), missing: None}
            with mock.patch.dict(sys.modules, modules):
                self.assertFalse(ir.has_tvm_tirx())
                self.assertFalse(ir.is_tir_expr(12))
                with self.assertRaisesRegex(ImportError, "Offline CUDA") as caught:
                    ir.require_tvm_tirx()
                self.assertIsInstance(caught.exception.__cause__, ImportError)

    def test_ir_bridge_with_fake_runtime(self):
        class Expr:
            pass

        api = SimpleNamespace(Expr=Expr, const=lambda x, t: (x, t),
                              PrimType=str, PtrType=lambda ty, scope: (ty, scope))
        tvm, ffi = SimpleNamespace(ir=api), object()
        with mock.patch.dict(sys.modules, {"tvm_tirx": tvm, "tvm_ffi": ffi}):
            self.assertTrue(ir.has_tvm_tirx())
            self.assertEqual(ir.require_tvm_tirx(), (tvm, ffi))
            expr = Expr()
            self.assertTrue(ir.is_tir_expr(expr))
            self.assertFalse(ir.is_tir_expr(1))
            self.assertIs(ir.to_tir_expr(expr, "float32"), expr)
            self.assertEqual(ir.to_tir_expr(42, "uint32"), (42, "uint32"))
            self.assertEqual(ir.to_tirx_type("const half **", scope="shared"),
                             (("float16", "shared"), "shared"))


class TestCudaBridge(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.patch = stack.enter_context
        self.patch(mock.patch.dict(cg._CUSTOM_HEADER_TAGS))
        self.patch(mock.patch.object(cg, "has_tvm_tirx", return_value=False))

    def test_composition_priority_ties_missing_and_duplicates(self):
        for tag, position, priority in (("z", "top", -1), ("b", "top", 2),
                                        ("a", "top", 2), ("last", "bottom", -5)):
            for _ in range(2):
                cg.register_cuda_header_tag(tag, f"\n<{tag}>\n", position=position, priority=priority)
        base = "#define uint unsigned int"
        expected = ("<z>\n#include <nccl.h>\n#include <nccl_device.h>\n<a>\n<b>\n"
                    + base + "\n<last>\n")
        for order in permutations(("a", "b", "z", "last", NCCL_DEVICE_HEADER_TAG)):
            tags = iter((*order, "unknown", *order))
            self.assertEqual(cg.build_cuda_header(tags, base), expected)
        self.assertEqual(cg.build_cuda_header(["unknown"], base), base)

    def test_header_conflicts_do_not_replace_original(self):
        cg.register_cuda_header_tag("x", "a")
        for snippet, position, priority in (("b", "top", 0), ("a", "bottom", 0), ("a", "top", 1)):
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                cg.register_cuda_header_tag("x", snippet, position=position, priority=priority)
        with self.assertRaisesRegex(ValueError, "position"):
            cg.register_cuda_header_tag("y", "b", position="middle")
        self.assertEqual(cg.build_cuda_header(["x", "y"], "base"), "a\nbase")

    def test_forwarding_projection_permutation_and_empty_operands(self):
        func = mock.Mock(return_value=object())
        self.patch(mock.patch.dict(sys.modules, {
            "tvm_tirx.backend.cuda.op": SimpleNamespace(func_call=func),
        }))
        self.patch(mock.patch.object(cg, "require_tvm_tirx"))
        self.patch(mock.patch.object(cg, "to_tirx_type", side_effect=lambda x: "ty:" + x))
        args = [10, 20, 30]
        for indices, expected in ((None, args), ((), []), ((1,), [20]), ((2, 0, 2), [30, 10, 30])):
            helper = cg.CudaHelper("f", "(int i)", "  return i;", "int", ("x", "y"), indices)
            call, tags = cg.emit_func_call(helper, args)
            self.assertIs(call, func.return_value)
            self.assertEqual(tags, ["x", "y"])
            self.assertEqual(helper.source_code,
                             "\n__forceinline__ __device__ int f(int i) {\n  return i;\n}\n")
            func.assert_called_once_with("f", *expected, helper.source_code, ty="ty:int")
            func.reset_mock()
        with self.assertRaises(IndexError):
            cg.emit_func_call(cg.CudaHelper("f", "()", "", arg_indices=(3,)), args)
        func.assert_not_called()
        self.assertEqual(args, [10, 20, 30])

    def test_registry_verbatim_name_and_isolated_argument_list(self):
        registry = {}
        self.patch(mock.patch.dict(sys.modules, {
            "tvm_tirx.backend.cuda.codegen.registry": SimpleNamespace(CODEGEN_REGISTRY=registry)
        }))
        self.patch(mock.patch.object(cg, "require_tvm_tirx"))
        self.patch(mock.patch.object(cg, "install_cuda_header_hook"))

        def lower(args, attrs):
            return (args.pop(), attrs), ("header",)

        cg.register_cuda_codegen("dist.lib.send", lower)
        original = [42]
        self.assertEqual(list(registry), ["dist.lib.send"])
        self.assertEqual(registry["dist.lib.send"](original, 7), ((42, 7), ["header"]))
        self.assertEqual(original, [42])


class TestHostShim(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "example with spaces.cpp"
        self.src.write_text('extern "C" int answer() { return ANSWER; }')
        self.options = dict(name="tiny", source_path=self.src, cache_dir=self.root)
        loaded = mock.patch.object(shim, "_LOADED_LIBS", {})
        self.addCleanup(loaded.stop)
        loaded.start()

    def test_pointer_conversions(self):
        limit = 1 << (8 * ctypes.sizeof(ctypes.c_void_p))
        for convert in (shim.as_ptr_int, shim.as_void_p):
            for x in (False, True, None, "0", 1.2):
                with self.assertRaises(TypeError):
                    convert(x)
            for x in (-1, limit, limit + 1):
                with self.assertRaises(ValueError):
                    convert(x)
            self.assertEqual(shim.as_ptr_int(convert(limit - 1)), limit - 1)
        self.assertEqual(shim.as_ptr_int(ctypes.c_void_p()), 0)
        p = ctypes.c_void_p(2**40 + 9)
        self.assertIs(shim.as_void_p(p), p)
        self.assertEqual(shim.as_ptr_int(p), p.value)

    def test_command_order_and_environment_precedence(self):
        with mock.patch.dict(os.environ, {"CXX": "custom++", "TIRX_DISTRIBUTED_CACHE_DIR": "env"}):
            self.assertEqual(shim.default_cache_dir(), Path("env"))
            self.assertEqual(shim.default_cache_dir(self.root), self.root)
            opts = dict(source_path=self.src, output_path="out.so", include_dirs=["a b", "c"],
                        lib_dirs=["d", "e"], libs=["foo", "-l:bar.so.2"], std="c++20",
                        extra_flags=["-DTEST", "-pthread"])
            self.assertEqual(shim.build_cpp_shim_command(**opts), [
                "custom++", "-O2", "-shared", "-fPIC", "-std=c++20", str(self.src),
                "-o", "out.so", "-DTEST", "-pthread", "-Ia b", "-Ic", "-Ld",
                "-Wl,-rpath,d", "-Le", "-Wl,-rpath,e", "-lfoo", "-l:bar.so.2",
            ])
            self.assertEqual(shim.build_cpp_shim_command(cxx="other", **opts)[0], "other")

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_compiler_fallback_order(self):
        opts = dict(source_path=self.src, output_path="out.so")
        with mock.patch.object(shim.shutil, "which", return_value="/bin/g++") as which:
            self.assertEqual(shim.build_cpp_shim_command(**opts)[0], "/bin/g++")
            which.assert_called_once_with("g++")
        with mock.patch.object(shim.shutil, "which", side_effect=[None, "/bin/clang++"]) as which:
            self.assertEqual(shim.build_cpp_shim_command(**opts)[0], "/bin/clang++")
            self.assertEqual(which.call_args_list, [mock.call("g++"), mock.call("clang++")])

    def test_compiler_source_link_and_environment_fingerprints(self):
        compiler = self.root / "mock++"
        compiler.write_text("version one")

        def key(*flags, env="one"):
            # Caller-supplied environment inputs use extra_fingerprint.
            return shim.compute_shim_cache_key(
                self.src, [str(compiler), *flags], include_dirs=[self.root],
                lib_dirs=[self.root], extra_fingerprint=[f"SDK={env}"],
            )

        first = key()
        self.assertRegex(first, r"^[a-f0-9]{16}$")
        self.assertEqual(first, key())
        self.assertEqual(len({first, key(env="two"), key("-O3"), key("-lfoo"),
                              key("-la", "-lb"), key("-lb", "-la")}), 6)
        for path in (compiler, self.src, *(self.root / name for name in (
                *shim._TRACKED_DEPENDENCY_HEADERS, "libnccl.so", "libnccl.so.2", "libnccl.so.2.32.7",
                "libcudart.so", "libcudart.so.12", "libcudart.so.13"))):
            path.parent.mkdir(parents=True, exist_ok=True)
            before = key()
            with path.open("ab") as f:
                f.write(b"changed")
            self.assertNotEqual(before, key(), str(path))

    def test_missing_compiler_leaves_no_partial_artifacts(self):
        with self.assertRaisesRegex(shim.ShimBuildError, "invoke C.*compiler") as caught:
            shim.compile_and_load_shim(**self.options, cxx=str(self.root / "absent"))
        self.assertIsInstance(caught.exception.__cause__, OSError)
        self.assertEqual(list(self.root.rglob("*.so")), [])
        self.assertEqual(shim._LOADED_LIBS, {})

    def test_build_and_load_failures_are_not_cached(self):
        proc = subprocess.CompletedProcess([], 1, stderr="bad flag")
        with mock.patch.object(shim.subprocess, "run", return_value=proc):
            with self.assertRaisesRegex(shim.ShimBuildError, "bad flag"):
                shim.compile_and_load_shim(**self.options)
            self.assertEqual(list(self.root.rglob("*.so")), [])
            proc.returncode = 0
            with mock.patch.object(ctypes, "CDLL", side_effect=OSError("broken")):
                with self.assertRaisesRegex(shim.ShimBuildError, "dlopen failed: broken"):
                    shim.compile_and_load_shim(**self.options)
        self.assertFalse(shim._LOADED_LIBS)

    @unittest.skipUnless(CXX, "requires g++ or clang++")
    def test_native_concurrent_first_load_disk_reuse_and_rebuild(self):
        start = Barrier(8, timeout=30)
        bind = mock.Mock(side_effect=lambda lib: lib)

        def load(n):
            return shim.compile_and_load_shim(
                **self.options, cxx=CXX, extra_flags=[f"-DANSWER={n}"], bind_fn=bind,
            )

        def worker(i):
            start.wait()
            return load(42)

        with mock.patch.object(shim.subprocess, "run", wraps=subprocess.run) as run:
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(worker, range(8)))
            self.assertTrue(all(lib is results[0] for lib in results))
            self.assertEqual(results[0].answer(), 42)
            self.assertEqual(list(shim._LOADED_LIBS.values()), [results[0]])
            bind.assert_called_once()
            shim._LOADED_LIBS.clear()
            self.assertEqual(load(42).answer(), 42)
            run.assert_called_once()
            self.assertEqual(load(17).answer(), 17)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(len(list(self.root.rglob("libtiny.so"))), 2)
