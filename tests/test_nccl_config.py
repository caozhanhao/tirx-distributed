"""Static backend flags, toolkit selection, and the NCCL requirements ABI."""

import itertools
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

if __package__:
    from ._support import D
else:
    from _support import D

from tirx_distributed.nccl import config, runtime

Config = D.nccl.NcclDevCommConfig


class TestRequirements(unittest.TestCase):
    def test_presets_and_c_struct_field_order(self):
        self.assertEqual(Config.gin(), Config())
        lsa = Config.lsa(barriers=7, multimem=True)
        self.assertEqual(lsa, Config(lsa_multimem=True, lsa_barrier_count=7,
                                    gin_connection_type="none", gin_type="none",
                                    gin_context_count=0, gin_signal_count=0, gin_counter_count=0))
        # Hybrid is configured on the GIN preset.
        cfg = Config.gin(contexts=2, signals=3, counters=4, rail_barriers=5,
                         world_barriers=6, hybrid_barriers=7, lsa_barriers=8,
                         lsa_multimem=True, gin_type="proxy", gin_exclusive_contexts=True,
                         gin_queue_depth=256, gin_strong_signals_required=False,
                         gin_va_signals_required=True, gin_custom_stride=9)
        c = cfg.to_c_struct()
        self.assertEqual([getattr(c, name) for name, _ in c._fields_],
                         [1, 7, 8, 5, 6, 0, 2, 3, 4, 1, 1, 256, 2, 0, 1, 9])
        self.assertEqual(Config(gin_force_enable=True).to_c_struct().gin_force_enable, 1)

    def test_all_backend_and_connection_ids(self):
        for name, n in dict(none=0, auto=0, proxy=2, gdaki=3, gpi=4, efa_gda=5).items():
            self.assertEqual(Config.gin(gin_type=name).to_c_struct().gin_type, n)
        for n, name in enumerate(("none", "full", "rail", "custom_stride")):
            cfg = Config.lsa() if n == 0 else Config.gin(connection_type=name)
            self.assertEqual(cfg.to_c_struct().gin_connection_type, n)

    def test_all_count_and_stride_boundaries(self):
        for field in ("barrier_count", "lsa_barrier_count", "rail_gin_barrier_count",
                      "world_gin_barrier_count", "gin_signal_count", "gin_context_count",
                      "gin_counter_count", "gin_queue_depth", "gin_custom_stride"):
            low = int(field == "gin_custom_stride")
            for value in (low, 2**31 - 1):
                c = Config(**{field: value}).to_c_struct()
                self.assertEqual(getattr(c, field), value)
            for bad in (None, True, False, "2", 1.5, -1, low - 1, 2**31):
                with self.subTest(field=field, bad=bad), self.assertRaisesRegex(ValueError, field):
                    Config(**{field: bad})

    def test_invalid_resource_combinations(self):
        for key in ("gin_type", "gin_connection_type"):
            for val in ("", "bogus", "GDAKI", None, 1):
                with self.subTest(key=key, val=val), self.assertRaisesRegex(ValueError, key):
                    Config(**{key: val})
        for conn in ("rail", "none", "custom_stride"):
            with self.assertRaisesRegex(ValueError, "gin_force_enable"):
                Config(gin_force_enable=True, gin_connection_type=conn)
        with self.assertRaisesRegex(ValueError, "world_gin_barrier_count"):
            Config.gin(connection_type="rail", world_barriers=1)
        for key in ("gin_context_count", "gin_signal_count", "gin_counter_count",
                    "world_gin_barrier_count", "rail_gin_barrier_count", "barrier_count"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "GIN resources"):
                replace(Config.lsa(), **{key: 1})

    def test_backend_flags_exact_order_all_nonempty_subsets(self):
        backends = ("gdaki", "proxy", "gpi", "efa_gda")
        for length in range(1, 5):
            for enabled in itertools.combinations(backends, length):
                with self.subTest(enabled=enabled):
                    cfg = config.backend_config(
                        arch="sm_90a", nccl_include="/custom headers", std="c++20",
                        gin_backends=iter((*enabled, enabled[0])), fast_math=False,
                        extra_nvcc=("-lineinfo", "-O3"), ptxas=["-v", 42],
                    )
                    flags = [f"-DNCCL_GIN_{b.upper()}_ENABLE={int(b in enabled)}" for b in backends]
                    self.assertEqual(cfg, {"cuda": {
                        "compiler": "nvcc", "arch": "sm_90a", "ptxas": ["-v", "42"],
                        "nvcc": ["--std=c++20", "-I/custom headers", *flags, "-lineinfo", "-O3"],
                    }})
        with mock.patch.object(config, "discover_nccl_paths", return_value=(None, None)):
            self.assertEqual(config.backend_config(gin_backends=None), {"cuda": {
                "compiler": "nvcc", "nvcc": ["--std=c++17", "--use_fast_math"],
            }})
        for bad in ([], iter(()), "proxy", ("gdaki", "unknown"), ("",), (None,)):
            with self.assertRaises(ValueError):
                config.backend_config(gin_backends=bad)

    def test_arch_is_forwarded_to_toolchain(self):
        # The binding performs no SM whitelist check, even on a malformed string.
        for arch in ("sm_90a", "sm_100a", "not-an-sm"):
            self.assertEqual(config.backend_config(arch=arch)["cuda"]["arch"], arch)


class TestToolkitDiscovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = mock.patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def tree(self, name, subdir="lib"):
        root = self.root / name
        inc, lib = root / "include", root / subdir
        (inc / "nccl_device").mkdir(parents=True)
        lib.mkdir(parents=True)
        for h in ("nccl.h", "nccl_device.h", "nccl_device/host.h", "cuda_runtime.h"):
            (inc / h).touch()
        (lib / "libnccl.so.2").touch()
        (lib / "libcudart.so.13").touch()
        return inc, lib

    def test_env_precedence_explicit_override_and_sibling(self):
        first = self.tree("first")
        second = self.tree("second", "lib64")
        os.environ.update(NCCL_HOME=str(first[0].parent), CUDA_HOME=str(first[0].parent),
                          CUDA_PATH=str(second[0].parent))
        self.assertEqual(config.discover_nccl_paths(), first)
        self.assertEqual(config.discover_cuda_paths(), first)
        for discover in (config.discover_nccl_paths, config.discover_cuda_paths):
            self.assertEqual(discover(explicit_include=second[0]), second)
            self.assertEqual(discover(explicit_lib_dir=second[1]), second)
        del os.environ["CUDA_HOME"]
        self.assertEqual(config.discover_cuda_paths(), second)
        os.environ.update(NCCL_INCLUDE_DIR=str(second[0]), NCCL_LIB_DIR=str(second[1]))
        self.assertEqual(config.discover_nccl_paths(), second)
        self.assertEqual(config.discover_nccl_paths(*first), first)
        self.assertEqual(config._dedupe_paths([*first, *first, *second]), [*first, *second])

    def test_reject_incomplete_environment_and_autodiscovery(self):
        for i, missing in enumerate(("nccl.h", "nccl_device.h", "nccl_device/host.h")):
            inc, lib = self.tree(str(i))
            (inc / missing).unlink()
            os.environ.update(NCCL_INCLUDE_DIR=str(inc), NCCL_LIB_DIR=str(lib))
            with mock.patch.object(config, "_candidate_nccl_roots", return_value=[inc.parent]):
                self.assertEqual(config.discover_nccl_paths(), (None, lib))
        with mock.patch.object(config, "_candidate_cuda_roots", return_value=[]):
            self.assertEqual(config.discover_cuda_paths("missing-inc", "missing-lib"), (None, None))

    def test_prefer_paired_then_split_multiarch_prefixes(self):
        inc, _ = self.tree("a")
        _, lib = self.tree("b", "lib/aarch64-linux-gnu")
        complete = self.tree("c", "lib/x86_64-linux-gnu")
        for path in (self.root / "a/lib").iterdir():
            path.unlink()
        for h in ("nccl_device.h", "cuda_runtime.h"):
            (self.root / "b/include" / h).unlink()
        roots = [self.root / x for x in "abc"]
        for kind in ("cuda", "nccl"):
            discover = getattr(config, f"discover_{kind}_paths")
            with mock.patch.object(config, f"_candidate_{kind}_roots", return_value=roots):
                self.assertEqual(discover(), complete)
            with mock.patch.object(config, f"_candidate_{kind}_roots", return_value=roots[:2]):
                self.assertEqual(discover(), (inc, lib))
            with mock.patch.object(config, f"_candidate_{kind}_roots", return_value=[]):
                self.assertEqual(discover(), (None, None))

    def test_link_flag_preference_and_runtime_shim_command(self):
        inc, lib = self.tree("nccl")
        cuda_inc, cuda_lib = self.tree("cuda", "lib64")
        cmd = runtime.build_shim_command(output_path=self.root / "out.so", cxx="test++",
                                         nccl_include=inc, cuda_include=cuda_inc)
        self.assertEqual(cmd[-8:], [f"-I{inc}", f"-I{cuda_inc}", f"-L{lib}", f"-Wl,-rpath,{lib}",
                                   f"-L{cuda_lib}", f"-Wl,-rpath,{cuda_lib}",
                                   "-l:libnccl.so.2", "-l:libcudart.so.13"])
        for name, versions, flag in (("nccl", ("2.32.7", "2"), config.nccl_link_flag),
                                     ("cudart", ("12.2.0", "12", "13"), config.cudart_link_flag)):
            path = self.root / name / "other"
            path.mkdir(parents=True)
            for missing in (None, self.root / "missing", path):
                self.assertEqual(flag(missing), f"-l{name}")
            for version in versions:
                soname = f"lib{name}.so.{version}"
                (path / soname).touch()
                self.assertEqual(flag(path), "-l:" + soname)
            (path / f"lib{name}.so").touch()
            self.assertEqual(flag(path), f"-l{name}")
