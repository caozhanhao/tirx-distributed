"""CPU-only regression checks for torchrun fixture lifetime and launch conventions."""

import ast
import os
import sys
import types
import unittest
from contextlib import ExitStack, contextmanager
from unittest import mock

if __package__:
    from . import _gpu_utils as gpu
    from ._support import ROOT
else:
    import _gpu_utils as gpu
    from _support import ROOT


class TestKernelContracts(unittest.TestCase):
    def test_kernel_scalar_arguments_are_packable(self):
        found = 0
        for file in (ROOT / "tests").glob("test_gpu_*.py"):
            for fn in ast.walk(ast.parse(file.read_text())):
                if not isinstance(fn, ast.FunctionDef):
                    continue
                if "T.function" not in [ast.unparse(d) for d in fn.decorator_list]:
                    continue
                found += 1
                for arg in fn.args.args:
                    annotation = arg.annotation
                    if isinstance(annotation, ast.Call):
                        spelling = ast.unparse(annotation.func)
                    else:
                        spelling = ast.unparse(annotation)
                    self.assertIn(spelling, ("T.Tensor", "T.Ptr", "T.int32", "T.int64"),
                                  f"{file.name}:{arg.lineno} {fn.name}({arg.arg})")
        self.assertGreater(found, 0)


class TestDistributedFixture(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.torch = types.ModuleType("torch")
        self.torch.cuda = mock.Mock()
        self.torch.cuda.get_device_capability.return_value = (9, 0)
        self.dist = self.torch.distributed = mock.Mock()
        self.dist.get_rank.return_value = 2
        self.dist.get_world_size.return_value = 3
        self.dist.is_initialized.return_value = False
        self.dist.init_process_group.side_effect = self.initialize
        self.tvm = types.ModuleType("tvm_tirx")
        self.ffi = types.ModuleType("tvm_ffi")
        stack.enter_context(mock.patch.dict(sys.modules, {
            "torch": self.torch, "torch.distributed": self.dist,
            "tvm_ffi": self.ffi, "tvm_tirx": self.tvm,
        }))
        stack.enter_context(mock.patch.dict(os.environ, {
            "LOCAL_RANK": "1", "WORLD_SIZE": "3", "TIRX_DISTRIBUTED_GIN_TYPE": "proxy"}))
        # Capture only our helper's exit callback, leaving CPython's registry alone.
        self.exit = stack.enter_context(mock.patch.object(gpu, "atexit"))

    def initialize(self, **kwargs):
        self.dist.is_initialized.return_value = True

    def case_class(self):
        class Fixture(gpu.GpuCase):
            pass

        Fixture.setUpClass()
        return Fixture

    def test_shared_group_initialized_once_across_classes_and_destroyed_at_exit(self):
        first = self.case_class()
        first.tearDownClass()
        second = self.case_class()
        second.tearDownClass()
        for cls in (first, second):
            self.assertEqual((cls.peer, cls.prev, cls.rank), (0, 1, 2))
            self.assertEqual((cls.gin_type, cls.arch), ("proxy", "sm_90a"))
        self.torch.cuda.set_device.assert_called_with(1)
        self.dist.init_process_group.assert_called_once()
        self.assertEqual(self.dist.init_process_group.call_args.kwargs["backend"], "gloo")
        self.dist.destroy_process_group.assert_not_called()
        self.exit.register.assert_called_once()
        callback, *args = self.exit.register.call_args.args
        callback(*args)
        self.dist.destroy_process_group.assert_called_once_with()

    def test_examples_bind_before_group_init_and_destroy_on_error(self):
        with mock.patch.object(sys, "path", [str(ROOT), *sys.path]):
            from examples._common import torch_dist

        events = []
        self.torch.cuda.set_device.side_effect = lambda device: events.append(device)
        self.dist.init_process_group.side_effect = lambda backend: events.append(backend)
        self.dist.destroy_process_group.side_effect = lambda: events.append("destroy")
        with self.assertRaisesRegex(RuntimeError, "launch"):
            with torch_dist() as group:
                self.assertEqual(group, (2, 3, self.dist.group.WORLD))
                raise RuntimeError("launch")
        self.assertEqual(events, [1, "nccl", "destroy"])
        self.torch.cuda.is_available.return_value = False
        with torch_dist(backend="gloo"):
            pass
        self.torch.cuda.set_device.assert_called_once_with(1)

    def test_external_group_and_replaced_group_are_never_destroyed(self):
        self.dist.is_initialized.return_value = True
        self.dist.get_world_size.return_value = 2
        self.dist.get_rank.return_value = 0
        cls = self.case_class()
        self.assertEqual((cls.peer, cls.prev), (1, 1))
        self.exit.register.assert_not_called()
        self.dist.init_process_group.assert_not_called()
        old = self.dist.group.WORLD
        self.dist.group.WORLD = object()
        gpu._destroy_owned_group(self.dist, old)
        self.dist.destroy_process_group.assert_not_called()

    def test_single_rank_and_collective_skip(self):
        self.dist.is_initialized.return_value = True
        self.dist.get_world_size.return_value = 1
        with self.assertRaises(unittest.SkipTest):
            self.case_class()
        self.dist.get_world_size.return_value = 3
        case = self.case_class()()
        self.dist.all_gather_object.side_effect = lambda out, flag: out.__setitem__(
            slice(None), [True, False, flag])
        with self.assertRaisesRegex(unittest.SkipTest, "multimem"):
            case.require_all(True, "multimem")
        self.tvm.compile = mock.Mock(return_value=object())
        with self.assertRaisesRegex(AssertionError, "peer failed"):
            case.compile("kernel")
        self.tvm.compile.side_effect = RuntimeError("NVCC failed")
        with self.assertRaisesRegex(RuntimeError, "NVCC failed"):
            case.compile("kernel")
        self.assertIs(self.dist.all_gather_object.call_args.args[1], False)

    def test_stream_is_current_and_launch_order_is_serialized(self):
        case = self.case_class()()
        events = []

        @contextmanager
        def use_stream(stream):
            self.assertIs(stream, self.torch.cuda.stream.return_value)
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

        self.ffi.use_torch_stream = use_stream
        self.torch.cuda.synchronize.side_effect = lambda: events.append("sync")
        self.dist.barrier.side_effect = lambda: events.append("barrier")
        case.launch_sequence((events.append, ("put",)), (events.append, ("fence",)))
        self.torch.cuda.stream.assert_called_once_with(self.torch.cuda.current_stream.return_value)
        self.assertEqual(events, ["sync", "barrier", "enter", "put", "fence", "exit", "sync", "barrier"])
