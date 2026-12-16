"""GPU fixtures shared by discovery and single-file torchrun invocations.

    TIRX_DISTRIBUTED_RUN_GPU_TESTS=1 torchrun --nproc_per_node=3 -m unittest discover -s tests -v

Repeat with TIRX_DISTRIBUTED_GIN_TYPE=proxy and/or NCCL_LSA_TEAM_SIZE=1.
Only the opt-in TestCase imports torch. Kernel builders also run in CPU-only
source tests, without constructing a process group or touching CUDA.
"""

import atexit
import os
import unittest
from contextlib import ExitStack
from datetime import timedelta

if __package__:
    from ._support import D
else:
    from _support import D

# Generous budget for healthy operations. The only intentional expiry uses 50,000.
HEALTHY = 20_000_000_000


def _destroy_owned_group(dist, group):
    if dist.is_initialized() and dist.group.WORLD is group:
        dist.destroy_process_group()


def pattern(size, rank, epoch=0):
    """Non-uniform bytes distinguish source ranks, epochs and shifted slices."""
    import torch

    i = torch.arange(size, dtype=torch.int32)
    return ((i * 13 + i // 251 + 43 * rank + 19 * epoch) % 251).to(torch.uint8)


def upload(win, data, offset=0):
    import torch

    view = None
    try:
        view = torch.from_dlpack(win.view(tuple(data.shape), data.dtype, byte_offset=offset))
        view.copy_(data)
        torch.cuda.synchronize()
    finally:
        del view


def download(win, shape=None, dtype="uint8", offset=0):
    import torch

    view = None
    try:
        view = torch.from_dlpack(win.view((win.nbytes,) if shape is None else shape, dtype,
                                         byte_offset=offset))
        return view.cpu()
    finally:
        del view


@unittest.skipUnless(os.environ.get("TIRX_DISTRIBUTED_RUN_GPU_TESTS") == "1",
                     "set TIRX_DISTRIBUTED_RUN_GPU_TESTS=1 under torchrun")
class GpuCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import torch.distributed as dist

        if not torch.cuda.is_available():
            raise unittest.SkipTest("requires CUDA")
        if not dist.is_initialized():
            if int(os.environ.get("WORLD_SIZE", 1)) < 2:
                raise unittest.SkipTest("requires at least two ranks under torchrun")
            dist.init_process_group(backend="gloo", timeout=timedelta(minutes=10))
            atexit.register(_destroy_owned_group, dist, dist.group.WORLD)
        cls.rank, cls.world_size = dist.get_rank(), dist.get_world_size()
        if cls.world_size < 2:
            raise unittest.SkipTest("requires world_size >= 2")
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", cls.rank)))
        major, minor = torch.cuda.get_device_capability()
        cls.arch = f"sm_{major}{minor}" + ("a" if major >= 9 else "")
        cls.peer = (cls.rank + 1) % cls.world_size
        cls.prev = (cls.rank - 1) % cls.world_size
        cls.gin_type = os.environ.get("TIRX_DISTRIBUTED_GIN_TYPE", "gdaki")
        cls.dist, cls.torch = dist, torch

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.sync)
        self.addCleanup(self.stack.close)
        self.sync()

    def sync(self):
        self.torch.cuda.synchronize()
        self.dist.barrier()

    def all_ranks(self, condition):
        flags = [None] * self.world_size
        self.dist.all_gather_object(flags, bool(condition))
        return all(flags)

    def require_all(self, condition, reason):
        if not self.all_ranks(condition):
            self.skipTest(reason)

    def context(self, cfg):
        ctx = self.stack.enter_context(D.nccl.NcclContext.from_process_group(config=cfg))
        self.ctx = ctx
        self.props = ctx.query_properties()
        self.require_all(self.props.device_api_support, "Device API unavailable")
        self.assertEqual((ctx.rank, ctx.nranks), (self.rank, self.world_size))
        ctx.require(cfg)
        self.cfg = ctx.backend_config(arch=self.arch)
        return ctx

    def gin(self, *, contexts=1, signals=0, counters=0, **kwargs):
        cfg = D.nccl.NcclDevCommConfig.gin(
            contexts=contexts, signals=signals, counters=counters, gin_type=self.gin_type, **kwargs)
        ctx = self.context(cfg)
        self.assertEqual(ctx.gin_backend, self.gin_type)
        return ctx

    def lsa(self, *, barriers=0, peers=True, multimem=False):
        if multimem:
            # Query before requesting multicast allocation on unsupported hardware.
            probe = self.context(D.nccl.NcclDevCommConfig.lsa())
            self.require_all(probe.lsa_size >= 2 and self.props.multimem_support,
                             "requires NVLS multicast and at least two LSA ranks")
            probe.close()
        ctx = self.context(D.nccl.NcclDevCommConfig.lsa(barriers=barriers, multimem=multimem))
        if peers:
            self.require_all(ctx.lsa_size >= 2, "requires multiple ranks per LSA team")
        return ctx

    def window(self, size, flags="coll_symmetric"):
        return self.stack.enter_context(self.ctx.alloc_window(size, flags=flags))

    def buffers(self, size):
        src, dst = self.window(size), self.window(size)
        upload(src, pattern(size, self.rank))
        upload(dst, self.torch.full((size,), 255, dtype=self.torch.uint8))
        return src, dst

    def status(self, *shape):
        return self.torch.full(shape, -1, device="cuda", dtype=self.torch.int32)

    def compile(self, kernel):
        import tvm_tirx

        # A rank-local NVCC error must not leave peers entering a device barrier.
        try:
            exe = tvm_tirx.compile(kernel, target="cuda")
        except Exception:
            self.all_ranks(False)
            raise
        self.assertTrue(self.all_ranks(True), "a peer failed to compile this kernel")
        return exe

    def launch(self, exe, *args):
        self.launch_sequence((exe, args))

    def launch_sequence(self, *calls):
        import torch
        import tvm_ffi

        # Do not race a peer's window initialization, JIT compilation or teardown.
        self.sync()
        with tvm_ffi.use_torch_stream(torch.cuda.stream(torch.cuda.current_stream())):
            for exe, args in calls:
                exe(*args)
        self.sync()

    def exact(self, observed, expected):
        self.torch.testing.assert_close(observed, expected, rtol=0, atol=0)

    def success(self, statuses):
        self.exact(statuses, self.torch.zeros_like(statuses))
