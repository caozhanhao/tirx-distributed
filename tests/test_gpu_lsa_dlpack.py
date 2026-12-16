"""CUDA window leases, LSA peer access and one multicast writer per reduced vector."""

import gc
import unittest
from contextlib import ExitStack

if __package__:
    from ._gpu_utils import D, HEALTHY, GpuCase, download, upload
else:
    from _gpu_utils import D, HEALTHY, GpuCase, download, upload


def local_kernel(cfg):
    from tvm_tirx.script import tirx as T

    @T.function
    def local_xor(win: T.Ptr("void"), size: T.int32):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128), backend_config=cfg)
        raw = T.decl_tensor(D.nccl.get_local_ptr(win, 128), ty_args=[T.Tensor((384,), "uint8")])
        tid = T.cuda.thread_idx("x")
        for i in range(3):
            j = i * 128 + tid
            if j < size:
                raw[j] = T.cast(raw[j] ^ T.uint8(90), "uint8")

    return local_xor


def lsa_kernel(cfg, n=3):
    from tvm_tirx.script import tirx as T

    @T.function
    def all_peers(ctx: T.Ptr("void"), win: T.Ptr("void"), mine: T.int32, world_base: T.int32,
                  readback: T.Tensor((2, n, 256), "int32"), status: T.Tensor((4, 64), "int32")):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=4, block=64), backend_config=cfg)
        cta = T.cuda.block_idx("x")
        tid = T.cuda.thread_idx("x")
        gid = cta * 64 + tid
        # Each sender owns one row in both halves of every peer's window.
        if tid == 0:
            D.nccl.barrier.lsa_sync(ctx, cta, coop="thread")
        T.cuda.cta_sync()
        for step in range(n):
            lp = (mine + step) % n
            lsa_dst = T.decl_tensor(D.nccl.get_lsa_ptr(win, T.cast(mine * 1024, "uint64"), lp),
                                    ty_args=[T.Tensor((256,), "int32")])
            world_dst = T.decl_tensor(
                D.nccl.get_peer_ptr(win, T.cast((n + mine) * 1024, "uint64"), world_base + lp),
                ty_args=[T.Tensor((256,), "int32")])
            code = (mine * n + lp + 1) * 256 + gid
            lsa_dst[gid] = code
            world_dst[gid] = -code
        D.nccl.barrier.lsa_sync(ctx, cta + 4, coop="cta")
        # Read a different sender's row on every peer, using the opposite lookup.
        row = (mine + 1) % n
        for p in range(n):
            a = T.decl_tensor(D.nccl.get_peer_ptr(win, T.cast(row * 1024, "uint64"), world_base + p),
                              ty_args=[T.Tensor((256,), "int32")])
            b = T.decl_tensor(D.nccl.get_lsa_ptr(win, T.cast((n + row) * 1024, "uint64"), p),
                              ty_args=[T.Tensor((256,), "int32")])
            readback[0, p, gid] = a[gid]
            readback[1, p, gid] = b[gid]
        T.cuda.cta_sync()
        if tid < 32:
            D.nccl.barrier.lsa_sync(ctx, cta + 8, coop="warp")
        T.cuda.cta_sync()
        status[cta, tid] = D.nccl.barrier.lsa_sync(ctx, cta + 12, coop="cta", timeout_cycles=HEALTHY)

    return all_peers


def multicast_kernel(cfg):
    from tvm_tirx.script import tirx as T

    @T.function
    def multicast(ctx: T.Ptr("void"), win: T.Ptr("void"), mine: T.int32):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32), backend_config=cfg)
        tid = T.cuda.thread_idx("x")
        v = T.alloc_local([4], "float32")
        D.nccl.barrier.lsa_sync(ctx, 0, multimem=True)
        # A rank only writes its own row. No other rank loads that row concurrently.
        off = T.cast(mine * 32 + tid, "uint64") * 16
        addr = D.nccl.get_lsa_multimem_ptr(win, off, ctx)
        T.ptx.multimem_ld_reduce.relaxed.sys.global_.add.v4.f32(v[0], v[1], v[2], v[3], addr)
        T.ptx.multimem_st.relaxed.sys.global_.v4.f32(addr, v[0], v[1], v[2], v[3])
        D.nccl.barrier.lsa_sync(ctx, 1, multimem=True)

    return multicast


class TestCudaWindows(GpuCase):
    def test_zero_copy_typed_views_roundtrip(self):
        torch = self.torch
        self.lsa(peers=False)
        exe = self.compile(local_kernel(self.cfg))
        for flags in ("default", "coll_symmetric"):
            with self.ctx.alloc_window(1024, flags=flags) as win:
                for dtype in (torch.float32, torch.bfloat16, torch.float16,
                              torch.int32, torch.int64, torch.uint8):
                    with self.subTest(flags=flags, dtype=dtype):
                        typed = alias = None
                        try:
                            typed = torch.from_dlpack(win.view((2, 3, 8), dtype, byte_offset=128))
                            alias = torch.from_dlpack(win.view((6, 8), dtype, byte_offset=128))
                            self.assertEqual(win.active_exports, 2)
                            self.assertEqual(typed.data_ptr(), win.data_ptr + 128)
                            self.assertEqual(alias.data_ptr(), typed.data_ptr())
                            self.assertEqual(typed.dtype, dtype)
                            self.assertEqual(typed.stride(), (24, 8, 1))
                            ref = torch.arange(48).to(dtype).reshape(6, 8)
                            alias.copy_(ref)
                            self.exact(typed.cpu().reshape(6, 8), ref)
                            self.launch(exe, win.device_handle, typed.nbytes)
                            self.exact(alias.cpu().view(torch.uint8), ref.view(torch.uint8) ^ 90)
                        finally:
                            del typed, alias
                            gc.collect()
                        self.assertEqual(win.active_exports, 0)

    def test_lease_blocks_deregister_then_reverse_teardown(self):
        torch = self.torch
        ctx = self.lsa(peers=False)
        with ExitStack() as windows:
            first = windows.enter_context(ctx.alloc_window(4096, flags="default"))
            last = windows.enter_context(ctx.alloc_window(4096, flags="coll_symmetric"))
            stale = last.view((16,), "int32")
            a = b = None
            try:
                a = torch.from_dlpack(stale)
                b = torch.from_dlpack(last.view((32,), "int64", byte_offset=128))
                with self.assertRaisesRegex(D.nccl.NcclShimError, "2 DLPack"):
                    last.close()
                a = None
                gc.collect()
                self.assertEqual(last.active_exports, 1)
                with self.assertRaisesRegex(D.nccl.NcclShimError, "1 DLPack"):
                    last.close()
            finally:
                del a, b
                gc.collect()
            last.close()
            self.assertFalse(first.is_closed)
            self.assertEqual(ctx._windows, {first})
            with self.assertRaises(BufferError):
                stale.__dlpack__()
        self.assertTrue(last.is_closed and first.is_closed)
        self.assertFalse(ctx._windows)


class TestLsaPeers(GpuCase):
    def test_all_peers_read_write_and_cooperative_barriers(self):
        torch = self.torch
        ctx = self.lsa(barriers=16)
        n, r = ctx.lsa_size, ctx.lsa_rank
        base = ctx.rank - r
        win = self.window(2 * n * 1024)
        upload(win, torch.zeros(2 * n * 256, dtype=torch.int32))
        mapped = [win.lsa_ptr(i, 4).value for i in range(n)]
        peers = [win.peer_ptr(base + i, 4).value for i in range(n)]
        self.assertTrue(self.all_ranks(all(mapped) and mapped == peers and len(set(mapped)) == n),
                        "LSA and world peer mappings must agree and cover distinct ranks")
        readback, status = self.status(2, n, 256), self.status(4, 64)
        self.launch(self.compile(lsa_kernel(self.cfg, n)), ctx.device_ptr, win.device_handle,
                    r, base, readback, status)
        self.success(status)
        grid = torch.arange(n * n * 256, dtype=torch.int32).reshape(n, n, 256) + 256
        received = grid[:, r, :]
        other_row = grid[(r + 1) % n, :, :]
        self.exact(download(win, (2, n, 256), "int32"), torch.stack((received, -received)))
        self.exact(readback.cpu(), torch.stack((other_row, -other_row)))

    def test_nvls_exact_reduce_then_multicast(self):
        torch = self.torch
        ctx = self.lsa(barriers=2, multimem=True)
        n = ctx.lsa_size
        win = self.window(n * 128 * 4)
        self.require_all(bool(win.multimem_ptr().value), "NVLS address unavailable")
        base = torch.arange(n * 128, dtype=torch.float32).reshape(n, 128) + 1
        upload(win, base + ctx.lsa_rank)
        self.launch(self.compile(multicast_kernel(self.cfg)), ctx.device_ptr,
                    win.device_handle, ctx.lsa_rank)
        self.exact(download(win, (n, 128), "float32"), base * n + n * (n - 1) // 2)


if __name__ == "__main__":
    unittest.main()
