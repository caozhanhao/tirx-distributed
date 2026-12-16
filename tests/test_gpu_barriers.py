"""Visibility at the barrier return point, with independent slots per CTA."""

import unittest

if __package__:
    from ._gpu_utils import D, HEALTHY, GpuCase, download, pattern, upload
else:
    from _gpu_utils import D, HEALTHY, GpuCase, download, pattern, upload


def fence_kernel(cfg):
    from tvm_tirx.script import tirx as T

    @T.function
    def fence_visibility(ctx: T.Ptr("void"), src: T.Ptr("void"), dst: T.Ptr("void"),
                         peer: T.int32, prev: T.int32, snapshot: T.Tensor((4, 64), "int32"),
                         status: T.Tensor((64,), "int32")):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64), backend_config=cfg)
        tid = T.cuda.thread_idx("x")
        data = T.decl_tensor(D.nccl.get_local_ptr(dst), ty_args=[T.Tensor((1024,), "int32")])
        D.nccl.barrier.gin_sync(ctx, 0, team="world", fence="none")
        D.nccl.gin.put(ctx, peer, dst, 256, src, 512, 256, coop="cta", remote_action="none")
        D.nccl.barrier.gin_sync(ctx, 1, team="world", fence="put")
        snapshot[0, tid] = data[64 + tid]

        D.nccl.gin.get(ctx, peer, src, 1024, dst, 768, 256, coop="cta")
        D.nccl.barrier.gin_sync(ctx, 2, team="world", fence="get")
        snapshot[1, tid] = data[192 + tid]

        D.nccl.gin.put(ctx, peer, dst, 1280, src, 1536, 256, coop="cta", remote_action="none")
        D.nccl.gin.get(ctx, prev, src, 2048, dst, 1792, 256, coop="cta")
        status[tid] = D.nccl.barrier.gin_sync(ctx, 3, team="world", fence="put|get",
                                             timeout_cycles=HEALTHY)
        snapshot[2, tid] = data[320 + tid]
        snapshot[3, tid] = data[448 + tid]

    return fence_visibility


def pull_kernel(cfg):
    from tvm_tirx.script import tirx as T

    @T.function
    def pull_offsets(ctx: T.Ptr("void"), src: T.Ptr("void"), dst: T.Ptr("void"),
                     peer: T.int32, use_request: T.int32):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32), backend_config=cfg)
        if T.cuda.thread_idx("x") == 0:
            D.nccl.gin.get(ctx, peer, src, 64, dst, 1024, 256)
            D.nccl.gin.get(ctx, peer, src, 2048, dst, 32, 64)
            D.nccl.gin.get(ctx, peer, src, 512, dst, 3072, 1024)
            if use_request == 0:
                D.nccl.gin.flush(ctx)
            else:
                req = T.alloc_local([2], "uint64")
                D.nccl.gin.flush_async(ctx, peer, req.ptr_to([0]))
                D.nccl.gin.wait_request(ctx, req.ptr_to([0]), memory_order="acq_rel")

    return pull_offsets


def hybrid_kernel(cfg, team="world"):
    from tvm_tirx.script import tirx as T

    @T.function
    def hybrid(ctx: T.Ptr("void"), status: T.Tensor((4, 64), "int32")):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=4, block=64), backend_config=cfg)
        cta = T.cuda.block_idx("x")
        tid = T.cuda.thread_idx("x")
        D.nccl.barrier.sync(ctx, cta, team=team, coop="cta", fence="none")
        D.nccl.barrier.sync(ctx, cta + 4, team=team, coop="cta", fence="put")
        D.nccl.barrier.sync(ctx, cta + 8, team=team, coop="cta", fence="get")
        status[cta, tid] = D.nccl.barrier.sync(ctx, cta + 12, team=team, coop="cta",
                                              fence="put|get", timeout_cycles=HEALTHY)

    return hybrid


def rail_kernel(cfg):
    from tvm_tirx.script import tirx as T

    @T.function
    def rail(ctx: T.Ptr("void"), status: T.Tensor((32,), "int32")):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32), backend_config=cfg)
        D.nccl.barrier.gin_sync(ctx, 0, team="rail", coop="warp", fence="none")
        tid = T.cuda.thread_idx("x")
        status[tid] = D.nccl.barrier.gin_sync(ctx, 1, team="rail", coop="warp", all_contexts=True,
                                             fence="put|get", timeout_cycles=HEALTHY)

    return rail


class TestGpuBarriers(GpuCase):
    def test_gin_fences_without_manual_flush_or_notification(self):
        ctx = self.gin(world_barriers=4)
        src, dst = self.buffers(4096)
        snapshot, status = self.status(4, 64), self.status(64)
        self.launch(self.compile(fence_kernel(self.cfg)), ctx.device_ptr, src.device_handle,
                    dst.device_handle, self.peer, self.prev, snapshot, status)
        self.success(status)
        observed = snapshot.cpu().view(self.torch.uint8)
        expected = self.torch.full((4096,), 255, dtype=self.torch.uint8)
        for i, (rank, remote, local) in enumerate((
            (self.prev, 512, 256), (self.peer, 1024, 768),
            (self.prev, 1536, 1280), (self.prev, 2048, 1792),
        )):
            with self.subTest(snapshot=i):
                ref = pattern(4096, rank)[remote:remote + 256]
                self.exact(observed[i], ref)
                expected[local:local + 256] = ref
        self.exact(download(dst), expected)

    def test_ring_get_with_explicit_flush(self):
        ctx = self.gin(signals=0)
        # Keep the original zero-signal request. Fail before launch if the
        # runtime did not provision the IB proxy's GET visibility buffer.
        if self.gin_type == "proxy":
            self.assertTrue(self.all_ranks(ctx.gin_signal_count >= 1))
        src, dst = self.buffers(4096)
        exe = self.compile(pull_kernel(self.cfg))
        remote = pattern(4096, self.peer)
        expected = self.torch.full((4096,), 255, dtype=self.torch.uint8)
        for start, dest, length in ((64, 1024, 256), (2048, 32, 64), (512, 3072, 1024)):
            expected[dest:dest + length] = remote[start:start + length]
        # Independent destinations prevent the request path from passing on
        # stale data written by the synchronous flush path.
        second = self.window(4096)
        for use_request, window in enumerate((dst, second)):
            with self.subTest(use_request=use_request):
                if use_request:
                    upload(window, self.torch.full((4096,), 255, dtype=self.torch.uint8))
                self.launch(exe, ctx.device_ptr, src.device_handle,
                            window.device_handle, self.peer, use_request)
                self.exact(download(window), expected)

    def _hybrid(self, team):
        ctx = self.gin(hybrid_barriers=16)
        if team == "lsa":
            self.require_all(ctx.lsa_size >= 2, "requires an LSA peer")
        if team == "rail":
            self.require_all(self.props.n_lsa_teams > 1, "requires multiple LSA teams")
        status = self.status(4, 64)
        self.launch(self.compile(hybrid_kernel(self.cfg, team)), ctx.device_ptr, status)
        self.success(status)

    def test_hybrid_world_four_ctas(self):
        self._hybrid("world")

    def test_hybrid_lsa_four_ctas(self):
        self._hybrid("lsa")

    def test_hybrid_rail_four_ctas(self):
        self._hybrid("rail")

    def test_gin_rail_all_contexts(self):
        ctx = self.gin(rail_barriers=2)
        self.require_all(self.props.n_lsa_teams > 1, "requires multiple LSA teams")
        status = self.status(32)
        self.launch(self.compile(rail_kernel(self.cfg)), ctx.device_ptr, status)
        self.success(status)


if __name__ == "__main__":
    unittest.main()
