"""Ring exchanges. One sender and one predecessor per rank, including odd worlds."""

import unittest

if __package__:
    from ._gpu_utils import D, HEALTHY, GpuCase, download, pattern, upload
else:
    from _gpu_utils import D, HEALTHY, GpuCase, download, pattern, upload

STRIDE = 256 * 1024 + 128


def indexed_kernel(cfg):
    from tvm_tirx.script import tirx as T

    @T.function
    def indexed(ctx: T.Ptr("void"), src: T.Ptr("void"), dst: T.Ptr("void"),
                peer: T.int32, size: T.int64, report: T.Tensor((12,), "int32"),
                status: T.Tensor((3, 64), "int32")):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64), backend_config=cfg)
        tid = T.cuda.thread_idx("x")
        n = T.cast(size, "uint64")
        # The strong notification on this same QP also covers the unsignalled put.
        if tid == 0:
            D.nccl.gin.put(ctx, peer, dst, 29, src, 11, n, remote_action="none",
                           local_action="weak_counter_inc", counter_id=1)
            D.nccl.gin.put(ctx, peer, dst, STRIDE + 29, src, STRIDE + 11, n,
                           remote_action="strong_signal_inc", signal_id=0)
        T.cuda.cta_sync()
        if tid < 32:
            D.nccl.gin.put(ctx, peer, dst, 2 * STRIDE + 29, src, 2 * STRIDE + 11, n,
                           coop="warp", remote_action="weak_signal_inc", signal_id=1,
                           local_action="weak_counter_inc", counter_id=0)
        T.cuda.cta_sync()
        D.nccl.gin.put(ctx, peer, dst, 3 * STRIDE + 29, src, 3 * STRIDE + 11, n,
                       coop="cta", remote_action="strong_signal_add", signal_id=2, signal_value=7)
        D.nccl.gin.put(ctx, peer, dst, 4 * STRIDE + 29, src, 4 * STRIDE + 11, n,
                       coop="cta", remote_action="weak_signal_add", signal_id=3, signal_value=11)
        D.nccl.gin.wait_counter(ctx, 1, 1, coop="cta")
        ctr_rc = D.nccl.gin.wait_counter(ctx, 0, 1, coop="cta", timeout_cycles=HEALTHY)
        status[0, tid] = ctr_rc
        status[1, tid] = D.nccl.gin.flush(ctx, coop="cta", memory_order="acq_rel",
                                          timeout_cycles=HEALTHY)
        sig_rc = D.nccl.gin.wait_signal(ctx, 1, signal_id=0, coop="cta", timeout_cycles=HEALTHY)
        status[2, tid] = sig_rc
        D.nccl.gin.wait_signal(ctx, 1, signal_id=1, coop="cta")
        D.nccl.gin.wait_signal(ctx, 7, signal_id=2, coop="cta")
        D.nccl.gin.wait_signal(ctx, 11, signal_id=3, coop="cta")
        T.cuda.cta_sync()
        if tid == 0:
            for i in range(4):
                report[i] = T.cast(D.nccl.gin.read_signal(ctx, signal_id=i), "int32")
            report[4] = T.cast(D.nccl.gin.read_counter(ctx, 0), "int32")
            report[5] = T.cast(D.nccl.gin.read_counter(ctx, 1), "int32")
        T.cuda.cta_sync()
        if tid == 0:
            # Only the leader's status is meaningful for these CTA waits.
            if sig_rc == 0:
                for i in range(4):
                    D.nccl.gin.reset_signal(ctx, signal_id=i)
            if ctr_rc == 0:
                D.nccl.gin.reset_counter(ctx, 0)
                D.nccl.gin.reset_counter(ctx, 1)
        T.cuda.cta_sync()
        if tid == 0:
            for i in range(4):
                report[6 + i] = T.cast(D.nccl.gin.read_signal(ctx, signal_id=i), "int32")
            report[10] = T.cast(D.nccl.gin.read_counter(ctx, 0), "int32")
            report[11] = T.cast(D.nccl.gin.read_counter(ctx, 1), "int32")

    return indexed


def epoch_kernel(cfg):
    from tvm_tirx.script import tirx as T

    @T.function
    def epoch_put(ctx: T.Ptr("void"), src: T.Ptr("void"), dst: T.Ptr("void"),
                  peer: T.int32, epoch: T.int32, seen: T.Tensor((16,), "int32")):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32), backend_config=cfg)
        if T.cuda.thread_idx("x") == 0:
            D.nccl.gin.put(ctx, peer, dst, 0, src, 0, 4096,
                           remote_action="weak_signal_inc", signal_id=0)
            D.nccl.gin.wait_signal(ctx, T.cast(epoch, "uint64"), signal_id=0)
            D.nccl.gin.flush(ctx)
            seen[epoch - 1] = T.cast(D.nccl.gin.read_signal(ctx, signal_id=0), "int32")

    return epoch_put


def signal_kernel(cfg):
    from tvm_tirx.script import tirx as T

    @T.function
    def standalone(ctx: T.Ptr("void"), out: T.Tensor((5,), "int32"), peer: T.int32):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32), backend_config=cfg)
        tid = T.cuda.thread_idx("x")
        if tid == 0:
            D.nccl.gin.increase_signal_shadow(ctx, 0, 1)
            D.nccl.gin.signal(ctx, peer, remote_action="strong_signal_inc", signal_id=0)
            D.nccl.gin.signal(ctx, peer, remote_action="weak_signal_inc", signal_id=1)
            D.nccl.gin.signal(ctx, peer, remote_action="strong_signal_add", signal_id=2, signal_value=13)
            D.nccl.gin.signal(ctx, peer, remote_action="weak_signal_add", signal_id=3, signal_value=19)
            D.nccl.gin.flush(ctx)
        T.cuda.cta_sync()
        D.nccl.gin.wait_signal_meet_shadow(ctx, 0, coop="cta")
        D.nccl.gin.wait_signal(ctx, 1, signal_id=1, coop="cta")
        D.nccl.gin.wait_signal(ctx, 13, signal_id=2, coop="cta")
        D.nccl.gin.wait_signal(ctx, 19, signal_id=3, coop="cta")
        if tid == 0:
            for i in range(4):
                out[i] = T.cast(D.nccl.gin.read_signal(ctx, signal_id=i), "int32")
            # No sender ever targets slot 4. A timeout here cannot poison a barrier.
            out[4] = D.nccl.gin.wait_signal(ctx, 1, signal_id=4, timeout_cycles=50000)

    return standalone


class TestGpuNcclGinSmoke(GpuCase):
    def test_indexed_put_actions_counter_and_resets(self):
        ctx = self.gin(signals=4, counters=2)
        exe = self.compile(indexed_kernel(self.cfg))
        total = 5 * STRIDE
        src, dst = self.buffers(total)
        guard = self.torch.full((total,), 255, dtype=self.torch.uint8)
        # All ranks finish prior resets before any rank issues the next round.
        for n in (8, 13, 4096, 256 * 1024):
            upload(dst, guard)
            report, status = self.status(12), self.status(3, 64)
            self.launch(exe, ctx.device_ptr, src.device_handle, dst.device_handle,
                        self.peer, n, report, status)
            # Leave the loop on every rank if completion/reset failed. Reusing a
            # slot after a timed-out wait could race a late notification.
            ok = not status.count_nonzero().item() and not report[6:].count_nonzero().item()
            self.assertTrue(self.all_ranks(ok), f"completion/reset failed for {n} bytes: "
                            f"rank={self.rank}, status={status.tolist()}, report={report.tolist()}")
            with self.subTest(nbytes=n):
                self.assertEqual(report.tolist(), [1, 1, 7, 11, 1, 1] + [0] * 6)
                expected = guard.clone()
                source = pattern(total, self.prev)
                for base in range(0, total, STRIDE):
                    expected[base + 29:base + 29 + n] = source[base + 11:base + 11 + n]
                self.exact(download(dst), expected)

    def test_rolling_signal_and_payload_16_launches(self):
        ctx = self.gin(signals=1)
        exe = self.compile(epoch_kernel(self.cfg))
        src, dst = self.buffers(4096)
        seen = self.status(16)
        for epoch in range(1, 17):
            with self.subTest(epoch=epoch):
                upload(src, pattern(4096, self.rank, epoch))
                self.launch(exe, ctx.device_ptr, src.device_handle, dst.device_handle,
                            self.peer, epoch, seen)
                self.exact(download(dst), pattern(4096, self.prev, epoch))
        self.assertEqual(seen.tolist(), list(range(1, 17)))

    def test_standalone_signals_shadow_and_real_timeout(self):
        ctx = self.gin(signals=5)
        out = self.status(5)
        self.launch(self.compile(signal_kernel(self.cfg)), ctx.device_ptr, out, self.peer)
        self.assertEqual(out[:4].tolist(), [1, 1, 13, 19])
        self.assertGreater(out[4].item(), 0)  # Excludes success and the unwritten -1 sentinel.


if __name__ == "__main__":
    unittest.main()
