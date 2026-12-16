"""GIN completion, VA notification, inline data, queue batching and context isolation."""

import struct
import unittest

if __package__:
    from ._gpu_utils import D, HEALTHY, GpuCase, download, pattern, upload
else:
    from _gpu_utils import D, HEALTHY, GpuCase, download, pattern, upload


def va_kernel(cfg):
    from tvm_tirx.script import tirx as T

    @T.function
    def va_signals(ctx: T.Ptr("void"), src: T.Ptr("void"), dst: T.Ptr("void"),
                   sig: T.Ptr("void"), peer: T.int32, report: T.Tensor((11,), "int32")):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32), backend_config=cfg)
        tid = T.cuda.thread_idx("x")
        if tid == 0:
            D.nccl.gin.put(ctx, peer, dst, 0, src, 0, 256, remote_action="strong_va_signal_inc",
                           signal_win=sig, signal_offset=64)
            D.nccl.gin.put(ctx, peer, dst, 256, src, 256, 256, remote_action="weak_va_signal_inc",
                           signal_win=sig, signal_offset=128)
            D.nccl.gin.put(ctx, peer, dst, 512, src, 512, 256, remote_action="strong_va_signal_add",
                           signal_win=sig, signal_offset=192, signal_value=5)
            D.nccl.gin.put(ctx, peer, dst, 768, src, 768, 256, remote_action="weak_va_signal_add",
                           signal_win=sig, signal_offset=256, signal_value=9)
            D.nccl.gin.signal(ctx, peer, remote_action="strong_va_signal_add",
                              signal_win=sig, signal_offset=320, signal_value=17)
            D.nccl.gin.flush(ctx)
            report[10] = D.nccl.gin.wait_signal(ctx, 1, signal_win=sig, signal_offset=64,
                                                timeout_cycles=HEALTHY)
            D.nccl.gin.wait_signal(ctx, 1, signal_win=sig, signal_offset=128)
            D.nccl.gin.wait_signal(ctx, 5, signal_win=sig, signal_offset=192)
            D.nccl.gin.wait_signal(ctx, 9, signal_win=sig, signal_offset=256)
            D.nccl.gin.wait_signal(ctx, 17, signal_win=sig, signal_offset=320)
            for i in range(5):
                off = T.cast((i + 1) * 64, "uint64")
                report[i] = T.cast(D.nccl.gin.read_signal(ctx, signal_win=sig, signal_offset=off), "int32")
        T.cuda.cta_sync()
        if tid == 0:
            if report[10] == 0:
                for i in range(5):
                    D.nccl.gin.reset_signal(ctx, signal_win=sig, signal_offset=T.cast((i + 1) * 64, "uint64"))
        T.cuda.cta_sync()
        if tid == 0:
            for i in range(5):
                off = T.cast((i + 1) * 64, "uint64")
                report[i + 5] = T.cast(D.nccl.gin.read_signal(ctx, signal_win=sig, signal_offset=off), "int32")

    return va_signals


def values_kernel(cfg):
    from tvm_tirx.script import tirx as T

    @T.function
    def inline_values(ctx: T.Ptr("void"), dst: T.Ptr("void"), peer: T.int32, rank: T.int32):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32), backend_config=cfg)
        if T.cuda.thread_idx("x") == 0:
            D.nccl.gin.put_value(ctx, peer, dst, 16, -1234 - rank, value_dtype="int32")
            D.nccl.gin.put_value(ctx, peer, dst, 32, T.cast(-1 - rank, "uint32"), value_dtype="uint32")
            D.nccl.gin.put_value(ctx, peer, dst, 48, T.cast(-11 - rank, "int64") * 65536 * 65536,
                                 value_dtype="int64")
            D.nccl.gin.put_value(ctx, peer, dst, 64, T.cast(-13 - rank, "uint64"), value_dtype="uint64")
            D.nccl.gin.put_value(ctx, peer, dst, 80, T.cast(rank, "float32") + T.float32(0.5),
                                 value_dtype="float32")
            D.nccl.gin.put_value(ctx, peer, dst, 96, T.cast(rank, "float64") - T.float64(0.125),
                                 value_dtype="float64", remote_action="strong_signal_inc", signal_id=0)
            D.nccl.gin.wait_signal(ctx, 1, signal_id=0)
            D.nccl.gin.flush(ctx)

    return inline_values


def async_kernel(cfg):
    from tvm_tirx.script import tirx as T

    @T.function
    def async_reuse(ctx: T.Ptr("void"), src: T.Ptr("void"), dst: T.Ptr("void"),
                    peer: T.int32, status: T.Tensor((1,), "int32")):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32), backend_config=cfg)
        if T.cuda.thread_idx("x") == 0:
            req = T.alloc_local([2], "uint64")
            buf = T.decl_tensor(D.nccl.get_local_ptr(src), ty_args=[T.Tensor((2048,), "int32")])
            D.nccl.gin.put(ctx, peer, dst, 0, src, 0, 4096,
                           remote_action="strong_signal_inc", signal_id=0)
            D.nccl.gin.flush_async(ctx, peer, req.ptr_to([0]))
            D.nccl.gin.wait_request(ctx, req.ptr_to([0]))
            for i in range(1024):
                buf[i] = 0
            D.nccl.gin.put(ctx, peer, dst, 4096, src, 4096, 4096,
                           remote_action="strong_signal_inc", signal_id=0)
            D.nccl.gin.flush_async(ctx, peer, req.ptr_to([0]))
            rc = D.nccl.gin.wait_request(ctx, req.ptr_to([0]), timeout_cycles=HEALTHY)
            if rc == 0:
                for i in range(1024):
                    buf[1024 + i] = 0
            status[0] = rc
            # wait_request protects the sender's source. Only the signal establishes
            # remote completion, and it is deliberately waited on after both overwrites.
            D.nccl.gin.wait_signal(ctx, 2, signal_id=0)

    return async_reuse


def batch_kernel(cfg):
    from tvm_tirx.script import tirx as T

    @T.function
    def batched_put(ctx: T.Ptr("void"), src: T.Ptr("void"), dst: T.Ptr("void"), peer: T.int32):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32), backend_config=cfg)
        if T.cuda.thread_idx("x") == 0:
            for i in range(8):
                off = T.cast(i * 64, "uint64")
                D.nccl.gin.put(ctx, peer, dst, off, src, off, 64, context_id=0,
                               opt_flags="aggregate_requests")
            # Ring the same QP before any wait or flush. Each small batch fits
            # comfortably in the queue, even when credit checks are skipped.
            D.nccl.gin.put(ctx, peer, dst, 512, src, 512, 64, context_id=0, opt_flags="default",
                           remote_action="strong_signal_inc", signal_id=0)
            D.nccl.gin.wait_signal(ctx, 1, signal_id=0)
            D.nccl.gin.flush(ctx)
            D.nccl.gin.put(ctx, peer, dst, 576, src, 576, 64, context_id=0,
                           opt_flags="may_skip_credit_check")
            D.nccl.gin.put(ctx, peer, dst, 640, src, 640, 64, context_id=0,
                           opt_flags="aggregate_requests|may_skip_credit_check")
            D.nccl.gin.put(ctx, peer, dst, 704, src, 704, 64, context_id=0, opt_flags="default",
                           remote_action="strong_signal_inc", signal_id=0)
            D.nccl.gin.wait_signal(ctx, 2, signal_id=0)
            D.nccl.gin.flush(ctx)

    return batched_put


def two_context_kernel(cfg):
    from tvm_tirx.script import tirx as T

    @T.function
    def two_context_put(ctx: T.Ptr("void"), src: T.Ptr("void"), dst: T.Ptr("void"), peer: T.int32):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=2, block=64), backend_config=cfg)
        cta = T.cuda.block_idx("x")
        off = T.cast(cta * 4096, "uint64")
        D.nccl.gin.put(ctx, peer, dst, off, src, off, 4096, context_id=cta, coop="cta", sharing="cta")

    return two_context_put


def all_context_fence_kernel(cfg):
    from tvm_tirx.script import tirx as T

    @T.function
    def fence_all(ctx: T.Ptr("void")):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64), backend_config=cfg)
        D.nccl.barrier.gin_sync(ctx, 0, team="world", all_contexts=True, fence="put")

    return fence_all


class TestAdvancedGin(GpuCase):
    def test_va_actions_and_reset(self):
        ctx = self.gin()
        src, dst = self.buffers(1024)
        sig = self.window(4096, flags="coll_symmetric")
        zeros = self.torch.zeros(4096, dtype=self.torch.uint8)
        upload(sig, zeros)
        report = self.status(11)
        self.launch(self.compile(va_kernel(self.cfg)), ctx.device_ptr, src.device_handle,
                    dst.device_handle, sig.device_handle, self.peer, report)
        self.assertEqual(report.tolist(), [1, 1, 5, 9, 17] + [0] * 6)
        self.exact(download(dst), pattern(1024, self.prev))
        self.exact(download(sig), zeros)

    def test_inline_values_exact_bit_patterns_and_guard_bytes(self):
        ctx = self.gin(signals=1)
        dst = self.window(128)
        guard = self.torch.full((128,), 0xA5, dtype=self.torch.uint8)
        upload(dst, guard)
        self.launch(self.compile(values_kernel(self.cfg)), ctx.device_ptr, dst.device_handle,
                    self.peer, self.rank)
        expected = bytearray(guard.tolist())
        p = self.prev
        values = (-1234 - p, 2**32 - 1 - p, (-11 - p) * 2**32, 2**64 - 13 - p, p + .5, p - .125)
        for i, (fmt, value) in enumerate(zip("iIqQfd", values), 1):
            struct.pack_into("<" + fmt, expected, i * 16, value)
        self.assertEqual(bytes(download(dst).tolist()), bytes(expected))

    def test_async_wait_then_immediate_source_reuse(self):
        ctx = self.gin(signals=1)
        src, dst = self.buffers(8192)
        status = self.status(1)
        self.launch(self.compile(async_kernel(self.cfg)), ctx.device_ptr,
                    src.device_handle, dst.device_handle, self.peer, status)
        self.success(status)
        self.exact(download(dst), pattern(8192, self.prev))
        self.exact(download(src), self.torch.zeros(8192, dtype=self.torch.uint8))

    def test_aggregate_and_credit_flags(self):
        ctx = self.gin(signals=1)
        src, dst = self.buffers(768)
        self.launch(self.compile(batch_kernel(self.cfg)), ctx.device_ptr, src.device_handle,
                    dst.device_handle, self.peer)
        self.exact(download(dst), pattern(768, self.prev))

    def test_two_ctas_two_contexts_one_fence(self):
        ctx = self.gin(contexts=2, world_barriers=1)
        src, dst = self.buffers(8192)
        # The stream orders both producer CTAs before the single fence CTA. Do
        # not concurrently touch CTA-private contexts from a second barrier CTA.
        self.launch_sequence(
            (self.compile(two_context_kernel(self.cfg)),
             (ctx.device_ptr, src.device_handle, dst.device_handle, self.peer)),
            (self.compile(all_context_fence_kernel(self.cfg)), (ctx.device_ptr,)),
        )
        self.exact(download(dst), pattern(8192, self.prev))


if __name__ == "__main__":
    unittest.main()
