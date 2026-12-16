"""Hierarchical Hybrid All-to-All: intra-node LSA + inter-node GIN (``@T.function``, 0 PTX).

Minimal end-to-end communication example (TIRx port of NCCL ``06_device_api/03_alltoall_hybrid``):
- Intra-node LSA peers via ``T.decl_tensor(D.nccl.get_lsa_ptr(...), "uint32x4")`` (0 PTX)
- Inter-node remote peers via ``D.nccl.gin.put`` + ``weak_signal_inc`` / ``wait_signal`` / ``flush``
- ``D.nccl.barrier.sync(..., team="world")`` coordinating both domains
- Zero-copy DLPack window views (``torch.from_dlpack(win.view(...))``)

Run (works on single-node H20 as well as multi-node RDMA)::

    torchrun --nproc_per_node=2 examples/alltoall_hybrid.py
    GIN_TYPE=proxy torchrun --nproc_per_node=2 examples/alltoall_hybrid.py
"""

from __future__ import annotations

import os

import tirx_distributed as D

try:
    from ._common import detect_cuda_arch, torch_dist
except ImportError:
    from _common import detect_cuda_arch, torch_dist


def build_kernel(
    *,
    num_ctas: int = 16,
    block_size: int = 256,
    arch: str = "sm_90a",
    backend_config: dict | None = None,
):
    from tvm_tirx.script import tirx as T

    cfg = backend_config or D.nccl.backend_config(arch=arch, gin_backends=("gdaki",))
    total_threads = num_ctas * block_size

    @T.function
    def alltoall_hybrid(
        ctx: T.Ptr("void"),
        send_win: T.Ptr("void"),
        recv_win: T.Ptr("void"),
        world_rank: T.int32,
        world_size: T.int32,
        lsa_rank: T.int32,
        lsa_size: T.int32,
        chunk_vec4: T.int64,
    ):
        T.device_entry(
            launch=T.cuda.LaunchConfig(grid=num_ctas, block=block_size),
            backend_config=cfg,
        )

        cta = T.cuda.block_idx("x")
        tid = T.cuda.thread_idx("x")
        gid = cta * block_size + tid

        start_lsa = world_rank - lsa_rank
        end_lsa = start_lsa + lsa_size
        num_remote = world_size - lsa_size
        chunk_bytes = T.cast(chunk_vec4, "uint64") * 16
        dst_base = world_rank * chunk_bytes

        # Snapshot signal value BEFORE entry barrier so early arrivals are never missed.
        sig_base = D.nccl.gin.read_signal(ctx, context_id=0, sharing="gpu", signal_id=0)

        D.nccl.barrier.sync(
            ctx,
            cta,
            team="world",
            coop="cta",
            context_id=0,
            sharing="gpu",
            memory_order="acquire",
            fence="none",
        )

        # 1. Remote peers (outside our LSA domain): RDMA GIN put on CTA 0.
        if cta == 0:
            for pi in range(T.ceildiv(start_lsa, block_size)):
                peer = tid + pi * block_size
                if peer < start_lsa:
                    D.nccl.gin.put(
                        ctx,
                        peer,
                        recv_win,
                        dst_base,
                        send_win,
                        peer * chunk_bytes,
                        chunk_bytes,
                        context_id=0,
                        team="world",
                        coop="thread",
                        sharing="gpu",
                        remote_action="weak_signal_inc",
                        signal_id=0,
                    )

            for pi in range(T.ceildiv(world_size - end_lsa, block_size)):
                peer = end_lsa + tid + pi * block_size
                if peer < world_size:
                    D.nccl.gin.put(
                        ctx,
                        peer,
                        recv_win,
                        dst_base,
                        send_win,
                        peer * chunk_bytes,
                        chunk_bytes,
                        context_id=0,
                        team="world",
                        coop="thread",
                        sharing="gpu",
                        remote_action="weak_signal_inc",
                        signal_id=0,
                    )

            if num_remote > 0:
                D.nccl.gin.wait_signal(
                    ctx,
                    sig_base + num_remote,
                    context_id=0,
                    coop="cta",
                    sharing="gpu",
                    signal_id=0,
                    memory_order="acquire",
                )
                D.nccl.gin.flush(ctx, context_id=0, coop="cta", sharing="gpu")

        # 2. Local peers (inside our LSA domain): 128-bit NVLink stores across all CTAs.
        n_iters = T.ceildiv(chunk_vec4, total_threads)
        for step in range(lsa_size):
            lp = (lsa_rank + step) % lsa_size
            wr = start_lsa + lp
            src_v4 = T.decl_tensor(
                D.nccl.get_local_ptr(send_win, wr * chunk_bytes),
                ty_args=[T.Tensor((chunk_vec4,), "uint32x4")],
            )
            dst_v4 = T.decl_tensor(
                D.nccl.get_lsa_ptr(recv_win, dst_base, lp),
                ty_args=[T.Tensor((chunk_vec4,), "uint32x4")],
            )
            for it in range(n_iters):
                vec_idx = gid + it * total_threads
                if vec_idx < chunk_vec4:
                    dst_v4[vec_idx] = src_v4[vec_idx]

        D.nccl.barrier.sync(
            ctx,
            cta,
            team="world",
            coop="cta",
            context_id=0,
            sharing="gpu",
            memory_order="acq_rel",
            fence="none",
        )

    return alltoall_hybrid


def main() -> None:
    import torch
    import torch.distributed as dist
    import tvm_ffi
    import tvm_tirx

    num_ctas, block_size = 16, 256
    rows, cols = 64, 1024
    gin_type = os.environ.get("GIN_TYPE", "gdaki")

    with torch_dist() as (rank, world_size, group):
        arch = detect_cuda_arch()
        shape = (world_size, rows, cols)
        dtype = torch.bfloat16
        total_bytes = world_size * rows * cols * 2
        chunk_bytes = total_bytes // world_size

        config = D.nccl.NcclDevCommConfig.gin(
            contexts=1,
            signals=1,
            counters=0,
            connection_type="full",
            hybrid_barriers=num_ctas,
            gin_type=gin_type,
        )
        with D.nccl.NcclContext.from_process_group(group, config=config) as ctx:
            props = ctx.query_properties()
            assert props.device_api_support, "NCCL Device API not supported"

            fn = build_kernel(
                num_ctas=num_ctas,
                block_size=block_size,
                arch=arch,
                backend_config=ctx.backend_config(arch=arch),
            )
            exe = tvm_tirx.compile(fn, target="cuda")

            with ctx.alloc_window(total_bytes, flags="coll_symmetric") as send_win:
                with ctx.alloc_window(total_bytes, flags="coll_symmetric") as recv_win:
                    send = torch.from_dlpack(send_win.view(shape, dtype))
                    recv = torch.from_dlpack(recv_win.view(shape, dtype))
                    try:
                        torch.manual_seed(3000 + rank)
                        torch.randn(shape, dtype=dtype, device="cuda", out=send)
                        recv.zero_()

                        ref = torch.empty_like(send)
                        dist.all_to_all_single(ref, send)

                        with tvm_ffi.use_torch_stream(
                            torch.cuda.stream(torch.cuda.current_stream())
                        ):
                            exe(
                                ctx.device_ptr,
                                send_win.device_handle,
                                recv_win.device_handle,
                                rank,
                                world_size,
                                ctx.lsa_rank,
                                ctx.lsa_size,
                                chunk_bytes // 16,
                            )
                        torch.cuda.synchronize()
                        assert torch.equal(recv, ref), f"rank={rank} mismatch"

                        if rank == 0:
                            print(
                                f"[PASS] alltoall_hybrid: world={world_size}, lsa={ctx.lsa_size}, "
                                f"remote={world_size - ctx.lsa_size}, shape={shape}, gin={ctx.gin_backend}"
                            )
                    finally:
                        del send, recv


if __name__ == "__main__":
    main()
