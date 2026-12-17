"""All-to-All using the unified thread-level Mooncake Device API (``@T.function``).

Demonstrates ``D.mooncake`` over Mooncake PG's ``DeviceTransferHandle``:
- Reuses an existing PyTorch ``backend="mooncake"`` ProcessGroup control plane
  and DTS via ``D.mooncake.MooncakeContext.from_process_group(group)``.
- Unified ``D.mooncake.put(..., signal_action="add", wait=True)`` across all
  DTS routes (self, P2P NVLink, RDMA IBGDA, NCCL Device, and HostProxy), with
  one warp of 32 threads owning the 32 ``transfer_lane`` slots 1:1.
- 1-D per-peer signal array ``sig[nranks]`` waited via ``D.mooncake.wait_signal``.
- Zero-copy DLPack window views backed by DTS ``RegionSlice`` allocations.

Run::

    MOONCAKE_ROOT=/path/to/Mooncake \\
      torchrun --standalone --nproc_per_node=2 examples/mooncake/alltoall.py

    # Force RDMA (IBGDA) or HostProxy route on a single node:
    MOONCAKE_PG_DISABLE_P2P_ROUTE=1 MOONCAKE_PG_DISABLE_RDMA_ROUTE=0 \\
      MOONCAKE_ROOT=/path/to/Mooncake \\
      torchrun --standalone --nproc_per_node=2 examples/mooncake/alltoall.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import tirx_distributed as D

try:
    from .._common import detect_cuda_arch, torch_dist
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from _common import detect_cuda_arch, torch_dist

DEFAULT_TRANSFER_LANES = 32


def build_kernel(
    *,
    transfer_lanes: int = DEFAULT_TRANSFER_LANES,
    arch: str = "sm_90a",
    backend_config: dict | None = None,
):
    from tvm_tirx.script import tirx as T

    if transfer_lanes <= 0 or transfer_lanes > 1024:
        raise ValueError(f"transfer_lanes must be in (0, 1024], got {transfer_lanes}")
    cfg = backend_config or D.mooncake.backend_config(arch=arch)

    @T.function
    def alltoall_mooncake(
        handle: T.Ptr("void"),
        send_off: T.int64,
        recv_off: T.int64,
        sig_off: T.int64,
        rank: T.int32,
        nranks: T.int32,
        chunk_bytes: T.int64,
        target_sig: T.int64,
        status: T.Tensor((2,), "int32"),
    ):
        T.device_entry(
            launch=T.cuda.LaunchConfig(grid=1, block=transfer_lanes),
            backend_config=cfg,
        )
        tid = T.cuda.thread_idx("x")

        send_base = T.cast(send_off, "uint64")
        recv_base = T.cast(recv_off, "uint64")
        sig_base = T.cast(sig_off, "uint64")
        nbytes = T.cast(chunk_bytes, "uint64")
        dst_slot_off = recv_base + T.cast(rank, "uint64") * nbytes
        remote_sig_off = sig_base + T.cast(rank, "uint64") * 8

        # 0. Initialize kernel status words.
        if tid == 0:
            status[0] = 0
            status[1] = 0
        T.cuda.cta_sync()

        # 1. Push send[peer] -> peer's recv[rank] and increment peer's sig[rank].
        #    Unified across self, P2P, RDMA, NCCL Device, and HostProxy routes;
        #    each thread tid exclusively owns transfer_lane=tid.
        for pi in range(T.ceildiv(nranks, transfer_lanes)):
            peer = tid + pi * transfer_lanes
            if peer < nranks:
                src_ptr = D.mooncake.local_ptr(handle, send_base + T.cast(peer, "uint64") * nbytes)
                put_rc = D.mooncake.put(
                    handle,
                    peer,
                    src_ptr,
                    dst_slot_off,
                    nbytes,
                    transfer_lane=tid,
                    signal_action="add",
                    signal_offset=remote_sig_off,
                    signal_value=1,
                    wait=True,
                )
                if put_rc != 0:
                    status[0] = put_rc
        T.cuda.cta_sync()

        # 2. Wait in parallel until every peer's signal slot sig[peer] reaches target_sig.
        for pi in range(T.ceildiv(nranks, transfer_lanes)):
            peer = tid + pi * transfer_lanes
            if peer < nranks:
                sig_ptr = D.mooncake.local_ptr(handle, sig_base + T.cast(peer, "uint64") * 8)
                wrc = D.mooncake.wait_signal(sig_ptr, T.cast(target_sig, "uint64"))
                if wrc != 0:
                    status[1] = wrc

    return alltoall_mooncake


def main() -> None:
    import mooncake.pg  # noqa: F401  # registers torch.distributed "mooncake" backend
    import torch
    import torch.distributed as dist
    import tvm_ffi
    import tvm_tirx

    rows, cols = 64, 1024
    mooncake_root = os.environ.get("MOONCAKE_ROOT")
    lib_path = os.environ.get("MOONCAKE_PG_LIB")
    enable_nccl_device = os.environ.get("MOONCAKE_ENABLE_NCCL_DEVICE", "0") == "1"

    with torch_dist(backend="mooncake") as (rank, world_size, group):
        arch = detect_cuda_arch()
        shape = (world_size, rows, cols)
        dtype = torch.bfloat16
        total_bytes = world_size * rows * cols * 2
        chunk_bytes = total_bytes // world_size

        # Reuses mooncake.pg's existing control plane and DTS (no second Coordinator).
        with D.mooncake.MooncakeContext.from_process_group(
            group,
            mooncake_root=mooncake_root,
            lib_path=lib_path,
        ) as ctx:
            fn = build_kernel(
                transfer_lanes=ctx.max_transfer_lanes,
                arch=arch,
                backend_config=ctx.backend_config(
                    arch=arch,
                    enable_nccl_device=enable_nccl_device,
                ),
            )
            exe = tvm_tirx.compile(fn, target="cuda")

            with ctx.alloc_window(total_bytes) as send_win, \
                 ctx.alloc_window(total_bytes) as recv_win, \
                 ctx.alloc_window(world_size * 8) as sig_win:
                # Verify symmetric region offsets across ranks before launching.
                local_offs = torch.tensor(
                    [recv_win.region_offset, sig_win.region_offset], dtype=torch.int64, device="cuda"
                )
                all_offs = torch.empty((world_size, 2), dtype=torch.int64, device="cuda")
                dist.all_gather_into_tensor(all_offs, local_offs, group=group)
                assert (all_offs == local_offs).all(), f"Non-symmetric DTS offsets: {all_offs.tolist()}"

                send = torch.from_dlpack(send_win.view(shape, dtype))
                recv = torch.from_dlpack(recv_win.view(shape, dtype))
                sig = torch.from_dlpack(sig_win.view((world_size,), torch.int64))
                status = torch.full((2,), -1, dtype=torch.int32, device="cuda")
                try:
                    torch.manual_seed(4000 + rank)
                    torch.randn(shape, dtype=dtype, device="cuda", out=send)
                    recv.zero_()
                    sig.zero_()

                    ref = torch.empty_like(send)
                    dist.all_to_all(list(ref.unbind(0)), list(send.unbind(0)), group=group)
                    torch.cuda.synchronize()
                    dist.barrier(group=group)

                    target_sig = 1
                    with tvm_ffi.use_torch_stream(
                        torch.cuda.stream(torch.cuda.current_stream())
                    ):
                        exe(
                            ctx.device_handle,
                            send_win.region_offset,
                            recv_win.region_offset,
                            sig_win.region_offset,
                            rank,
                            world_size,
                            chunk_bytes,
                            target_sig,
                            status,
                        )
                    torch.cuda.synchronize()
                    assert int(status[0].item()) == D.mooncake.TRANSFER_SUCCEEDED, (
                        f"rank={rank} put status={int(status[0].item())}"
                    )
                    assert int(status[1].item()) == D.mooncake.SIGNAL_REACHED, (
                        f"rank={rank} wait_signal status={int(status[1].item())}"
                    )
                    assert torch.equal(recv, ref), f"rank={rank} mismatch"

                    direct_peers = sum(
                        1
                        for p in range(world_size)
                        if p != rank and ctx.route_info(p).directly_addressable
                    )
                    if rank == 0:
                        print(
                            f"[PASS] examples/mooncake/alltoall.py: world={world_size}, "
                            f"direct_peers={direct_peers}, remote_peers={world_size - 1 - direct_peers}, "
                            f"shape={shape}"
                        )
                finally:
                    del send, recv, sig


if __name__ == "__main__":
    main()
