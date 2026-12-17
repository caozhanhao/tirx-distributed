# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from NVIDIA NCCL:
# https://github.com/NVIDIA/nccl/blob/v2.32.3-1/docs/examples/07_kernel_fusion/02_rmsnorm_multimem/c/main.cu
# Rewritten in TIRx with vectorized multimem operations and CTA-local RMSNorm.

"""Zero-Copy 3-Phase Fused ReduceScatter -> RMSNorm -> AllGather via ``@T.function``.

Comm-compute fusion example (TIRx port of NCCL ``07_kernel_fusion/02_rmsnorm_multimem``):
1. Upstream GEMM writes its local partial activation *directly* into the symmetric
   ``NcclWindow`` via zero-copy DLPack (``win.view``) — eliminating the staging copy.
2. One fused TIRx kernel executes all three phases over ``win`` in-place:
   - **Reduce-Scatter**: 128-bit ``T.ptx.multimem_ld_reduce`` on this rank's token shard
   - **RMSNorm**: built-in ``T.cuda.cta_sum`` + ``T.rsqrt`` (zero manual warp-shuffle PTX)
   - **All-Gather**: scale by ``weight`` and multicast back via 128-bit ``T.ptx.multimem_st``

Run (requires single LSA domain with NVLS Multimem support, e.g. NVSwitch H20 / B300)::

    torchrun --nproc_per_node=2 examples/nccl/allreduce_rmsnorm_multimem.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import tirx_distributed as D

try:
    from .._common import detect_cuda_arch, torch_dist
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from _common import detect_cuda_arch, torch_dist


def build_kernel(
    *,
    hidden_size: int = 4096,
    eps: float = 1e-6,
    num_ctas: int = 16,
    block_size: int = 256,
    arch: str = "sm_90a",
    backend_config: dict | None = None,
):
    from tvm_tirx.script import tirx as T

    if hidden_size <= 0 or hidden_size % 4 != 0:
        raise ValueError(f"hidden_size must be a positive multiple of 4, got {hidden_size}")
    if block_size <= 0 or block_size > 1024 or block_size % 32 != 0:
        raise ValueError(f"block_size must be a multiple of 32 in (0, 1024], got {block_size}")
    num_warps = block_size // 32
    if num_warps & (num_warps - 1) != 0:
        raise ValueError(f"block_size // 32 must be a power of two for T.cuda.cta_sum, got {num_warps}")
    if hidden_size * 4 > 44 * 1024:
        raise ValueError(f"hidden_size={hidden_size} exceeds 44 KiB static smem budget")

    cfg = backend_config or D.nccl.backend_config(arch=arch, gin_backends=("proxy",))
    n_tiles = (hidden_size + block_size * 4 - 1) // (block_size * 4)

    @T.function
    def rmsnorm_multimem_3phase(
        ctx: T.Ptr("void"),
        win: T.Ptr("void"),
        weight: T.Tensor((hidden_size,), "float32"),
        lsa_rank: T.int32,
        tokens_per_rank: T.int32,
    ):
        T.device_entry(
            launch=T.cuda.LaunchConfig(grid=num_ctas, block=block_size),
            backend_config=cfg,
        )

        cta = T.cuda.block_idx("x")
        tid = T.cuda.thread_idx("x")

        x_smem = T.alloc_shared([hidden_size], "float32")
        scratch = T.alloc_shared([num_warps], "float32")
        v = T.alloc_local([4], "float32")

        # Wait until every rank's upstream GEMM writes to `win` are visible over NVLS.
        D.nccl.barrier.lsa_sync(ctx, cta, coop="cta", multimem=True, memory_order="acq_rel")

        # Each rank owns a disjoint slice [lsa_rank * tokens_per_rank, (lsa_rank + 1) * tokens_per_rank).
        local_row: T.int32 = cta
        while local_row < tokens_per_rank:
            row_base = (T.cast(lsa_rank, "uint64") * tokens_per_rank + local_row) * hidden_size

            # Phase 1 (Reduce-Scatter): NVLS multicast load-reduce -> smem + sum(x^2).
            ss: T.float32 = 0.0
            for ki in range(n_tiles):
                col = (ki * block_size + tid) * 4
                if col < hidden_size:
                    byte_off = (row_base + col) * 4
                    mc_ptr = D.nccl.get_lsa_multimem_ptr(win, byte_off, ctx)
                    T.ptx.multimem_ld_reduce.relaxed.sys.global_.add.v4.f32(
                        v[0], v[1], v[2], v[3], mc_ptr
                    )
                    for k in T.unroll(4):
                        ss += v[k] * v[k]
                        x_smem[col + k] = v[k]

            # Phase 2 (RMSNorm): built-in CTA-wide sum reduction -> inv_rms.
            total_ss = T.cuda.cta_sum(ss, num_warps, scratch.ptr_to([0]))
            inv_rms = T.rsqrt(total_ss / T.float32(hidden_size) + T.float32(eps))

            # Phase 3 (All-Gather): normalize + scale -> NVLS multicast store to all ranks.
            for ki in range(n_tiles):
                col = (ki * block_size + tid) * 4
                if col < hidden_size:
                    byte_off = (row_base + col) * 4
                    mc_ptr = D.nccl.get_lsa_multimem_ptr(win, byte_off, ctx)
                    for k in T.unroll(4):
                        v[k] = x_smem[col + k] * inv_rms * weight[col + k]
                    T.ptx.multimem_st.relaxed.sys.global_.v4.f32(
                        mc_ptr, v[0], v[1], v[2], v[3]
                    )

            T.cuda.cta_sync()
            local_row += num_ctas

        # Ensure every rank's multicast stores are globally visible across NVLS.
        D.nccl.barrier.lsa_sync(ctx, cta, coop="cta", multimem=True, memory_order="acq_rel")

    return rmsnorm_multimem_3phase


def main() -> None:
    import torch
    import torch.distributed as dist
    import tvm_ffi
    import tvm_tirx

    num_tokens, hidden, eps = 256, 4096, 1e-6
    num_ctas, block_size = 16, 256

    with torch_dist() as (rank, world_size, group):
        assert num_tokens % world_size == 0, (
            f"num_tokens ({num_tokens}) must be divisible by world_size ({world_size})"
        )
        arch = detect_cuda_arch()
        tokens_per_rank = num_tokens // world_size
        nbytes = num_tokens * hidden * 4

        torch.manual_seed(42)
        weight = torch.randn((hidden,), dtype=torch.float32, device="cuda")

        # Simulate a TP row-parallel down-projection whose output lands straight in `NcclWindow`.
        torch.manual_seed(3000 + rank)
        act = torch.randn((num_tokens, 1024), dtype=torch.float32, device="cuda")
        w_down = torch.randn((1024, hidden), dtype=torch.float32, device="cuda") * 0.02

        config = D.nccl.NcclDevCommConfig.lsa(barriers=num_ctas, multimem=True)
        with D.nccl.NcclContext.from_process_group(group, config=config) as ctx:
            props = ctx.query_properties()
            assert props.device_api_support, "NCCL Device API not supported"
            assert props.n_lsa_teams == 1, f"Expected single LSA team, got {props.n_lsa_teams}"
            assert props.multimem_support, "NVLS multimem not supported on this topology"

            fn = build_kernel(
                hidden_size=hidden,
                eps=eps,
                num_ctas=num_ctas,
                block_size=block_size,
                arch=arch,
                backend_config=ctx.backend_config(arch=arch, gin_backends=("proxy",)),
            )
            exe = tvm_tirx.compile(fn, target="cuda")

            with ctx.alloc_window(nbytes) as win:
                buf = torch.from_dlpack(win.view((num_tokens, hidden), torch.float32))
                try:
                    torch.matmul(act, w_down, out=buf)

                    ref = buf.clone()
                    dist.all_reduce(ref)
                    ref = ref * torch.rsqrt(ref.pow(2).mean(dim=-1, keepdim=True) + eps) * weight

                    with tvm_ffi.use_torch_stream(
                        torch.cuda.stream(torch.cuda.current_stream())
                    ):
                        exe(
                            ctx.device_ptr,
                            win.device_handle,
                            weight,
                            ctx.lsa_rank,
                            tokens_per_rank,
                        )
                    torch.cuda.synchronize()
                    torch.testing.assert_close(buf, ref, atol=1e-4, rtol=1e-4)

                    if rank == 0:
                        print(
                            f"[PASS] allreduce_rmsnorm_multimem: "
                            f"world={world_size}, shape=({num_tokens}, {hidden})"
                        )
                finally:
                    del buf


if __name__ == "__main__":
    main()
