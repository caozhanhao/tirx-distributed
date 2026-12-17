# Do NOT enable `from __future__ import annotations` in a tirx-lite (`txl`) module:
# `@txl.kernel` evaluates live parameter annotations at decoration time.
"""Intra-node NVLink / MNNVL LSA FP32 AllReduce via ``@txl.kernel()`` (128-bit ``v4.f32``).

Demonstrates ``tirx-lite`` (``TIRx-kernels`` frontend) integration with NCCL LSA:
- Standard PyTorch tensor input/output staged into a symmetric ``NcclWindow``
- Direct peer reads over NVLink / MNNVL via ``D.nccl.get_lsa_ptr`` + 128-bit ``txl.ptx``
- One-shot CTA-scoped ``D.nccl.barrier.lsa_sync(..., multimem=False)`` (no NVLS required)
- Passes ``tirx_kernels.tirx_lite.low_level_ir.check_low_level_ir``

Run (requires ``tvm_tirx`` + ``tirx_kernels`` + PyTorch + NCCL 2.32.x)::

    torchrun --nproc_per_node=2 examples/nccl/allreduce_lsa_txl.py
"""

import sys
from pathlib import Path
from typing import Optional

import tirx_distributed as D

try:
    from .._common import detect_cuda_arch, torch_dist
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from _common import detect_cuda_arch, torch_dist


def build_kernel(
    *,
    lsa_size: int = 8,
    num_ctas: int = 16,
    block_size: int = 256,
    arch: str = "sm_90a",
    backend_config: Optional[dict] = None,
):
    import tirx_kernels.tirx_lite as txl

    if lsa_size <= 0 or num_ctas <= 0 or block_size <= 0:
        raise ValueError("lsa_size, num_ctas, and block_size must be positive")

    cfg = backend_config or D.nccl.backend_config(arch=arch, gin_backends=("proxy",))
    total_threads = num_ctas * block_size
    n_elems = txl.int64()

    @txl.kernel()
    def allreduce_lsa_f32(
        ctx: txl.Ptr("void"),
        win: txl.Ptr("void"),
        inp: txl.Tensor((n_elems,), "float32"),
        out: txl.Tensor((n_elems,), "float32"),
        lsa_rank: "int32",
        num_vec4: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=num_ctas, block=block_size),
            backend_config=cfg,
        )

        cta = txl.cta_id()
        gid = cta * block_size + txl.thread_id()
        n_iters = (num_vec4 + total_threads - 1) // total_threads
        acc = [txl.local_scalar("float32") for _ in range(4)]
        peer_v = [txl.local_scalar("float32") for _ in range(4)]

        # 1. Stage local partial tensor into the symmetric LSA window.
        with txl.serial(n_iters) as it:
            vec_idx = gid + it * total_threads
            with txl.if_(vec_idx < num_vec4), txl.then_():
                idx4 = txl.cast(vec_idx, "int64") * 4
                byte_off = txl.cast(vec_idx, "uint64") * 16
                txl.ptx.ld.global_.v4.f32(*acc, inp.ptr_to([idx4]))
                txl.ptx.st.global_.v4.f32(D.nccl.get_local_ptr(win, byte_off), *acc)

        D.nccl.barrier.lsa_sync(ctx, cta, coop="cta", multimem=False, memory_order="acq_rel")

        # 2. Sum every LSA peer's window slice directly over NVLink in rotated order.
        with txl.serial(n_iters) as it:
            vec_idx = gid + it * total_threads
            with txl.if_(vec_idx < num_vec4), txl.then_():
                idx4 = txl.cast(vec_idx, "int64") * 4
                byte_off = txl.cast(vec_idx, "uint64") * 16
                txl.ptx.ld.global_.v4.f32(*acc, D.nccl.get_local_ptr(win, byte_off))
                for step in range(1, lsa_size):
                    peer = (lsa_rank + step) % lsa_size
                    txl.ptx.ld.global_.v4.f32(*peer_v, D.nccl.get_lsa_ptr(win, byte_off, peer))
                    for k in range(4):
                        txl.assign(acc[k], acc[k] + peer_v[k])
                txl.ptx.st.global_.v4.f32(out.ptr_to([idx4]), *acc)

        D.nccl.barrier.lsa_sync(ctx, cta, coop="cta", multimem=False, memory_order="acq_rel")

    return allreduce_lsa_f32


def main() -> None:
    import torch
    import torch.distributed as dist
    import tvm_ffi

    num_ctas, block_size = 16, 256
    shape = (1024, 4096)

    with torch_dist() as (rank, world_size, group):
        arch = detect_cuda_arch()
        torch.manual_seed(1234 + rank)
        x = torch.randn(shape, dtype=torch.float32, device="cuda")
        out = torch.empty_like(x)
        ref = x.clone()
        dist.all_reduce(ref)

        config = D.nccl.NcclDevCommConfig.lsa(barriers=num_ctas)
        with D.nccl.NcclContext.from_process_group(group, config=config) as ctx:
            props = ctx.query_properties()
            assert props.device_api_support, "NCCL Device API not supported"
            assert props.n_lsa_teams == 1, f"Expected single LSA team, got {props.n_lsa_teams}"

            exe = build_kernel(
                lsa_size=ctx.lsa_size,
                num_ctas=num_ctas,
                block_size=block_size,
                arch=arch,
                backend_config=ctx.backend_config(arch=arch, gin_backends=("proxy",)),
            ).compile()

            with ctx.alloc_window(x.nbytes) as win:
                with tvm_ffi.use_torch_stream(torch.cuda.stream(torch.cuda.current_stream())):
                    exe(
                        ctx.device_ptr,
                        win.device_handle,
                        x.view(-1),
                        out.view(-1),
                        ctx.lsa_rank,
                        x.numel() // 4,
                    )
                torch.cuda.synchronize()

        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
        if rank == 0:
            print(f"[PASS] allreduce_lsa_txl: world={world_size}, shape={shape}")


if __name__ == "__main__":
    main()
