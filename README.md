# tirx-distributed

Out-of-tree GPU communication bindings for [TVM TIRx](https://github.com/apache/tvm-tirx). Currently supports the NVIDIA NCCL 2.32+ Device API.

> [!NOTE]
> **Experimental (`D.mooncake`)**: An early prototype of [Mooncake](https://github.com/kvcache-ai/Mooncake) Device API bindings — including elastic collective and simplified MoE EP PoCs — is available on the [`exp/mooncake`](https://github.com/caozhanhao/tirx-distributed/tree/exp/mooncake) branch, targeting [`kvcache-ai/Mooncake@czh/mooncake-device-api-exp`](https://github.com/kvcache-ai/Mooncake/tree/czh/mooncake-device-api-exp).

## Requirements & Install

- Python >= 3.10
- `apache-tvm-tirx`, `apache-tvm-ffi`
- CUDA 12.8+ and NVIDIA NCCL 2.32+
- Optional: PyTorch (examples and GPU tests), `tirx-kernels` (`@txl.kernel` example)

```bash
pip install -e .
```

## API Overview

`import tirx_distributed as D`:

| Area | Key Symbols |
| --- | --- |
| **Host runtime** | `D.nccl.NcclContext`, `NcclWindow` (zero-copy DLPack via `.view(...)`), `NcclDevCommConfig`, `D.nccl.backend_config(...)` |
| **Window pointers** | `D.nccl.get_local_ptr`, `get_lsa_ptr`, `get_peer_ptr`, `get_lsa_multimem_ptr` |
| **Barriers** | `D.nccl.barrier.lsa_sync`, `gin_sync`, `sync` (LSA / GIN / hybrid world, optional `timeout_cycles`) |
| **GIN** | `D.nccl.gin.put`, `put_value`, `get`, `signal`, `flush`, `flush_async`, `wait_request`, `{read,wait,reset}_{signal,counter}` |

## Example: Hybrid All-to-All

Intra-node peers copy over NVLink (LSA) while remote peers transfer over GIN:

```python
import torch, tvm_ffi, tvm_tirx
from tvm_tirx.script import tirx as T
import tirx_distributed as D

def build_alltoall(backend_config, num_ctas=16, block_size=256):
    total_threads = num_ctas * block_size

    @T.function
    def alltoall_hybrid(
        ctx: T.Ptr("void"), send_win: T.Ptr("void"), recv_win: T.Ptr("void"),
        rank: T.int32, nranks: T.int32, lsa_rank: T.int32, lsa_size: T.int32, chunk_vec4: T.int64,
    ):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=num_ctas, block=block_size), backend_config=backend_config)
        cta, tid = T.cuda.block_idx("x"), T.cuda.thread_idx("x")
        gid = cta * block_size + tid

        # Partition world ranks into intra-node LSA [start_lsa, start_lsa + lsa_size) and `num_remote` peers outside it.
        start_lsa = rank - lsa_rank
        num_remote = nranks - lsa_size
        # Each peer chunk is chunk_vec4 x 16B (uint32x4); our outgoing data always lands at slot `rank` on every peer.
        chunk_bytes = T.cast(chunk_vec4, "uint64") * 16
        dst_base = rank * chunk_bytes

        # Snapshot signal baseline BEFORE the entry barrier so early remote puts are never missed.
        sig_base = D.nccl.gin.read_signal(ctx, context_id=0, sharing="gpu", signal_id=0)
        # Wait until all ranks have populated send_win and are ready to receive into recv_win.
        D.nccl.barrier.sync(ctx, cta, team="world", coop="cta", sharing="gpu", memory_order="acquire", fence="none")

        # 1. Remote peers (inter-node): CTA 0 posts one GIN put per remote peer while CTAs 1..N overlap LSA copies.
        if cta == 0:
            for pi in range(T.ceildiv(num_remote, block_size)):
                r = tid + pi * block_size
                if r < num_remote:
                    # Map compact remote index [0, num_remote) -> world rank, skipping our LSA range.
                    peer = T.if_then_else(r < start_lsa, r, r + lsa_size)
                    # Push local send_win[peer] -> peer's recv_win[rank] and increment peer's signal 0 on landing.
                    D.nccl.gin.put(
                        ctx, peer, recv_win, dst_base, send_win, peer * chunk_bytes, chunk_bytes,
                        context_id=0, team="world", coop="thread", sharing="gpu",
                        remote_action="weak_signal_inc", signal_id=0,
                    )
            if num_remote > 0:
                # Wait for all remote puts into our recv_win, then flush local outgoing puts so send_win is reusable.
                D.nccl.gin.wait_signal(ctx, sig_base + num_remote, context_id=0, coop="cta", sharing="gpu", signal_id=0)
                D.nccl.gin.flush(ctx, context_id=0, coop="cta", sharing="gpu")

        # 2. Local peers (intra-node NVLink): all CTAs copy 128-bit uint32x4 vectors in rotated peer order.
        for step in range(lsa_size):
            lp = (lsa_rank + step) % lsa_size
            # Cast raw NCCL window pointers to typed 128-bit vector views for coalesced LDG.128 / STG.128.
            src_v4 = T.decl_tensor(D.nccl.get_local_ptr(send_win, (start_lsa + lp) * chunk_bytes),
                                   ty_args=[T.Tensor((chunk_vec4,), "uint32x4")])
            dst_v4 = T.decl_tensor(D.nccl.get_lsa_ptr(recv_win, dst_base, lp),
                                   ty_args=[T.Tensor((chunk_vec4,), "uint32x4")])
            for it in range(T.ceildiv(chunk_vec4, total_threads)):
                idx = gid + it * total_threads
                if idx < chunk_vec4:
                    dst_v4[idx] = src_v4[idx]

        # Hierarchical world barrier (LSA + rail GIN) publishes NVLink writes; fence="none" since GIN already flushed.
        D.nccl.barrier.sync(ctx, cta, team="world", coop="cta", sharing="gpu", memory_order="acq_rel", fence="none")
    return alltoall_hybrid

# Host setup: allocate 1 GIN context, 1 signal slot, and 1 hybrid barrier slot per CTA.
num_ctas, block_size = 16, 256
cfg = D.nccl.NcclDevCommConfig.gin(contexts=1, signals=1, hybrid_barriers=num_ctas)
with D.nccl.NcclContext.from_process_group(group, config=cfg) as ctx:
    # Compile directly with stock tvm_tirx (backend_config injects NCCL headers, C++17, and active GIN macros).
    exe = tvm_tirx.compile(build_alltoall(ctx.backend_config(arch="sm_90a"), num_ctas, block_size), target="cuda")
    # Allocate collective symmetric windows and expose them to PyTorch zero-copy via DLPack.
    with ctx.alloc_window(total_bytes, flags="coll_symmetric") as send_win, \
         ctx.alloc_window(total_bytes, flags="coll_symmetric") as recv_win:
        send = torch.from_dlpack(send_win.view(shape, torch.bfloat16))
        recv = torch.from_dlpack(recv_win.view(shape, torch.bfloat16))
        try:
            torch.randn(shape, dtype=torch.bfloat16, device="cuda", out=send)
            # Launch on PyTorch's current CUDA stream so prior PyTorch ops are ordered before the kernel.
            with tvm_ffi.use_torch_stream(torch.cuda.stream(torch.cuda.current_stream())):
                exe(ctx.device_ptr, send_win.device_handle, recv_win.device_handle,
                    ctx.rank, ctx.nranks, ctx.lsa_rank, ctx.lsa_size, chunk_bytes // 16)
        finally:
            # Release PyTorch DLPack leases before exiting `with` closes the underlying NCCL windows.
            del send, recv
```

## Running Examples & Tests

```bash
# Examples
torchrun --standalone --nproc_per_node=2 examples/alltoall_hybrid.py
torchrun --standalone --nproc_per_node=2 examples/allreduce_rmsnorm_multimem.py
torchrun --standalone --nproc_per_node=2 examples/allreduce_lsa_txl.py

# Offline + 0-GPU TIRx codegen tests
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Multi-GPU tests (see tests/README.md for full matrix & backend options)
TIRX_DISTRIBUTED_RUN_GPU_TESTS=1 \
  torchrun --standalone --nproc_per_node=2 -m unittest discover -s tests -p 'test_gpu_*.py' -v
```

See [tests/README.md](tests/README.md) for the full test layout and multi-GPU matrix options.
