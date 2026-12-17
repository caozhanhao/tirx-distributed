# tirx-distributed

Out-of-tree GPU communication bindings for [TVM TIRx](https://github.com/apache/tvm-tirx). Supports the NVIDIA NCCL 2.32+ Device API, plus experimental support for the [Mooncake](https://github.com/kvcache-ai/Mooncake/tree/czh/mooncake-device-api-exp) Device API.

> [!NOTE]
> **Experimental (`D.mooncake`)**: Mooncake support lives on the `exp/mooncake` branch and targets [`kvcache-ai/Mooncake@czh/mooncake-device-api-exp`](https://github.com/kvcache-ai/Mooncake/tree/czh/mooncake-device-api-exp).
> The current Mooncake Device API is exposed directly from `mooncake-pg`'s internal device transfer layer — originally designed for collectives — as an early prototype, **not** the final design or implementation; both host/device APIs and binary layouts are unstable.
> See the PoCs: [multi-route All-to-All](examples/mooncake/alltoall.py), [elastic collective (AllReduce)](examples/mooncake/allreduce_elastic.py), and [simplified elastic MoE dispatch/combine](examples/mooncake/moe_ep_elastic.py).

## Requirements & Install

- Python >= 3.10, Linux, C++17 host compiler (`CXX`, `g++`, or `clang++`)
- `apache-tvm-tirx`, `apache-tvm-ffi`
- CUDA 12.8+ (NVCC) and NVIDIA NCCL 2.32+ (`nccl_device.h` + matching `libnccl.so.2`, `D.nccl`)
- Optional: PyTorch (examples and GPU tests), `tirx-kernels` (`@txl.kernel` example)
- For the Mooncake Device API backend (`D.mooncake`), install `mooncake` from [kvcache-ai/Mooncake (`czh/mooncake-device-api-exp`)](https://github.com/kvcache-ai/Mooncake/tree/czh/mooncake-device-api-exp) with `WITH_PG=ON USE_CUDA=ON` (`mooncake.pg` with `libmooncake_pg.so` beside it)

```bash
pip install -e .                  # Base package (zero runtime dependencies)
pip install -e '.[tirx,examples]' # Include TIRx, FFI, PyTorch, and tirx-kernels
```

## API Overview

`import tirx_distributed as D`:

| Area | Key Symbols |
| --- | --- |
| **NCCL host runtime** | `D.nccl.NcclContext`, `NcclWindow` (zero-copy DLPack via `.view(...)`), `NcclDevCommConfig`, `D.nccl.backend_config(...)` |
| **NCCL window pointers** | `D.nccl.get_local_ptr`, `get_lsa_ptr`, `get_peer_ptr`, `get_lsa_multimem_ptr` |
| **NCCL barriers** | `D.nccl.barrier.lsa_sync`, `gin_sync`, `sync` (LSA / GIN / hybrid world, optional `timeout_cycles`) |
| **NCCL GIN** | `D.nccl.gin.put`, `put_value`, `get`, `signal`, `flush`, `flush_async`, `wait_request`, `{read,wait,reset}_{signal,counter}` |
| **Mooncake host & elastic** | `D.mooncake.MooncakeContext` (`connect`, `from_process_group`, `from_existing`, `activate_ranks`, `deactivate_ranks`, `join`, `push_link_events`, `sync_after_failure`), `MooncakeWindow`, `D.mooncake.backend_config(...)` |
| **Mooncake device ops** | `D.mooncake.{local_ptr,remote_ptr,route_type,is_direct}`, `put`, `put_async`, `wait_ticket`, `signal`, `read_signal`, `wait_signal` |

## Example: Hybrid All-to-All

Intra-node peers copy over NVLink (LSA) while remote peers transfer over GIN. See [examples/nccl/alltoall_hybrid.py](examples/nccl/alltoall_hybrid.py) for the complete host setup, window allocation, and runnable `torchrun` script:

```python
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
        cta = T.cuda.block_idx("x")
        tid = T.cuda.thread_idx("x")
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
                    # Start just past the local LSA team and wrap at the end of the world.
                    peer = (start_lsa + lsa_size + r) % nranks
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
```

## Running Examples & Tests

```bash
# NCCL examples
torchrun --standalone --nproc_per_node=2 examples/nccl/alltoall_hybrid.py
torchrun --standalone --nproc_per_node=2 examples/nccl/allreduce_rmsnorm_multimem.py
torchrun --standalone --nproc_per_node=2 examples/nccl/allreduce_lsa_txl.py

# Mooncake examples (MOONCAKE_ROOT points to the matching Mooncake source tree for device headers)
MOONCAKE_ROOT=/path/to/Mooncake torchrun --standalone --nproc_per_node=2 examples/mooncake/alltoall.py  # 2 GPUs: multi-route All-to-All
MOONCAKE_ROOT=/path/to/Mooncake python3 examples/mooncake/allreduce_elastic.py                         # 3 GPUs: elastic collective + recovery
MOONCAKE_ROOT=/path/to/Mooncake python3 examples/mooncake/moe_ep_elastic.py                            # 3 GPUs: simplified elastic MoE dispatch/combine

# Offline + 0-GPU TIRx codegen tests
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Multi-GPU tests (see tests/README.md for full matrix & backend options)
TIRX_DISTRIBUTED_RUN_GPU_TESTS=1 \
  torchrun --standalone --nproc_per_node=2 -m unittest discover -s tests -p 'test_gpu_*.py' -v
```

See [tests/README.md](tests/README.md) for the full test layout and multi-GPU matrix options.
