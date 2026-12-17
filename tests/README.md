# Testing tirx-distributed

Run from the repository root. The tests put the checkout's `src/` on the
import path. Installation of the package is unnecessary.

## Offline

```sh
python3 -m py_compile tests/*.py
python3 -m unittest discover -s tests -v
```

The offline cases use the standard library. Native compilation tests use
`CXX`, then `g++` or `clang++`, and temporary cache directories. They skip
if no compiler is configured or found. The CUDA specialization matrix checks the Python
emitters and their ABI projections without invoking a CUDA compiler.
Mooncake tests cover path discovery, CUDA emitters and the host runtime with a mock PG library.

## CUDA source generation

With `tvm_tirx` and `tvm_ffi` installed, discovery also compiles the GPU test
kernels and examples to CUDA source. Installing `tirx_kernels` enables the
two tirx-lite checks. To run just this layer, use

```sh
python3 -m unittest tests.test_tirx_integration -v
```

The tests enable `TVM_TIRX_COMPILE_FORCE_FALLBACK=1` locally and specify
`sm_90a`. This checks TIRx tracing, IR, helper definitions and call sites.
The Mooncake examples also compile to CUDA source without loading Mooncake PG.
Compilation against vendor headers and device execution still need a CUDA host.

## Multi-GPU

Use the [GPU toolchain](../README.md#requirements--install), CUDA PyTorch with
Gloo, and one visible GPU per local rank. Leave TIRx fallback mode unset.
GDAKI needs a compatible GPU-initiated RDMA path. Proxy tests require the NCCL
proxy transport and a supported network. LSA peer tests need at least two
mapped ranks per team. NVLS tests also need multicast support on every rank.

```sh
TIRX_DISTRIBUTED_RUN_GPU_TESTS=1 \
  torchrun --standalone --nproc_per_node=2 -m unittest discover -s tests -v

TIRX_DISTRIBUTED_RUN_GPU_TESTS=1 TIRX_DISTRIBUTED_GIN_TYPE=proxy NCCL_LSA_TEAM_SIZE=1 \
  torchrun --standalone --nproc_per_node=3 -m unittest discover -s tests -v
```

Vary the rank count (2, 3 or more), GIN backend (`gdaki` by default, or
`proxy`) and LSA layout independently. Run once with the default LSA layout
for peer and NVLS tests and once with `NCCL_LSA_TEAM_SIZE=1` for cross-team
traffic. All ranks must run the same selection. To isolate one module,
replace `discover -s tests` with e.g. `tests.test_gpu_gin_advanced`.

For a proxy GET followed by `flush()` on NCCL 2.32.7, provision at least
one indexed signal even if the kernel sends no notifications. The IB
proxy uses the signal buffer's registration for the GET visibility flush.
With no signals or GIN barriers the registration can be absent, causing
a crash in `ncclRmaIbProxyIFlush`. The runtime reserves this slot for
proxy and automatic backend selection when needed. The explicit GET test
requests zero signals and checks the registration before launch.
`ctx.gin_signal_count` counts usable indexed slots, including this extra
slot when provisioned. `ctx.gin_signal_pool_size` also counts NCCL's private
barrier slots and is for diagnostics only.

Each rank uses the next rank as its ring destination and receives from its
predecessor. Topology-dependent skips are coordinated across ranks. A single
Gloo group bootstraps the dedicated NCCL contexts, with process-exit cleanup
only for a group created by this suite. Each test releases its windows in
reverse acquisition order before closing the context.
