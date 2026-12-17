"""``tirx-distributed`` — TIRx bindings & build/codegen infrastructure for GPU communication libraries.

Canonical import: ``import tirx_distributed as D``

This package intentionally provides **no** cross-backend portable abstraction
layer and **no** custom TIR compilation pipeline. Instead, it handles the
low-level TIRx/CUDA/host-ABI infrastructure once in :mod:`tirx_distributed.common` and
exposes direct, first-class TIRx bindings per communication library:

* :mod:`tirx_distributed.nccl` — NVIDIA NCCL Device API bindings:
  - ``D.nccl.gin.*`` (GPU-Initiated Networking RDMA puts/gets/signals/counters)
  - ``D.nccl.get_{local,lsa,peer,lsa_multimem}_ptr`` (pure NVLink/MNNVL & NVLS
    multicast pointer lookups feeding ``txl.ptx.ld.global_``, ``txl.ptx.st.global_``,
    ``T.ptx.multimem_ld_reduce`` and ``T.ptx.multimem_st``)
  - ``D.nccl.barrier.{lsa_sync,gin_sync,sync}`` (one-shot LSA / GIN / hybrid barriers)
  - ``D.nccl.backend_config(...)`` + on-demand compiled host shim
    (``D.nccl.NcclContext`` / ``D.nccl.NcclWindow``)
* ``D.mooncake`` — experimental thread-level transfers and elastic groups over Mooncake PG.
* Kernels compile directly with stock ``txl.Kernel.compile()`` or
  ``tvm_tirx.compile(...)``.
"""

from __future__ import annotations

from . import common, mooncake, nccl
from .common.ir import has_tvm_tirx

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "common",
    "has_tvm_tirx",
    "mooncake",
    "nccl",
]
