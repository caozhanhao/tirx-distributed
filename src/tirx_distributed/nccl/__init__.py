"""NCCL Device API bindings for TIRx.

Surface:
- ``D.nccl.gin.*``                                 — GPU-Initiated Networking (RDMA puts/gets/signals/counters)
- ``D.nccl.get_{local,lsa,peer,lsa_multimem}_ptr`` — pure NVLink/MNNVL & NVLS multicast pointer lookups
  (feed directly into ``txl.ptx.ld/st.global_`` and ``txl.ptx.multimem_ld_reduce`` / ``multimem_st``)
- ``D.nccl.barrier.{lsa_sync,gin_sync,sync}``      — stateless one-shot LSA / GIN / hybrid barriers
- ``D.nccl.backend_config(...)``                   — NVCC + C++17 + NCCL include discovery + GIN feature macros
- ``D.nccl.NcclContext`` / ``NcclWindow`` / ``NcclDevCommConfig`` — thin on-demand compiled host shim
"""

from . import barrier, gin
from .config import backend_config, discover_nccl_paths
from .ptr import (
    get_local_ptr,
    get_lsa_multimem_ptr,
    get_lsa_ptr,
    get_peer_ptr,
)
from .runtime import (
    NcclCommProperties,
    NcclContext,
    NcclDevCommConfig,
    NcclShimError,
    NcclWindow,
)

__all__ = [
    "NcclCommProperties",
    "NcclContext",
    "NcclDevCommConfig",
    "NcclShimError",
    "NcclWindow",
    "backend_config",
    "barrier",
    "discover_nccl_paths",
    "get_local_ptr",
    "get_lsa_multimem_ptr",
    "get_lsa_ptr",
    "get_peer_ptr",
    "gin",
]
