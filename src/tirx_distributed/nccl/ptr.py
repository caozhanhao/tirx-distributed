"""Device-side NCCL Window pointer lookups (LSA / Peer / Multimem).

Instead of wrapping NCCL's C++ copy/reduce templates (``reduce_copy.h``), these
4 thin pure ops translate an ``ncclWindow_t`` into a raw global device pointer
(``txl.Ptr("void")`` / ``void*``) that feeds directly into TIRx / ``txl.ptx``
instructions (``ld.global_``, ``st.global_``, ``multimem_ld_reduce``,
``multimem_st``, ``multimem_red``, ``cp.async``, etc.).
"""

from __future__ import annotations

from tirx_distributed.common.cuda_codegen import (
    CudaHelper,
    emit_func_call,
    register_cuda_codegen,
)
from tirx_distributed.common.ir import (
    define_device_op,
    emit_value_call,
    has_tvm_tirx,
    make_op_call,
    require_tvm_tirx,
    to_tir_expr,
)

from .config import NCCL_DEVICE_HEADER_TAG, ensure_nccl_header_tag

NCCL_PTR_OP_NAMES: tuple[str, ...] = (
    "dist.nccl.get_local_ptr",
    "dist.nccl.get_lsa_ptr",
    "dist.nccl.get_peer_ptr",
    "dist.nccl.get_lsa_multimem_ptr",
)

_PTR_OPS_REGISTERED = False


# ---------------------------------------------------------------------------
# Pure-Python CUDA helper codegen (offline testable)
# ---------------------------------------------------------------------------


def codegen_get_local_ptr() -> CudaHelper:
    return CudaHelper(
        helper_name="tirx_dist_nccl_get_local_ptr",
        c_signature="(const void* win, uint64_t offset)",
        body=(
            "  return ncclGetLocalPointer(\n"
            "      reinterpret_cast<ncclWindow_t>(const_cast<void*>(win)),\n"
            "      static_cast<size_t>(offset));"
        ),
        return_type="void*",
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
    )


def codegen_get_lsa_ptr() -> CudaHelper:
    return CudaHelper(
        helper_name="tirx_dist_nccl_get_lsa_ptr",
        c_signature="(const void* win, uint64_t offset, int32_t lsa_peer)",
        body=(
            "  return ncclGetLsaPointer(\n"
            "      reinterpret_cast<ncclWindow_t>(const_cast<void*>(win)),\n"
            "      static_cast<size_t>(offset),\n"
            "      static_cast<int>(lsa_peer));"
        ),
        return_type="void*",
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
    )


def codegen_get_peer_ptr() -> CudaHelper:
    return CudaHelper(
        helper_name="tirx_dist_nccl_get_peer_ptr",
        c_signature="(const void* win, uint64_t offset, int32_t peer)",
        body=(
            "  return ncclGetPeerPointer(\n"
            "      reinterpret_cast<ncclWindow_t>(const_cast<void*>(win)),\n"
            "      static_cast<size_t>(offset),\n"
            "      static_cast<int>(peer));"
        ),
        return_type="void*",
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
    )


def codegen_get_lsa_multimem_ptr() -> CudaHelper:
    return CudaHelper(
        helper_name="tirx_dist_nccl_get_lsa_multimem_ptr",
        c_signature="(const void* win, uint64_t offset, const void* ctx)",
        body=(
            "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
            "  return ncclGetLsaMultimemPointer(\n"
            "      reinterpret_cast<ncclWindow_t>(const_cast<void*>(win)),\n"
            "      static_cast<size_t>(offset),\n"
            "      comm);"
        ),
        return_type="void*",
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
    )


# ---------------------------------------------------------------------------
# Op & CodeGen registration
# ---------------------------------------------------------------------------


def register_nccl_ptrs() -> None:
    """Idempotently register the 4 pure NCCL window pointer lookup Ops and codegens."""
    global _PTR_OPS_REGISTERED
    ensure_nccl_header_tag()
    if _PTR_OPS_REGISTERED:
        return
    require_tvm_tirx()

    define_device_op(
        "dist.nccl.get_local_ptr",
        "NCCL Device API ncclGetLocalPointer(win, offset) -> void*.",
        [("win", "Registered ncclWindow_t."), ("offset", "Byte offset into window.")],
        return_dtype="void*",
        effect="pure",
    )
    define_device_op(
        "dist.nccl.get_lsa_ptr",
        "NCCL Device API ncclGetLsaPointer(win, offset, lsa_peer) -> void*.",
        [
            ("win", "Registered ncclWindow_t."),
            ("offset", "Byte offset into window."),
            ("lsa_peer", "Target rank within the LSA (NVLink/MNNVL) team (int32)."),
        ],
        return_dtype="void*",
        effect="pure",
    )
    define_device_op(
        "dist.nccl.get_peer_ptr",
        "NCCL Device API ncclGetPeerPointer(win, offset, peer) -> void*.",
        [
            ("win", "Registered ncclWindow_t."),
            ("offset", "Byte offset into window."),
            ("peer", "Target world rank reachable over LSA (int32)."),
        ],
        return_dtype="void*",
        effect="pure",
    )
    define_device_op(
        "dist.nccl.get_lsa_multimem_ptr",
        "NCCL Device API ncclGetLsaMultimemPointer(win, offset, comm) -> void*.",
        [
            ("win", "Registered ncclWindow_t."),
            ("offset", "Byte offset into window."),
            ("ctx", "Device pointer to ncclDevComm (created with lsa_multimem=True)."),
        ],
        return_dtype="void*",
        effect="pure",
    )

    register_cuda_codegen(
        "dist.nccl.get_local_ptr",
        lambda args, _attrs: emit_func_call(codegen_get_local_ptr(), args),
    )
    register_cuda_codegen(
        "dist.nccl.get_lsa_ptr",
        lambda args, _attrs: emit_func_call(codegen_get_lsa_ptr(), args),
    )
    register_cuda_codegen(
        "dist.nccl.get_peer_ptr",
        lambda args, _attrs: emit_func_call(codegen_get_peer_ptr(), args),
    )
    register_cuda_codegen(
        "dist.nccl.get_lsa_multimem_ptr",
        lambda args, _attrs: emit_func_call(codegen_get_lsa_multimem_ptr(), args),
    )

    _PTR_OPS_REGISTERED = True


# ---------------------------------------------------------------------------
# User-facing pure expression builders
# ---------------------------------------------------------------------------


def get_local_ptr(win, offset=0):
    """Return local device pointer ``ncclGetLocalPointer(win, offset)`` as ``void*``."""
    call = make_op_call("dist.nccl.get_local_ptr", [win, to_tir_expr(offset, "uint64")], {})
    return emit_value_call(call, name="local_ptr")


def get_lsa_ptr(win, offset, lsa_peer):
    """Return NVLink/MNNVL peer pointer ``ncclGetLsaPointer(win, offset, lsa_peer)`` as ``void*``."""
    call = make_op_call(
        "dist.nccl.get_lsa_ptr",
        [win, to_tir_expr(offset, "uint64"), to_tir_expr(lsa_peer, "int32")],
        {},
    )
    return emit_value_call(call, name="lsa_ptr")


def get_peer_ptr(win, offset, peer):
    """Return NVLink/MNNVL peer pointer ``ncclGetPeerPointer(win, offset, peer)`` as ``void*``."""
    call = make_op_call(
        "dist.nccl.get_peer_ptr",
        [win, to_tir_expr(offset, "uint64"), to_tir_expr(peer, "int32")],
        {},
    )
    return emit_value_call(call, name="peer_ptr")


def get_lsa_multimem_ptr(win, offset, ctx):
    """Return NVLS multicast address ``ncclGetLsaMultimemPointer(win, offset, comm)`` for ``T.ptx.multimem.*``."""
    call = make_op_call(
        "dist.nccl.get_lsa_multimem_ptr",
        [win, to_tir_expr(offset, "uint64"), ctx],
        {},
    )
    return emit_value_call(call, name="multimem_ptr")


if has_tvm_tirx():
    register_nccl_ptrs()

__all__ = [
    "NCCL_PTR_OP_NAMES",
    "get_local_ptr",
    "get_lsa_multimem_ptr",
    "get_lsa_ptr",
    "get_peer_ptr",
]
