"""Direct TIRx bindings for NCCL Device API Barriers: ``D.nccl.barrier.*``.

Provides stateless one-shot barrier calls backed by NCCL's session helpers
(construct -> sync -> destruct, persisting epochs in ``comm.resourceWindow``):

* ``D.nccl.barrier.lsa_sync`` — intra-LSA (NVLink / MNNVL) barrier, optional NVLS multimem
* ``D.nccl.barrier.gin_sync`` — inter-node GIN barrier (rail or world, single or all contexts, put/get drain fence)
* ``D.nccl.barrier.sync``     — hybrid hierarchical barrier (world / rail / lsa, combining LSA + GIN automatically)
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from tirx_distributed.common.cuda_codegen import (
    CudaHelper,
    emit_func_call,
    register_cuda_codegen,
)
from tirx_distributed.common.ir import (
    define_device_op,
    emit_value_call,
    emit_void_call,
    get_attr,
    has_tvm_tirx,
    make_op_call,
    require_tvm_tirx,
    to_tir_expr,
)

from ._spec import (
    COOP_MAP,
    MEMORY_ORDER_MAP,
    SHARING_MAP,
    Coop,
    MemoryOrder,
    Sharing,
    flush_memory_order_cpp,
    normalize_choice,
)
from .config import NCCL_DEVICE_HEADER_TAG, ensure_nccl_header_tag

GinBarrierTeam = Literal["rail", "world"]
HybridBarrierTeam = Literal["world", "rail", "lsa"]
FenceBit = Literal["none", "put", "get"]
Fence = Literal["none", "put", "get", "put|get", "get|put"]

NCCL_BARRIER_OP_NAMES: tuple[str, ...] = (
    "dist.nccl.barrier.lsa_sync",
    "dist.nccl.barrier.lsa_sync_timeout",
    "dist.nccl.barrier.gin_sync",
    "dist.nccl.barrier.gin_sync_timeout",
    "dist.nccl.barrier.sync",
    "dist.nccl.barrier.sync_timeout",
)

_FENCE_BIT_MAP: dict[str, tuple[str, str]] = {
    "none": ("ncclGinFenceLevel::None", "none"),
    "put": ("ncclGinFenceLevel::Put", "put"),
    "get": ("ncclGinFenceLevel::Get", "get"),
}

_GIN_BARRIER_TEAMS: dict[str, tuple[str, str]] = {
    "rail": ("ncclTeamTagRail{}", "rail"),
    "world": ("ncclTeamTagWorld{}", "world"),
}

_HYBRID_BARRIER_TEAMS: dict[str, tuple[str, str]] = {
    "world": ("ncclTeamTagWorld{}", "world"),
    "rail": ("ncclTeamTagRail{}", "rail"),
    "lsa": ("ncclTeamTagLsa{}", "lsa"),
}

_BARRIER_OPS_REGISTERED = False


def normalize_fence(fence: str | Iterable[str]) -> str:
    """Normalize ``fence`` (``"none"``, ``"put"``, ``"get"``, ``"put|get"``) to canonical string."""
    if isinstance(fence, str):
        parts = [p.strip().lower() for p in fence.split("|") if p.strip()]
    else:
        parts = [str(p).strip().lower() for p in fence if str(p).strip()]

    if not parts:
        return "none"

    selected: list[str] = []
    for part in parts:
        if part not in _FENCE_BIT_MAP:
            raise ValueError(
                f"Invalid fence entry {part!r}; expected entries from {tuple(_FENCE_BIT_MAP)}"
            )
        if part != "none" and part not in selected:
            selected.append(part)

    if not selected:
        return "none"
    # Canonical deterministic order: put before get (or sorted: get, put).
    selected.sort()
    return "|".join(selected)


def format_fence_cpp(canonical_fence: str) -> tuple[str, str]:
    parts = [p for p in canonical_fence.split("|") if p]
    if not parts or parts == ["none"]:
        return _FENCE_BIT_MAP["none"]
    cpp_exprs = [_FENCE_BIT_MAP[p][0] for p in parts]
    suffixes = [_FENCE_BIT_MAP[p][1] for p in parts]
    if len(cpp_exprs) == 1:
        return cpp_exprs[0], suffixes[0]
    return f"({' | '.join(cpp_exprs)})", "_".join(suffixes)


# ---------------------------------------------------------------------------
# Pure-Python CUDA helper codegen (offline testable)
# ---------------------------------------------------------------------------


def codegen_lsa_barrier_sync(
    *,
    coop: str = "cta",
    multimem: bool = False,
    memory_order: str = "acq_rel",
    with_timeout: bool = False,
) -> CudaHelper:
    """Generate a one-shot ``ncclLsaBarrierSession`` sync helper."""
    coop = normalize_choice(coop, COOP_MAP, "coop")
    memory_order = normalize_choice(memory_order, MEMORY_ORDER_MAP, "memory_order")
    if not isinstance(multimem, bool):
        raise ValueError(f"multimem must be bool, got {multimem!r}")

    coop_cpp, coop_sfx = COOP_MAP[coop]
    ord_cpp, ord_sfx = MEMORY_ORDER_MAP[memory_order]
    mm_sfx = "mm" if multimem else "uc"
    mm_cpp = "true" if multimem else "false"
    t_sfx = "timeout_" if with_timeout else ""

    helper_name = f"tirx_dist_nccl_lsa_barrier_{t_sfx}{coop_sfx}_{mm_sfx}_{ord_sfx}"
    if with_timeout:
        c_signature = "(const void* ctx, uint32_t index, uint64_t timeout_cycles)"
        sync_line = f"  return static_cast<int32_t>(bar.sync(coop, {ord_cpp}, timeout_cycles));"
    else:
        c_signature = "(const void* ctx, uint32_t index)"
        sync_line = f"  bar.sync(coop, {ord_cpp});"

    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  auto coop = {coop_cpp};\n"
        f"  ncclLsaBarrierSession<decltype(coop)> bar(coop, comm, ncclTeamTagLsa{{}}, index, {mm_cpp});\n"
        f"{sync_line}"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature=c_signature,
        body=body,
        return_type="int32_t" if with_timeout else "void",
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
    )


def codegen_gin_barrier_sync(
    *,
    team: str = "rail",
    coop: str = "cta",
    all_contexts: bool = False,
    sharing: str = "gpu",
    memory_order: str = "acq_rel",
    fence: str | Iterable[str] = "put|get",
    with_timeout: bool = False,
) -> CudaHelper:
    """Generate a one-shot ``ncclGinBarrierSession`` sync helper."""
    team = normalize_choice(team, _GIN_BARRIER_TEAMS, "team")
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    memory_order = normalize_choice(memory_order, MEMORY_ORDER_MAP, "memory_order")
    if not isinstance(all_contexts, bool):
        raise ValueError(f"all_contexts must be bool, got {all_contexts!r}")
    canonical_fence = normalize_fence(fence)

    team_cpp, team_sfx = _GIN_BARRIER_TEAMS[team]
    coop_cpp, coop_sfx = COOP_MAP[coop]
    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]
    ord_cpp, ord_sfx = MEMORY_ORDER_MAP[memory_order]
    fence_cpp, fence_sfx = format_fence_cpp(canonical_fence)

    # Full IR arg layout:
    #   void (3):    0:ctx 1:index 2:context_id
    #   timeout (4): 0:ctx 1:index 2:timeout_cycles 3:context_id
    if all_contexts:
        ctx_sfx = "allctx"
        gin_init_line = ""
        gin_arg = "ncclGinAllContexts(comm)"
        if with_timeout:
            arg_indices = (0, 1, 2)
            c_signature = "(const void* ctx, uint32_t index, uint64_t timeout_cycles)"
        else:
            arg_indices = (0, 1)
            c_signature = "(const void* ctx, uint32_t index)"
    else:
        ctx_sfx = f"ctx_{sharing_sfx}"
        gin_init_line = f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
        gin_arg = "gin"
        if with_timeout:
            arg_indices = (0, 1, 2, 3)
            c_signature = "(const void* ctx, uint32_t index, uint64_t timeout_cycles, int32_t context_id)"
        else:
            arg_indices = (0, 1, 2)
            c_signature = "(const void* ctx, uint32_t index, int32_t context_id)"

    t_sfx = "timeout_" if with_timeout else ""
    helper_name = (
        f"tirx_dist_nccl_gin_barrier_{t_sfx}{team_sfx}_{coop_sfx}_{ctx_sfx}_{ord_sfx}_{fence_sfx}"
    )
    if with_timeout:
        sync_line = (
            f"  return static_cast<int32_t>(bar.sync(coop, {ord_cpp}, {fence_cpp}, timeout_cycles));"
        )
    else:
        sync_line = f"  bar.sync(coop, {ord_cpp}, {fence_cpp});"

    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"{gin_init_line}"
        f"  auto coop = {coop_cpp};\n"
        f"  ncclGinBarrierSession<decltype(coop)> bar(coop, {gin_arg}, {team_cpp}, index);\n"
        f"{sync_line}"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature=c_signature,
        body=body,
        return_type="int32_t" if with_timeout else "void",
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
        arg_indices=arg_indices,
    )


def codegen_hybrid_barrier_sync(
    *,
    team: str = "world",
    coop: str = "cta",
    sharing: str = "gpu",
    multimem: bool = False,
    memory_order: str = "acq_rel",
    fence: str | Iterable[str] = "put|get",
    with_timeout: bool = False,
) -> CudaHelper:
    """Generate a one-shot ``ncclBarrierSession`` hybrid sync helper."""
    team = normalize_choice(team, _HYBRID_BARRIER_TEAMS, "team")
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    memory_order = normalize_choice(memory_order, MEMORY_ORDER_MAP, "memory_order")
    if not isinstance(multimem, bool):
        raise ValueError(f"multimem must be bool, got {multimem!r}")
    if team == "rail" and multimem:
        raise ValueError("ncclBarrierSession on team='rail' does not support multimem=True")
    canonical_fence = normalize_fence(fence)

    team_cpp, team_sfx = _HYBRID_BARRIER_TEAMS[team]
    coop_cpp, coop_sfx = COOP_MAP[coop]
    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]
    ord_cpp, ord_sfx = MEMORY_ORDER_MAP[memory_order]
    fence_cpp, fence_sfx = format_fence_cpp(canonical_fence)
    mm_cpp = "true" if multimem else "false"
    mm_sfx = "mm" if multimem else "uc"

    # Full IR arg layout:
    #   void (3):    0:ctx 1:index 2:context_id
    #   timeout (4): 0:ctx 1:index 2:timeout_cycles 3:context_id
    if team == "lsa":
        # LSA hybrid constructor takes comm directly (no ncclGin).
        if with_timeout:
            arg_indices = (0, 1, 2)
            c_signature = "(const void* ctx, uint32_t index, uint64_t timeout_cycles)"
        else:
            arg_indices = (0, 1)
            c_signature = "(const void* ctx, uint32_t index)"
        setup_lines = (
            f"  ncclBarrierSession<decltype(coop)> bar(coop, {team_cpp}, comm, index, {mm_cpp});\n"
        )
        mode_sfx = f"{mm_sfx}"
    elif team == "rail":
        if with_timeout:
            arg_indices = (0, 1, 2, 3)
            c_signature = "(const void* ctx, uint32_t index, uint64_t timeout_cycles, int32_t context_id)"
        else:
            arg_indices = (0, 1, 2)
            c_signature = "(const void* ctx, uint32_t index, int32_t context_id)"
        setup_lines = (
            f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
            f"  ncclBarrierSession<decltype(coop)> bar(coop, {team_cpp}, gin, index);\n"
        )
        mode_sfx = f"{sharing_sfx}"
    else:  # team == "world"
        # NCCL 2.32.7's hybrid Put path can issue a producer flush using
        # releaseOrderOf(ord). The proxy passes that order to an atomic load
        # (notably for timed flushes), where release is illegal. seq_cst is
        # legal for the load and preserves both halves of the barrier.
        if "put" in canonical_fence:
            ord_cpp = flush_memory_order_cpp(memory_order)
        if with_timeout:
            arg_indices = (0, 1, 2, 3)
            c_signature = "(const void* ctx, uint32_t index, uint64_t timeout_cycles, int32_t context_id)"
        else:
            arg_indices = (0, 1, 2)
            c_signature = "(const void* ctx, uint32_t index, int32_t context_id)"
        setup_lines = (
            f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
            f"  ncclBarrierSession<decltype(coop)> bar(coop, {team_cpp}, gin, index, {mm_cpp});\n"
        )
        mode_sfx = f"{sharing_sfx}_{mm_sfx}"

    t_sfx = "timeout_" if with_timeout else ""
    helper_name = (
        f"tirx_dist_nccl_barrier_{t_sfx}{team_sfx}_{coop_sfx}_{mode_sfx}_{ord_sfx}_{fence_sfx}"
    )
    if with_timeout:
        sync_line = (
            f"  return static_cast<int32_t>(bar.sync(coop, {ord_cpp}, {fence_cpp}, timeout_cycles));"
        )
    else:
        sync_line = f"  bar.sync(coop, {ord_cpp}, {fence_cpp});"

    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  auto coop = {coop_cpp};\n"
        f"{setup_lines}"
        f"{sync_line}"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature=c_signature,
        body=body,
        return_type="int32_t" if with_timeout else "void",
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
        arg_indices=arg_indices,
    )


# ---------------------------------------------------------------------------
# Op & CodeGen registration
# ---------------------------------------------------------------------------


def register_nccl_barriers() -> None:
    """Idempotently register ``dist.nccl.barrier.*`` TIRx Ops and CUDA codegens."""
    global _BARRIER_OPS_REGISTERED
    ensure_nccl_header_tag()
    if _BARRIER_OPS_REGISTERED:
        return
    require_tvm_tirx()

    define_device_op(
        "dist.nccl.barrier.lsa_sync",
        "One-shot NCCL LSA barrier (NVLink/MNNVL, optional NVLS multimem).",
        [("ctx", "Device pointer to ncclDevComm."), ("index", "Barrier slot index (uint32).")],
    )
    define_device_op(
        "dist.nccl.barrier.lsa_sync_timeout",
        "Bounded one-shot NCCL LSA barrier; returns ncclResult_t as int32.",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("index", "Barrier slot index (uint32)."),
            ("timeout_cycles", "Timeout budget in GPU cycles (uint64)."),
        ],
        return_dtype="int32",
    )
    define_device_op(
        "dist.nccl.barrier.gin_sync",
        "One-shot NCCL GIN barrier (rail or world, single or all contexts, put/get drain fence).",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("index", "Barrier slot index (uint32)."),
            ("context_id", "GIN context index (int32; ignored when all_contexts=True)."),
        ],
    )
    define_device_op(
        "dist.nccl.barrier.gin_sync_timeout",
        "Bounded one-shot NCCL GIN barrier; returns ncclResult_t as int32.",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("index", "Barrier slot index (uint32)."),
            ("timeout_cycles", "Timeout budget in GPU cycles (uint64)."),
            ("context_id", "GIN context index (int32; ignored when all_contexts=True)."),
        ],
        return_dtype="int32",
    )
    define_device_op(
        "dist.nccl.barrier.sync",
        "One-shot NCCL hybrid barrier (world / rail / lsa).",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("index", "Barrier slot index (uint32)."),
            ("context_id", "GIN context index (int32; ignored for team='lsa')."),
        ],
    )
    define_device_op(
        "dist.nccl.barrier.sync_timeout",
        "Bounded one-shot NCCL hybrid barrier; returns ncclResult_t as int32.",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("index", "Barrier slot index (uint32)."),
            ("timeout_cycles", "Timeout budget in GPU cycles (uint64)."),
            ("context_id", "GIN context index (int32; ignored for team='lsa')."),
        ],
        return_dtype="int32",
    )

    def _cg_lsa_sync(args, attrs, *, with_timeout: bool):
        helper = codegen_lsa_barrier_sync(
            coop=get_attr(attrs, "coop", "cta"),
            multimem=bool(get_attr(attrs, "multimem", False)),
            memory_order=get_attr(attrs, "memory_order", "acq_rel"),
            with_timeout=with_timeout,
        )
        return emit_func_call(helper, args)

    register_cuda_codegen(
        "dist.nccl.barrier.lsa_sync",
        lambda args, attrs: _cg_lsa_sync(args, attrs, with_timeout=False),
    )
    register_cuda_codegen(
        "dist.nccl.barrier.lsa_sync_timeout",
        lambda args, attrs: _cg_lsa_sync(args, attrs, with_timeout=True),
    )

    def _cg_gin_sync(args, attrs, *, with_timeout: bool):
        helper = codegen_gin_barrier_sync(
            team=get_attr(attrs, "team", "rail"),
            coop=get_attr(attrs, "coop", "cta"),
            all_contexts=bool(get_attr(attrs, "all_contexts", False)),
            sharing=get_attr(attrs, "sharing", "gpu"),
            memory_order=get_attr(attrs, "memory_order", "acq_rel"),
            fence=get_attr(attrs, "fence", "put|get"),
            with_timeout=with_timeout,
        )
        return emit_func_call(helper, args)

    register_cuda_codegen(
        "dist.nccl.barrier.gin_sync",
        lambda args, attrs: _cg_gin_sync(args, attrs, with_timeout=False),
    )
    register_cuda_codegen(
        "dist.nccl.barrier.gin_sync_timeout",
        lambda args, attrs: _cg_gin_sync(args, attrs, with_timeout=True),
    )

    def _cg_hybrid_sync(args, attrs, *, with_timeout: bool):
        helper = codegen_hybrid_barrier_sync(
            team=get_attr(attrs, "team", "world"),
            coop=get_attr(attrs, "coop", "cta"),
            sharing=get_attr(attrs, "sharing", "gpu"),
            multimem=bool(get_attr(attrs, "multimem", False)),
            memory_order=get_attr(attrs, "memory_order", "acq_rel"),
            fence=get_attr(attrs, "fence", "put|get"),
            with_timeout=with_timeout,
        )
        return emit_func_call(helper, args)

    register_cuda_codegen(
        "dist.nccl.barrier.sync",
        lambda args, attrs: _cg_hybrid_sync(args, attrs, with_timeout=False),
    )
    register_cuda_codegen(
        "dist.nccl.barrier.sync_timeout",
        lambda args, attrs: _cg_hybrid_sync(args, attrs, with_timeout=True),
    )

    _BARRIER_OPS_REGISTERED = True


# ---------------------------------------------------------------------------
# User-facing direct bindings (D.nccl.barrier.*)
# ---------------------------------------------------------------------------


def lsa_sync(
    ctx,
    index=0,
    *,
    coop: Coop = "cta",
    multimem: bool = False,
    memory_order: MemoryOrder = "acq_rel",
    timeout_cycles=None,
):
    """One-shot LSA (NVLink / MNNVL) barrier. Requires ``lsa_barrier_count > index``.

    When ``timeout_cycles`` is set, the returned ``int32`` status is per-thread
    (not reduced across ``coop``) and a timed-out barrier epoch must not be reused.
    """
    coop = normalize_choice(coop, COOP_MAP, "coop")
    memory_order = normalize_choice(memory_order, MEMORY_ORDER_MAP, "memory_order")
    if not isinstance(multimem, bool):
        raise ValueError(f"multimem must be bool, got {multimem!r}")
    attrs = {"coop": coop, "multimem": multimem, "memory_order": memory_order}
    if timeout_cycles is None:
        call = make_op_call(
            "dist.nccl.barrier.lsa_sync",
            [ctx, to_tir_expr(index, "uint32")],
            attrs,
        )
        return emit_void_call(call)
    call = make_op_call(
        "dist.nccl.barrier.lsa_sync_timeout",
        [ctx, to_tir_expr(index, "uint32"), to_tir_expr(timeout_cycles, "uint64")],
        attrs,
    )
    return emit_value_call(call, name="lsa_barrier_status")


def gin_sync(
    ctx,
    index=0,
    *,
    team: GinBarrierTeam = "rail",
    coop: Coop = "cta",
    context_id=0,
    all_contexts: bool = False,
    sharing: Sharing = "gpu",
    memory_order: MemoryOrder = "acq_rel",
    fence: Fence | Iterable[FenceBit] = "put|get",
    timeout_cycles=None,
):
    """One-shot GIN barrier (requires ``rail_gin_barrier_count`` or ``world_gin_barrier_count``).

    When ``timeout_cycles`` is set, the returned ``int32`` status follows NCCL's
    per-thread timeout semantics (and internal flushes may not inherit the
    timeout); do not reuse a timed-out barrier epoch.
    """
    team = normalize_choice(team, _GIN_BARRIER_TEAMS, "team")
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    memory_order = normalize_choice(memory_order, MEMORY_ORDER_MAP, "memory_order")
    if not isinstance(all_contexts, bool):
        raise ValueError(f"all_contexts must be bool, got {all_contexts!r}")
    canonical_fence = normalize_fence(fence)
    attrs = {
        "team": team,
        "coop": coop,
        "all_contexts": all_contexts,
        "sharing": sharing,
        "memory_order": memory_order,
        "fence": canonical_fence,
    }
    if timeout_cycles is None:
        call = make_op_call(
            "dist.nccl.barrier.gin_sync",
            [ctx, to_tir_expr(index, "uint32"), to_tir_expr(context_id, "int32")],
            attrs,
        )
        return emit_void_call(call)
    call = make_op_call(
        "dist.nccl.barrier.gin_sync_timeout",
        [
            ctx,
            to_tir_expr(index, "uint32"),
            to_tir_expr(timeout_cycles, "uint64"),
            to_tir_expr(context_id, "int32"),
        ],
        attrs,
    )
    return emit_value_call(call, name="gin_barrier_status")


def sync(
    ctx,
    index=0,
    *,
    team: HybridBarrierTeam = "world",
    coop: Coop = "cta",
    context_id=0,
    sharing: Sharing = "gpu",
    multimem: bool = False,
    memory_order: MemoryOrder = "acq_rel",
    fence: Fence | Iterable[FenceBit] = "put|get",
    timeout_cycles=None,
):
    """One-shot hybrid barrier (world / rail / lsa). Requires ``barrier_count > index``.

    When ``timeout_cycles`` is set, the returned ``int32`` status is per-thread
    (not synchronized across ``coop``) and a timed-out barrier epoch must not be reused.
    """
    team = normalize_choice(team, _HYBRID_BARRIER_TEAMS, "team")
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    memory_order = normalize_choice(memory_order, MEMORY_ORDER_MAP, "memory_order")
    if not isinstance(multimem, bool):
        raise ValueError(f"multimem must be bool, got {multimem!r}")
    if team == "rail" and multimem:
        raise ValueError("ncclBarrierSession on team='rail' does not support multimem=True")
    canonical_fence = normalize_fence(fence)
    attrs = {
        "team": team,
        "coop": coop,
        "sharing": sharing,
        "multimem": multimem,
        "memory_order": memory_order,
        "fence": canonical_fence,
    }
    if timeout_cycles is None:
        call = make_op_call(
            "dist.nccl.barrier.sync",
            [ctx, to_tir_expr(index, "uint32"), to_tir_expr(context_id, "int32")],
            attrs,
        )
        return emit_void_call(call)
    call = make_op_call(
        "dist.nccl.barrier.sync_timeout",
        [
            ctx,
            to_tir_expr(index, "uint32"),
            to_tir_expr(timeout_cycles, "uint64"),
            to_tir_expr(context_id, "int32"),
        ],
        attrs,
    )
    return emit_value_call(call, name="barrier_status")


if has_tvm_tirx():
    register_nccl_barriers()

__all__ = [
    "NCCL_BARRIER_OP_NAMES",
    "gin_sync",
    "lsa_sync",
    "sync",
]
