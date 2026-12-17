"""Direct TIRx bindings for NVIDIA NCCL Device API (GIN): ``D.nccl.gin.*``.

Every function constructs an opaque first-class ``dist.nccl.gin.*`` TIRx Op
whose static C++ template arguments are passed as Python keyword arguments.
Compiles directly under TVM's stock ``pipeline="tirx"`` (including
``txl.Kernel.compile()``) with zero custom lowering passes.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from tirx_distributed.common.ir import (
    define_device_op,
    emit_value_call,
    emit_void_call,
    is_tir_expr,
    make_op_call,
    require_tvm_tirx,
    to_tir_expr,
)

from .codegen import register_nccl_gin_codegen
from .spec import (
    ADD_REMOTE_ACTIONS,
    COOP_MAP,
    INDEXED_REMOTE_ACTIONS,
    LOAD_MEMORY_ORDER_MAP,
    MEMORY_ORDER_MAP,
    SEGMENT_MAP,
    SHARING_MAP,
    TEAM_MAP,
    THREAD_SCOPE_MAP,
    VA_REMOTE_ACTIONS,
    Coop,
    GinTeam,
    LoadMemoryOrder,
    LocalAction,
    MemoryOrder,
    OptFlag,
    OptFlags,
    PutValueDtype,
    RemoteAction,
    Segment,
    Sharing,
    SignalAction,
    ThreadScope,
    normalize_choice,
    normalize_local_action,
    normalize_opt_flags,
    normalize_put_value_dtype,
    normalize_remote_action,
    validate_bits,
    validate_signal_mode,
)

NCCL_GIN_OP_NAMES: tuple[str, ...] = (
    "dist.nccl.gin.put",
    "dist.nccl.gin.put_value",
    "dist.nccl.gin.get",
    "dist.nccl.gin.signal",
    "dist.nccl.gin.flush",
    "dist.nccl.gin.flush_timeout",
    "dist.nccl.gin.flush_async",
    "dist.nccl.gin.wait_request",
    "dist.nccl.gin.wait_request_timeout",
    "dist.nccl.gin.wait_signal",
    "dist.nccl.gin.wait_signal_timeout",
    "dist.nccl.gin.wait_signal_meet_shadow",
    "dist.nccl.gin.increase_signal_shadow",
    "dist.nccl.gin.read_signal",
    "dist.nccl.gin.reset_signal",
    "dist.nccl.gin.wait_counter",
    "dist.nccl.gin.wait_counter_timeout",
    "dist.nccl.gin.read_counter",
    "dist.nccl.gin.reset_counter",
)

_NCCL_GIN_OPS_REGISTERED = False


def register_nccl_gin() -> None:
    """Idempotently register all ``dist.nccl.gin.*`` TIRx Ops and CUDA codegen hooks."""
    global _NCCL_GIN_OPS_REGISTERED
    if _NCCL_GIN_OPS_REGISTERED:
        return
    require_tvm_tirx()

    define_device_op(
        "dist.nccl.gin.put",
        "NCCL Device API ncclGin::put.",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("peer", "Target rank within selected team (int32)."),
            ("dst_win", "Destination ncclWindow_t."),
            ("dst_offset", "Destination byte offset."),
            ("src_win", "Source ncclWindow_t."),
            ("src_offset", "Source byte offset."),
            ("nbytes", "Transfer length in bytes."),
            ("context_id", "GIN context index (int32)."),
            ("signal_id", "Indexed signal id (uint32)."),
            ("signal_win", "VA signal ncclWindow_t."),
            ("signal_offset", "VA signal byte offset."),
            ("signal_value", "Signal addend (uint64)."),
            ("counter_id", "Local counter id (uint32)."),
        ],
    )

    define_device_op(
        "dist.nccl.gin.put_value",
        "NCCL Device API ncclGin::putValue<T> (sizeof(T) <= 8).",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("peer", "Target rank within selected team (int32)."),
            ("dst_win", "Destination ncclWindow_t."),
            ("dst_offset", "Destination byte offset."),
            ("value", "Inline scalar value (<= 8 bytes)."),
            ("context_id", "GIN context index (int32)."),
            ("signal_id", "Indexed signal id (uint32)."),
            ("signal_win", "VA signal ncclWindow_t."),
            ("signal_offset", "VA signal byte offset."),
            ("signal_value", "Signal addend (uint64)."),
        ],
    )

    define_device_op(
        "dist.nccl.gin.get",
        "NCCL Device API ncclGin::get (remote_win -> local_win).",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("peer", "Source rank within selected team (int32)."),
            ("remote_win", "Remote source ncclWindow_t."),
            ("remote_offset", "Remote source byte offset."),
            ("local_win", "Local destination ncclWindow_t."),
            ("local_offset", "Local destination byte offset."),
            ("nbytes", "Transfer length in bytes."),
            ("context_id", "GIN context index (int32)."),
        ],
    )

    define_device_op(
        "dist.nccl.gin.signal",
        "NCCL Device API ncclGin::signal.",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("peer", "Target rank within selected team (int32)."),
            ("context_id", "GIN context index (int32)."),
            ("signal_id", "Indexed signal id (uint32)."),
            ("signal_win", "VA signal ncclWindow_t."),
            ("signal_offset", "VA signal byte offset."),
            ("signal_value", "Signal addend (uint64)."),
        ],
    )

    define_device_op(
        "dist.nccl.gin.flush",
        "NCCL Device API ncclGin::flush (void).",
        [("ctx", "Device pointer to ncclDevComm."), ("context_id", "GIN context index (int32).")],
    )

    define_device_op(
        "dist.nccl.gin.flush_timeout",
        "NCCL Device API ncclGin::flush with timeoutCycles; returns ncclResult_t as int32.",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("timeout_cycles", "Timeout budget in GPU cycles (uint64)."),
            ("context_id", "GIN context index (int32)."),
        ],
        return_dtype="int32",
    )

    define_device_op(
        "dist.nccl.gin.flush_async",
        "NCCL Device API ncclGin::flushAsync writing a 16-byte ncclGinRequest_t.",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("peer", "Peer rank within selected team (int32)."),
            ("req_ptr", "Pointer to 16-byte local storage (e.g. uint64[2]) for ncclGinRequest_t."),
            ("context_id", "GIN context index (int32)."),
        ],
    )

    define_device_op(
        "dist.nccl.gin.wait_request",
        "NCCL Device API ncclGin::wait(ncclGinRequest_t&) (void).",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("req_ptr", "Pointer to 16-byte ncclGinRequest_t storage."),
            ("context_id", "GIN context index (int32)."),
        ],
    )

    define_device_op(
        "dist.nccl.gin.wait_request_timeout",
        "NCCL Device API ncclGin::wait(ncclGinRequest_t&, ..., timeoutCycles); returns int32.",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("req_ptr", "Pointer to 16-byte ncclGinRequest_t storage."),
            ("timeout_cycles", "Timeout budget in GPU cycles (uint64)."),
            ("context_id", "GIN context index (int32)."),
        ],
        return_dtype="int32",
    )

    define_device_op(
        "dist.nccl.gin.wait_signal",
        "NCCL Device API ncclGin::waitSignal (indexed or VA, void).",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("least", "Expected rolling threshold (uint64)."),
            ("context_id", "GIN context index (int32)."),
            ("signal_id", "Indexed signal id (uint32)."),
            ("signal_win", "VA signal ncclWindow_t."),
            ("signal_offset", "VA signal byte offset."),
        ],
    )

    define_device_op(
        "dist.nccl.gin.wait_signal_timeout",
        "NCCL Device API ncclGin::waitSignal with timeoutCycles; returns ncclResult_t as int32.",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("least", "Expected rolling threshold (uint64)."),
            ("timeout_cycles", "Timeout budget in GPU cycles (uint64)."),
            ("context_id", "GIN context index (int32)."),
            ("signal_id", "Indexed signal id (uint32)."),
            ("signal_win", "VA signal ncclWindow_t."),
            ("signal_offset", "VA signal byte offset."),
        ],
        return_dtype="int32",
    )

    define_device_op(
        "dist.nccl.gin.wait_signal_meet_shadow",
        "NCCL Device API ncclGin::waitSignalMeetShadow.",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("signal_id", "Indexed signal id (uint32)."),
            ("context_id", "GIN context index (int32)."),
        ],
    )

    define_device_op(
        "dist.nccl.gin.increase_signal_shadow",
        "NCCL Device API ncclGin::increaseSignalShadow.",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("signal_id", "Indexed signal id (uint32)."),
            ("delta", "Shadow increment (uint64)."),
            ("context_id", "GIN context index (int32)."),
        ],
    )

    define_device_op(
        "dist.nccl.gin.read_signal",
        "NCCL Device API ncclGin::readSignal (indexed or VA); returns uint64.",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("context_id", "GIN context index (int32)."),
            ("signal_id", "Indexed signal id (uint32)."),
            ("signal_win", "VA signal ncclWindow_t."),
            ("signal_offset", "VA signal byte offset."),
        ],
        return_dtype="uint64",
    )

    define_device_op(
        "dist.nccl.gin.reset_signal",
        "NCCL Device API ncclGin::resetSignal (indexed or VA).",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("context_id", "GIN context index (int32)."),
            ("signal_id", "Indexed signal id (uint32)."),
            ("signal_win", "VA signal ncclWindow_t."),
            ("signal_offset", "VA signal byte offset."),
        ],
    )

    define_device_op(
        "dist.nccl.gin.wait_counter",
        "NCCL Device API ncclGin::waitCounter (void).",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("counter_id", "Local counter id (uint32)."),
            ("least", "Expected rolling threshold (uint64)."),
            ("context_id", "GIN context index (int32)."),
        ],
    )

    define_device_op(
        "dist.nccl.gin.wait_counter_timeout",
        "NCCL Device API ncclGin::waitCounter with timeoutCycles; returns ncclResult_t as int32.",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("counter_id", "Local counter id (uint32)."),
            ("least", "Expected rolling threshold (uint64)."),
            ("timeout_cycles", "Timeout budget in GPU cycles (uint64)."),
            ("context_id", "GIN context index (int32)."),
        ],
        return_dtype="int32",
    )

    define_device_op(
        "dist.nccl.gin.read_counter",
        "NCCL Device API ncclGin::readCounter; returns uint64.",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("counter_id", "Local counter id (uint32)."),
            ("context_id", "GIN context index (int32)."),
        ],
        return_dtype="uint64",
    )

    define_device_op(
        "dist.nccl.gin.reset_counter",
        "NCCL Device API ncclGin::resetCounter.",
        [
            ("ctx", "Device pointer to ncclDevComm."),
            ("counter_id", "Local counter id (uint32)."),
            ("context_id", "GIN context index (int32)."),
        ],
    )

    register_nccl_gin_codegen()
    _NCCL_GIN_OPS_REGISTERED = True


def _validate_remote_action_operands(
    remote_action: str,
    *,
    signal_id: Any,
    signal_win: Any,
    signal_offset: Any,
    signal_value: Any,
) -> None:
    if remote_action == "none":
        if signal_id is not None or signal_win is not None or signal_offset is not None:
            raise ValueError(
                "signal_id / signal_win / signal_offset provided while remote_action='none'"
            )
        return
    if remote_action in INDEXED_REMOTE_ACTIONS:
        if signal_id is None:
            raise ValueError(f"remote_action={remote_action!r} requires signal_id")
        if signal_win is not None or signal_offset is not None:
            raise ValueError(
                f"remote_action={remote_action!r} is indexed and cannot take signal_win/signal_offset"
            )
    elif remote_action in VA_REMOTE_ACTIONS:
        if signal_win is None or signal_offset is None:
            raise ValueError(
                f"remote_action={remote_action!r} requires both signal_win and signal_offset"
            )
        if signal_id is not None:
            raise ValueError(
                f"remote_action={remote_action!r} is a VA signal and cannot take signal_id"
            )
    if remote_action in ADD_REMOTE_ACTIONS and signal_value is None:
        raise ValueError(f"remote_action={remote_action!r} requires signal_value")


def _validate_local_action_operands(local_action: str, *, counter_id: Any) -> None:
    if local_action == "none":
        if counter_id is not None:
            raise ValueError("counter_id provided while local_action='none'")
    elif local_action == "weak_counter_inc":
        if counter_id is None:
            raise ValueError("local_action='weak_counter_inc' requires counter_id")


# ---------------------------------------------------------------------------
# User-facing direct bindings (D.nccl.gin.*)
# ---------------------------------------------------------------------------


def put(
    ctx,
    peer,
    dst_win,
    dst_offset,
    src_win,
    src_offset,
    nbytes,
    *,
    context_id=0,
    team: GinTeam = "world",
    coop: Coop = "thread",
    sharing: Sharing = "gpu",
    remote_action: RemoteAction = "none",
    signal_id=None,
    signal_win=None,
    signal_offset=None,
    signal_value=1,
    local_action: LocalAction = "none",
    counter_id=None,
    given_release: ThreadScope = "thread",
    required_release: ThreadScope = "device",
    opt_flags: OptFlags | Iterable[OptFlag] = "default",
    segment: Segment = "device",
):
    """Direct binding for ``ncclGin::put``.

    Warning: setting ``opt_flags="aggregate_requests"`` skips NIC doorbell
    ringing on GDAKI; you MUST issue a subsequent non-aggregated request on
    the same ``(context_id, peer)`` QP before ``flush`` / ``wait_signal``.
    """
    team = normalize_choice(team, TEAM_MAP, "team")
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    remote_action = normalize_remote_action(remote_action, allow_none=True)
    local_action = normalize_local_action(local_action)
    given_release = normalize_choice(given_release, THREAD_SCOPE_MAP, "given_release")
    required_release = normalize_choice(required_release, THREAD_SCOPE_MAP, "required_release")
    canonical_flags = normalize_opt_flags(opt_flags)
    segment = normalize_choice(segment, SEGMENT_MAP, "segment")

    _validate_remote_action_operands(
        remote_action,
        signal_id=signal_id,
        signal_win=signal_win,
        signal_offset=signal_offset,
        signal_value=signal_value,
    )
    _validate_local_action_operands(local_action, counter_id=counter_id)

    sig_win_expr = dst_win if signal_win is None else signal_win
    call = make_op_call(
        "dist.nccl.gin.put",
        [
            ctx,
            to_tir_expr(peer, "int32"),
            dst_win,
            to_tir_expr(dst_offset, "uint64"),
            src_win,
            to_tir_expr(src_offset, "uint64"),
            to_tir_expr(nbytes, "uint64"),
            to_tir_expr(context_id, "int32"),
            to_tir_expr(0 if signal_id is None else signal_id, "uint32"),
            sig_win_expr,
            to_tir_expr(0 if signal_offset is None else signal_offset, "uint64"),
            to_tir_expr(0 if remote_action == "none" else signal_value, "uint64"),
            to_tir_expr(0 if counter_id is None else counter_id, "uint32"),
        ],
        {
            "team": team,
            "coop": coop,
            "sharing": sharing,
            "remote_action": remote_action,
            "local_action": local_action,
            "given_release": given_release,
            "required_release": required_release,
            "opt_flags": canonical_flags,
            "segment": segment,
        },
    )
    return emit_void_call(call)


def put_value(
    ctx,
    peer,
    dst_win,
    dst_offset,
    value,
    *,
    context_id=0,
    team: GinTeam = "world",
    coop: Coop = "thread",
    sharing: Sharing = "gpu",
    remote_action: RemoteAction = "none",
    signal_id=None,
    signal_win=None,
    signal_offset=None,
    signal_value=1,
    given_release: ThreadScope = "thread",
    required_release: ThreadScope = "device",
    opt_flags: OptFlags | Iterable[OptFlag] = "default",
    value_dtype: PutValueDtype | None = None,
):
    """Direct binding for ``ncclGin::putValue<T>`` (``sizeof(T) <= 8``).

    Warning: setting ``opt_flags="aggregate_requests"`` skips NIC doorbell
    ringing on GDAKI; follow it with a non-aggregated request on the same
    ``(context_id, peer)`` QP before ``flush`` / ``wait_signal``.
    """
    team = normalize_choice(team, TEAM_MAP, "team")
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    remote_action = normalize_remote_action(remote_action, allow_none=True)
    given_release = normalize_choice(given_release, THREAD_SCOPE_MAP, "given_release")
    required_release = normalize_choice(required_release, THREAD_SCOPE_MAP, "required_release")
    canonical_flags = normalize_opt_flags(opt_flags)

    _validate_remote_action_operands(
        remote_action,
        signal_id=signal_id,
        signal_win=signal_win,
        signal_offset=signal_offset,
        signal_value=signal_value,
    )

    if is_tir_expr(value):
        inferred_dtype = str(value.ty.dtype)
        resolved_dtype = normalize_put_value_dtype(value_dtype or inferred_dtype)
        val_expr = value
    else:
        resolved_dtype = normalize_put_value_dtype(value_dtype or "uint64")
        val_expr = to_tir_expr(value, resolved_dtype)

    sig_win_expr = dst_win if signal_win is None else signal_win
    call = make_op_call(
        "dist.nccl.gin.put_value",
        [
            ctx,
            to_tir_expr(peer, "int32"),
            dst_win,
            to_tir_expr(dst_offset, "uint64"),
            val_expr,
            to_tir_expr(context_id, "int32"),
            to_tir_expr(0 if signal_id is None else signal_id, "uint32"),
            sig_win_expr,
            to_tir_expr(0 if signal_offset is None else signal_offset, "uint64"),
            to_tir_expr(0 if remote_action == "none" else signal_value, "uint64"),
        ],
        {
            "value_dtype": resolved_dtype,
            "team": team,
            "coop": coop,
            "sharing": sharing,
            "remote_action": remote_action,
            "given_release": given_release,
            "required_release": required_release,
            "opt_flags": canonical_flags,
        },
    )
    return emit_void_call(call)


def get(
    ctx,
    peer,
    remote_win,
    remote_offset,
    local_win,
    local_offset,
    nbytes,
    *,
    context_id=0,
    team: GinTeam = "world",
    coop: Coop = "thread",
    sharing: Sharing = "gpu",
    opt_flags: OptFlags | Iterable[OptFlag] = "default",
    segment: Segment = "device",
):
    """Direct binding for ``ncclGin::get`` (remote first, local second).

    Warning: setting ``opt_flags="aggregate_requests"`` skips NIC doorbell
    ringing on GDAKI. Issue a non-aggregated request on the same
    ``(context_id, peer)`` QP before flushing or waiting for completion.
    """
    team = normalize_choice(team, TEAM_MAP, "team")
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    canonical_flags = normalize_opt_flags(opt_flags)
    segment = normalize_choice(segment, SEGMENT_MAP, "segment")

    call = make_op_call(
        "dist.nccl.gin.get",
        [
            ctx,
            to_tir_expr(peer, "int32"),
            remote_win,
            to_tir_expr(remote_offset, "uint64"),
            local_win,
            to_tir_expr(local_offset, "uint64"),
            to_tir_expr(nbytes, "uint64"),
            to_tir_expr(context_id, "int32"),
        ],
        {
            "team": team,
            "coop": coop,
            "sharing": sharing,
            "opt_flags": canonical_flags,
            "segment": segment,
        },
    )
    return emit_void_call(call)


def signal(
    ctx,
    peer,
    *,
    context_id=0,
    team: GinTeam = "world",
    coop: Coop = "thread",
    sharing: Sharing = "gpu",
    remote_action: SignalAction = "strong_signal_inc",
    signal_id=None,
    signal_win=None,
    signal_offset=None,
    signal_value=1,
    given_release: ThreadScope = "thread",
    required_release: ThreadScope = "device",
    opt_flags: OptFlags | Iterable[OptFlag] = "default",
):
    """Direct binding for ``ncclGin::signal``.

    Warning: setting ``opt_flags="aggregate_requests"`` skips NIC doorbell
    ringing on GDAKI; follow it with a non-aggregated request on the same
    ``(context_id, peer)`` QP before ``flush`` / ``wait_signal``.
    """
    team = normalize_choice(team, TEAM_MAP, "team")
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    remote_action = normalize_remote_action(remote_action, allow_none=False)
    given_release = normalize_choice(given_release, THREAD_SCOPE_MAP, "given_release")
    required_release = normalize_choice(required_release, THREAD_SCOPE_MAP, "required_release")
    canonical_flags = normalize_opt_flags(opt_flags)

    _validate_remote_action_operands(
        remote_action,
        signal_id=signal_id,
        signal_win=signal_win,
        signal_offset=signal_offset,
        signal_value=signal_value,
    )

    sig_win_expr = ctx if signal_win is None else signal_win
    call = make_op_call(
        "dist.nccl.gin.signal",
        [
            ctx,
            to_tir_expr(peer, "int32"),
            to_tir_expr(context_id, "int32"),
            to_tir_expr(0 if signal_id is None else signal_id, "uint32"),
            sig_win_expr,
            to_tir_expr(0 if signal_offset is None else signal_offset, "uint64"),
            to_tir_expr(signal_value, "uint64"),
        ],
        {
            "team": team,
            "coop": coop,
            "sharing": sharing,
            "remote_action": remote_action,
            "given_release": given_release,
            "required_release": required_release,
            "opt_flags": canonical_flags,
        },
    )
    return emit_void_call(call)


def flush(
    ctx,
    *,
    context_id=0,
    coop: Coop = "thread",
    sharing: Sharing = "gpu",
    memory_order: MemoryOrder = "acquire",
    timeout_cycles=None,
):
    """Direct binding for ``ncclGin::flush`` (void, or eagerly-bound ``int32`` status with timeout)."""
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    memory_order = normalize_choice(memory_order, MEMORY_ORDER_MAP, "memory_order")
    attrs = {"coop": coop, "sharing": sharing, "memory_order": memory_order}
    if timeout_cycles is None:
        call = make_op_call("dist.nccl.gin.flush", [ctx, to_tir_expr(context_id, "int32")], attrs)
        return emit_void_call(call)

    call = make_op_call(
        "dist.nccl.gin.flush_timeout",
        [ctx, to_tir_expr(timeout_cycles, "uint64"), to_tir_expr(context_id, "int32")],
        attrs,
    )
    return emit_value_call(call, name="gin_flush_status")


def flush_async(
    ctx,
    peer,
    req_ptr,
    *,
    context_id=0,
    team: GinTeam = "world",
    coop: Coop = "thread",
    sharing: Sharing = "gpu",
    opt_flags: OptFlags | Iterable[OptFlag] = "default",
):
    """Direct binding for ``ncclGin::flushAsync`` writing a 16-byte ``ncclGinRequest_t``."""
    team = normalize_choice(team, TEAM_MAP, "team")
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    canonical_flags = normalize_opt_flags(opt_flags)
    call = make_op_call(
        "dist.nccl.gin.flush_async",
        [ctx, to_tir_expr(peer, "int32"), req_ptr, to_tir_expr(context_id, "int32")],
        {"team": team, "coop": coop, "sharing": sharing, "opt_flags": canonical_flags},
    )
    return emit_void_call(call)


def wait_request(
    ctx,
    req_ptr,
    *,
    context_id=0,
    coop: Coop = "thread",
    sharing: Sharing = "gpu",
    memory_order: MemoryOrder = "acquire",
    timeout_cycles=None,
):
    """Direct binding for ``ncclGin::wait(ncclGinRequest_t&, ...)``."""
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    memory_order = normalize_choice(memory_order, MEMORY_ORDER_MAP, "memory_order")
    attrs = {"coop": coop, "sharing": sharing, "memory_order": memory_order}
    if timeout_cycles is None:
        call = make_op_call(
            "dist.nccl.gin.wait_request",
            [ctx, req_ptr, to_tir_expr(context_id, "int32")],
            attrs,
        )
        return emit_void_call(call)

    call = make_op_call(
        "dist.nccl.gin.wait_request_timeout",
        [ctx, req_ptr, to_tir_expr(timeout_cycles, "uint64"), to_tir_expr(context_id, "int32")],
        attrs,
    )
    return emit_value_call(call, name="gin_wait_req_status")


def wait_signal(
    ctx,
    least,
    *,
    context_id=0,
    coop: Coop = "thread",
    sharing: Sharing = "gpu",
    signal_id=None,
    signal_win=None,
    signal_offset=None,
    bits: int = 64,
    memory_order: LoadMemoryOrder = "acquire",
    timeout_cycles=None,
):
    """Direct binding for ``ncclGin::waitSignal`` (indexed or VA, void or bounded timeout).

    ``memory_order`` must be a valid atomic-load order (``"relaxed"``,
    ``"acquire"``, or ``"seq_cst"``). When ``timeout_cycles`` is set, the
    returned ``int32`` status follows NCCL's per-thread / leader semantics and
    is not reduced across ``coop``.
    """
    signal_kind = validate_signal_mode(
        signal_id=signal_id, signal_win=signal_win, signal_offset=signal_offset
    )
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    bits = validate_bits(bits, max_bits=64)
    memory_order = normalize_choice(memory_order, LOAD_MEMORY_ORDER_MAP, "memory_order")

    attrs = {
        "signal_kind": signal_kind,
        "coop": coop,
        "sharing": sharing,
        "bits": bits,
        "memory_order": memory_order,
    }
    sig_win_expr = ctx if signal_win is None else signal_win
    if timeout_cycles is None:
        call = make_op_call(
            "dist.nccl.gin.wait_signal",
            [
                ctx,
                to_tir_expr(least, "uint64"),
                to_tir_expr(context_id, "int32"),
                to_tir_expr(0 if signal_id is None else signal_id, "uint32"),
                sig_win_expr,
                to_tir_expr(0 if signal_offset is None else signal_offset, "uint64"),
            ],
            attrs,
        )
        return emit_void_call(call)

    call = make_op_call(
        "dist.nccl.gin.wait_signal_timeout",
        [
            ctx,
            to_tir_expr(least, "uint64"),
            to_tir_expr(timeout_cycles, "uint64"),
            to_tir_expr(context_id, "int32"),
            to_tir_expr(0 if signal_id is None else signal_id, "uint32"),
            sig_win_expr,
            to_tir_expr(0 if signal_offset is None else signal_offset, "uint64"),
        ],
        attrs,
    )
    return emit_value_call(call, name="gin_wait_sig_status")


def wait_signal_meet_shadow(
    ctx,
    signal_id,
    *,
    context_id=0,
    coop: Coop = "thread",
    sharing: Sharing = "gpu",
    bits: int = 64,
    memory_order: LoadMemoryOrder = "acquire",
):
    """Direct binding for ``ncclGin::waitSignalMeetShadow``."""
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    bits = validate_bits(bits, max_bits=64)
    memory_order = normalize_choice(memory_order, LOAD_MEMORY_ORDER_MAP, "memory_order")
    call = make_op_call(
        "dist.nccl.gin.wait_signal_meet_shadow",
        [ctx, to_tir_expr(signal_id, "uint32"), to_tir_expr(context_id, "int32")],
        {"coop": coop, "sharing": sharing, "bits": bits, "memory_order": memory_order},
    )
    return emit_void_call(call)


def increase_signal_shadow(
    ctx,
    signal_id,
    delta,
    *,
    context_id=0,
    sharing: Sharing = "gpu",
):
    """Direct binding for ``ncclGin::increaseSignalShadow``."""
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    call = make_op_call(
        "dist.nccl.gin.increase_signal_shadow",
        [
            ctx,
            to_tir_expr(signal_id, "uint32"),
            to_tir_expr(delta, "uint64"),
            to_tir_expr(context_id, "int32"),
        ],
        {"sharing": sharing},
    )
    return emit_void_call(call)


def read_signal(
    ctx,
    *,
    context_id=0,
    sharing: Sharing = "gpu",
    signal_id=None,
    signal_win=None,
    signal_offset=None,
    bits: int = 64,
    memory_order: LoadMemoryOrder = "acquire",
):
    """Direct binding for ``ncclGin::readSignal`` (indexed or VA); eagerly binds ``uint64``."""
    signal_kind = validate_signal_mode(
        signal_id=signal_id, signal_win=signal_win, signal_offset=signal_offset
    )
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    bits = validate_bits(bits, max_bits=64)
    memory_order = normalize_choice(memory_order, LOAD_MEMORY_ORDER_MAP, "memory_order")
    sig_win_expr = ctx if signal_win is None else signal_win
    call = make_op_call(
        "dist.nccl.gin.read_signal",
        [
            ctx,
            to_tir_expr(context_id, "int32"),
            to_tir_expr(0 if signal_id is None else signal_id, "uint32"),
            sig_win_expr,
            to_tir_expr(0 if signal_offset is None else signal_offset, "uint64"),
        ],
        {
            "signal_kind": signal_kind,
            "sharing": sharing,
            "bits": bits,
            "memory_order": memory_order,
        },
    )
    return emit_value_call(call, name="gin_signal_val")


def reset_signal(
    ctx,
    *,
    context_id=0,
    sharing: Sharing = "gpu",
    signal_id=None,
    signal_win=None,
    signal_offset=None,
):
    """Direct binding for ``ncclGin::resetSignal`` (indexed or VA)."""
    signal_kind = validate_signal_mode(
        signal_id=signal_id, signal_win=signal_win, signal_offset=signal_offset
    )
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    sig_win_expr = ctx if signal_win is None else signal_win
    call = make_op_call(
        "dist.nccl.gin.reset_signal",
        [
            ctx,
            to_tir_expr(context_id, "int32"),
            to_tir_expr(0 if signal_id is None else signal_id, "uint32"),
            sig_win_expr,
            to_tir_expr(0 if signal_offset is None else signal_offset, "uint64"),
        ],
        {"signal_kind": signal_kind, "sharing": sharing},
    )
    return emit_void_call(call)


def wait_counter(
    ctx,
    counter_id,
    least,
    *,
    context_id=0,
    coop: Coop = "thread",
    sharing: Sharing = "gpu",
    bits: int = 56,
    memory_order: LoadMemoryOrder = "acquire",
    timeout_cycles=None,
):
    """Direct binding for ``ncclGin::waitCounter`` (up to 56 bits; void or bounded timeout).

    ``memory_order`` must be a valid atomic-load order (``"relaxed"``,
    ``"acquire"``, or ``"seq_cst"``).
    """
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    bits = validate_bits(bits, max_bits=56)
    memory_order = normalize_choice(memory_order, LOAD_MEMORY_ORDER_MAP, "memory_order")
    attrs = {"coop": coop, "sharing": sharing, "bits": bits, "memory_order": memory_order}
    if timeout_cycles is None:
        call = make_op_call(
            "dist.nccl.gin.wait_counter",
            [
                ctx,
                to_tir_expr(counter_id, "uint32"),
                to_tir_expr(least, "uint64"),
                to_tir_expr(context_id, "int32"),
            ],
            attrs,
        )
        return emit_void_call(call)

    call = make_op_call(
        "dist.nccl.gin.wait_counter_timeout",
        [
            ctx,
            to_tir_expr(counter_id, "uint32"),
            to_tir_expr(least, "uint64"),
            to_tir_expr(timeout_cycles, "uint64"),
            to_tir_expr(context_id, "int32"),
        ],
        attrs,
    )
    return emit_value_call(call, name="gin_wait_ctr_status")


def read_counter(
    ctx,
    counter_id,
    *,
    context_id=0,
    sharing: Sharing = "gpu",
    bits: int = 56,
    memory_order: LoadMemoryOrder = "acquire",
):
    """Direct binding for ``ncclGin::readCounter``; eagerly binds ``uint64``."""
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    bits = validate_bits(bits, max_bits=56)
    memory_order = normalize_choice(memory_order, LOAD_MEMORY_ORDER_MAP, "memory_order")
    call = make_op_call(
        "dist.nccl.gin.read_counter",
        [ctx, to_tir_expr(counter_id, "uint32"), to_tir_expr(context_id, "int32")],
        {"sharing": sharing, "bits": bits, "memory_order": memory_order},
    )
    return emit_value_call(call, name="gin_counter_val")


def reset_counter(ctx, counter_id, *, context_id=0, sharing: Sharing = "gpu"):
    """Direct binding for ``ncclGin::resetCounter``."""
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    call = make_op_call(
        "dist.nccl.gin.reset_counter",
        [ctx, to_tir_expr(counter_id, "uint32"), to_tir_expr(context_id, "int32")],
        {"sharing": sharing},
    )
    return emit_void_call(call)


__all__ = [
    "NCCL_GIN_OP_NAMES",
    "flush",
    "flush_async",
    "get",
    "increase_signal_shadow",
    "put",
    "put_value",
    "read_counter",
    "read_signal",
    "reset_counter",
    "reset_signal",
    "signal",
    "wait_counter",
    "wait_request",
    "wait_signal",
    "wait_signal_meet_shadow",
]
