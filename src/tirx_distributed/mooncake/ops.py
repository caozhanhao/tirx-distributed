"""Direct TIRx bindings for the thread-level Mooncake Device API.

All operations in this module are thread-level and operate directly on
Mooncake PG's ``DeviceTransferHandle`` across all four DTS routes
(P2P, RDMA/IBGDA, NCCL Device, and HostProxy).

Use a single publisher per naturally aligned 8-byte signal slot. For rolling
counters, keep each increment and the producer-consumer distance below 2**63.
NCCL GIN cannot attach ``"set"`` to a payload. Use ``"add"`` for portable puts.
"""

from __future__ import annotations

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

from .config import MOONCAKE_DEVICE_HEADER_TAG, ensure_mooncake_header_tag

SignalActionKind = Literal["none", "add", "set"]
StandaloneSignalAction = Literal["add", "set"]

# Route types (match mooncake::DeviceRouteType in transfer_types.cuh)
ROUTE_UNREACHABLE = 0
ROUTE_P2P = 1
ROUTE_HOST_PROXY = 2
ROUTE_RDMA = 3
ROUTE_NCCL_DEVICE = 4

# Transfer outcomes (match mooncake::TransferResult in transfer_types.cuh)
TRANSFER_SUCCEEDED = 0
TRANSFER_ROUTE_UNAVAILABLE = 1
TRANSFER_TIMED_OUT = 2
TRANSFER_FAILED = 3

# Wait outcomes (match mooncake::SignalWaitStatus in transfer_types.cuh)
SIGNAL_REACHED = 0
SIGNAL_TIMED_OUT = 1

# Opaque local buffer size in bytes for put_async / wait_ticket
TICKET_BYTES = 64

_SIGNAL_ACTION_MAP: dict[str, tuple[int, str]] = {
    "none": (0, "nosig"),
    "add": (1, "sigadd"),
    "set": (2, "sigset"),
}

_STANDALONE_SIGNAL_MAP: dict[str, tuple[int, str]] = {
    "add": (1, "add"),
    "set": (2, "set"),
}

MOONCAKE_OP_NAMES: tuple[str, ...] = (
    "dist.mooncake.local_ptr",
    "dist.mooncake.remote_ptr",
    "dist.mooncake.route_type",
    "dist.mooncake.is_direct",
    "dist.mooncake.put",
    "dist.mooncake.put_async",
    "dist.mooncake.wait_ticket",
    "dist.mooncake.signal",
    "dist.mooncake.read_signal",
    "dist.mooncake.wait_signal",
)

_MOONCAKE_OPS_REGISTERED = False


def _normalize_signal_action(action: str, table: dict[str, tuple[int, str]], name: str) -> str:
    if not isinstance(action, str) or action not in table:
        raise ValueError(f"Invalid {name}={action!r}; expected one of {tuple(table)}")
    return action


# ---------------------------------------------------------------------------
# Pure-Python CUDA helper codegen (offline testable)
# ---------------------------------------------------------------------------


def codegen_local_ptr() -> CudaHelper:
    return CudaHelper(
        helper_name="tirx_dist_mc_local_ptr",
        c_signature="(const void* handle, uint64_t offset)",
        body=(
            "  return mooncake::device_api::localPtr(\n"
            "      reinterpret_cast<const mooncake::DeviceTransferHandle*>(handle),\n"
            "      offset);"
        ),
        return_type="void*",
        header_tags=(MOONCAKE_DEVICE_HEADER_TAG,),
    )


def codegen_remote_ptr() -> CudaHelper:
    return CudaHelper(
        helper_name="tirx_dist_mc_remote_ptr",
        c_signature="(const void* handle, int32_t peer, uint64_t remote_offset)",
        body=(
            "  return mooncake::device_api::remotePtr(\n"
            "      reinterpret_cast<const mooncake::DeviceTransferHandle*>(handle),\n"
            "      peer, remote_offset);"
        ),
        return_type="void*",
        header_tags=(MOONCAKE_DEVICE_HEADER_TAG,),
    )


def codegen_route_type() -> CudaHelper:
    return CudaHelper(
        helper_name="tirx_dist_mc_route_type",
        c_signature="(const void* handle, int32_t peer)",
        body=(
            "  return mooncake::device_api::routeType(\n"
            "      reinterpret_cast<const mooncake::DeviceTransferHandle*>(handle),\n"
            "      peer);"
        ),
        return_type="int32_t",
        header_tags=(MOONCAKE_DEVICE_HEADER_TAG,),
    )


def codegen_is_direct() -> CudaHelper:
    return CudaHelper(
        helper_name="tirx_dist_mc_is_direct",
        c_signature="(const void* handle, int32_t peer)",
        body=(
            "  return mooncake::device_api::isDirect(\n"
            "      reinterpret_cast<const mooncake::DeviceTransferHandle*>(handle),\n"
            "      peer);"
        ),
        return_type="int32_t",
        header_tags=(MOONCAKE_DEVICE_HEADER_TAG,),
    )


def codegen_put(
    *,
    signal_action: SignalActionKind = "none",
    wait: bool = False,
) -> CudaHelper:
    """Generate a thread-level ``mooncake::device_api::put`` helper."""
    action = _normalize_signal_action(signal_action, _SIGNAL_ACTION_MAP, "signal_action")
    kind_int, sfx = _SIGNAL_ACTION_MAP[action]
    mode_sfx = "sync" if wait else "submit"

    # Full IR arg order (9):
    #   0:handle 1:peer 2:local_ptr 3:remote_offset 4:nbytes
    #   5:transfer_lane 6:signal_offset 7:signal_value 8:timeout_ticks
    if action == "none":
        arg_indices = (0, 1, 2, 3, 4, 5, 8)
        c_signature = (
            "(const void* handle, int32_t peer, const void* local_ptr, "
            "uint64_t remote_offset, uint64_t nbytes, uint32_t transfer_lane, "
            "uint64_t timeout_ticks)"
        )
        sig_expr = "mooncake::SignalAction{}"
    else:
        arg_indices = (0, 1, 2, 3, 4, 5, 6, 7, 8)
        c_signature = (
            "(const void* handle, int32_t peer, const void* local_ptr, "
            "uint64_t remote_offset, uint64_t nbytes, uint32_t transfer_lane, "
            "uint64_t signal_offset, uint64_t signal_value, uint64_t timeout_ticks)"
        )
        sig_expr = (
            f"mooncake::device_api::makeSignalAction({kind_int}, signal_offset, signal_value)"
        )

    if wait:
        tail = "  return static_cast<int32_t>(ticket.wait());"
    else:
        tail = "  return static_cast<int32_t>(ticket.submitResult());"

    body = (
        "  const auto ticket = mooncake::device_api::put(\n"
        "      reinterpret_cast<const mooncake::DeviceTransferHandle*>(handle),\n"
        "      peer, local_ptr, remote_offset, nbytes, transfer_lane,\n"
        f"      {sig_expr}, timeout_ticks);\n"
        f"{tail}"
    )
    return CudaHelper(
        helper_name=f"tirx_dist_mc_put_{mode_sfx}_{sfx}",
        c_signature=c_signature,
        body=body,
        return_type="int32_t",
        header_tags=(MOONCAKE_DEVICE_HEADER_TAG,),
        arg_indices=arg_indices,
    )


def codegen_put_async(*, signal_action: SignalActionKind = "none") -> CudaHelper:
    """Generate a thread-level ``put`` helper writing a ``TransferTicket`` into ``ticket_buf``."""
    action = _normalize_signal_action(signal_action, _SIGNAL_ACTION_MAP, "signal_action")
    kind_int, sfx = _SIGNAL_ACTION_MAP[action]

    # Full IR arg order (10):
    #   0:handle 1:peer 2:local_ptr 3:remote_offset 4:nbytes 5:ticket_ptr
    #   6:transfer_lane 7:signal_offset 8:signal_value 9:timeout_ticks
    if action == "none":
        arg_indices = (0, 1, 2, 3, 4, 5, 6, 9)
        c_signature = (
            "(const void* handle, int32_t peer, const void* local_ptr, "
            "uint64_t remote_offset, uint64_t nbytes, void* ticket_ptr, "
            "uint32_t transfer_lane, uint64_t timeout_ticks)"
        )
        sig_expr = "mooncake::SignalAction{}"
    else:
        arg_indices = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
        c_signature = (
            "(const void* handle, int32_t peer, const void* local_ptr, "
            "uint64_t remote_offset, uint64_t nbytes, void* ticket_ptr, "
            "uint32_t transfer_lane, uint64_t signal_offset, uint64_t signal_value, "
            "uint64_t timeout_ticks)"
        )
        sig_expr = (
            f"mooncake::device_api::makeSignalAction({kind_int}, signal_offset, signal_value)"
        )

    body = (
        "  const auto ticket = mooncake::device_api::put(\n"
        "      reinterpret_cast<const mooncake::DeviceTransferHandle*>(handle),\n"
        "      peer, local_ptr, remote_offset, nbytes, transfer_lane,\n"
        f"      {sig_expr}, timeout_ticks);\n"
        "  mooncake::device_api::storeTicket(ticket_ptr, ticket);"
    )
    return CudaHelper(
        helper_name=f"tirx_dist_mc_put_async_{sfx}",
        c_signature=c_signature,
        body=body,
        return_type="void",
        header_tags=(MOONCAKE_DEVICE_HEADER_TAG,),
        arg_indices=arg_indices,
    )


def codegen_wait_ticket() -> CudaHelper:
    return CudaHelper(
        helper_name="tirx_dist_mc_wait_ticket",
        c_signature="(const void* ticket_ptr)",
        body="  return static_cast<int32_t>(mooncake::device_api::waitTicket(ticket_ptr));",
        return_type="int32_t",
        header_tags=(MOONCAKE_DEVICE_HEADER_TAG,),
    )


def codegen_signal(
    *,
    action: StandaloneSignalAction = "add",
    wait: bool = False,
) -> CudaHelper:
    act = _normalize_signal_action(action, _STANDALONE_SIGNAL_MAP, "action")
    kind_int, sfx = _STANDALONE_SIGNAL_MAP[act]
    mode_sfx = "sync" if wait else "submit"
    if wait:
        tail = "  return static_cast<int32_t>(ticket.wait());"
    else:
        tail = "  return static_cast<int32_t>(ticket.submitResult());"
    body = (
        "  const auto ticket = mooncake::device_api::signal(\n"
        "      reinterpret_cast<const mooncake::DeviceTransferHandle*>(handle),\n"
        "      peer,\n"
        f"      mooncake::device_api::makeSignalAction({kind_int}, signal_offset, signal_value),\n"
        "      transfer_lane, timeout_ticks);\n"
        f"{tail}"
    )
    return CudaHelper(
        helper_name=f"tirx_dist_mc_signal_{mode_sfx}_{sfx}",
        c_signature=(
            "(const void* handle, int32_t peer, uint64_t signal_offset, "
            "uint64_t signal_value, uint32_t transfer_lane, uint64_t timeout_ticks)"
        ),
        body=body,
        return_type="int32_t",
        header_tags=(MOONCAKE_DEVICE_HEADER_TAG,),
    )


def codegen_read_signal() -> CudaHelper:
    return CudaHelper(
        helper_name="tirx_dist_mc_read_signal",
        c_signature="(const void* local_signal_ptr)",
        body=(
            "  return mooncake::device_api::readSignal(\n"
            "      reinterpret_cast<const uint64_t*>(local_signal_ptr));"
        ),
        return_type="uint64_t",
        header_tags=(MOONCAKE_DEVICE_HEADER_TAG,),
    )


def codegen_wait_signal() -> CudaHelper:
    return CudaHelper(
        helper_name="tirx_dist_mc_wait_signal",
        c_signature="(const void* local_signal_ptr, uint64_t least, uint64_t timeout_ticks)",
        body=(
            "  return static_cast<int32_t>(mooncake::device_api::waitSignal(\n"
            "      reinterpret_cast<const uint64_t*>(local_signal_ptr),\n"
            "      least, timeout_ticks).status);"
        ),
        return_type="int32_t",
        header_tags=(MOONCAKE_DEVICE_HEADER_TAG,),
    )


# ---------------------------------------------------------------------------
# Op & CodeGen registration
# ---------------------------------------------------------------------------


def register_mooncake_ops() -> None:
    """Idempotently register all ``dist.mooncake.*`` Ops and CUDA codegens."""
    global _MOONCAKE_OPS_REGISTERED
    ensure_mooncake_header_tag()
    if _MOONCAKE_OPS_REGISTERED:
        return
    require_tvm_tirx()

    define_device_op(
        "dist.mooncake.local_ptr",
        "Return local GPU pointer inside DTS peer_accessible_region at offset.",
        [("handle", "DeviceTransferHandle*"), ("offset", "Byte offset (uint64)")],
        return_dtype="void*",
        effect="pure",
    )
    define_device_op(
        "dist.mooncake.remote_ptr",
        "Return directly mapped peer GPU pointer (or NULL if RDMA/HostProxy).",
        [
            ("handle", "DeviceTransferHandle*"),
            ("peer", "GlobalRank (int32)"),
            ("remote_offset", "Byte offset into peer region (uint64)"),
        ],
        return_dtype="void*",
        effect="pure",
    )
    define_device_op(
        "dist.mooncake.route_type",
        "Return DeviceRouteType int32 for peer (0=Unreachable,1=P2p,2=HostProxy,3=Rdma,4=NcclDevice).",
        [("handle", "DeviceTransferHandle*"), ("peer", "GlobalRank (int32)")],
        return_dtype="int32",
        effect="pure",
    )
    define_device_op(
        "dist.mooncake.is_direct",
        "Return 1 if peer has a direct mapped VA (P2P / NCCL LSA), else 0.",
        [("handle", "DeviceTransferHandle*"), ("peer", "GlobalRank (int32)")],
        return_dtype="int32",
        effect="pure",
    )
    define_device_op(
        "dist.mooncake.put",
        "Thread-level one-sided put over Mooncake DTS (optional signal & wait).",
        [
            ("handle", "DeviceTransferHandle*"),
            ("peer", "GlobalRank (int32)"),
            ("local_ptr", "Source pointer inside DTS region"),
            ("remote_offset", "Destination offset in peer region (uint64)"),
            ("nbytes", "Transfer size in bytes (uint64)"),
            ("transfer_lane", "DTS submission transfer lane [0, 32) (uint32)"),
            ("signal_offset", "Remote signal byte offset (uint64)"),
            ("signal_value", "Signal delta or set value (uint64)"),
            ("timeout_ticks", "Optional clock64 timeout ticks (0 = infinite)"),
        ],
        return_dtype="int32",
        effect="opaque",
    )
    define_device_op(
        "dist.mooncake.put_async",
        "Thread-level async put writing a TransferTicket into a 64B local buffer.",
        [
            ("handle", "DeviceTransferHandle*"),
            ("peer", "GlobalRank (int32)"),
            ("local_ptr", "Source pointer inside DTS region"),
            ("remote_offset", "Destination offset in peer region (uint64)"),
            ("nbytes", "Transfer size in bytes (uint64)"),
            ("ticket_ptr", "Pointer to 64-byte local ticket buffer"),
            ("transfer_lane", "DTS submission transfer lane [0, 32) (uint32)"),
            ("signal_offset", "Remote signal byte offset (uint64)"),
            ("signal_value", "Signal delta or set value (uint64)"),
            ("timeout_ticks", "Optional clock64 timeout ticks (0 = infinite)"),
        ],
        return_dtype="void",
        effect="opaque",
    )
    define_device_op(
        "dist.mooncake.wait_ticket",
        "Single-thread wait on a TransferTicket written by put_async.",
        [("ticket_ptr", "Pointer to 64-byte local ticket buffer")],
        return_dtype="int32",
        effect="opaque",
    )
    define_device_op(
        "dist.mooncake.signal",
        "Thread-level remote signal (add or set) over Mooncake DTS.",
        [
            ("handle", "DeviceTransferHandle*"),
            ("peer", "GlobalRank (int32)"),
            ("signal_offset", "Remote signal byte offset (uint64)"),
            ("signal_value", "Delta (add) or value (set) (uint64)"),
            ("transfer_lane", "DTS submission transfer lane [0, 32) (uint32)"),
            ("timeout_ticks", "Optional clock64 timeout ticks (0 = infinite)"),
        ],
        return_dtype="int32",
        effect="opaque",
    )
    define_device_op(
        "dist.mooncake.read_signal",
        "Thread-level acquire load of a 64-bit signal slot in local DTS memory.",
        [("local_signal_ptr", "Pointer to uint64_t signal slot")],
        return_dtype="uint64",
        effect="opaque",
    )
    define_device_op(
        "dist.mooncake.wait_signal",
        "Thread-level rolling-comparison wait until *local_signal_ptr >= least.",
        [
            ("local_signal_ptr", "Pointer to uint64_t signal slot"),
            ("least", "Target uint64 value"),
            ("timeout_ticks", "Optional clock64 timeout ticks (0 = infinite)"),
        ],
        return_dtype="int32",
        effect="opaque",
    )

    register_cuda_codegen(
        "dist.mooncake.local_ptr",
        lambda args, _attrs: emit_func_call(codegen_local_ptr(), args),
    )
    register_cuda_codegen(
        "dist.mooncake.remote_ptr",
        lambda args, _attrs: emit_func_call(codegen_remote_ptr(), args),
    )
    register_cuda_codegen(
        "dist.mooncake.route_type",
        lambda args, _attrs: emit_func_call(codegen_route_type(), args),
    )
    register_cuda_codegen(
        "dist.mooncake.is_direct",
        lambda args, _attrs: emit_func_call(codegen_is_direct(), args),
    )
    register_cuda_codegen(
        "dist.mooncake.put",
        lambda args, attrs: emit_func_call(
            codegen_put(
                signal_action=get_attr(attrs, "signal_action", "none"),
                wait=bool(get_attr(attrs, "wait", 0)),
            ),
            args,
        ),
    )
    register_cuda_codegen(
        "dist.mooncake.put_async",
        lambda args, attrs: emit_func_call(
            codegen_put_async(signal_action=get_attr(attrs, "signal_action", "none")),
            args,
        ),
    )
    register_cuda_codegen(
        "dist.mooncake.wait_ticket",
        lambda args, _attrs: emit_func_call(codegen_wait_ticket(), args),
    )
    register_cuda_codegen(
        "dist.mooncake.signal",
        lambda args, attrs: emit_func_call(
            codegen_signal(
                action=get_attr(attrs, "action", "add"),
                wait=bool(get_attr(attrs, "wait", 0)),
            ),
            args,
        ),
    )
    register_cuda_codegen(
        "dist.mooncake.read_signal",
        lambda args, _attrs: emit_func_call(codegen_read_signal(), args),
    )
    register_cuda_codegen(
        "dist.mooncake.wait_signal",
        lambda args, _attrs: emit_func_call(codegen_wait_signal(), args),
    )

    _MOONCAKE_OPS_REGISTERED = True


# ---------------------------------------------------------------------------
# User-facing TIRx expression builders
# ---------------------------------------------------------------------------


def local_ptr(handle, offset=0):
    """Return local device pointer inside DTS ``peer_accessible_region`` at ``offset``."""
    call = make_op_call("dist.mooncake.local_ptr", [handle, to_tir_expr(offset, "uint64")], {})
    return emit_value_call(call, name="mc_local_ptr")


def remote_ptr(handle, peer, remote_offset=0):
    """Return directly mapped peer GPU pointer (or NULL for RDMA/HostProxy routes)."""
    call = make_op_call(
        "dist.mooncake.remote_ptr",
        [handle, to_tir_expr(peer, "int32"), to_tir_expr(remote_offset, "uint64")],
        {},
    )
    return emit_value_call(call, name="mc_remote_ptr")


def route_type(handle, peer):
    """Return ``DeviceRouteType`` int32 for ``peer``."""
    call = make_op_call(
        "dist.mooncake.route_type",
        [handle, to_tir_expr(peer, "int32")],
        {},
    )
    return emit_value_call(call, name="mc_route_type")


def is_direct(handle, peer):
    """Return int32 ``1`` if ``peer`` is directly addressable via ``remote_ptr``, else ``0``."""
    call = make_op_call(
        "dist.mooncake.is_direct",
        [handle, to_tir_expr(peer, "int32")],
        {},
    )
    return emit_value_call(call, name="mc_is_direct")


def put(
    handle,
    peer,
    local_ptr,
    remote_offset,
    nbytes,
    *,
    transfer_lane=0,
    signal_action: SignalActionKind = "none",
    signal_offset=0,
    signal_value=1,
    timeout_ticks=0,
    wait: bool = False,
):
    """Thread-level one-sided put over Mooncake DTS.

    Returns ``int32`` ``TransferResult`` (``0=Succeeded, 1=RouteUnavailable,
    2=TimedOut, 3=Failed``). Pass ``wait=True`` to wait for local completion
    before reusing ``local_ptr``, or use :func:`put_async` + :func:`wait_ticket`
    to overlap transfers on distinct lanes. Use ``signal_action="add"`` with a
    single-publisher signal slot. NCCL GIN does not support attached ``"set"``.
    """
    action = _normalize_signal_action(signal_action, _SIGNAL_ACTION_MAP, "signal_action")
    call = make_op_call(
        "dist.mooncake.put",
        [
            handle,
            to_tir_expr(peer, "int32"),
            local_ptr,
            to_tir_expr(remote_offset, "uint64"),
            to_tir_expr(nbytes, "uint64"),
            to_tir_expr(transfer_lane, "uint32"),
            to_tir_expr(signal_offset, "uint64"),
            to_tir_expr(signal_value, "uint64"),
            to_tir_expr(timeout_ticks, "uint64"),
        ],
        {"signal_action": action, "wait": int(bool(wait))},
    )
    return emit_value_call(call, name="mc_put_status")


def put_async(
    handle,
    peer,
    local_ptr,
    remote_offset,
    nbytes,
    ticket_ptr,
    *,
    transfer_lane=0,
    signal_action: SignalActionKind = "none",
    signal_offset=0,
    signal_value=1,
    timeout_ticks=0,
):
    """Submit a put and store its 64-byte ticket at ``ticket_ptr``.

    HostProxy allows one outstanding ticket per lane. Wait before reusing
    that lane, and use distinct lanes and tickets for concurrent puts.
    The same signal restrictions as :func:`put` apply. Timeout does not cancel a put.
    """
    action = _normalize_signal_action(signal_action, _SIGNAL_ACTION_MAP, "signal_action")
    call = make_op_call(
        "dist.mooncake.put_async",
        [
            handle,
            to_tir_expr(peer, "int32"),
            local_ptr,
            to_tir_expr(remote_offset, "uint64"),
            to_tir_expr(nbytes, "uint64"),
            ticket_ptr,
            to_tir_expr(transfer_lane, "uint32"),
            to_tir_expr(signal_offset, "uint64"),
            to_tir_expr(signal_value, "uint64"),
            to_tir_expr(timeout_ticks, "uint64"),
        ],
        {"signal_action": action},
    )
    return emit_void_call(call)


def wait_ticket(ticket_ptr):
    """Single-thread wait on a ticket written by :func:`put_async` -> ``int32`` ``TransferResult``."""
    call = make_op_call("dist.mooncake.wait_ticket", [ticket_ptr], {})
    return emit_value_call(call, name="mc_ticket_status")


def signal(
    handle,
    peer,
    signal_offset,
    *,
    transfer_lane=0,
    action: StandaloneSignalAction = "add",
    value=1,
    timeout_ticks=0,
    wait: bool = False,
):
    """Signal a single-publisher, 8-byte aligned slot. Returns ``TransferResult``.

    For ``"add"``, use a delta in [1, 2**63) and keep the producer and consumer
    less than 2**63 apart. Some routes implement add as a read followed by a write.
    """
    act = _normalize_signal_action(action, _STANDALONE_SIGNAL_MAP, "action")
    call = make_op_call(
        "dist.mooncake.signal",
        [
            handle,
            to_tir_expr(peer, "int32"),
            to_tir_expr(signal_offset, "uint64"),
            to_tir_expr(value, "uint64"),
            to_tir_expr(transfer_lane, "uint32"),
            to_tir_expr(timeout_ticks, "uint64"),
        ],
        {"action": act, "wait": int(bool(wait))},
    )
    return emit_value_call(call, name="mc_sig_status")


def read_signal(local_signal_ptr):
    """Thread-level acquire load of a 64-bit signal slot -> ``uint64``."""
    call = make_op_call("dist.mooncake.read_signal", [local_signal_ptr], {})
    return emit_value_call(call, name="mc_sig_val")


def wait_signal(local_signal_ptr, least, *, timeout_ticks=0):
    """Wait on an 8-byte aligned counter using rolling uint64 order (distance < 2**63)."""
    call = make_op_call(
        "dist.mooncake.wait_signal",
        [
            local_signal_ptr,
            to_tir_expr(least, "uint64"),
            to_tir_expr(timeout_ticks, "uint64"),
        ],
        {},
    )
    return emit_value_call(call, name="mc_wait_status")


if has_tvm_tirx():
    register_mooncake_ops()

__all__ = [
    "MOONCAKE_OP_NAMES",
    "ROUTE_HOST_PROXY",
    "ROUTE_NCCL_DEVICE",
    "ROUTE_P2P",
    "ROUTE_RDMA",
    "ROUTE_UNREACHABLE",
    "SIGNAL_REACHED",
    "SIGNAL_TIMED_OUT",
    "TICKET_BYTES",
    "TRANSFER_FAILED",
    "TRANSFER_ROUTE_UNAVAILABLE",
    "TRANSFER_SUCCEEDED",
    "TRANSFER_TIMED_OUT",
    "SignalActionKind",
    "StandaloneSignalAction",
    "codegen_is_direct",
    "codegen_local_ptr",
    "codegen_put",
    "codegen_put_async",
    "codegen_read_signal",
    "codegen_remote_ptr",
    "codegen_route_type",
    "codegen_signal",
    "codegen_wait_signal",
    "codegen_wait_ticket",
    "is_direct",
    "local_ptr",
    "put",
    "put_async",
    "read_signal",
    "register_mooncake_ops",
    "remote_ptr",
    "route_type",
    "signal",
    "wait_signal",
    "wait_ticket",
]
