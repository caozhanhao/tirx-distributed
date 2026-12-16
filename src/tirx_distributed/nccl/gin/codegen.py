"""Pure-Python CUDA C++ emitters and TVM CodeGenCUDA hooks for ``dist.nccl.gin.*``."""

from __future__ import annotations

from tirx_distributed.common.cuda_codegen import (
    CudaHelper,
    emit_func_call,
    register_cuda_codegen,
)
from tirx_distributed.common.ir import get_attr

from .._spec import flush_memory_order_cpp
from ..config import NCCL_DEVICE_HEADER_TAG, ensure_nccl_header_tag
from .spec import (
    COOP_MAP,
    LOAD_MEMORY_ORDER_MAP,
    MEMORY_ORDER_MAP,
    PUT_VALUE_DTYPE_TO_C,
    SEGMENT_MAP,
    SHARING_MAP,
    TEAM_MAP,
    THREAD_SCOPE_MAP,
    format_opt_flags_cpp,
    normalize_choice,
    normalize_local_action,
    normalize_opt_flags,
    normalize_put_value_dtype,
    normalize_remote_action,
    validate_bits,
)

_CODEGEN_REGISTERED = False


def _remote_action_cpp_and_params(remote_action: str) -> tuple[str, list[str], list[int]]:
    """Return ``(cpp_expr, extra_c_params, arg_indices_from_tail)``.

    Tail operand order on ``put`` / ``put_value`` / ``signal``:
    ``(signal_id, signal_win, signal_offset, signal_value)`` = indices ``(0, 1, 2, 3)``.
    """
    if remote_action == "none":
        return "ncclGin_None{}", [], []
    if remote_action == "strong_signal_inc":
        return (
            "ncclGin_StrongSignalInc{static_cast<ncclGinSignal_t>(signal_id)}",
            ["uint32_t signal_id"],
            [0],
        )
    if remote_action == "weak_signal_inc":
        return (
            "ncclGin_WeakSignalInc{static_cast<ncclGinSignal_t>(signal_id)}",
            ["uint32_t signal_id"],
            [0],
        )
    if remote_action == "strong_signal_add":
        return (
            "ncclGin_StrongSignalAdd{static_cast<ncclGinSignal_t>(signal_id), signal_value}",
            ["uint32_t signal_id", "uint64_t signal_value"],
            [0, 3],
        )
    if remote_action == "weak_signal_add":
        return (
            "ncclGin_WeakSignalAdd{static_cast<ncclGinSignal_t>(signal_id), signal_value}",
            ["uint32_t signal_id", "uint64_t signal_value"],
            [0, 3],
        )
    if remote_action == "strong_va_signal_inc":
        return (
            "ncclGin_StrongVASignalInc{"
            "reinterpret_cast<ncclWindow_t>(const_cast<void*>(signal_win)), "
            "static_cast<size_t>(signal_offset)}",
            ["const void* signal_win", "uint64_t signal_offset"],
            [1, 2],
        )
    if remote_action == "weak_va_signal_inc":
        return (
            "ncclGin_WeakVASignalInc{"
            "reinterpret_cast<ncclWindow_t>(const_cast<void*>(signal_win)), "
            "static_cast<size_t>(signal_offset)}",
            ["const void* signal_win", "uint64_t signal_offset"],
            [1, 2],
        )
    if remote_action == "strong_va_signal_add":
        return (
            "ncclGin_StrongVASignalAdd{"
            "reinterpret_cast<ncclWindow_t>(const_cast<void*>(signal_win)), "
            "static_cast<size_t>(signal_offset), signal_value}",
            ["const void* signal_win", "uint64_t signal_offset", "uint64_t signal_value"],
            [1, 2, 3],
        )
    if remote_action == "weak_va_signal_add":
        return (
            "ncclGin_WeakVASignalAdd{"
            "reinterpret_cast<ncclWindow_t>(const_cast<void*>(signal_win)), "
            "static_cast<size_t>(signal_offset), signal_value}",
            ["const void* signal_win", "uint64_t signal_offset", "uint64_t signal_value"],
            [1, 2, 3],
        )
    raise ValueError(f"Unhandled remote_action={remote_action!r}")


def _local_action_cpp_and_params(local_action: str) -> tuple[str, list[str], bool]:
    if local_action == "none":
        return "ncclGin_None{}", [], False
    if local_action == "weak_counter_inc":
        return (
            "ncclGin_WeakCounterInc{static_cast<ncclGinCounter_t>(counter_id)}",
            ["uint32_t counter_id"],
            True,
        )
    raise ValueError(f"Unhandled local_action={local_action!r}")


# ---------------------------------------------------------------------------
# Pure-Python CUDA helper codegen (offline testable without tvm_tirx)
# ---------------------------------------------------------------------------


def codegen_gin_put(
    *,
    team: str = "world",
    coop: str = "thread",
    sharing: str = "gpu",
    remote_action: str = "none",
    local_action: str = "none",
    given_release: str = "thread",
    required_release: str = "device",
    opt_flags: str = "default",
    segment: str = "device",
) -> CudaHelper:
    """Generate a specialized ``ncclGin::put`` helper and its active operand indices."""
    team = normalize_choice(team, TEAM_MAP, "team")
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    remote_action = normalize_remote_action(remote_action, allow_none=True)
    local_action = normalize_local_action(local_action)
    given_release = normalize_choice(given_release, THREAD_SCOPE_MAP, "given_release")
    required_release = normalize_choice(required_release, THREAD_SCOPE_MAP, "required_release")
    canonical_flags = normalize_opt_flags(opt_flags)
    segment = normalize_choice(segment, SEGMENT_MAP, "segment")

    team_cpp, team_sfx = TEAM_MAP[team]
    coop_cpp, coop_sfx = COOP_MAP[coop]
    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]
    given_cpp, given_sfx = THREAD_SCOPE_MAP[given_release]
    req_cpp, req_sfx = THREAD_SCOPE_MAP[required_release]
    flags_cpp, flags_sfx = format_opt_flags_cpp(canonical_flags)
    seg_cpp, seg_sfx = SEGMENT_MAP[segment]

    remote_cpp, remote_params, remote_tail_idx = _remote_action_cpp_and_params(remote_action)
    local_cpp, local_params, has_counter = _local_action_cpp_and_params(local_action)

    # Full IR arg layout (13):
    #   0:ctx 1:peer 2:dst_win 3:dst_offset 4:src_win 5:src_offset 6:nbytes 7:context_id
    #   8:signal_id 9:signal_win 10:signal_offset 11:signal_value 12:counter_id
    base_params = [
        "const void* ctx",
        "int32_t peer",
        "const void* dst_win",
        "uint64_t dst_offset",
        "const void* src_win",
        "uint64_t src_offset",
        "uint64_t nbytes",
        "int32_t context_id",
    ]
    arg_indices = (
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        *(8 + i for i in remote_tail_idx),
        *((12,) if has_counter else ()),
    )

    all_params = base_params + remote_params + local_params
    helper_name = (
        f"tirx_dist_nccl_gin_put_{team_sfx}_{coop_sfx}_{sharing_sfx}_"
        f"{remote_action}_{local_action}_rel_{given_sfx}_{req_sfx}_{flags_sfx}_{seg_sfx}"
    )

    seg_line = f",\n      {seg_cpp}" if segment != "device" else ""
    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
        "  gin.put(\n"
        f"      {team_cpp},\n"
        "      static_cast<int>(peer),\n"
        "      reinterpret_cast<ncclWindow_t>(const_cast<void*>(dst_win)),\n"
        "      static_cast<size_t>(dst_offset),\n"
        "      reinterpret_cast<ncclWindow_t>(const_cast<void*>(src_win)),\n"
        "      static_cast<size_t>(src_offset),\n"
        "      static_cast<size_t>(nbytes),\n"
        f"      {remote_cpp},\n"
        f"      {local_cpp},\n"
        f"      {coop_cpp},\n"
        "      ncclGin_None{},\n"
        f"      {given_cpp},\n"
        f"      {req_cpp},\n"
        f"      {flags_cpp}{seg_line});"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature="(" + ", ".join(all_params) + ")",
        body=body,
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
        arg_indices=arg_indices,
    )


def codegen_gin_put_value(
    *,
    value_dtype: str = "uint64",
    team: str = "world",
    coop: str = "thread",
    sharing: str = "gpu",
    remote_action: str = "none",
    given_release: str = "thread",
    required_release: str = "device",
    opt_flags: str = "default",
) -> CudaHelper:
    """Generate a specialized ``ncclGin::putValue<T>`` helper and its active operand indices."""
    value_dtype = normalize_put_value_dtype(value_dtype)
    value_c_type = PUT_VALUE_DTYPE_TO_C[value_dtype]
    team = normalize_choice(team, TEAM_MAP, "team")
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    remote_action = normalize_remote_action(remote_action, allow_none=True)
    given_release = normalize_choice(given_release, THREAD_SCOPE_MAP, "given_release")
    required_release = normalize_choice(required_release, THREAD_SCOPE_MAP, "required_release")
    canonical_flags = normalize_opt_flags(opt_flags)

    team_cpp, team_sfx = TEAM_MAP[team]
    coop_cpp, coop_sfx = COOP_MAP[coop]
    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]
    given_cpp, given_sfx = THREAD_SCOPE_MAP[given_release]
    req_cpp, req_sfx = THREAD_SCOPE_MAP[required_release]
    flags_cpp, flags_sfx = format_opt_flags_cpp(canonical_flags)

    remote_cpp, remote_params, remote_tail_idx = _remote_action_cpp_and_params(remote_action)

    # Full IR arg layout (10):
    #   0:ctx 1:peer 2:dst_win 3:dst_offset 4:value 5:context_id
    #   6:signal_id 7:signal_win 8:signal_offset 9:signal_value
    base_params = [
        "const void* ctx",
        "int32_t peer",
        "const void* dst_win",
        "uint64_t dst_offset",
        f"{value_c_type} value",
        "int32_t context_id",
    ]
    arg_indices = (0, 1, 2, 3, 4, 5, *(6 + i for i in remote_tail_idx))
    all_params = base_params + remote_params
    helper_name = (
        f"tirx_dist_nccl_gin_put_value_{value_dtype}_{team_sfx}_{coop_sfx}_{sharing_sfx}_"
        f"{remote_action}_rel_{given_sfx}_{req_sfx}_{flags_sfx}"
    )
    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
        "  gin.putValue(\n"
        f"      {team_cpp},\n"
        "      static_cast<int>(peer),\n"
        "      reinterpret_cast<ncclWindow_t>(const_cast<void*>(dst_win)),\n"
        "      static_cast<size_t>(dst_offset),\n"
        "      value,\n"
        f"      {remote_cpp},\n"
        f"      {coop_cpp},\n"
        "      ncclGin_None{},\n"
        f"      {given_cpp},\n"
        f"      {req_cpp},\n"
        f"      {flags_cpp});"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature="(" + ", ".join(all_params) + ")",
        body=body,
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
        arg_indices=arg_indices,
    )


def codegen_gin_get(
    *,
    team: str = "world",
    coop: str = "thread",
    sharing: str = "gpu",
    opt_flags: str = "default",
    segment: str = "device",
) -> CudaHelper:
    """Generate a specialized ``ncclGin::get`` helper."""
    team = normalize_choice(team, TEAM_MAP, "team")
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    canonical_flags = normalize_opt_flags(opt_flags)
    segment = normalize_choice(segment, SEGMENT_MAP, "segment")

    team_cpp, team_sfx = TEAM_MAP[team]
    coop_cpp, coop_sfx = COOP_MAP[coop]
    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]
    flags_cpp, flags_sfx = format_opt_flags_cpp(canonical_flags)
    seg_cpp, seg_sfx = SEGMENT_MAP[segment]

    seg_line = f",\n      {seg_cpp}" if segment != "device" else ""
    helper_name = f"tirx_dist_nccl_gin_get_{team_sfx}_{coop_sfx}_{sharing_sfx}_{flags_sfx}_{seg_sfx}"
    c_signature = (
        "(const void* ctx, int32_t peer, const void* remote_win, uint64_t remote_offset, "
        "const void* local_win, uint64_t local_offset, uint64_t nbytes, int32_t context_id)"
    )
    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
        "  gin.get(\n"
        f"      {team_cpp},\n"
        "      static_cast<int>(peer),\n"
        "      reinterpret_cast<ncclWindow_t>(const_cast<void*>(remote_win)),\n"
        "      static_cast<size_t>(remote_offset),\n"
        "      reinterpret_cast<ncclWindow_t>(const_cast<void*>(local_win)),\n"
        "      static_cast<size_t>(local_offset),\n"
        "      static_cast<size_t>(nbytes),\n"
        f"      {coop_cpp},\n"
        "      ncclGin_None{},\n"
        f"      {flags_cpp}{seg_line});"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature=c_signature,
        body=body,
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
    )


def codegen_gin_signal(
    *,
    team: str = "world",
    coop: str = "thread",
    sharing: str = "gpu",
    remote_action: str = "strong_signal_inc",
    given_release: str = "thread",
    required_release: str = "device",
    opt_flags: str = "default",
) -> CudaHelper:
    """Generate a specialized ``ncclGin::signal`` helper and its active operand indices."""
    team = normalize_choice(team, TEAM_MAP, "team")
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    remote_action = normalize_remote_action(remote_action, allow_none=False)
    given_release = normalize_choice(given_release, THREAD_SCOPE_MAP, "given_release")
    required_release = normalize_choice(required_release, THREAD_SCOPE_MAP, "required_release")
    canonical_flags = normalize_opt_flags(opt_flags)

    team_cpp, team_sfx = TEAM_MAP[team]
    coop_cpp, coop_sfx = COOP_MAP[coop]
    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]
    given_cpp, given_sfx = THREAD_SCOPE_MAP[given_release]
    req_cpp, req_sfx = THREAD_SCOPE_MAP[required_release]
    flags_cpp, flags_sfx = format_opt_flags_cpp(canonical_flags)

    remote_cpp, remote_params, remote_tail_idx = _remote_action_cpp_and_params(remote_action)

    # Full IR arg layout (7):
    #   0:ctx 1:peer 2:context_id 3:signal_id 4:signal_win 5:signal_offset 6:signal_value
    base_params = ["const void* ctx", "int32_t peer", "int32_t context_id"]
    arg_indices = (0, 1, 2, *(3 + i for i in remote_tail_idx))
    all_params = base_params + remote_params
    helper_name = (
        f"tirx_dist_nccl_gin_signal_{team_sfx}_{coop_sfx}_{sharing_sfx}_"
        f"{remote_action}_rel_{given_sfx}_{req_sfx}_{flags_sfx}"
    )
    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
        "  gin.signal(\n"
        f"      {team_cpp},\n"
        "      static_cast<int>(peer),\n"
        f"      {remote_cpp},\n"
        f"      {coop_cpp},\n"
        "      ncclGin_None{},\n"
        f"      {given_cpp},\n"
        f"      {req_cpp},\n"
        f"      {flags_cpp});"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature="(" + ", ".join(all_params) + ")",
        body=body,
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
        arg_indices=arg_indices,
    )


def codegen_gin_flush(
    *,
    coop: str = "thread",
    sharing: str = "gpu",
    memory_order: str = "acquire",
    with_timeout: bool = False,
) -> CudaHelper:
    """Generate a specialized ``ncclGin::flush`` helper (void or timeout returning int32)."""
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    memory_order = normalize_choice(memory_order, MEMORY_ORDER_MAP, "memory_order")

    coop_cpp, coop_sfx = COOP_MAP[coop]
    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]
    ord_cpp, ord_sfx = flush_memory_order_cpp(memory_order), MEMORY_ORDER_MAP[memory_order][1]

    if with_timeout:
        helper_name = f"tirx_dist_nccl_gin_flush_timeout_{coop_sfx}_{sharing_sfx}_{ord_sfx}"
        c_signature = "(const void* ctx, uint64_t timeout_cycles, int32_t context_id)"
        body = (
            "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
            f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
            f"  return static_cast<int32_t>(gin.flush({coop_cpp}, {ord_cpp}, ncclGin_None{{}}, timeout_cycles));"
        )
        return CudaHelper(
            helper_name=helper_name,
            c_signature=c_signature,
            body=body,
            return_type="int32_t",
            header_tags=(NCCL_DEVICE_HEADER_TAG,),
        )

    helper_name = f"tirx_dist_nccl_gin_flush_{coop_sfx}_{sharing_sfx}_{ord_sfx}"
    c_signature = "(const void* ctx, int32_t context_id)"
    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
        f"  gin.flush({coop_cpp}, {ord_cpp});"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature=c_signature,
        body=body,
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
    )


def codegen_gin_flush_async(
    *,
    team: str = "world",
    coop: str = "thread",
    sharing: str = "gpu",
    opt_flags: str = "default",
) -> CudaHelper:
    """Generate a specialized ``ncclGin::flushAsync`` helper."""
    team = normalize_choice(team, TEAM_MAP, "team")
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    canonical_flags = normalize_opt_flags(opt_flags)

    team_cpp, team_sfx = TEAM_MAP[team]
    coop_cpp, coop_sfx = COOP_MAP[coop]
    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]
    flags_cpp, flags_sfx = format_opt_flags_cpp(canonical_flags)

    helper_name = f"tirx_dist_nccl_gin_flush_async_{team_sfx}_{coop_sfx}_{sharing_sfx}_{flags_sfx}"
    c_signature = "(const void* ctx, int32_t peer, void* req_ptr, int32_t context_id)"
    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
        "  gin.flushAsync(\n"
        f"      {team_cpp},\n"
        "      static_cast<uint32_t>(peer),\n"
        "      reinterpret_cast<ncclGinRequest_t*>(req_ptr),\n"
        f"      {coop_cpp},\n"
        f"      {flags_cpp});"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature=c_signature,
        body=body,
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
    )


def codegen_gin_wait_request(
    *,
    coop: str = "thread",
    sharing: str = "gpu",
    memory_order: str = "acquire",
    with_timeout: bool = False,
) -> CudaHelper:
    """Generate a specialized ``ncclGin::wait(ncclGinRequest_t&, ...)`` helper."""
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    memory_order = normalize_choice(memory_order, MEMORY_ORDER_MAP, "memory_order")

    coop_cpp, coop_sfx = COOP_MAP[coop]
    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]
    ord_cpp, ord_sfx = flush_memory_order_cpp(memory_order), MEMORY_ORDER_MAP[memory_order][1]

    if with_timeout:
        helper_name = f"tirx_dist_nccl_gin_wait_req_timeout_{coop_sfx}_{sharing_sfx}_{ord_sfx}"
        c_signature = "(const void* ctx, void* req_ptr, uint64_t timeout_cycles, int32_t context_id)"
        body = (
            "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
            f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
            "  return static_cast<int32_t>(gin.wait(\n"
            "      *reinterpret_cast<ncclGinRequest_t*>(req_ptr),\n"
            f"      {coop_cpp}, ncclGin_None{{}}, {ord_cpp}, timeout_cycles));"
        )
        return CudaHelper(
            helper_name=helper_name,
            c_signature=c_signature,
            body=body,
            return_type="int32_t",
            header_tags=(NCCL_DEVICE_HEADER_TAG,),
        )

    helper_name = f"tirx_dist_nccl_gin_wait_req_{coop_sfx}_{sharing_sfx}_{ord_sfx}"
    c_signature = "(const void* ctx, void* req_ptr, int32_t context_id)"
    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
        "  gin.wait(\n"
        "      *reinterpret_cast<ncclGinRequest_t*>(req_ptr),\n"
        f"      {coop_cpp}, ncclGin_None{{}}, {ord_cpp});"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature=c_signature,
        body=body,
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
    )


def codegen_gin_wait_signal(
    *,
    signal_kind: str = "indexed",
    coop: str = "thread",
    sharing: str = "gpu",
    bits: int = 64,
    memory_order: str = "acquire",
    with_timeout: bool = False,
) -> CudaHelper:
    """Generate a specialized ``ncclGin::waitSignal`` helper (indexed or VA, void or timeout)."""
    if signal_kind not in ("indexed", "va"):
        raise ValueError(f"Invalid signal_kind={signal_kind!r}; expected 'indexed' or 'va'")
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    bits = validate_bits(bits, max_bits=64)
    memory_order = normalize_choice(memory_order, LOAD_MEMORY_ORDER_MAP, "memory_order")

    coop_cpp, coop_sfx = COOP_MAP[coop]
    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]
    ord_cpp, ord_sfx = LOAD_MEMORY_ORDER_MAP[memory_order]

    # Full IR arg layout:
    #   void (6):    0:ctx 1:least 2:context_id 3:signal_id 4:signal_win 5:signal_offset
    #   timeout (7): 0:ctx 1:least 2:timeout_cycles 3:context_id 4:signal_id 5:signal_win 6:signal_offset
    if signal_kind == "indexed":
        if with_timeout:
            arg_indices = (0, 4, 1, 2, 3)
            c_signature = (
                "(const void* ctx, uint32_t signal_id, uint64_t least, "
                "uint64_t timeout_cycles, int32_t context_id)"
            )
            call_line = (
                f"  return static_cast<int32_t>(gin.waitSignal("
                f"{coop_cpp}, static_cast<ncclGinSignal_t>(signal_id), least, {bits}, {ord_cpp}, timeout_cycles));"
            )
        else:
            arg_indices = (0, 3, 1, 2)
            c_signature = "(const void* ctx, uint32_t signal_id, uint64_t least, int32_t context_id)"
            call_line = (
                f"  gin.waitSignal({coop_cpp}, static_cast<ncclGinSignal_t>(signal_id), "
                f"least, {bits}, {ord_cpp});"
            )
    else:
        if with_timeout:
            arg_indices = (0, 5, 6, 1, 2, 3)
            c_signature = (
                "(const void* ctx, const void* signal_win, uint64_t signal_offset, "
                "uint64_t least, uint64_t timeout_cycles, int32_t context_id)"
            )
            call_line = (
                "  return static_cast<int32_t>(gin.waitSignal(\n"
                f"      {coop_cpp}, reinterpret_cast<ncclWindow_t>(const_cast<void*>(signal_win)), "
                f"static_cast<size_t>(signal_offset), least, {bits}, {ord_cpp}, timeout_cycles));"
            )
        else:
            arg_indices = (0, 4, 5, 1, 2)
            c_signature = (
                "(const void* ctx, const void* signal_win, uint64_t signal_offset, "
                "uint64_t least, int32_t context_id)"
            )
            call_line = (
                "  gin.waitSignal(\n"
                f"      {coop_cpp}, reinterpret_cast<ncclWindow_t>(const_cast<void*>(signal_win)), "
                f"static_cast<size_t>(signal_offset), least, {bits}, {ord_cpp});"
            )

    t_sfx = "timeout_" if with_timeout else ""
    helper_name = (
        f"tirx_dist_nccl_gin_wait_sig_{t_sfx}{signal_kind}_{coop_sfx}_{sharing_sfx}_b{bits}_{ord_sfx}"
    )
    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
        f"{call_line}"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature=c_signature,
        body=body,
        return_type="int32_t" if with_timeout else "void",
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
        arg_indices=arg_indices,
    )


def codegen_gin_wait_signal_meet_shadow(
    *,
    coop: str = "thread",
    sharing: str = "gpu",
    bits: int = 64,
    memory_order: str = "acquire",
) -> CudaHelper:
    """Generate ``ncclGin::waitSignalMeetShadow``."""
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    bits = validate_bits(bits, max_bits=64)
    memory_order = normalize_choice(memory_order, LOAD_MEMORY_ORDER_MAP, "memory_order")

    coop_cpp, coop_sfx = COOP_MAP[coop]
    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]
    ord_cpp, ord_sfx = LOAD_MEMORY_ORDER_MAP[memory_order]

    helper_name = f"tirx_dist_nccl_gin_wait_sig_shadow_{coop_sfx}_{sharing_sfx}_b{bits}_{ord_sfx}"
    c_signature = "(const void* ctx, uint32_t signal_id, int32_t context_id)"
    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
        f"  gin.waitSignalMeetShadow({coop_cpp}, static_cast<ncclGinSignal_t>(signal_id), {bits}, {ord_cpp});"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature=c_signature,
        body=body,
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
    )


def codegen_gin_increase_signal_shadow(*, sharing: str = "gpu") -> CudaHelper:
    """Generate ``ncclGin::increaseSignalShadow``."""
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]
    helper_name = f"tirx_dist_nccl_gin_inc_sig_shadow_{sharing_sfx}"
    c_signature = "(const void* ctx, uint32_t signal_id, uint64_t delta, int32_t context_id)"
    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
        "  gin.increaseSignalShadow(static_cast<ncclGinSignal_t>(signal_id), delta);"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature=c_signature,
        body=body,
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
    )


def codegen_gin_read_signal(
    *,
    signal_kind: str = "indexed",
    sharing: str = "gpu",
    bits: int = 64,
    memory_order: str = "acquire",
) -> CudaHelper:
    """Generate ``ncclGin::readSignal`` (indexed or VA, returning ``uint64_t``)."""
    if signal_kind not in ("indexed", "va"):
        raise ValueError(f"Invalid signal_kind={signal_kind!r}; expected 'indexed' or 'va'")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    bits = validate_bits(bits, max_bits=64)
    memory_order = normalize_choice(memory_order, LOAD_MEMORY_ORDER_MAP, "memory_order")

    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]
    ord_cpp, ord_sfx = LOAD_MEMORY_ORDER_MAP[memory_order]

    # Full IR arg layout (5): 0:ctx 1:context_id 2:signal_id 3:signal_win 4:signal_offset
    if signal_kind == "indexed":
        arg_indices = (0, 2, 1)
        c_signature = "(const void* ctx, uint32_t signal_id, int32_t context_id)"
        call_line = f"  return gin.readSignal(static_cast<ncclGinSignal_t>(signal_id), {bits}, {ord_cpp});"
    else:
        arg_indices = (0, 3, 4, 1)
        c_signature = (
            "(const void* ctx, const void* signal_win, uint64_t signal_offset, int32_t context_id)"
        )
        call_line = (
            "  return gin.readSignal(\n"
            "      reinterpret_cast<ncclWindow_t>(const_cast<void*>(signal_win)), "
            f"static_cast<size_t>(signal_offset), {bits}, {ord_cpp});"
        )

    helper_name = f"tirx_dist_nccl_gin_read_sig_{signal_kind}_{sharing_sfx}_b{bits}_{ord_sfx}"
    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
        f"{call_line}"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature=c_signature,
        body=body,
        return_type="uint64_t",
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
        arg_indices=arg_indices,
    )


def codegen_gin_reset_signal(
    *,
    signal_kind: str = "indexed",
    sharing: str = "gpu",
) -> CudaHelper:
    """Generate ``ncclGin::resetSignal`` (indexed or VA)."""
    if signal_kind not in ("indexed", "va"):
        raise ValueError(f"Invalid signal_kind={signal_kind!r}; expected 'indexed' or 'va'")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]

    # Full IR arg layout (5): 0:ctx 1:context_id 2:signal_id 3:signal_win 4:signal_offset
    if signal_kind == "indexed":
        arg_indices = (0, 2, 1)
        c_signature = "(const void* ctx, uint32_t signal_id, int32_t context_id)"
        call_line = "  gin.resetSignal(static_cast<ncclGinSignal_t>(signal_id));"
    else:
        arg_indices = (0, 3, 4, 1)
        c_signature = (
            "(const void* ctx, const void* signal_win, uint64_t signal_offset, int32_t context_id)"
        )
        call_line = (
            "  gin.resetSignal(\n"
            "      reinterpret_cast<ncclWindow_t>(const_cast<void*>(signal_win)), "
            "static_cast<size_t>(signal_offset));"
        )

    helper_name = f"tirx_dist_nccl_gin_reset_sig_{signal_kind}_{sharing_sfx}"
    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
        f"{call_line}"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature=c_signature,
        body=body,
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
        arg_indices=arg_indices,
    )


def codegen_gin_wait_counter(
    *,
    coop: str = "thread",
    sharing: str = "gpu",
    bits: int = 56,
    memory_order: str = "acquire",
    with_timeout: bool = False,
) -> CudaHelper:
    """Generate ``ncclGin::waitCounter`` (void or timeout returning int32)."""
    coop = normalize_choice(coop, COOP_MAP, "coop")
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    bits = validate_bits(bits, max_bits=56)
    memory_order = normalize_choice(memory_order, LOAD_MEMORY_ORDER_MAP, "memory_order")

    coop_cpp, coop_sfx = COOP_MAP[coop]
    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]
    ord_cpp, ord_sfx = LOAD_MEMORY_ORDER_MAP[memory_order]

    if with_timeout:
        helper_name = f"tirx_dist_nccl_gin_wait_ctr_timeout_{coop_sfx}_{sharing_sfx}_b{bits}_{ord_sfx}"
        c_signature = (
            "(const void* ctx, uint32_t counter_id, uint64_t least, "
            "uint64_t timeout_cycles, int32_t context_id)"
        )
        body = (
            "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
            f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
            f"  return static_cast<int32_t>(gin.waitCounter("
            f"{coop_cpp}, static_cast<ncclGinCounter_t>(counter_id), least, {bits}, {ord_cpp}, timeout_cycles));"
        )
        return CudaHelper(
            helper_name=helper_name,
            c_signature=c_signature,
            body=body,
            return_type="int32_t",
            header_tags=(NCCL_DEVICE_HEADER_TAG,),
        )

    helper_name = f"tirx_dist_nccl_gin_wait_ctr_{coop_sfx}_{sharing_sfx}_b{bits}_{ord_sfx}"
    c_signature = "(const void* ctx, uint32_t counter_id, uint64_t least, int32_t context_id)"
    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
        f"  gin.waitCounter({coop_cpp}, static_cast<ncclGinCounter_t>(counter_id), least, {bits}, {ord_cpp});"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature=c_signature,
        body=body,
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
    )


def codegen_gin_read_counter(
    *,
    sharing: str = "gpu",
    bits: int = 56,
    memory_order: str = "acquire",
) -> CudaHelper:
    """Generate ``ncclGin::readCounter`` (returning ``uint64_t``)."""
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    bits = validate_bits(bits, max_bits=56)
    memory_order = normalize_choice(memory_order, LOAD_MEMORY_ORDER_MAP, "memory_order")

    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]
    ord_cpp, ord_sfx = LOAD_MEMORY_ORDER_MAP[memory_order]

    helper_name = f"tirx_dist_nccl_gin_read_ctr_{sharing_sfx}_b{bits}_{ord_sfx}"
    c_signature = "(const void* ctx, uint32_t counter_id, int32_t context_id)"
    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
        f"  return gin.readCounter(static_cast<ncclGinCounter_t>(counter_id), {bits}, {ord_cpp});"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature=c_signature,
        body=body,
        return_type="uint64_t",
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
    )


def codegen_gin_reset_counter(*, sharing: str = "gpu") -> CudaHelper:
    """Generate ``ncclGin::resetCounter``."""
    sharing = normalize_choice(sharing, SHARING_MAP, "sharing")
    sharing_cpp, sharing_sfx = SHARING_MAP[sharing]
    helper_name = f"tirx_dist_nccl_gin_reset_ctr_{sharing_sfx}"
    c_signature = "(const void* ctx, uint32_t counter_id, int32_t context_id)"
    body = (
        "  const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);\n"
        f"  ncclGin gin(comm, static_cast<int>(context_id), {sharing_cpp});\n"
        "  gin.resetCounter(static_cast<ncclGinCounter_t>(counter_id));"
    )
    return CudaHelper(
        helper_name=helper_name,
        c_signature=c_signature,
        body=body,
        header_tags=(NCCL_DEVICE_HEADER_TAG,),
    )


# ---------------------------------------------------------------------------
# TVM CodeGenCUDA hooks
# ---------------------------------------------------------------------------


def register_nccl_gin_codegen() -> None:
    """Idempotently register all ``dist.nccl.gin.*`` hooks into TVM's ``CODEGEN_REGISTRY``."""
    global _CODEGEN_REGISTERED
    ensure_nccl_header_tag()
    if _CODEGEN_REGISTERED:
        return

    def _cg_put(args, attrs):
        helper = codegen_gin_put(
            team=get_attr(attrs, "team", "world"),
            coop=get_attr(attrs, "coop", "thread"),
            sharing=get_attr(attrs, "sharing", "gpu"),
            remote_action=get_attr(attrs, "remote_action", "none"),
            local_action=get_attr(attrs, "local_action", "none"),
            given_release=get_attr(attrs, "given_release", "thread"),
            required_release=get_attr(attrs, "required_release", "device"),
            opt_flags=get_attr(attrs, "opt_flags", "default"),
            segment=get_attr(attrs, "segment", "device"),
        )
        return emit_func_call(helper, args)

    def _cg_put_value(args, attrs):
        val_dtype = get_attr(attrs, "value_dtype", None)
        if val_dtype is None:
            val_dtype = str(args[4].ty.dtype)
        helper = codegen_gin_put_value(
            value_dtype=val_dtype,
            team=get_attr(attrs, "team", "world"),
            coop=get_attr(attrs, "coop", "thread"),
            sharing=get_attr(attrs, "sharing", "gpu"),
            remote_action=get_attr(attrs, "remote_action", "none"),
            given_release=get_attr(attrs, "given_release", "thread"),
            required_release=get_attr(attrs, "required_release", "device"),
            opt_flags=get_attr(attrs, "opt_flags", "default"),
        )
        return emit_func_call(helper, args)

    def _cg_get(args, attrs):
        helper = codegen_gin_get(
            team=get_attr(attrs, "team", "world"),
            coop=get_attr(attrs, "coop", "thread"),
            sharing=get_attr(attrs, "sharing", "gpu"),
            opt_flags=get_attr(attrs, "opt_flags", "default"),
            segment=get_attr(attrs, "segment", "device"),
        )
        return emit_func_call(helper, args)

    def _cg_signal(args, attrs):
        helper = codegen_gin_signal(
            team=get_attr(attrs, "team", "world"),
            coop=get_attr(attrs, "coop", "thread"),
            sharing=get_attr(attrs, "sharing", "gpu"),
            remote_action=get_attr(attrs, "remote_action", "strong_signal_inc"),
            given_release=get_attr(attrs, "given_release", "thread"),
            required_release=get_attr(attrs, "required_release", "device"),
            opt_flags=get_attr(attrs, "opt_flags", "default"),
        )
        return emit_func_call(helper, args)

    def _cg_flush(args, attrs):
        helper = codegen_gin_flush(
            coop=get_attr(attrs, "coop", "thread"),
            sharing=get_attr(attrs, "sharing", "gpu"),
            memory_order=get_attr(attrs, "memory_order", "acquire"),
            with_timeout=False,
        )
        return emit_func_call(helper, args)

    def _cg_flush_timeout(args, attrs):
        helper = codegen_gin_flush(
            coop=get_attr(attrs, "coop", "thread"),
            sharing=get_attr(attrs, "sharing", "gpu"),
            memory_order=get_attr(attrs, "memory_order", "acquire"),
            with_timeout=True,
        )
        return emit_func_call(helper, args)

    def _cg_flush_async(args, attrs):
        helper = codegen_gin_flush_async(
            team=get_attr(attrs, "team", "world"),
            coop=get_attr(attrs, "coop", "thread"),
            sharing=get_attr(attrs, "sharing", "gpu"),
            opt_flags=get_attr(attrs, "opt_flags", "default"),
        )
        return emit_func_call(helper, args)

    def _cg_wait_request(args, attrs):
        helper = codegen_gin_wait_request(
            coop=get_attr(attrs, "coop", "thread"),
            sharing=get_attr(attrs, "sharing", "gpu"),
            memory_order=get_attr(attrs, "memory_order", "acquire"),
            with_timeout=False,
        )
        return emit_func_call(helper, args)

    def _cg_wait_request_timeout(args, attrs):
        helper = codegen_gin_wait_request(
            coop=get_attr(attrs, "coop", "thread"),
            sharing=get_attr(attrs, "sharing", "gpu"),
            memory_order=get_attr(attrs, "memory_order", "acquire"),
            with_timeout=True,
        )
        return emit_func_call(helper, args)

    def _cg_wait_signal(args, attrs):
        helper = codegen_gin_wait_signal(
            signal_kind=get_attr(attrs, "signal_kind", "indexed"),
            coop=get_attr(attrs, "coop", "thread"),
            sharing=get_attr(attrs, "sharing", "gpu"),
            bits=int(get_attr(attrs, "bits", 64)),
            memory_order=get_attr(attrs, "memory_order", "acquire"),
            with_timeout=False,
        )
        return emit_func_call(helper, args)

    def _cg_wait_signal_timeout(args, attrs):
        helper = codegen_gin_wait_signal(
            signal_kind=get_attr(attrs, "signal_kind", "indexed"),
            coop=get_attr(attrs, "coop", "thread"),
            sharing=get_attr(attrs, "sharing", "gpu"),
            bits=int(get_attr(attrs, "bits", 64)),
            memory_order=get_attr(attrs, "memory_order", "acquire"),
            with_timeout=True,
        )
        return emit_func_call(helper, args)

    def _cg_wait_signal_meet_shadow(args, attrs):
        helper = codegen_gin_wait_signal_meet_shadow(
            coop=get_attr(attrs, "coop", "thread"),
            sharing=get_attr(attrs, "sharing", "gpu"),
            bits=int(get_attr(attrs, "bits", 64)),
            memory_order=get_attr(attrs, "memory_order", "acquire"),
        )
        return emit_func_call(helper, args)

    def _cg_increase_signal_shadow(args, attrs):
        helper = codegen_gin_increase_signal_shadow(sharing=get_attr(attrs, "sharing", "gpu"))
        return emit_func_call(helper, args)

    def _cg_read_signal(args, attrs):
        helper = codegen_gin_read_signal(
            signal_kind=get_attr(attrs, "signal_kind", "indexed"),
            sharing=get_attr(attrs, "sharing", "gpu"),
            bits=int(get_attr(attrs, "bits", 64)),
            memory_order=get_attr(attrs, "memory_order", "acquire"),
        )
        return emit_func_call(helper, args)

    def _cg_reset_signal(args, attrs):
        helper = codegen_gin_reset_signal(
            signal_kind=get_attr(attrs, "signal_kind", "indexed"),
            sharing=get_attr(attrs, "sharing", "gpu"),
        )
        return emit_func_call(helper, args)

    def _cg_wait_counter(args, attrs):
        helper = codegen_gin_wait_counter(
            coop=get_attr(attrs, "coop", "thread"),
            sharing=get_attr(attrs, "sharing", "gpu"),
            bits=int(get_attr(attrs, "bits", 56)),
            memory_order=get_attr(attrs, "memory_order", "acquire"),
            with_timeout=False,
        )
        return emit_func_call(helper, args)

    def _cg_wait_counter_timeout(args, attrs):
        helper = codegen_gin_wait_counter(
            coop=get_attr(attrs, "coop", "thread"),
            sharing=get_attr(attrs, "sharing", "gpu"),
            bits=int(get_attr(attrs, "bits", 56)),
            memory_order=get_attr(attrs, "memory_order", "acquire"),
            with_timeout=True,
        )
        return emit_func_call(helper, args)

    def _cg_read_counter(args, attrs):
        helper = codegen_gin_read_counter(
            sharing=get_attr(attrs, "sharing", "gpu"),
            bits=int(get_attr(attrs, "bits", 56)),
            memory_order=get_attr(attrs, "memory_order", "acquire"),
        )
        return emit_func_call(helper, args)

    def _cg_reset_counter(args, attrs):
        helper = codegen_gin_reset_counter(sharing=get_attr(attrs, "sharing", "gpu"))
        return emit_func_call(helper, args)

    register_cuda_codegen("dist.nccl.gin.put", _cg_put)
    register_cuda_codegen("dist.nccl.gin.put_value", _cg_put_value)
    register_cuda_codegen("dist.nccl.gin.get", _cg_get)
    register_cuda_codegen("dist.nccl.gin.signal", _cg_signal)
    register_cuda_codegen("dist.nccl.gin.flush", _cg_flush)
    register_cuda_codegen("dist.nccl.gin.flush_timeout", _cg_flush_timeout)
    register_cuda_codegen("dist.nccl.gin.flush_async", _cg_flush_async)
    register_cuda_codegen("dist.nccl.gin.wait_request", _cg_wait_request)
    register_cuda_codegen("dist.nccl.gin.wait_request_timeout", _cg_wait_request_timeout)
    register_cuda_codegen("dist.nccl.gin.wait_signal", _cg_wait_signal)
    register_cuda_codegen("dist.nccl.gin.wait_signal_timeout", _cg_wait_signal_timeout)
    register_cuda_codegen("dist.nccl.gin.wait_signal_meet_shadow", _cg_wait_signal_meet_shadow)
    register_cuda_codegen("dist.nccl.gin.increase_signal_shadow", _cg_increase_signal_shadow)
    register_cuda_codegen("dist.nccl.gin.read_signal", _cg_read_signal)
    register_cuda_codegen("dist.nccl.gin.reset_signal", _cg_reset_signal)
    register_cuda_codegen("dist.nccl.gin.wait_counter", _cg_wait_counter)
    register_cuda_codegen("dist.nccl.gin.wait_counter_timeout", _cg_wait_counter_timeout)
    register_cuda_codegen("dist.nccl.gin.read_counter", _cg_read_counter)
    register_cuda_codegen("dist.nccl.gin.reset_counter", _cg_reset_counter)

    _CODEGEN_REGISTERED = True


__all__ = [
    "register_nccl_gin_codegen",
]
