"""Static keyword option tables and validators for NCCL GIN bindings."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from .._spec import (
    COOP_MAP,
    LOAD_MEMORY_ORDER_MAP,
    MEMORY_ORDER_MAP,
    SHARING_MAP,
    Coop,
    LoadMemoryOrder,
    MemoryOrder,
    Sharing,
    normalize_choice,
)

GinTeam = Literal["world", "rail"]
ThreadScope = Literal["thread", "block", "device", "system"]
Segment = Literal["device", "mixed", "host_numa"]
RemoteAction = Literal[
    "none",
    "strong_signal_inc",
    "weak_signal_inc",
    "strong_signal_add",
    "weak_signal_add",
    "strong_va_signal_inc",
    "weak_va_signal_inc",
    "strong_va_signal_add",
    "weak_va_signal_add",
]
SignalAction = Literal[
    "strong_signal_inc",
    "weak_signal_inc",
    "strong_signal_add",
    "weak_signal_add",
    "strong_va_signal_inc",
    "weak_va_signal_inc",
    "strong_va_signal_add",
    "weak_va_signal_add",
]
LocalAction = Literal["none", "weak_counter_inc"]
OptFlag = Literal["default", "may_skip_credit_check", "aggregate_requests"]
OptFlags = Literal[
    "default",
    "may_skip_credit_check",
    "aggregate_requests",
    "aggregate_requests|may_skip_credit_check",
    "may_skip_credit_check|aggregate_requests",
]
PutValueDtype = Literal[
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "int8",
    "int16",
    "int32",
    "int64",
    "float32",
    "float64",
]

# Option -> (C++ spelling, short deterministic suffix for helper_name)

TEAM_MAP: dict[str, tuple[str, str]] = {
    "world": ("ncclTeamWorld(comm)", "world"),
    "rail": ("ncclTeamRail(comm)", "rail"),
}

THREAD_SCOPE_MAP: dict[str, tuple[str, str]] = {
    "thread": ("cuda::thread_scope_thread", "t"),
    "block": ("cuda::thread_scope_block", "b"),
    "device": ("cuda::thread_scope_device", "d"),
    "system": ("cuda::thread_scope_system", "s"),
}

SEGMENT_MAP: dict[str, tuple[str, str]] = {
    "device": ("ncclGin_SegmentDevice{}", "dev"),
    "mixed": ("ncclGin_SegmentMixed{}", "mix"),
    "host_numa": ("ncclGin_SegmentHostNuma{}", "hnuma"),
}

REMOTE_ACTION_KINDS: tuple[str, ...] = (
    "none",
    "strong_signal_inc",
    "weak_signal_inc",
    "strong_signal_add",
    "weak_signal_add",
    "strong_va_signal_inc",
    "weak_va_signal_inc",
    "strong_va_signal_add",
    "weak_va_signal_add",
)

INDEXED_REMOTE_ACTIONS: frozenset[str] = frozenset(
    {
        "strong_signal_inc",
        "weak_signal_inc",
        "strong_signal_add",
        "weak_signal_add",
    }
)

VA_REMOTE_ACTIONS: frozenset[str] = frozenset(
    {
        "strong_va_signal_inc",
        "weak_va_signal_inc",
        "strong_va_signal_add",
        "weak_va_signal_add",
    }
)

ADD_REMOTE_ACTIONS: frozenset[str] = frozenset(
    {
        "strong_signal_add",
        "weak_signal_add",
        "strong_va_signal_add",
        "weak_va_signal_add",
    }
)

LOCAL_ACTION_KINDS: tuple[str, ...] = (
    "none",
    "weak_counter_inc",
)

OPT_FLAG_MAP: dict[str, tuple[str, str]] = {
    "default": ("ncclGinOptFlagsDefault", "def"),
    "may_skip_credit_check": ("ncclGinOptFlagsMaySkipCreditCheck", "skipcc"),
    "aggregate_requests": ("ncclGinOptFlagsAggregateRequests", "agg"),
}

# Scalar types legal for ncclGin::putValue (requires sizeof(T) <= 8).
PUT_VALUE_DTYPE_TO_C: dict[str, str] = {
    "uint8": "uint8_t",
    "uint16": "uint16_t",
    "uint32": "uint32_t",
    "uint64": "uint64_t",
    "int8": "int8_t",
    "int16": "int16_t",
    "int32": "int32_t",
    "int64": "int64_t",
    "float32": "float",
    "float64": "double",
}


def normalize_remote_action(value: str, *, allow_none: bool = True) -> str:
    if not isinstance(value, str) or value not in REMOTE_ACTION_KINDS:
        raise ValueError(
            f"Invalid remote_action={value!r}; expected one of {REMOTE_ACTION_KINDS}"
        )
    if not allow_none and value == "none":
        raise ValueError("remote_action='none' is not allowed for standalone signal()")
    return value


def normalize_local_action(value: str) -> str:
    if not isinstance(value, str) or value not in LOCAL_ACTION_KINDS:
        raise ValueError(
            f"Invalid local_action={value!r}; expected one of {LOCAL_ACTION_KINDS}"
        )
    return value


def normalize_opt_flags(flags: str | Iterable[str]) -> str:
    """Normalize ``opt_flags`` to a deterministic pipe-joined string for ``DictAttrs``."""
    if isinstance(flags, str):
        raw_parts = [p.strip() for p in flags.split("|") if p.strip()]
    else:
        raw_parts = [str(p).strip() for p in flags if str(p).strip()]

    if not raw_parts:
        return "default"

    selected: list[str] = []
    for part in raw_parts:
        if part not in OPT_FLAG_MAP:
            raise ValueError(
                f"Invalid opt_flags entry {part!r}; expected entries from {tuple(OPT_FLAG_MAP)}"
            )
        if part != "default" and part not in selected:
            selected.append(part)

    if not selected:
        return "default"
    selected.sort()
    return "|".join(selected)


def format_opt_flags_cpp(canonical_flags: str) -> tuple[str, str]:
    """Return ``(cpp_expr, helper_suffix)`` for canonical pipe-joined ``opt_flags``."""
    parts = [p for p in canonical_flags.split("|") if p]
    if not parts or parts == ["default"]:
        return OPT_FLAG_MAP["default"]
    cpp_exprs = [OPT_FLAG_MAP[p][0] for p in parts]
    suffixes = [OPT_FLAG_MAP[p][1] for p in parts]
    if len(cpp_exprs) == 1:
        return cpp_exprs[0], suffixes[0]
    return f"({' | '.join(cpp_exprs)})", "_".join(suffixes)


def normalize_put_value_dtype(dtype: str) -> str:
    if not isinstance(dtype, str) or dtype not in PUT_VALUE_DTYPE_TO_C:
        raise ValueError(
            f"Unsupported put_value dtype={dtype!r}; "
            f"expected one of {tuple(PUT_VALUE_DTYPE_TO_C)} (sizeof(T) <= 8)"
        )
    return dtype


def validate_bits(bits: int, *, max_bits: int = 64, name: str = "bits") -> int:
    """Validate an integer bit-width in ``[1, max_bits]``."""
    if not isinstance(bits, int) or isinstance(bits, bool) or not (1 <= bits <= max_bits):
        raise ValueError(f"Invalid {name}={bits!r}; expected int in [1, {max_bits}]")
    return bits


def validate_signal_mode(*, signal_id, signal_win, signal_offset) -> str:
    """Validate mutually exclusive indexed vs VA signal selectors and return ``'indexed'`` or ``'va'``."""
    has_indexed = signal_id is not None
    has_va = signal_win is not None or signal_offset is not None
    if has_indexed and has_va:
        raise ValueError(
            "Specify either signal_id (indexed) OR (signal_win, signal_offset) (VA), not both"
        )
    if has_va:
        if signal_win is None or signal_offset is None:
            raise ValueError("VA signal requires both signal_win and signal_offset")
        return "va"
    if not has_indexed:
        raise ValueError("Specify either signal_id (indexed) or (signal_win, signal_offset) (VA)")
    return "indexed"


__all__ = [
    "ADD_REMOTE_ACTIONS",
    "COOP_MAP",
    "Coop",
    "GinTeam",
    "INDEXED_REMOTE_ACTIONS",
    "LOAD_MEMORY_ORDER_MAP",
    "LOCAL_ACTION_KINDS",
    "LoadMemoryOrder",
    "LocalAction",
    "MEMORY_ORDER_MAP",
    "MemoryOrder",
    "OPT_FLAG_MAP",
    "OptFlag",
    "OptFlags",
    "PUT_VALUE_DTYPE_TO_C",
    "PutValueDtype",
    "REMOTE_ACTION_KINDS",
    "RemoteAction",
    "SEGMENT_MAP",
    "SHARING_MAP",
    "Segment",
    "Sharing",
    "SignalAction",
    "TEAM_MAP",
    "THREAD_SCOPE_MAP",
    "ThreadScope",
    "VA_REMOTE_ACTIONS",
    "normalize_choice",
    "normalize_local_action",
    "normalize_opt_flags",
    "normalize_put_value_dtype",
    "normalize_remote_action",
    "format_opt_flags_cpp",
    "validate_bits",
    "validate_signal_mode",
]
