"""Shared NCCL Device API static option tables used by both ``barrier`` and ``gin``."""

from __future__ import annotations

from typing import Literal

Coop = Literal["thread", "warp", "cta"]
Sharing = Literal["gpu", "cta", "thread"]
MemoryOrder = Literal["relaxed", "acquire", "release", "acq_rel", "seq_cst"]
LoadMemoryOrder = Literal["relaxed", "acquire", "seq_cst"]

# Option -> (C++ spelling, short deterministic suffix for helper_name)

COOP_MAP: dict[str, tuple[str, str]] = {
    "thread": ("ncclCoopThread{}", "thread"),
    "warp": ("ncclCoopWarp{}", "warp"),
    "cta": ("ncclCoopCta{}", "cta"),
}

SHARING_MAP: dict[str, tuple[str, str]] = {
    "gpu": ("NCCL_GIN_RESOURCE_SHARING_GPU", "gpu"),
    "cta": ("NCCL_GIN_RESOURCE_SHARING_CTA", "cta"),
    "thread": ("NCCL_GIN_RESOURCE_SHARING_THREAD", "thread"),
}

# Full C++/CUDA memory orders for barriers and fences (flush / wait_request / barrier.*).
MEMORY_ORDER_MAP: dict[str, tuple[str, str]] = {
    "relaxed": ("cuda::memory_order_relaxed", "rlx"),
    "acquire": ("cuda::memory_order_acquire", "acq"),
    "release": ("cuda::memory_order_release", "rel"),
    "acq_rel": ("cuda::memory_order_acq_rel", "acqrel"),
    "seq_cst": ("cuda::memory_order_seq_cst", "sc"),
}

# Legal memory orders for cuda::atomic_ref::load (read_signal / wait_signal / read_counter / wait_counter).
# C++20 / libcu++ forbids release and acq_rel on atomic loads.
LOAD_MEMORY_ORDER_MAP: dict[str, tuple[str, str]] = {
    "relaxed": ("cuda::memory_order_relaxed", "rlx"),
    "acquire": ("cuda::memory_order_acquire", "acq"),
    "seq_cst": ("cuda::memory_order_seq_cst", "sc"),
}


def flush_memory_order_cpp(order: str) -> str:
    """Keep proxy completion loads legal without dropping release semantics."""
    cpp, _ = MEMORY_ORDER_MAP[order]
    if order in LOAD_MEMORY_ORDER_MAP:
        return cpp
    # NCCL 2.32.7 forwards the order to ci.load(ord) for a timed flush
    # and for GET visibility in wait(request). Release/acq_rel are illegal
    # loads. Only promote on the active proxy connection, even in a fat binary.
    return (
        "(comm.ginNetDeviceTypes[gin.connectionId] == NCCL_NET_DEVICE_GIN_PROXY "
        f"? cuda::memory_order_seq_cst : {cpp})"
    )


def normalize_choice(value: str, table: dict[str, tuple[str, str]], name: str) -> str:
    if not isinstance(value, str) or value not in table:
        raise ValueError(f"Invalid {name}={value!r}; expected one of {tuple(table)}")
    return value
