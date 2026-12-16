"""Direct TIRx bindings for NCCL Device API (GIN): ``tirx_distributed.nccl.gin``."""

from tirx_distributed.common.ir import has_tvm_tirx

from . import codegen, spec
from .ops import (
    NCCL_GIN_OP_NAMES,
    flush,
    flush_async,
    get,
    increase_signal_shadow,
    put,
    put_value,
    read_counter,
    read_signal,
    register_nccl_gin,
    reset_counter,
    reset_signal,
    signal,
    wait_counter,
    wait_request,
    wait_signal,
    wait_signal_meet_shadow,
)

if has_tvm_tirx():
    register_nccl_gin()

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
