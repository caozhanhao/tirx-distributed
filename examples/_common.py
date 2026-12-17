"""Minimal PyTorch distributed bootstrap helpers for examples.

Intentionally contains zero ``tirx_distributed`` / NCCL wrappers so every
example shows the complete host lifecycle explicitly.
"""

from __future__ import annotations

import os
from contextlib import contextmanager


def detect_cuda_arch() -> str:
    """Return the active GPU's NVCC SM arch string (e.g. ``sm_90a`` / ``sm_100a``)."""
    import torch

    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}{'a' if major >= 9 else ''}"


@contextmanager
def torch_dist(backend: str = "nccl"):
    """Bind ``LOCAL_RANK`` CUDA device, initialize ``torch.distributed``, and yield ``(rank, world, group)``."""
    import torch
    import torch.distributed as dist

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    dist.init_process_group(backend=backend)
    try:
        yield dist.get_rank(), dist.get_world_size(), dist.group.WORLD
    finally:
        dist.destroy_process_group()
