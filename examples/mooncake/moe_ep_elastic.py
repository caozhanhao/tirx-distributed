"""Simplified elastic & fault-tolerant MoE Expert Parallelism (EP) PoC
(Dispatch -> Expert -> Combine) using ``D.mooncake`` (``@T.function``).

This is a self-contained, simplified float32 EP proof of concept (not a 1:1
port of ``mooncake-ep`` or DeepEP low-latency kernels). It demonstrates a
complete MoE EP forward path across four live membership transitions using
**two pre-compiled TIRx kernels**, a **runtime GPU ``expert_to_rank`` routing
table**, and **one persistent PyTorch ``backend="mooncake"`` ProcessGroup**
reused via ``D.mooncake.MooncakeContext.from_process_group()`` (zero kernel
recompilation, zero communicator teardown on survivors):

1. **Initial 2-rank EP** ``{0, 1}`` (``max_group_size=3``):
   ``expert_to_rank = [0, 0, 0, 1, 1, 1]`` (3 experts/rank).
2. **Elastic scale-up** ``{0, 1} -> {0, 1, 2}``:
   Rank 2 joins dynamically via ``is_extension=True`` + ``ctx.join()`` while
   ranks 0 & 1 call ``ctx.activate_ranks([2])``; routing rebalances to
   ``expert_to_rank = [0, 0, 1, 1, 2, 2]`` (2 experts/rank).
3. **Hard crash + device-side timeout + redundant-expert failover** ``{0, 2}``:
   - Rank 1 exits abruptly via ``os._exit(0)``.
   - Survivors ``{0, 2}`` launch ``ep_dispatch`` with finite ``timeout_ticks``;
     ``D.mooncake.wait_signal`` / ``put`` returns cleanly without GPU hang and
     records ``failed_peers == [0, 1, 0]``.
   - Survivors report positive/negative link evidence via
     ``ctx.push_link_events(...)`` and call ``ctx.sync_after_failure()``; the
     Coordinator auto-deactivates rank 1, and host reroutes rank 1's experts to
     redundant replicas on ``{0, 2}`` (``expert_to_rank = [0, 0, 0, 2, 2, 2]``).
   - Full Dispatch -> Expert -> Combine completes with exact MoE reference match.
4. **Live replacement** ``{0, 2} -> {0, 1*, 2}``:
   - A fresh process joins as rank 1; DTS hot-swaps rank 1's route in place
     and routing restores ``expert_to_rank = [0, 0, 1, 1, 2, 2]``.
   - Full Dispatch -> Expert -> Combine completes with exact MoE reference match.

Run (requires >= 3 CUDA GPUs and ``mooncake.pg``)::

    MOONCAKE_ROOT=/path/to/Mooncake python3 examples/mooncake/moe_ep_elastic.py
"""

from __future__ import annotations

from contextlib import contextmanager
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

import tirx_distributed as D

try:
    from .._common import detect_cuda_arch
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from _common import detect_cuda_arch

MAX_RANKS = 3
NUM_EXPERTS = 6
TOP_K = 2
TOKENS_PER_RANK = 16
MAX_TOKENS_PER_PEER = TOKENS_PER_RANK * TOP_K  # 32
# Per-peer dispatch metadata layout: [count, exp_0, ..., exp_{M-1}], 16B-aligned.
META_COLS = ((1 + MAX_TOKENS_PER_PEER + 3) // 4) * 4  # 36 int32s (144 B)
HIDDEN = 64
BLOCK_SIZE = 256
BROKEN_RANK = 1

# Dynamic expert placement tables (swapped on host without kernel recompilation).
ROUTING_2_RANKS = (0, 0, 0, 1, 1, 1)
ROUTING_3_RANKS = (0, 0, 1, 1, 2, 2)
ROUTING_FAILOVER_02 = (0, 0, 0, 2, 2, 2)


def build_dispatch_kernel(
    *,
    max_ranks: int = MAX_RANKS,
    num_experts: int = NUM_EXPERTS,
    top_k: int = TOP_K,
    tokens_per_rank: int = TOKENS_PER_RANK,
    hidden: int = HIDDEN,
    block_size: int = BLOCK_SIZE,
    transfer_lanes: int = 32,
    arch: str = "sm_90a",
    backend_config: dict[str, Any] | None = None,
):
    from tvm_tirx.script import tirx as T

    if transfer_lanes <= 0:
        raise ValueError(f"transfer_lanes must be positive, got {transfer_lanes}")
    cfg = backend_config or D.mooncake.backend_config(arch=arch)
    max_tokens_per_peer = tokens_per_rank * top_k
    meta_cols = ((1 + max_tokens_per_peer + 3) // 4) * 4
    peer_tok_bytes = max_tokens_per_peer * hidden * 4
    peer_meta_bytes = meta_cols * 4
    total_pack = tokens_per_rank * top_k * hidden
    send_lanes = min(transfer_lanes, block_size)
    n_peer_iters = (max_ranks + block_size - 1) // block_size
    n_pack_iters = (total_pack + block_size - 1) // block_size
    n_lane_iters = (max_ranks + send_lanes - 1) // send_lanes

    @T.function
    def ep_dispatch(
        handle: T.Ptr("void"),
        disp_send_off: T.int64,
        disp_recv_off: T.int64,
        disp_meta_send_off: T.int64,
        disp_meta_recv_off: T.int64,
        disp_sig_off: T.int64,
        tokens_in: T.Tensor((tokens_per_rank, hidden), "float32"),
        topk_idx: T.Tensor((tokens_per_rank, top_k), "int32"),
        expert_to_rank: T.Tensor((num_experts,), "int32"),
        active_mask: T.Tensor((max_ranks,), "int32"),
        expected_sig: T.Tensor((max_ranks,), "int64"),
        tok_dst_slot: T.Tensor((tokens_per_rank, top_k), "int32"),
        failed_peers: T.Tensor((max_ranks,), "int32"),
        status: T.Tensor((1,), "int32"),
        rank: T.int32,
        timeout_ticks: T.int64,
    ):
        T.device_entry(
            launch=T.cuda.LaunchConfig(grid=1, block=block_size),
            backend_config=cfg,
        )
        tid = T.cuda.thread_idx("x")
        disp_send_base = T.cast(disp_send_off, "uint64")
        disp_recv_base = T.cast(disp_recv_off, "uint64")
        meta_send_base = T.cast(disp_meta_send_off, "uint64")
        meta_recv_base = T.cast(disp_meta_recv_off, "uint64")
        sig_base = T.cast(disp_sig_off, "uint64")
        timeout_u64 = T.cast(timeout_ticks, "uint64")
        my_sig_off = sig_base + T.cast(rank, "uint64") * 8

        disp_send = T.decl_tensor(
            D.mooncake.local_ptr(handle, disp_send_base),
            ty_args=[T.Tensor((max_ranks, max_tokens_per_peer, hidden), "float32")],
        )
        disp_meta_send = T.decl_tensor(
            D.mooncake.local_ptr(handle, meta_send_base),
            ty_args=[T.Tensor((max_ranks, meta_cols), "int32")],
        )

        # 1. Reset failure flags and per-peer packed token counts.
        for pi in range(n_peer_iters):
            p = tid + pi * block_size
            if p < max_ranks:
                failed_peers[p] = 0
                disp_meta_send[p, 0] = 0
        T.cuda.cta_sync()

        # 2. Assign each (token, k) route to a compact slot on its owner rank.
        if tid == 0:
            for t in range(tokens_per_rank):
                for k in range(top_k):
                    exp = topk_idx[t, k]
                    peer = expert_to_rank[exp]
                    slot = disp_meta_send[peer, 0]
                    disp_meta_send[peer, 0] = slot + 1
                    disp_meta_send[peer, 1 + slot] = exp
                    tok_dst_slot[t, k] = slot
        T.cuda.cta_sync()

        # 3. Copy routed token hidden states into per-peer contiguous DTS slices.
        for it in range(n_pack_iters):
            flat = tid + it * block_size
            if flat < total_pack:
                tk = flat // hidden
                h = flat % hidden
                t = tk // top_k
                k = tk % top_k
                exp = topk_idx[t, k]
                peer = expert_to_rank[exp]
                slot = tok_dst_slot[t, k]
                disp_send[peer, slot, h] = tokens_in[t, h]
        T.cuda.cta_sync()

        # 4. Push packed payloads + metadata (with fused signal-add(1)) to every
        #    active peer (including self); threads 0..send_lanes-1 own transfer_lane 1:1.
        if tid < send_lanes:
            for pi in range(n_lane_iters):
                peer = tid + pi * send_lanes
                if peer < max_ranks:
                    if active_mask[peer] != 0:
                        cnt = disp_meta_send[peer, 0]
                        peer_err: T.int32 = 0
                        if cnt > 0:
                            tok_bytes = T.cast(cnt, "uint64") * (hidden * 4)
                            src_tok = D.mooncake.local_ptr(
                                handle, disp_send_base + T.cast(peer, "uint64") * peer_tok_bytes
                            )
                            dst_tok_off = disp_recv_base + T.cast(rank, "uint64") * peer_tok_bytes
                            put_rc = D.mooncake.put(
                                handle,
                                peer,
                                src_tok,
                                dst_tok_off,
                                tok_bytes,
                                transfer_lane=tid,
                                signal_action="none",
                                timeout_ticks=timeout_u64,
                                wait=True,
                            )
                            if put_rc != 0:
                                peer_err = 1
                        if peer_err == 0:
                            meta_bytes = T.cast(cnt + 1, "uint64") * 4
                            src_meta = D.mooncake.local_ptr(
                                handle, meta_send_base + T.cast(peer, "uint64") * peer_meta_bytes
                            )
                            dst_meta_off = meta_recv_base + T.cast(rank, "uint64") * peer_meta_bytes
                            meta_rc = D.mooncake.put(
                                handle,
                                peer,
                                src_meta,
                                dst_meta_off,
                                meta_bytes,
                                transfer_lane=tid,
                                signal_action="add",
                                signal_offset=my_sig_off,
                                signal_value=1,
                                timeout_ticks=timeout_u64,
                                wait=True,
                            )
                            if meta_rc != 0:
                                peer_err = 1
                        if peer_err != 0:
                            failed_peers[peer] = 1
        T.cuda.cta_sync()

        # 5. Wait in parallel for all active peers' dispatch signals; advance expected_sig on arrival.
        local_err: T.int32 = 0
        for pi in range(n_peer_iters):
            peer = tid + pi * block_size
            if peer < max_ranks:
                if active_mask[peer] != 0:
                    if failed_peers[peer] != 0:
                        local_err = 1
                    else:
                        peer_sig_ptr = D.mooncake.local_ptr(
                            handle, sig_base + T.cast(peer, "uint64") * 8
                        )
                        target = expected_sig[peer] + 1
                        wrc = D.mooncake.wait_signal(
                            peer_sig_ptr, T.cast(target, "uint64"), timeout_ticks=timeout_u64
                        )
                        if wrc == 0:
                            expected_sig[peer] = target
                        else:
                            failed_peers[peer] = 1
                            local_err = 1

        any_err = T.cuda.syncthreads_or(local_err)
        if tid == 0:
            status[0] = T.if_then_else(any_err != 0, T.int32(1), T.int32(0))

    return ep_dispatch


def build_combine_kernel(
    *,
    max_ranks: int = MAX_RANKS,
    num_experts: int = NUM_EXPERTS,
    top_k: int = TOP_K,
    tokens_per_rank: int = TOKENS_PER_RANK,
    hidden: int = HIDDEN,
    block_size: int = BLOCK_SIZE,
    transfer_lanes: int = 32,
    arch: str = "sm_90a",
    backend_config: dict[str, Any] | None = None,
):
    from tvm_tirx.script import tirx as T

    if transfer_lanes <= 0:
        raise ValueError(f"transfer_lanes must be positive, got {transfer_lanes}")
    cfg = backend_config or D.mooncake.backend_config(arch=arch)
    max_tokens_per_peer = tokens_per_rank * top_k
    meta_cols = ((1 + max_tokens_per_peer + 3) // 4) * 4
    peer_tok_bytes = max_tokens_per_peer * hidden * 4
    total_out = tokens_per_rank * hidden
    send_lanes = min(transfer_lanes, block_size)
    n_peer_iters = (max_ranks + block_size - 1) // block_size
    n_lane_iters = (max_ranks + send_lanes - 1) // send_lanes
    n_out_iters = (total_out + block_size - 1) // block_size

    @T.function
    def ep_combine(
        handle: T.Ptr("void"),
        comb_send_off: T.int64,
        comb_recv_off: T.int64,
        disp_meta_recv_off: T.int64,
        comb_sig_off: T.int64,
        topk_idx: T.Tensor((tokens_per_rank, top_k), "int32"),
        topk_weights: T.Tensor((tokens_per_rank, top_k), "float32"),
        tok_dst_slot: T.Tensor((tokens_per_rank, top_k), "int32"),
        expert_to_rank: T.Tensor((num_experts,), "int32"),
        active_mask: T.Tensor((max_ranks,), "int32"),
        expected_sig: T.Tensor((max_ranks,), "int64"),
        out: T.Tensor((tokens_per_rank, hidden), "float32"),
        failed_peers: T.Tensor((max_ranks,), "int32"),
        status: T.Tensor((1,), "int32"),
        rank: T.int32,
        timeout_ticks: T.int64,
    ):
        T.device_entry(
            launch=T.cuda.LaunchConfig(grid=1, block=block_size),
            backend_config=cfg,
        )
        tid = T.cuda.thread_idx("x")
        comb_send_base = T.cast(comb_send_off, "uint64")
        comb_recv_base = T.cast(comb_recv_off, "uint64")
        meta_recv_base = T.cast(disp_meta_recv_off, "uint64")
        sig_base = T.cast(comb_sig_off, "uint64")
        timeout_u64 = T.cast(timeout_ticks, "uint64")
        my_sig_off = sig_base + T.cast(rank, "uint64") * 8

        disp_meta_recv = T.decl_tensor(
            D.mooncake.local_ptr(handle, meta_recv_base),
            ty_args=[T.Tensor((max_ranks, meta_cols), "int32")],
        )

        # 1. Reset failure flags.
        for pi in range(n_peer_iters):
            p = tid + pi * block_size
            if p < max_ranks:
                failed_peers[p] = 0
        T.cuda.cta_sync()

        # 2. Return expert outputs to each active source peer via fused put + signal-add(1).
        #    When cnt == 0, all 4 DTS routes automatically send only the signal.
        if tid < send_lanes:
            for pi in range(n_lane_iters):
                peer = tid + pi * send_lanes
                if peer < max_ranks:
                    if active_mask[peer] != 0:
                        cnt = disp_meta_recv[peer, 0]
                        tok_bytes = T.cast(cnt, "uint64") * (hidden * 4)
                        src_ptr = D.mooncake.local_ptr(
                            handle, comb_send_base + T.cast(peer, "uint64") * peer_tok_bytes
                        )
                        dst_off = comb_recv_base + T.cast(rank, "uint64") * peer_tok_bytes
                        put_rc = D.mooncake.put(
                            handle,
                            peer,
                            src_ptr,
                            dst_off,
                            tok_bytes,
                            transfer_lane=tid,
                            signal_action="add",
                            signal_offset=my_sig_off,
                            signal_value=1,
                            timeout_ticks=timeout_u64,
                            wait=True,
                        )
                        if put_rc != 0:
                            failed_peers[peer] = 1
        T.cuda.cta_sync()

        # 3. Wait in parallel for every active peer's returned expert outputs;
        #    advance expected_sig on arrival.
        local_err: T.int32 = 0
        for pi in range(n_peer_iters):
            peer = tid + pi * block_size
            if peer < max_ranks:
                if active_mask[peer] != 0:
                    if failed_peers[peer] != 0:
                        local_err = 1
                    else:
                        peer_sig_ptr = D.mooncake.local_ptr(
                            handle, sig_base + T.cast(peer, "uint64") * 8
                        )
                        target = expected_sig[peer] + 1
                        wrc = D.mooncake.wait_signal(
                            peer_sig_ptr, T.cast(target, "uint64"), timeout_ticks=timeout_u64
                        )
                        if wrc == 0:
                            expected_sig[peer] = target
                        else:
                            failed_peers[peer] = 1
                            local_err = 1

        any_err = T.cuda.syncthreads_or(local_err)
        if tid == 0:
            status[0] = T.if_then_else(any_err != 0, T.int32(1), T.int32(0))

        # 4. Weighted Top-K reduction into local output tokens.
        if any_err == 0:
            comb_recv = T.decl_tensor(
                D.mooncake.local_ptr(handle, comb_recv_base),
                ty_args=[T.Tensor((max_ranks, max_tokens_per_peer, hidden), "float32")],
            )
            for it in range(n_out_iters):
                flat = tid + it * block_size
                if flat < total_out:
                    t = flat // hidden
                    h = flat % hidden
                    acc: T.float32 = 0.0
                    for k in range(top_k):
                        exp = topk_idx[t, k]
                        peer = expert_to_rank[exp]
                        slot = tok_dst_slot[t, k]
                        acc += topk_weights[t, k] * comb_recv[peer, slot, h]
                    out[t, h] = acc

    return ep_combine


def build_kernel(
    *,
    max_ranks: int = MAX_RANKS,
    num_experts: int = NUM_EXPERTS,
    top_k: int = TOP_K,
    tokens_per_rank: int = TOKENS_PER_RANK,
    hidden: int = HIDDEN,
    block_size: int = BLOCK_SIZE,
    transfer_lanes: int = 32,
    arch: str = "sm_90a",
    backend_config: dict[str, Any] | None = None,
):
    """Build the ``(ep_dispatch, ep_combine)`` TIRx kernel pair."""
    common = dict(
        max_ranks=max_ranks,
        num_experts=num_experts,
        top_k=top_k,
        tokens_per_rank=tokens_per_rank,
        hidden=hidden,
        block_size=block_size,
        transfer_lanes=transfer_lanes,
        arch=arch,
        backend_config=backend_config,
    )
    return build_dispatch_kernel(**common), build_combine_kernel(**common)


def _make_local_batch(seed: int):
    import torch

    gen = torch.Generator(device="cuda").manual_seed(seed)
    tokens = torch.randn((TOKENS_PER_RANK, HIDDEN), generator=gen, dtype=torch.float32, device="cuda")
    # Cycle primary expert so every expert in [0, NUM_EXPERTS) is exercised on every rank.
    e0 = torch.arange(TOKENS_PER_RANK, dtype=torch.int32, device="cuda") % NUM_EXPERTS
    delta = 1 + torch.randint(
        0, NUM_EXPERTS - 1, (TOKENS_PER_RANK,), generator=gen, dtype=torch.int32, device="cuda"
    )
    e1 = (e0 + delta) % NUM_EXPERTS
    topk_idx = torch.stack([e0, e1], dim=1).contiguous()
    logits = torch.randn((TOKENS_PER_RANK, TOP_K), generator=gen, dtype=torch.float32, device="cuda")
    topk_weights = torch.softmax(logits, dim=-1).contiguous()
    return tokens, topk_idx, topk_weights


def _moe_reference(tokens, topk_idx, topk_weights, expert_weights):
    import torch

    ref = torch.zeros_like(tokens)
    for k in range(TOP_K):
        w = expert_weights[topk_idx[:, k].long()]
        y = torch.nn.functional.silu(torch.bmm(tokens.unsqueeze(1), w).squeeze(1))
        ref = ref + topk_weights[:, k : k + 1] * y
    return ref


def _wait_until(predicate, *, timeout_s: float, desc: str) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise TimeoutError(f"Timed out waiting for: {desc}")


class _EpWorkerSession:
    """Owns compiled Dispatch/Combine kernels, persistent MooncakeContext, and DTS windows."""

    def __init__(
        self,
        ctx: D.mooncake.MooncakeContext,
        dispatch_exe,
        combine_exe,
        windows: dict[str, D.mooncake.MooncakeWindow],
        views: dict[str, Any],
        expert_weights,
        disp_expected_sig,
        comb_expected_sig,
    ):
        self.ctx = ctx
        self.dispatch_exe = dispatch_exe
        self.combine_exe = combine_exe
        self.windows = windows
        self.views = views
        self.expert_weights = expert_weights
        self.disp_expected_sig = disp_expected_sig
        self.comb_expected_sig = comb_expected_sig

    @property
    def rank(self) -> int:
        return self.ctx.rank

    def _launch_dispatch(
        self, *, tokens, topk_idx, routing: tuple[int, ...], timeout_ms: float
    ):
        import torch
        import tvm_ffi

        mask = [1 if active else 0 for active in self.ctx.active_ranks()]
        active_mask = torch.tensor(mask, dtype=torch.int32, device="cuda")
        expert_to_rank = torch.tensor(routing, dtype=torch.int32, device="cuda")
        tok_dst_slot = torch.empty((TOKENS_PER_RANK, TOP_K), dtype=torch.int32, device="cuda")
        failed = torch.full((MAX_RANKS,), -1, dtype=torch.int32, device="cuda")
        status = torch.full((1,), -1, dtype=torch.int32, device="cuda")
        timeout_ticks = self.ctx.ms_to_ticks(timeout_ms)

        with tvm_ffi.use_torch_stream(torch.cuda.stream(torch.cuda.current_stream())):
            self.dispatch_exe(
                self.ctx.device_handle,
                self.windows["disp_send"].region_offset,
                self.windows["disp_recv"].region_offset,
                self.windows["disp_meta_send"].region_offset,
                self.windows["disp_meta_recv"].region_offset,
                self.windows["disp_sig"].region_offset,
                tokens,
                topk_idx,
                expert_to_rank,
                active_mask,
                self.disp_expected_sig,
                tok_dst_slot,
                failed,
                status,
                self.rank,
                timeout_ticks,
            )
        torch.cuda.synchronize()
        return (
            int(status.item()),
            failed.cpu().tolist(),
            mask,
            expert_to_rank,
            active_mask,
            tok_dst_slot,
        )

    def _run_local_experts(self, *, mask: list[int], routing: tuple[int, ...]) -> int:
        import torch

        owned_experts = {e for e, owner in enumerate(routing) if owner == self.rank}
        disp_recv = self.views["disp_recv"]
        disp_meta_recv = self.views["disp_meta_recv"]
        comb_send = self.views["comb_send"]

        counts = disp_meta_recv[:, 0].cpu().tolist()
        total_processed = 0
        for src_rank, active in enumerate(mask):
            if not active:
                continue
            cnt = int(counts[src_rank])
            if cnt == 0:
                continue
            exp_ids = disp_meta_recv[src_rank, 1 : 1 + cnt]
            received_set = set(exp_ids.cpu().tolist())
            assert received_set <= owned_experts, (
                f"rank={self.rank} received experts {received_set} outside owned {owned_experts}"
            )
            x = disp_recv[src_rank, :cnt]
            w = self.expert_weights[exp_ids.long()]
            y = torch.nn.functional.silu(torch.bmm(x.unsqueeze(1), w).squeeze(1))
            comb_send[src_rank, :cnt].copy_(y)
            total_processed += cnt
        return total_processed

    def _launch_combine(
        self,
        *,
        topk_idx,
        topk_weights,
        tok_dst_slot,
        expert_to_rank,
        active_mask,
        timeout_ms: float,
    ):
        import torch
        import tvm_ffi

        out = torch.empty((TOKENS_PER_RANK, HIDDEN), dtype=torch.float32, device="cuda")
        failed = torch.full((MAX_RANKS,), -1, dtype=torch.int32, device="cuda")
        status = torch.full((1,), -1, dtype=torch.int32, device="cuda")
        timeout_ticks = self.ctx.ms_to_ticks(timeout_ms)

        with tvm_ffi.use_torch_stream(torch.cuda.stream(torch.cuda.current_stream())):
            self.combine_exe(
                self.ctx.device_handle,
                self.windows["comb_send"].region_offset,
                self.windows["comb_recv"].region_offset,
                self.windows["disp_meta_recv"].region_offset,
                self.windows["comb_sig"].region_offset,
                topk_idx,
                topk_weights,
                tok_dst_slot,
                expert_to_rank,
                active_mask,
                self.comb_expected_sig,
                out,
                failed,
                status,
                self.rank,
                timeout_ticks,
            )
        torch.cuda.synchronize()
        return int(status.item()), failed.cpu().tolist(), out

    def run_ep_step(
        self,
        *,
        routing: tuple[int, ...],
        batch_id: int,
        expected_mask: list[int],
        label: str,
        input_id: int | None = None,
        timeout_ms: float = 10_000,
    ) -> int:
        import torch

        seed = 7000 + batch_id * 100 + (self.rank if input_id is None else input_id)
        tokens, topk_idx, topk_weights = _make_local_batch(seed)

        # 1. Dispatch tokens according to current expert_to_rank table.
        st, failed, mask, expert_to_rank, active_mask, tok_dst_slot = self._launch_dispatch(
            tokens=tokens, topk_idx=topk_idx, routing=routing, timeout_ms=timeout_ms
        )
        assert st == D.mooncake.SIGNAL_REACHED, (
            f"rank={self.rank} {label} dispatch status={st} failed={failed}"
        )
        assert mask == expected_mask, f"rank={self.rank} {label} mask={mask} != {expected_mask}"

        # 2. Local expert MLP directly on zero-copy DTS DLPack views.
        processed = self._run_local_experts(mask=mask, routing=routing)

        # 3. Combine processed expert outputs back to origin ranks & reduce Top-K.
        cst, comb_failed, out = self._launch_combine(
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            tok_dst_slot=tok_dst_slot,
            expert_to_rank=expert_to_rank,
            active_mask=active_mask,
            timeout_ms=timeout_ms,
        )
        assert cst == D.mooncake.SIGNAL_REACHED, (
            f"rank={self.rank} {label} combine status={cst} failed={comb_failed}"
        )

        # 4. Verify mathematical invariance against local PyTorch MoE reference.
        ref = _moe_reference(tokens, topk_idx, topk_weights, self.expert_weights)
        assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4), (
            f"rank={self.rank} {label} MoE output mismatch: max_diff={(out - ref).abs().max().item()}"
        )

        # Feed positive link evidence for healthy active peers to the control plane.
        self.ctx.push_link_events(
            {p: "success" for p, active in enumerate(mask) if active and p != self.rank}
        )
        return processed

    def run_dispatch_expect_timeout(
        self, *, routing: tuple[int, ...], batch_id: int, dead_rank: int, timeout_ms: float = 1500
    ) -> tuple[list[int], list[int]]:
        tokens, topk_idx, _ = _make_local_batch(7000 + batch_id * 100 + self.rank)
        st, failed, mask, _, _, _ = self._launch_dispatch(
            tokens=tokens, topk_idx=topk_idx, routing=routing, timeout_ms=timeout_ms
        )
        assert st == D.mooncake.SIGNAL_TIMED_OUT, (
            f"rank={self.rank} expected dispatch timeout after rank {dead_rank} crash, got status={st}"
        )
        assert failed[dead_rank] == 1, f"rank={self.rank} expected failed[{dead_rank}]=1, got {failed}"
        return failed, mask

    def admit_rank(self, peer: int) -> None:
        _wait_until(
            lambda: self.ctx.peer_state([peer])[0],
            timeout_s=90.0,
            desc=f"rank {self.rank} waiting for peer {peer}",
        )
        resp = self.ctx.activate_ranks([peer])
        assert resp.applied, f"rank={self.rank} activate_ranks([{peer}]) failed: {resp}"

    def reconcile_failure(self, failed: list[int], mask: list[int]) -> None:
        import torch

        self.ctx.push_link_events(
            {
                p: ("failure" if failed[p] else "success")
                for p, active in enumerate(mask)
                if active and p != self.rank
            }
        )
        sync_resp = self.ctx.sync_after_failure()
        assert sync_resp.status in (
            D.mooncake.SYNC_RECONCILED,
            D.mooncake.SYNC_NO_PENDING,
        ), f"rank={self.rank} sync_after_failure failed: {sync_resp}"
        # Reset deactivated slots so any stray signal from a crashed incarnation
        # cannot cause a false wakeup when a replacement joins that rank.
        for p, active in enumerate(self.ctx.active_ranks()):
            if not active:
                self.views["disp_sig"][p] = 0
                self.views["comb_sig"][p] = 0
                self.disp_expected_sig[p] = 0
                self.comb_expected_sig[p] = 0
        torch.cuda.synchronize()


@contextmanager
def _open_session(
    rank: int,
    *,
    nranks: int,
    master_addr: str,
    master_port: int,
    is_extension: bool = False,
):
    import mooncake.pg as pg
    import torch
    import torch.distributed as dist
    import tvm_tirx

    torch.cuda.set_device(rank)
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)

    arch = detect_cuda_arch()
    mooncake_root = os.environ.get("MOONCAKE_ROOT")
    lib_path = os.environ.get("MOONCAKE_PG_LIB")
    enable_nccl_device = os.environ.get("MOONCAKE_ENABLE_NCCL_DEVICE", "0") == "1"

    dist.init_process_group(
        backend="mooncake",
        rank=rank,
        world_size=nranks,
        pg_options=pg.MooncakeBackendOptions(MAX_RANKS, is_extension),
    )
    try:
        with D.mooncake.MooncakeContext.from_process_group(
            mooncake_root=mooncake_root,
            lib_path=lib_path,
        ) as ctx:
            dispatch_fn, combine_fn = build_kernel(
                max_ranks=MAX_RANKS,
                num_experts=NUM_EXPERTS,
                top_k=TOP_K,
                tokens_per_rank=TOKENS_PER_RANK,
                hidden=HIDDEN,
                block_size=BLOCK_SIZE,
                transfer_lanes=ctx.max_transfer_lanes,
                arch=arch,
                backend_config=ctx.backend_config(
                    arch=arch,
                    enable_nccl_device=enable_nccl_device,
                ),
            )
            dispatch_exe = tvm_tirx.compile(dispatch_fn, target="cuda")
            combine_exe = tvm_tirx.compile(combine_fn, target="cuda")

            tok_buf_bytes = MAX_RANKS * MAX_TOKENS_PER_PEER * HIDDEN * 4
            meta_buf_bytes = MAX_RANKS * META_COLS * 4
            sig_buf_bytes = MAX_RANKS * 8

            # Allocate symmetric DTS windows in identical order across all ranks/incarnations.
            with ctx.alloc_window(tok_buf_bytes) as disp_send_win, \
                 ctx.alloc_window(tok_buf_bytes) as disp_recv_win, \
                 ctx.alloc_window(meta_buf_bytes) as disp_meta_send_win, \
                 ctx.alloc_window(meta_buf_bytes) as disp_meta_recv_win, \
                 ctx.alloc_window(tok_buf_bytes) as comb_send_win, \
                 ctx.alloc_window(tok_buf_bytes) as comb_recv_win, \
                 ctx.alloc_window(sig_buf_bytes) as disp_sig_win, \
                 ctx.alloc_window(sig_buf_bytes) as comb_sig_win:
                windows = {
                    "disp_send": disp_send_win,
                    "disp_recv": disp_recv_win,
                    "disp_meta_send": disp_meta_send_win,
                    "disp_meta_recv": disp_meta_recv_win,
                    "comb_send": comb_send_win,
                    "comb_recv": comb_recv_win,
                    "disp_sig": disp_sig_win,
                    "comb_sig": comb_sig_win,
                }
                tok_shape = (MAX_RANKS, MAX_TOKENS_PER_PEER, HIDDEN)
                meta_shape = (MAX_RANKS, META_COLS)
                views = {
                    "disp_send": torch.from_dlpack(disp_send_win.view(tok_shape, torch.float32)),
                    "disp_recv": torch.from_dlpack(disp_recv_win.view(tok_shape, torch.float32)),
                    "disp_meta_send": torch.from_dlpack(disp_meta_send_win.view(meta_shape, torch.int32)),
                    "disp_meta_recv": torch.from_dlpack(disp_meta_recv_win.view(meta_shape, torch.int32)),
                    "comb_send": torch.from_dlpack(comb_send_win.view(tok_shape, torch.float32)),
                    "comb_recv": torch.from_dlpack(comb_recv_win.view(tok_shape, torch.float32)),
                    "disp_sig": torch.from_dlpack(disp_sig_win.view((MAX_RANKS,), torch.int64)),
                    "comb_sig": torch.from_dlpack(comb_sig_win.view((MAX_RANKS,), torch.int64)),
                }
                disp_expected_sig = torch.zeros((MAX_RANKS,), dtype=torch.int64, device="cuda")
                comb_expected_sig = torch.zeros((MAX_RANKS,), dtype=torch.int64, device="cuda")
                try:
                    for t in views.values():
                        t.zero_()
                    del t
                    # Deterministic per-expert weights (includes redundant failover replicas).
                    w_gen = torch.Generator(device="cuda").manual_seed(12345)
                    expert_weights = torch.randn(
                        (NUM_EXPERTS, HIDDEN, HIDDEN),
                        generator=w_gen,
                        dtype=torch.float32,
                        device="cuda",
                    ) * (HIDDEN ** -0.5)
                    torch.cuda.synchronize()
                    if not is_extension:
                        # Ensure initial peers finish zeroing signal windows before Phase 1.
                        dist.barrier()
                    yield _EpWorkerSession(
                        ctx,
                        dispatch_exe,
                        combine_exe,
                        windows,
                        views,
                        expert_weights,
                        disp_expected_sig,
                        comb_expected_sig,
                    )
                finally:
                    views.clear()
    finally:
        dist.destroy_process_group()


def _run_survivor_recovery(session: _EpWorkerSession, events: dict[str, Any]) -> None:
    """Shared Phases 3a -> 3b -> 4 flow for surviving ranks {0, 2}."""
    rank = session.rank
    assert events["rank1_reaped"].wait(timeout=60.0)

    # Phase 3a: Detect dead rank 1 cleanly during Dispatch (no GPU hang).
    failed, mask = session.run_dispatch_expect_timeout(
        routing=ROUTING_3_RANKS, batch_id=3, dead_rank=BROKEN_RANK
    )
    if rank == 0:
        print(
            f"[PASS] Phase 3a (fault detection): EP dispatch timed out cleanly, "
            f"failed_peers={failed}"
        )

    # Phase 3b: Report link evidence -> Coordinator auto-deactivates rank 1 ->
    # reroute rank 1's experts onto redundant replicas on {0, 2}.
    session.reconcile_failure(failed, mask)
    processed = session.run_ep_step(
        routing=ROUTING_FAILOVER_02,
        batch_id=4,
        expected_mask=[1, 0, 1],
        label="phase3b_failover",
    )
    if rank == 0:
        print(
            f"[PASS] Phase 3b (redundant-expert failover {{0, 2}}): "
            f"routing={list(ROUTING_FAILOVER_02)}, rank0_processed={processed} tokens"
        )
        events["start_replacement"].set()

    # Phase 4: Survivors {0, 2} admit replacement rank 1* -> rebalance back to {0, 1*, 2}.
    # Coordinator serializes concurrent activate_ranks behind the ViewUpdate ACK barrier.
    session.admit_rank(BROKEN_RANK)
    processed = session.run_ep_step(
        routing=ROUTING_3_RANKS,
        batch_id=5,
        expected_mask=[1, 1, 1],
        label="phase4_replacement",
    )
    if rank == 0:
        print(
            f"[PASS] Phase 4 (live replacement {{0, 1*, 2}}): "
            f"routing={list(ROUTING_3_RANKS)}, rank0_processed={processed} tokens"
        )


def _run_role(role: str, rank: int, result_queue, fn) -> None:
    try:
        fn()
        result_queue.put((role, rank, "ok"))
    except Exception as exc:
        result_queue.put((role, rank, f"ERROR: {type(exc).__name__}: {exc}"))
        raise


def primary_worker(
    rank: int, master_addr: str, master_port: int, events: dict[str, Any], result_queue
) -> None:
    """Initial ranks 0 & 1: Phase 1 -> Phase 2 -> rank 1 crashes -> rank 0 recovers."""
    def _body() -> None:
        with _open_session(rank, nranks=2, master_addr=master_addr, master_port=master_port) as session:
            # Phase 1: Initial 2-rank EP {0, 1}
            processed = session.run_ep_step(
                routing=ROUTING_2_RANKS,
                batch_id=1,
                expected_mask=[1, 1, 0],
                label="phase1_init",
            )
            if rank == 0:
                print(
                    f"[PASS] Phase 1 (initial EP {{0, 1}}): "
                    f"routing={list(ROUTING_2_RANKS)}, rank0_processed={processed} tokens"
                )
                events["start_extension"].set()

            # Phase 2: Ranks {0, 1} admit extension rank 2 -> rebalance to 3-rank EP {0, 1, 2}
            session.admit_rank(2)
            processed = session.run_ep_step(
                routing=ROUTING_3_RANKS,
                batch_id=2,
                expected_mask=[1, 1, 1],
                label="phase2_scaleup",
            )
            if rank == 0:
                print(
                    f"[PASS] Phase 2 (elastic scale-up {{0, 1, 2}}): "
                    f"routing={list(ROUTING_3_RANKS)}, rank0_processed={processed} tokens"
                )

            # Phase 3: Hard crash rank 1 via os._exit(0); survivor rank 0 continues.
            if rank == BROKEN_RANK:
                result_queue.put(("primary", rank, "crashed_intentionally"))
                result_queue.close()
                result_queue.join_thread()
                os._exit(0)
            _run_survivor_recovery(session, events)

    _run_role("primary", rank, result_queue, _body)


def extension_worker(
    rank: int, master_addr: str, master_port: int, events: dict[str, Any], result_queue
) -> None:
    """Late-joining rank 2: joins in Phase 2, then survives Phase 3 & Phase 4."""
    def _body() -> None:
        assert events["start_extension"].wait(timeout=60.0)
        with _open_session(
            rank,
            nranks=MAX_RANKS,
            master_addr=master_addr,
            master_port=master_port,
            is_extension=True,
        ) as session:
            session.ctx.join()
            session.run_ep_step(
                routing=ROUTING_3_RANKS,
                batch_id=2,
                expected_mask=[1, 1, 1],
                label="phase2_scaleup",
            )
            _run_survivor_recovery(session, events)

    _run_role("extension", rank, result_queue, _body)


def replacement_worker(
    rank: int, master_addr: str, master_port: int, events: dict[str, Any], result_queue
) -> None:
    """Fresh replacement rank 1*: joins in Phase 4 and resumes experts [2, 3]."""
    def _body() -> None:
        assert events["start_replacement"].wait(timeout=60.0)
        with _open_session(
            rank,
            nranks=MAX_RANKS,
            master_addr=master_addr,
            master_port=master_port,
            is_extension=True,
        ) as session:
            session.ctx.join()
            session.run_ep_step(
                routing=ROUTING_3_RANKS,
                batch_id=5,
                expected_mask=[1, 1, 1],
                label="phase4_replacement",
                input_id=10,
            )

    _run_role("replacement", rank, result_queue, _body)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main() -> None:
    import torch
    import torch.multiprocessing as mp

    if torch.cuda.device_count() < MAX_RANKS:
        raise RuntimeError(
            f"examples/mooncake/moe_ep_elastic.py requires >= {MAX_RANKS} CUDA GPUs, "
            f"found {torch.cuda.device_count()}"
        )

    master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
    master_port = int(os.environ.get("MASTER_PORT", str(_find_free_port())))

    mp_ctx = mp.get_context("spawn")
    result_queue = mp_ctx.Queue()
    events = {
        name: mp_ctx.Event()
        for name in ("start_extension", "rank1_reaped", "start_replacement")
    }

    p0 = mp_ctx.Process(target=primary_worker, args=(0, master_addr, master_port, events, result_queue))
    p1 = mp_ctx.Process(target=primary_worker, args=(1, master_addr, master_port, events, result_queue))
    p2 = mp_ctx.Process(target=extension_worker, args=(2, master_addr, master_port, events, result_queue))
    p1_rep = mp_ctx.Process(
        target=replacement_worker, args=(1, master_addr, master_port, events, result_queue)
    )

    for proc in (p0, p1, p2, p1_rep):
        proc.start()

    # Reap crashed rank 1 before survivors launch Phase 3a so its process is genuinely gone.
    p1.join(timeout=180.0)
    assert p1.exitcode == 0, f"original rank 1 exited unexpectedly with code {p1.exitcode}"
    events["rank1_reaped"].set()

    for name, proc in (("p0", p0), ("p2", p2), ("p1_rep", p1_rep)):
        proc.join(timeout=240.0)
        assert proc.exitcode == 0, f"{name} failed with exitcode={proc.exitcode}"

    results = [result_queue.get(timeout=5.0) for _ in range(4)]
    for role, rank, status in results:
        assert status in ("ok", "crashed_intentionally"), f"Worker ({role}, {rank}) failed: {status}"
    print("[PASS] examples/mooncake/moe_ep_elastic.py: all 4 elastic MoE EP phases succeeded")


if __name__ == "__main__":
    main()
