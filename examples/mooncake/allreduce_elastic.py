"""Elastic & fault-tolerant AllReduce using ``D.mooncake`` (``@T.function``).

Demonstrates four live membership transitions using **one compiled TIRx kernel**
and **one persistent PyTorch ``backend="mooncake"`` ProcessGroup** reused via
``D.mooncake.MooncakeContext.from_process_group()`` (zero kernel recompilation,
zero duplicate Coordinator, zero communicator teardown on survivors):

1. **Initial 2-rank group** ``{0, 1}`` (``max_group_size=3``): AllReduce = ``1 + 2 = 3``.
2. **Elastic scale-up** ``{0, 1} -> {0, 1, 2}``: rank 2 joins dynamically via
   ``is_extension=True`` + ``ctx.join()`` while ranks 0 & 1 call
   ``ctx.activate_ranks([2])``; AllReduce = ``1 + 2 + 3 = 6``.
3. **Hard crash + device-side timeout + control-plane reconciliation**:
   - Rank 1 exits abruptly via ``os._exit(0)``.
   - Survivors ``{0, 2}`` launch the same kernel with finite ``timeout_ticks``;
     ``D.mooncake.wait_signal`` returns ``SIGNAL_TIMED_OUT`` cleanly (no GPU hang)
     and records ``failed_peers == [0, 1, 0]``.
   - Survivors push positive/negative link evidence via
     ``ctx.push_link_events(...)`` and call ``ctx.sync_after_failure()``;
     the Coordinator automatically reconciles the failure and deactivates rank 1
     so the same kernel continues on degraded ``{0, 2}`` -> AllReduce = ``1 + 3 = 4``.
4. **Live replacement** ``{0, 2} -> {0, 1*, 2}``:
   - A fresh process joins as rank 1 (contributing ``10.0`` instead of ``2.0``);
     DTS hot-swaps rank 1's route in place underneath the existing
     ``DeviceTransferHandle*`` -> AllReduce = ``1 + 10 + 3 = 14``.

Run (requires >= 3 CUDA GPUs and ``mooncake.pg``)::

    MOONCAKE_ROOT=/path/to/Mooncake python3 examples/mooncake/allreduce_elastic.py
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
NUMEL = 4096
BLOCK_SIZE = 256
BROKEN_RANK = 1


def build_kernel(
    *,
    max_ranks: int = MAX_RANKS,
    numel: int = NUMEL,
    block_size: int = BLOCK_SIZE,
    transfer_lanes: int = 32,
    arch: str = "sm_90a",
    backend_config: dict[str, Any] | None = None,
):
    from tvm_tirx.script import tirx as T

    if transfer_lanes <= 0:
        raise ValueError(f"transfer_lanes must be positive, got {transfer_lanes}")
    cfg = backend_config or D.mooncake.backend_config(arch=arch)
    msg_bytes = numel * 4  # float32
    send_lanes = min(transfer_lanes, block_size)
    n_iters = (numel + block_size - 1) // block_size
    n_peer_iters = (max_ranks + block_size - 1) // block_size
    n_lane_iters = (max_ranks + send_lanes - 1) // send_lanes

    @T.function
    def allreduce_elastic(
        handle: T.Ptr("void"),
        send_off: T.int64,
        recv_off: T.int64,
        sig_off: T.int64,
        active_mask: T.Tensor((max_ranks,), "int32"),
        expected_sig: T.Tensor((max_ranks,), "int64"),
        out: T.Tensor((numel,), "float32"),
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
        send_base = T.cast(send_off, "uint64")
        recv_base = T.cast(recv_off, "uint64")
        sig_base = T.cast(sig_off, "uint64")
        timeout_u64 = T.cast(timeout_ticks, "uint64")
        my_slot_off = recv_base + T.cast(rank, "uint64") * msg_bytes
        my_sig_off = sig_base + T.cast(rank, "uint64") * 8

        # 1. Clear per-peer failure flags, then publish our contribution to every
        #    active peer (including self) via fused put + attached signal-add(1)
        #    (threads 0..send_lanes-1 own transfer_lane 0..send_lanes-1).
        for pi in range(n_peer_iters):
            p = tid + pi * block_size
            if p < max_ranks:
                failed_peers[p] = 0
        T.cuda.cta_sync()

        if tid < send_lanes:
            src_ptr = D.mooncake.local_ptr(handle, send_base)
            for pi in range(n_lane_iters):
                peer = tid + pi * send_lanes
                if peer < max_ranks:
                    if active_mask[peer] != 0:
                        put_rc = D.mooncake.put(
                            handle,
                            peer,
                            src_ptr,
                            my_slot_off,
                            msg_bytes,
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

        # 2. Wait in parallel for every active peer's signal slot to reach
        #    expected_sig[peer] + 1; advance expected_sig[peer] only on arrival.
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

        # 3. Reduce across all active peers if every active peer arrived in time.
        if any_err == 0:
            recv_all = T.decl_tensor(
                D.mooncake.local_ptr(handle, recv_base),
                ty_args=[T.Tensor((max_ranks, numel), "float32")],
            )
            for it in range(n_iters):
                idx = tid + it * block_size
                if idx < numel:
                    acc: T.float32 = 0.0
                    for peer in range(max_ranks):
                        if active_mask[peer] != 0:
                            acc += recv_all[peer, idx]
                    out[idx] = acc

    return allreduce_elastic


def _wait_until(predicate, *, timeout_s: float, desc: str) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise TimeoutError(f"Timed out waiting for: {desc}")


class _WorkerSession:
    """Owns one compiled kernel + persistent MooncakeContext + DTS windows for a worker."""

    def __init__(
        self,
        ctx: D.mooncake.MooncakeContext,
        exe,
        send_win,
        recv_win,
        sig_win,
        views: dict[str, Any],
        expected_sig,
    ):
        self.ctx = ctx
        self.exe = exe
        self.send_win = send_win
        self.recv_win = recv_win
        self.sig_win = sig_win
        self.views = views
        self.expected_sig = expected_sig

    @property
    def rank(self) -> int:
        return self.ctx.rank

    def _launch(self, *, value: float, timeout_ms: float):
        import torch
        import tvm_ffi

        self.views["send"].fill_(value)
        mask = [1 if active else 0 for active in self.ctx.active_ranks()]
        active_mask = torch.tensor(mask, dtype=torch.int32, device="cuda")
        out = torch.empty((NUMEL,), dtype=torch.float32, device="cuda")
        failed = torch.full((MAX_RANKS,), -1, dtype=torch.int32, device="cuda")
        status = torch.full((1,), -1, dtype=torch.int32, device="cuda")
        timeout_ticks = self.ctx.ms_to_ticks(timeout_ms)

        with tvm_ffi.use_torch_stream(torch.cuda.stream(torch.cuda.current_stream())):
            self.exe(
                self.ctx.device_handle,
                self.send_win.region_offset,
                self.recv_win.region_offset,
                self.sig_win.region_offset,
                active_mask,
                self.expected_sig,
                out,
                failed,
                status,
                self.rank,
                timeout_ticks,
            )
        torch.cuda.synchronize()
        return int(status.item()), failed.cpu().tolist(), out.cpu(), mask

    def run_allreduce(
        self,
        *,
        value: float,
        expected_sum: float,
        expected_mask: list[int],
        label: str,
        timeout_ms: float = 10_000,
    ) -> None:
        import torch

        st, failed, out, mask = self._launch(value=value, timeout_ms=timeout_ms)
        assert st == D.mooncake.SIGNAL_REACHED, f"rank={self.rank} {label} status={st} failed={failed}"
        assert mask == expected_mask, f"rank={self.rank} {label} mask={mask} != {expected_mask}"
        assert torch.allclose(out, torch.full((NUMEL,), expected_sum)), (
            f"rank={self.rank} {label} mismatch: expected {expected_sum}, "
            f"max_diff={(out - expected_sum).abs().max().item()}"
        )
        # Feed positive link evidence for all active remote peers to the control plane.
        self.ctx.push_link_events(
            {p: "success" for p, active in enumerate(mask) if active and p != self.rank}
        )

    def run_expect_timeout(
        self, *, value: float, dead_rank: int, timeout_ms: float = 1500
    ) -> tuple[list[int], list[int]]:
        st, failed, _out, mask = self._launch(value=value, timeout_ms=timeout_ms)
        assert st == D.mooncake.SIGNAL_TIMED_OUT, (
            f"rank={self.rank} expected timeout after rank {dead_rank} crash, got status={st}"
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

        # Report both negative (failed peers) and positive (healthy peers) data-plane
        # evidence, then wait for Coordinator reconciliation to auto-deactivate dead ranks.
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
                self.views["sig"][p] = 0
                self.expected_sig[p] = 0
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
        # Reuses mooncake.pg's existing control plane and DTS (no second Coordinator).
        with D.mooncake.MooncakeContext.from_process_group(
            mooncake_root=mooncake_root,
            lib_path=lib_path,
        ) as ctx:
            fn = build_kernel(
                max_ranks=MAX_RANKS,
                numel=NUMEL,
                block_size=BLOCK_SIZE,
                transfer_lanes=ctx.max_transfer_lanes,
                arch=arch,
                backend_config=ctx.backend_config(
                    arch=arch,
                    enable_nccl_device=enable_nccl_device,
                ),
            )
            exe = tvm_tirx.compile(fn, target="cuda")
            with ctx.alloc_window(NUMEL * 4) as send_win, \
                 ctx.alloc_window(MAX_RANKS * NUMEL * 4) as recv_win, \
                 ctx.alloc_window(MAX_RANKS * 8) as sig_win:
                views = {
                    "send": torch.from_dlpack(send_win.view((NUMEL,), torch.float32)),
                    "recv": torch.from_dlpack(recv_win.view((MAX_RANKS, NUMEL), torch.float32)),
                    "sig": torch.from_dlpack(sig_win.view((MAX_RANKS,), torch.int64)),
                }
                expected_sig = torch.zeros((MAX_RANKS,), dtype=torch.int64, device="cuda")
                try:
                    views["recv"].zero_()
                    views["sig"].zero_()
                    torch.cuda.synchronize()
                    if not is_extension:
                        # Ensure initial peers finish zeroing signal windows before Phase 1.
                        dist.barrier()
                    yield _WorkerSession(ctx, exe, send_win, recv_win, sig_win, views, expected_sig)
                finally:
                    views.clear()
    finally:
        dist.destroy_process_group()


def _run_survivor_recovery(session: _WorkerSession, events: dict[str, Any]) -> None:
    """Shared Phases 3a -> 3b -> 4 flow for surviving ranks {0, 2}."""
    rank = session.rank
    assert events["rank1_reaped"].wait(timeout=60.0)

    # Phase 3a: Detect dead rank 1 via device wait_signal timeout (no GPU hang).
    failed, mask = session.run_expect_timeout(
        value=float(rank + 1), dead_rank=BROKEN_RANK
    )
    if rank == 0:
        print(f"[PASS] Phase 3a (fault detection): GPU wait_signal timed out, failed_peers={failed}")

    # Phase 3b: Report link evidence to control plane -> Coordinator auto-deactivates rank 1,
    # and continue on degraded {0, 2}.
    session.reconcile_failure(failed, mask)
    session.run_allreduce(
        value=float(rank + 1), expected_sum=4.0, expected_mask=[1, 0, 1], label="phase3b"
    )
    if rank == 0:
        print("[PASS] Phase 3b (degraded {0, 2} after control-plane reconciliation): sum=4.0")
        events["start_replacement"].set()

    # Phase 4: Survivors {0, 2} admit live replacement rank 1 (contributing 10.0) -> {0, 1*, 2}.
    # Coordinator serializes concurrent activate_ranks behind the ViewUpdate ACK barrier.
    session.admit_rank(BROKEN_RANK)
    session.run_allreduce(
        value=float(rank + 1), expected_sum=14.0, expected_mask=[1, 1, 1], label="phase4"
    )
    if rank == 0:
        print("[PASS] Phase 4 (live replacement {0, 1*, 2}): sum=14.0")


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
            # Phase 1: 2-rank AllReduce {0, 1} -> 1 + 2 = 3.0
            session.run_allreduce(
                value=float(rank + 1), expected_sum=3.0, expected_mask=[1, 1, 0], label="phase1"
            )
            if rank == 0:
                print("[PASS] Phase 1 (initial {0, 1}): sum=3.0")
                events["start_extension"].set()

            # Phase 2: Ranks {0, 1} admit extension rank 2 -> {0, 1, 2}, sum = 1 + 2 + 3 = 6.0
            session.admit_rank(2)
            session.run_allreduce(
                value=float(rank + 1), expected_sum=6.0, expected_mask=[1, 1, 1], label="phase2"
            )
            if rank == 0:
                print("[PASS] Phase 2 (elastic scale-up {0, 1, 2}): sum=6.0")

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
            session.run_allreduce(
                value=float(rank + 1), expected_sum=6.0, expected_mask=[1, 1, 1], label="phase2"
            )
            _run_survivor_recovery(session, events)

    _run_role("extension", rank, result_queue, _body)


def replacement_worker(
    rank: int, master_addr: str, master_port: int, events: dict[str, Any], result_queue
) -> None:
    """Fresh replacement rank 1: joins in Phase 4 contributing 10.0."""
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
            session.run_allreduce(
                value=10.0, expected_sum=14.0, expected_mask=[1, 1, 1], label="phase4"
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
            f"examples/mooncake/allreduce_elastic.py requires >= {MAX_RANKS} CUDA GPUs, "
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
    print("[PASS] examples/mooncake/allreduce_elastic.py: all 4 elastic + fault-tolerance phases succeeded")


if __name__ == "__main__":
    main()
