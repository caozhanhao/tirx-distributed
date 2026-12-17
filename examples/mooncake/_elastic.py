"""Shared multi-process driver for the elastic Mooncake PoC examples."""

from __future__ import annotations

import os


def run_elastic_workers(primary, extension, replacement) -> None:
    """Run the 2 -> 3 -> 2 -> 3 rank scenario shared by the elastic examples."""
    import socket
    import torch.multiprocessing as mp

    addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
    if "MASTER_PORT" in os.environ:
        port = int(os.environ["MASTER_PORT"])
    else:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    events = {k: ctx.Event() for k in ("start_extension", "rank1_reaped", "start_replacement")}
    args = (addr, port, events, results)
    rank0 = ctx.Process(name="primary-0", target=primary, args=(0, *args))
    rank1 = ctx.Process(name="primary-1", target=primary, args=(1, *args))
    rank2 = ctx.Process(name="extension-2", target=extension, args=(2, *args))
    new_rank1 = ctx.Process(name="replacement-1", target=replacement, args=(1, *args))
    workers = (rank0, rank1, rank2, new_rank1)
    try:
        for proc in workers:
            proc.start()
        # Reap the original rank 1 before the survivors probe it.
        for proc in (rank1, rank0, rank2, new_rank1):
            proc.join(timeout=180 if proc is rank1 else 240)
            if proc.exitcode is None:
                raise TimeoutError(f"{proc.name} did not exit in time")
            if proc.exitcode != 0:
                raise RuntimeError(f"{proc.name} exited with code {proc.exitcode}")
            if proc is rank1:
                events["rank1_reaped"].set()
        for _ in workers:
            role, rank, status = results.get(timeout=5)
            expected = "crashed_intentionally" if (role, rank) == ("primary", 1) else "ok"
            if status != expected:
                raise RuntimeError(f"Worker ({role}, {rank}) failed: {status}")
    finally:
        for proc in workers:
            if proc.is_alive():
                proc.terminate()
        for proc in workers:
            if proc.pid is not None:
                proc.join(timeout=5)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
        results.close()
        results.join_thread()
