"""Start and stop local worker processes (used by ``run_experiment.py --spawn-workers N`` and the tests)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]

# One BLAS/OpenMP thread per process, so W workers on one machine use W cores and do not oversubscribe (D-019).
SINGLE_THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


@dataclass
class WorkerProcess:
    port: int
    url: str
    proc: subprocess.Popen
    log_file: IO[str] | None = None

    def kill(self) -> None:
        """Abruptly kill the worker (simulates a crash)."""
        if self.proc.poll() is None:
            self.proc.kill()


def port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def wait_healthy(urls: list[str], timeout_s: float = 60.0) -> None:
    """Block until every URL answers ``GET /health`` with 200, or raise ``TimeoutError``."""
    deadline = time.monotonic() + timeout_s
    pending = list(urls)
    with httpx.Client(timeout=1.0) as client:
        while pending:
            for url in list(pending):
                try:
                    if client.get(f"{url}/health").status_code == 200:
                        pending.remove(url)
                except httpx.HTTPError:
                    pass
            if pending:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"workers not healthy after {timeout_s}s: {pending}")
                time.sleep(0.2)


def spawn_workers(
    count: int,
    base_port: int = 8001,
    host: str = "127.0.0.1",
    log_dir: Path | None = None,
    ready_timeout_s: float = 60.0,
) -> list[WorkerProcess]:
    """Start ``count`` uvicorn workers on ``base_port .. base_port+count-1`` and wait until they are healthy."""
    ports = [base_port + i for i in range(count)]
    busy = [p for p in ports if not port_is_free(host, p)]
    if busy:
        raise RuntimeError(f"ports already in use: {busy} (stop old workers with scripts/stop_workers.ps1)")
    workers: list[WorkerProcess] = []
    try:
        for port in ports:
            env = {**os.environ, **SINGLE_THREAD_ENV, "PGA_WORKER_ID": f"{socket.gethostname()}:{port}"}
            env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            log_file = None
            if log_dir is not None:
                log_dir.mkdir(parents=True, exist_ok=True)
                log_file = open(log_dir / f"worker_{port}.log", "w")  # noqa: SIM115 (closed in stop_workers)
            out = log_file if log_file is not None else subprocess.DEVNULL
            cmd = [
                sys.executable, "-m", "uvicorn", "pga.worker.app:app",
                "--host", host, "--port", str(port), "--log-level", "warning", "--no-access-log",
            ]
            proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
            workers.append(WorkerProcess(port=port, url=f"http://{host}:{port}", proc=proc, log_file=log_file))
        wait_healthy([w.url for w in workers], ready_timeout_s)
    except BaseException:
        stop_workers(workers)
        raise
    return workers


def stop_workers(workers: list[WorkerProcess], timeout_s: float = 10.0) -> None:
    """Terminate the worker processes and wait for them to exit."""
    for w in workers:
        if w.proc.poll() is None:
            w.proc.terminate()
    for w in workers:
        try:
            w.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            w.proc.kill()
            w.proc.wait()
        if w.log_file is not None:
            w.log_file.close()
