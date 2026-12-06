"""FastAPI worker service.

Run with ``python -m uvicorn pga.worker.app:app --host 127.0.0.1 --port 8001``. Set ``PGA_WORKER_ID`` to name the worker
(the spawner uses ``hostname:port``). CPU-bound endpoints are plain ``def`` so FastAPI runs them in its thread pool
and ``/health`` keeps answering while a worker computes.
"""

from __future__ import annotations

import os
import socket

from fastapi import FastAPI, HTTPException

from pga import __version__
from pga.perf import disable_power_throttling
from pga.problems.registry import PROBLEMS
from pga.schemas import EvolveRequest, EvolveResponse, HealthResponse
from pga.worker.handler import InvalidTaskError, run_evolve

disable_power_throttling()  # keep worker timings comparable on a laptop (D-023)

WORKER_ID = os.environ.get("PGA_WORKER_ID") or f"{socket.gethostname()}:pid{os.getpid()}"

app = FastAPI(
    title="PGA worker",
    version=__version__,
    description="Stateless genetic-algorithm worker: POST a population, get it back evolved for n_generations.",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness check used by the coordinator before a run."""
    return HealthResponse(status="ready", worker_id=WORKER_ID)


@app.get("/info")
def info() -> dict:
    """Static facts about this worker."""
    return {
        "worker_id": WORKER_ID,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "cpu_count": os.cpu_count(),
        "problems": sorted(PROBLEMS),
        "version": __version__,
    }


@app.post("/evolve", response_model=EvolveResponse)
def evolve(req: EvolveRequest) -> EvolveResponse:
    """Evolve the given population for ``n_generations`` (a pure function of the request)."""
    try:
        return run_evolve(req, WORKER_ID)
    except InvalidTaskError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
