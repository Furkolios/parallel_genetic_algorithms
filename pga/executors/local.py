"""In-process executor: runs tasks one after another through the same function as the worker endpoint."""

from __future__ import annotations

from typing import Any

from pga.executors.base import EvolveResult, EvolveTask, build_payload
from pga.schemas import EvolveRequest
from pga.worker.handler import run_evolve


class LocalExecutor:
    """Serial, in-process execution. ``rtt = compute`` and ``worker = "local"``."""

    name = "local"
    n_workers = 1

    async def evolve_many(
        self, problem_spec: dict[str, Any], ga_params: dict[str, Any], tasks: list[EvolveTask]
    ) -> list[EvolveResult]:
        results: list[EvolveResult] = []
        for task in tasks:
            req = EvolveRequest.model_validate(build_payload(problem_spec, ga_params, task))
            resp = run_evolve(req, worker_id="local")
            results.append(
                EvolveResult(
                    lane_id=task.lane_id,
                    population=resp.population,
                    fitness=resp.fitness,
                    best_per_generation=resp.best_per_generation,
                    evaluations=resp.evaluations,
                    compute_seconds=resp.compute_seconds,
                    rtt_seconds=resp.compute_seconds,
                    worker="local",
                )
            )
        return results

    async def close(self) -> None:
        return None
