"""Executor abstraction: algorithms submit evolve tasks and never know whether they run in-process or on workers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class EvolveTask:
    """One unit of work: evolve ``population`` for ``n_generations`` with ``mutation_rate`` and ``seed``."""

    lane_id: str
    population: list[list[float]]
    fitness: list[float] | None
    mutation_rate: float
    n_generations: int
    seed: int


@dataclass
class EvolveResult:
    """The outcome of one task, with timing. ``rtt_seconds`` is measured at the coordinator."""

    lane_id: str
    population: list[list[float]]
    fitness: list[float]
    best_per_generation: list[float]
    evaluations: int
    compute_seconds: float
    rtt_seconds: float
    worker: str


class Executor(Protocol):
    """Runs a batch of independent evolve tasks and returns their results in the same order."""

    name: str
    n_workers: int

    async def evolve_many(
        self, problem_spec: dict[str, Any], ga_params: dict[str, Any], tasks: list[EvolveTask]
    ) -> list[EvolveResult]: ...


def build_payload(problem_spec: dict[str, Any], ga_params: dict[str, Any], task: EvolveTask) -> dict[str, Any]:
    """The JSON body of ``POST /evolve`` for one task."""
    return {
        "problem": problem_spec,
        "ga": ga_params,
        "population": task.population,
        "fitness": task.fitness,
        "mutation_rate": task.mutation_rate,
        "n_generations": task.n_generations,
        "seed": task.seed,
    }
