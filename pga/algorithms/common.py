"""Shared pieces of the three algorithms: the run configuration, the run result and the epoch bookkeeping."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pga.executors.base import EvolveResult
from pga.problems.base import Problem


@dataclass
class AlgoConfig:
    """Parameters of one algorithm run on one problem (design.md section 6).

    ``N`` is the EFS lane size; the standard GA uses 2N and the island model K islands of 2N/K.
    """

    N: int
    G_in: int
    epochs: int
    mu_slow: float = 0.1
    mu_fast: float = 0.9
    ga: dict[str, Any] = field(default_factory=lambda: {"tournament_k": 3, "crossover_rate": 0.9, "elitism": 1})
    mutation_rate: float | None = None  # standard GA only
    islands: int = 4
    mu_island: float | None = None  # default: mu_slow
    migrants: int = 2

    @property
    def generations(self) -> int:
        return self.G_in * self.epochs


@dataclass
class RunResult:
    """Everything one run produces (design.md section 4.3)."""

    algorithm: str
    executor: str
    n_workers: int
    best_individual: list[float]
    best_fitness: float
    objective: dict[str, Any]
    evaluations: int
    wall_s: float
    compute_s: float
    overhead_s: float
    history: list[dict[str, Any]]
    best_per_generation: list[float]
    workers_used: list[str] = field(default_factory=list)


class RunRecorder:
    """Accumulates timing, evaluations and history across epochs."""

    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.evaluations = 0
        self.compute_s = 0.0
        self.overhead_s = 0.0
        self.history: list[dict[str, Any]] = []
        self.best_per_generation: list[float] = []
        self.workers: set[str] = set()
        self.best_fitness = -np.inf
        self.best_individual: list[float] | None = None

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def record_epoch(self, epoch: int, G_in: int, results: list[EvolveResult]) -> None:
        """Add the results of one epoch. Overhead is taken from the slowest task (the critical path)."""
        self.evaluations += sum(r.evaluations for r in results)
        self.compute_s += sum(r.compute_seconds for r in results)
        slowest = max(results, key=lambda r: r.rtt_seconds)
        self.overhead_s += max(0.0, slowest.rtt_seconds - slowest.compute_seconds)
        self.workers.update(r.worker for r in results)
        for g in range(G_in):
            self.best_per_generation.append(max(r.best_per_generation[g] for r in results))
        for r in results:
            i = int(np.argmax(r.fitness))
            if r.fitness[i] > self.best_fitness:
                self.best_fitness = float(r.fitness[i])
                self.best_individual = list(r.population[i])
        self.history.append(
            {
                "epoch": epoch,
                "generation": epoch * G_in,
                "elapsed_s": self.elapsed(),
                "best_fitness": self.best_fitness,
                "best_individual": self.best_individual,
            }
        )

    def finish(self, algorithm: str, executor: Any, problem: Problem) -> RunResult:
        wall = self.elapsed()
        assert self.best_individual is not None
        best = problem.from_json(self.best_individual)
        return RunResult(
            algorithm=algorithm,
            executor=executor.name,
            n_workers=executor.n_workers,
            best_individual=self.best_individual,
            best_fitness=self.best_fitness,
            objective=problem.objective(best),  # computed after the clock stopped
            evaluations=self.evaluations,
            wall_s=wall,
            compute_s=self.compute_s,
            overhead_s=self.overhead_s,
            history=self.history,
            best_per_generation=self.best_per_generation,
            workers_used=sorted(self.workers),
        )


def random_population(problem: Problem, size: int, rng: np.random.Generator) -> list[list[float]]:
    """A random population in wire format."""
    return [problem.to_json(problem.random_individual(rng)) for _ in range(size)]
