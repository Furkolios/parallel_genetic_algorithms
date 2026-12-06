"""Standard GA baseline: one population of 2N, evolved epoch by epoch (G_in generations per call) at one rate."""

from __future__ import annotations

from typing import Any

from pga.algorithms.common import AlgoConfig, RunRecorder, RunResult, random_population
from pga.executors.base import EvolveTask, Executor
from pga.problems.registry import build_problem
from pga.seeding import init_rng, task_seed


async def run(problem_spec: dict[str, Any], cfg: AlgoConfig, executor: Executor, seed: int) -> RunResult:
    """Run the standard GA with ``cfg.mutation_rate`` (default ``mu_slow``) for ``cfg.epochs`` epochs."""
    problem = build_problem(problem_spec)
    rate = cfg.mu_slow if cfg.mutation_rate is None else cfg.mutation_rate
    rec = RunRecorder()
    pop = random_population(problem, 2 * cfg.N, init_rng(seed, 0))
    fit: list[float] | None = None
    for epoch in range(1, cfg.epochs + 1):
        task = EvolveTask("ga", pop, fit, rate, cfg.G_in, task_seed(seed, epoch, 0))
        (res,) = await executor.evolve_many(problem_spec, cfg.ga, [task])
        rec.record_epoch(epoch, cfg.G_in, [res])
        pop, fit = res.population, res.fitness
    return rec.finish("standard", executor, problem)
