"""Evolving Fast and Slow (arXiv 2005.05268), distributed through an executor.

Each epoch both lanes start from the same population P (size N): the fast lane evolves it with mu_fast and the slow
lane with mu_slow, concurrently, for G_in generations. The coordinator then merges the two populations (2N) and keeps
the top N by fitness (the aggregation step, D-003).
"""

from __future__ import annotations

from typing import Any

from pga.algorithms.common import AlgoConfig, RunRecorder, RunResult, random_population
from pga.executors.base import EvolveResult, EvolveTask, Executor
from pga.ga.operators import top_n
from pga.problems.registry import build_problem
from pga.seeding import init_rng, task_seed

FAST, SLOW = 0, 1


def merge_top_n(results: list[EvolveResult], n: int) -> tuple[list[list[float]], list[float]]:
    """Merge the lane populations and keep the best ``n``. On ties the fast lane wins because it comes first."""
    pop = [ind for r in results for ind in r.population]
    fit = [f for r in results for f in r.fitness]
    keep = top_n(fit, n)
    return [pop[i] for i in keep], [fit[i] for i in keep]


async def run(problem_spec: dict[str, Any], cfg: AlgoConfig, executor: Executor, seed: int) -> RunResult:
    """Run EFS for ``cfg.epochs`` epochs of ``cfg.G_in`` sub-generations."""
    problem = build_problem(problem_spec)
    rec = RunRecorder()
    pop = random_population(problem, cfg.N, init_rng(seed, 0))
    fit: list[float] | None = None
    for epoch in range(1, cfg.epochs + 1):
        tasks = [
            EvolveTask("fast", pop, fit, cfg.mu_fast, cfg.G_in, task_seed(seed, epoch, FAST)),
            EvolveTask("slow", pop, fit, cfg.mu_slow, cfg.G_in, task_seed(seed, epoch, SLOW)),
        ]
        results = await executor.evolve_many(problem_spec, cfg.ga, tasks)
        rec.record_epoch(epoch, cfg.G_in, results)
        pop, fit = merge_top_n(results, cfg.N)
    return rec.finish("efs", executor, problem)
