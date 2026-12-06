"""Island model (bonus): K islands of 2N/K evolve concurrently; ring migration at the coordinator every epoch (D-009)."""

from __future__ import annotations

from typing import Any

from pga.algorithms.common import AlgoConfig, RunRecorder, RunResult, random_population
from pga.executors.base import EvolveTask, Executor
from pga.ga.operators import top_n
from pga.problems.registry import build_problem
from pga.seeding import init_rng, task_seed


def ring_migration(
    pops: list[list[list[float]]], fits: list[list[float]], m: int
) -> tuple[list[list[list[float]]], list[list[float]]]:
    """The top-m of island k replace the worst-m of island (k+1) mod K. Uses pre-migration snapshots (synchronous)."""
    k_count = len(pops)
    if k_count < 2 or m <= 0:
        return pops, fits
    emigrants = []
    for pop, fit in zip(pops, fits):
        best = top_n(fit, m)
        emigrants.append(([list(pop[i]) for i in best], [fit[i] for i in best]))
    new_pops = [list(p) for p in pops]
    new_fits = [list(f) for f in fits]
    for k in range(k_count):
        dst = (k + 1) % k_count
        worst = top_n([-f for f in fits[dst]], m)  # m worst of the destination (before migration)
        for slot, (ind, f) in zip(worst, zip(*emigrants[k])):
            new_pops[dst][slot] = ind
            new_fits[dst][slot] = f
    return new_pops, new_fits


async def run(problem_spec: dict[str, Any], cfg: AlgoConfig, executor: Executor, seed: int) -> RunResult:
    """Run the homogeneous island model (all islands use ``mu_island``, default ``mu_slow``)."""
    problem = build_problem(problem_spec)
    k_count = cfg.islands
    if (2 * cfg.N) % k_count != 0:
        raise ValueError(f"2N = {2 * cfg.N} is not divisible by K = {k_count}")
    size = 2 * cfg.N // k_count
    if cfg.migrants >= size:
        raise ValueError(f"migrants ({cfg.migrants}) must be smaller than the island size ({size})")
    rate = cfg.mu_slow if cfg.mu_island is None else cfg.mu_island
    rec = RunRecorder()
    pops = [random_population(problem, size, init_rng(seed, k)) for k in range(k_count)]
    fits: list[list[float] | None] = [None] * k_count
    for epoch in range(1, cfg.epochs + 1):
        tasks = [
            EvolveTask(f"island{k}", pops[k], fits[k], rate, cfg.G_in, task_seed(seed, epoch, k)) for k in range(k_count)
        ]
        results = await executor.evolve_many(problem_spec, cfg.ga, tasks)
        rec.record_epoch(epoch, cfg.G_in, results)
        pops, new_fits = ring_migration([r.population for r in results], [r.fitness for r in results], cfg.migrants)
        fits = list(new_fits)
    return rec.finish("island", executor, problem)
