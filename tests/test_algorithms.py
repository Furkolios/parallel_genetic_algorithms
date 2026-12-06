"""Phase 2 tests: algorithms on the LocalExecutor."""

from __future__ import annotations

import pytest

from pga.algorithms import ALGORITHMS
from pga.algorithms.common import AlgoConfig
from pga.algorithms.efs import merge_top_n
from pga.algorithms.island import ring_migration
from pga.executors.base import EvolveResult
from pga.executors.local import LocalExecutor
from pga.seeding import task_seed

SPECS = {
    "tsp": {"name": "tsp", "params": {"instance": "berlin52"}},
    "linreg": {"name": "linreg", "params": {"n": 1000, "d": 10, "noise": 0.5, "seed": 42}},
    "featsel": {"name": "featsel", "params": {"n": 2000, "seed": 42}},
}


def small_cfg(problem: str) -> AlgoConfig:
    if problem == "featsel":
        return AlgoConfig(N=4, G_in=2, epochs=2, islands=2, migrants=1, ga={"memoize": True})
    return AlgoConfig(N=8, G_in=3, epochs=4, islands=4, migrants=1)


@pytest.mark.parametrize("problem", list(SPECS))
@pytest.mark.parametrize("algorithm", list(ALGORITHMS))
async def test_algorithms_run_locally(problem: str, algorithm: str) -> None:
    cfg = small_cfg(problem)
    res = await ALGORITHMS[algorithm](SPECS[problem], cfg, LocalExecutor(), seed=0)
    assert len(res.history) == cfg.epochs
    assert len(res.best_per_generation) == cfg.generations
    assert res.best_fitness == max(res.best_per_generation)
    assert res.evaluations > 0 and res.wall_s > 0
    assert res.overhead_s == 0.0
    best = [h["best_fitness"] for h in res.history]
    assert all(b2 >= b1 for b1, b2 in zip(best, best[1:]))


async def test_efs_history_is_non_decreasing_and_deterministic() -> None:
    cfg = AlgoConfig(N=20, G_in=5, epochs=10)
    a = await ALGORITHMS["efs"](SPECS["tsp"], cfg, LocalExecutor(), seed=3)
    b = await ALGORITHMS["efs"](SPECS["tsp"], cfg, LocalExecutor(), seed=3)
    bpg = a.best_per_generation
    assert all(y >= x for x, y in zip(bpg, bpg[1:]))
    assert a.best_fitness == b.best_fitness and a.best_individual == b.best_individual
    assert a.best_per_generation == b.best_per_generation
    assert bpg[-1] > bpg[0]


def _res(lane: str, fit: list[float]) -> EvolveResult:
    return EvolveResult(lane, [[float(i)] for i in range(len(fit))], fit, [max(fit)], 0, 0.0, 0.0, "x")


def test_merge_keeps_top_n() -> None:
    pop, fit = merge_top_n([_res("fast", [1.0, 5.0, 3.0]), _res("slow", [4.0, 2.0, 6.0])], 3)
    assert fit == [6.0, 5.0, 4.0]
    assert pop == [[2.0], [1.0], [0.0]]


def test_ring_migration() -> None:
    pops = [[[0.0], [1.0], [2.0]], [[10.0], [11.0], [12.0]]]
    fits = [[1.0, 9.0, 5.0], [3.0, 2.0, 8.0]]
    new_pops, new_fits = ring_migration(pops, fits, 1)
    assert new_fits[1] == [3.0, 9.0, 8.0] and new_pops[1][1] == [1.0]  # best of island 0 replaced the worst of island 1
    assert new_fits[0] == [8.0, 9.0, 5.0] and new_pops[0][0] == [12.0]
    assert fits == [[1.0, 9.0, 5.0], [3.0, 2.0, 8.0]]  # inputs untouched


def test_task_seeds_are_distinct_and_stable() -> None:
    seeds = {task_seed(0, e, k) for e in range(5) for k in range(4)}
    assert len(seeds) == 20
    assert task_seed(1, 2, 3) == task_seed(1, 2, 3)
