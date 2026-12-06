"""Phase 1 tests: GA engine."""

from __future__ import annotations

import numpy as np

from pga.ga.engine import evolve
from pga.problems.registry import build_problem

TSP = {"name": "tsp", "params": {"instance": "berlin52"}}
FEATSEL = {"name": "featsel", "params": {"n": 2000, "seed": 42}}
PARAMS = {"tournament_k": 3, "crossover_rate": 0.9, "elitism": 1}


def _run(seed: int, gens: int = 30, rate: float = 0.5, size: int = 40):
    p = build_problem(TSP)
    init = np.random.default_rng(1000)
    pop = [p.random_individual(init) for _ in range(size)]
    return evolve(pop, None, p, rate, gens, PARAMS, np.random.default_rng(seed))


def test_evolve_is_deterministic_for_a_seed() -> None:
    a, b = _run(7), _run(7)
    assert np.array_equal(a.fitness, b.fitness)
    assert all(np.array_equal(x, y) for x, y in zip(a.population, b.population))
    assert a.best_per_generation == b.best_per_generation
    c = _run(8)
    assert not np.array_equal(a.fitness, c.fitness)


def test_elite_fitness_never_decreases() -> None:
    out = _run(3, gens=60)
    best = out.best_per_generation
    assert all(b2 >= b1 for b1, b2 in zip(best, best[1:]))


def test_evaluation_count() -> None:
    out = _run(0, gens=10, size=40)
    assert out.evaluations == 40 + 10 * 39  # initial population + (size - elites) per generation
    assert len(out.population) == 40


def test_plain_ga_improves_tsp_within_100_generations() -> None:
    out = _run(0, gens=100, rate=0.9, size=100)
    initial = _run(0, gens=1, rate=0.9, size=100).best_per_generation[0]
    assert out.best_per_generation[-1] > initial * 0.6  # tour length (negative fitness) shrinks by > 40 %


def test_memoization_saves_evaluations_without_changing_results() -> None:
    p = build_problem(FEATSEL)
    init = np.random.default_rng(5)
    pop = [p.random_individual(init) for _ in range(10)]
    plain = evolve(pop, None, p, 0.1, 3, PARAMS, np.random.default_rng(1), memoize=False)
    memo = evolve(pop, None, p, 0.1, 3, PARAMS, np.random.default_rng(1), memoize=True)
    assert np.array_equal(plain.fitness, memo.fitness)
    assert memo.evaluations <= plain.evaluations
