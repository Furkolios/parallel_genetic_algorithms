"""Tests for the problem instances and their operators."""

from __future__ import annotations

import numpy as np
import pytest

from pga.problems.registry import build_problem
from pga.problems.tsp import DATA_DIR, load_tsplib_tour

TSP = {"name": "tsp", "params": {"instance": "berlin52"}}
LINREG = {"name": "linreg", "params": {"n": 1000, "d": 10, "noise": 0.5, "seed": 42}}
FEATSEL = {"name": "featsel", "params": {"n": 2000, "seed": 42}}


def test_berlin52_optimal_tour_is_7542() -> None:
    p = build_problem(TSP)
    tour = load_tsplib_tour(DATA_DIR / "berlin52.opt.tour")
    assert p.n == 52
    assert p.is_valid(tour)
    assert p.tour_length(tour) == 7542
    assert p.fitness(tour) == -7542.0
    assert p.gap_pct(p.fitness(tour)) == pytest.approx(0.0)


def test_registry_caches_instances() -> None:
    assert build_problem(TSP) is build_problem({"params": {"instance": "berlin52"}, "name": "tsp"})


def test_ox1_and_inversion_return_valid_permutations() -> None:
    p = build_problem(TSP)
    rng = np.random.default_rng(0)
    for _ in range(500):
        a, b = p.random_individual(rng), p.random_individual(rng)
        child = p.crossover(a, b, rng)
        assert p.is_valid(child)
        assert p.is_valid(p.mutate(child, 1.0, rng))
        assert p.is_valid(p.mutate(child, 0.0, rng))


def test_tsp_json_roundtrip() -> None:
    p = build_problem(TSP)
    ind = p.random_individual(np.random.default_rng(1))
    back = p.from_json([float(x) for x in p.to_json(ind)])
    assert np.array_equal(ind, back)


def test_linreg_ols_reference() -> None:
    p = build_problem(LINREG)
    assert p.gap_pct(p.fitness(p.w_ols)) == pytest.approx(0.0, abs=1e-9)
    # The true weights are near-optimal: MSE ~ noise^2 and a gap of a few percent at most.
    assert p.mse(p.w_true) == pytest.approx(0.25, rel=0.2)
    assert 0.0 <= p.gap_pct(p.fitness(p.w_true)) < 5.0
    # Random weights are far worse.
    rnd = p.random_individual(np.random.default_rng(0))
    assert p.gap_pct(p.fitness(rnd)) > 100.0


def test_linreg_operators_respect_bounds() -> None:
    p = build_problem(LINREG)
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b = p.random_individual(rng), p.random_individual(rng)
        c = p.mutate(p.crossover(a, b, rng), 1.0, rng)
        assert c.shape == (11,)
        assert np.all(np.abs(c) <= p.bound)


def test_featsel_true_subset_beats_random_subsets() -> None:
    p = build_problem(FEATSEL)
    rng = np.random.default_rng(0)
    f_true = p.fitness(p.true_mask)
    randoms = [p.fitness(p.random_individual(rng)) for _ in range(8)]
    assert f_true > max(randoms)
    assert p.accuracy_true > p.accuracy_all - 0.02
    assert p.fitness(np.zeros(50, dtype=np.int8)) == 0.0


def test_featsel_objective_and_inverse_fitness() -> None:
    p = build_problem(FEATSEL)
    obj = p.objective(p.true_mask)
    assert obj["n_selected"] == 10
    assert obj["recall_relevant"] == 1.0 and obj["precision_relevant"] == 1.0
    f = p.fitness(p.true_mask)
    assert p.accuracy_from_fitness(f, 10) == pytest.approx(obj["accuracy"])


def test_featsel_operators() -> None:
    p = build_problem(FEATSEL)
    rng = np.random.default_rng(3)
    a, b = p.random_individual(rng), p.random_individual(rng)
    c = p.crossover(a, b, rng)
    assert set(np.unique(c)).issubset({0, 1}) and c.shape == (50,)
    assert np.array_equal(p.mutate(a, 1.0, rng), 1 - a)
    assert np.array_equal(p.mutate(a, 0.0, rng), a)
