"""The single GA engine used by every method (standard GA, EFS lanes, islands).

Generation step: keep ``elitism`` elites unchanged, then fill the population with children made by tournament
selection, crossover (with probability ``crossover_rate``, otherwise a copy of parent 1) and the problem's mutation.
Only new children are evaluated. All randomness comes from the ``rng`` argument.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pga.ga.operators import elite_indices, tournament_select
from pga.problems.base import Individual, Problem

DEFAULT_PARAMS: dict[str, Any] = {"tournament_k": 3, "crossover_rate": 0.9, "elitism": 1}


@dataclass
class EvolveOutcome:
    """Result of :func:`evolve`."""

    population: list[Individual]
    fitness: np.ndarray
    best_per_generation: list[float] = field(default_factory=list)
    evaluations: int = 0


class FitnessEvaluator:
    """Evaluates individuals and counts real evaluations; optional per-call memoization by genotype (D-011)."""

    def __init__(self, problem: Problem, memoize: bool = False) -> None:
        self.problem = problem
        self.memoize = memoize
        self.cache: dict[bytes, float] = {}
        self.evaluations = 0

    def __call__(self, ind: Individual) -> float:
        if self.memoize:
            k = self.problem.key(ind)
            hit = self.cache.get(k)
            if hit is not None:
                return hit
        value = float(self.problem.fitness(ind))
        self.evaluations += 1
        if self.memoize:
            self.cache[k] = value
        return value


def ga_step(
    pop: list[Individual],
    fit: np.ndarray,
    problem: Problem,
    mutation_rate: float,
    params: dict[str, Any],
    rng: np.random.Generator,
    evaluator: FitnessEvaluator | None = None,
) -> tuple[list[Individual], np.ndarray, int]:
    """Run one generation. Returns the new population, its fitness and the number of real evaluations."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    evaluator = evaluator or FitnessEvaluator(problem)
    before = evaluator.evaluations
    size = len(pop)
    n_elite = min(int(p["elitism"]), size)
    elites = elite_indices(fit, n_elite)
    new_pop: list[Individual] = [pop[i].copy() for i in elites]
    new_fit: list[float] = [float(fit[i]) for i in elites]
    k, cx_rate = int(p["tournament_k"]), float(p["crossover_rate"])
    while len(new_pop) < size:
        a = pop[tournament_select(fit, k, rng)]
        if rng.random() < cx_rate:
            b = pop[tournament_select(fit, k, rng)]
            child = problem.crossover(a, b, rng)
        else:
            child = a.copy()
        child = problem.mutate(child, mutation_rate, rng)
        new_pop.append(child)
        new_fit.append(evaluator(child))
    return new_pop, np.asarray(new_fit, dtype=float), evaluator.evaluations - before


def evolve(
    pop: list[Individual],
    fit: np.ndarray | list[float] | None,
    problem: Problem,
    mutation_rate: float,
    n_generations: int,
    params: dict[str, Any],
    rng: np.random.Generator,
    memoize: bool = False,
) -> EvolveOutcome:
    """Evolve ``pop`` for ``n_generations``. If ``fit`` is None the population is evaluated first (counted)."""
    evaluator = FitnessEvaluator(problem, memoize=memoize)
    if fit is None:
        fit_arr = np.asarray([evaluator(ind) for ind in pop], dtype=float)
    else:
        fit_arr = np.asarray(fit, dtype=float)
        if memoize:
            for ind, f in zip(pop, fit_arr):
                evaluator.cache.setdefault(problem.key(ind), float(f))
    best: list[float] = []
    for _ in range(n_generations):
        pop, fit_arr, _ = ga_step(pop, fit_arr, problem, mutation_rate, params, rng, evaluator)
        best.append(float(fit_arr.max()))
    return EvolveOutcome(population=pop, fitness=fit_arr, best_per_generation=best, evaluations=evaluator.evaluations)
