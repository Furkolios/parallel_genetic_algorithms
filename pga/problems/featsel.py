"""Feature selection with a GA (the application of the EFS paper).

Toy dataset from the paper: X ~ U(0, 1) with 50 features, y = 1 if the mean of the first 10 features > 0.5.
Encoding: a binary vector of length 50. Fitness = alpha * CV-accuracy + (1 - alpha) * (1 - n_selected / 50).
The classifier is a LogisticRegression evaluated with deterministic 3-fold CV (``KFold(3, shuffle=False)``).
Crossover: single point. Mutation: per gene bit flip with probability ``rate``. Empty subsets get fitness 0.
"""

from __future__ import annotations

import warnings
from functools import cached_property
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from pga.problems.base import Individual, fitness_gap_pct


class FeatSelProblem:
    """Select a small subset of features that keeps classification accuracy high."""

    name = "featsel"
    maximize = True

    def __init__(
        self,
        n: int = 2000,
        n_features: int = 50,
        n_relevant: int = 10,
        seed: int = 42,
        alpha: float = 0.9,
        cv: int = 3,
        max_iter: int = 200,
    ) -> None:
        self.n, self.n_features, self.n_relevant = n, n_features, n_relevant
        self.seed, self.alpha, self.cv, self.max_iter = seed, alpha, cv, max_iter
        rng = np.random.default_rng(seed)
        self.X = rng.uniform(0.0, 1.0, size=(n, n_features))
        self.y = (self.X[:, :n_relevant].mean(axis=1) > 0.5).astype(np.int64)
        self.folds = list(KFold(n_splits=cv, shuffle=False).split(self.X))
        self.genome_length = n_features

    # --- genotype operations -------------------------------------------------------------------------------------
    def random_individual(self, rng: np.random.Generator) -> Individual:
        return rng.integers(0, 2, size=self.n_features).astype(np.int8)

    def cv_accuracy(self, mask: Individual) -> float:
        """Mean 3-fold CV accuracy of a LogisticRegression on the selected columns (0.0 for an empty subset)."""
        cols = np.flatnonzero(mask)
        if cols.size == 0:
            return 0.0
        Xs = self.X[:, cols]
        scores = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            for train, test in self.folds:
                clf = LogisticRegression(max_iter=self.max_iter)
                clf.fit(Xs[train], self.y[train])
                scores.append(float((clf.predict(Xs[test]) == self.y[test]).mean()))
        return float(np.mean(scores))

    def fitness_from(self, accuracy: float, n_selected: int) -> float:
        return self.alpha * accuracy + (1.0 - self.alpha) * (1.0 - n_selected / self.n_features)

    def fitness(self, ind: Individual) -> float:
        n_sel = int(ind.sum())
        if n_sel == 0:
            return 0.0
        return self.fitness_from(self.cv_accuracy(ind), n_sel)

    def crossover(self, a: Individual, b: Individual, rng: np.random.Generator) -> Individual:
        point = int(rng.integers(1, self.n_features))
        return np.concatenate([a[:point], b[point:]]).astype(np.int8)

    def mutate(self, ind: Individual, rate: float, rng: np.random.Generator) -> Individual:
        flips = rng.random(self.n_features) < rate
        return np.where(flips, 1 - ind, ind).astype(np.int8)

    # --- wire format ---------------------------------------------------------------------------------------------
    def to_json(self, ind: Individual) -> list:
        return [int(x) for x in ind]

    def from_json(self, data: list) -> Individual:
        return np.asarray(data, dtype=float).astype(np.int8)

    def key(self, ind: Individual) -> bytes:
        return ind.tobytes()

    # --- metrics -------------------------------------------------------------------------------------------------
    @cached_property
    def true_mask(self) -> np.ndarray:
        mask = np.zeros(self.n_features, dtype=np.int8)
        mask[: self.n_relevant] = 1
        return mask

    @cached_property
    def accuracy_all(self) -> float:
        return self.cv_accuracy(np.ones(self.n_features, dtype=np.int8))

    @cached_property
    def accuracy_true(self) -> float:
        return self.cv_accuracy(self.true_mask)

    def reference(self) -> dict[str, Any]:
        return {
            "accuracy_all_features": self.accuracy_all,
            "accuracy_true_subset": self.accuracy_true,
            "fitness_true_subset": self.reference_fitness(),
        }

    def reference_fitness(self) -> float:
        """Fitness of the subset made of exactly the relevant features."""
        return self.fitness_from(self.accuracy_true, self.n_relevant)

    def gap_pct(self, fitness: float) -> float:
        return fitness_gap_pct(fitness, self.reference_fitness())

    def accuracy_from_fitness(self, fitness: float, n_selected: int) -> float:
        """Invert the fitness formula (exact, no extra CV run)."""
        if n_selected == 0:
            return 0.0
        return (fitness - (1.0 - self.alpha) * (1.0 - n_selected / self.n_features)) / self.alpha

    def objective(self, ind: Individual) -> dict[str, Any]:
        sel = np.flatnonzero(ind)
        relevant = set(range(self.n_relevant))
        hits = len(relevant.intersection(sel.tolist()))
        return {
            "accuracy": self.cv_accuracy(ind),
            "n_selected": int(sel.size),
            "recall_relevant": hits / self.n_relevant,
            "precision_relevant": hits / sel.size if sel.size else 0.0,
        }

    def target_reached(self, ind: Individual, fitness: float, target: dict[str, Any]) -> bool:
        """Default target: CV accuracy at least that of the all-features model (``target['accuracy']`` overrides)."""
        acc_target = float(target.get("accuracy", self.accuracy_all))
        return self.accuracy_from_fitness(fitness, int(ind.sum())) >= acc_target - 1e-12
