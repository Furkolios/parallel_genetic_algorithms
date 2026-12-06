"""Linear-regression weights found by a GA.

Synthetic data: X ~ N(0, 1) with ``d`` features plus a bias column, true weights ~ U(-5, 5), y = X w + N(0, noise^2).
Encoding: a real vector of length d + 1, genes clipped to [-bound, bound]. Fitness = -MSE.
Crossover: BLX-alpha (alpha = 0.5). Mutation: per gene, with probability ``rate`` add N(0, sigma_m), then clip.
Reference: the OLS solution (``numpy.linalg.lstsq``).
"""

from __future__ import annotations

from functools import cached_property
from typing import Any

import numpy as np

from pga.problems.base import Individual, fitness_gap_pct


class LinRegProblem:
    """Fit linear-regression weights by minimizing the mean squared error."""

    name = "linreg"
    maximize = True

    def __init__(
        self,
        n: int = 1000,
        d: int = 10,
        noise: float = 0.5,
        seed: int = 42,
        bound: float = 10.0,
        sigma_m: float = 0.5,
        blx_alpha: float = 0.5,
    ) -> None:
        self.n, self.d, self.noise, self.seed = n, d, noise, seed
        self.bound, self.sigma_m, self.blx_alpha = bound, sigma_m, blx_alpha
        rng = np.random.default_rng(seed)
        features = rng.standard_normal((n, d))
        self.X = np.hstack([features, np.ones((n, 1))])  # last column = bias
        self.w_true = rng.uniform(-5.0, 5.0, size=d + 1)
        self.y = self.X @ self.w_true + rng.normal(0.0, noise, size=n)
        self.genome_length = d + 1

    # --- genotype operations -------------------------------------------------------------------------------------
    def random_individual(self, rng: np.random.Generator) -> Individual:
        return rng.uniform(-self.bound, self.bound, size=self.genome_length)

    def mse(self, w: Individual) -> float:
        r = self.X @ w - self.y
        return float(r @ r / self.n)

    def fitness(self, ind: Individual) -> float:
        return -self.mse(ind)

    def crossover(self, a: Individual, b: Individual, rng: np.random.Generator) -> Individual:
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        span = hi - lo
        child = rng.uniform(lo - self.blx_alpha * span, hi + self.blx_alpha * span)
        return np.clip(child, -self.bound, self.bound)

    def mutate(self, ind: Individual, rate: float, rng: np.random.Generator) -> Individual:
        mask = rng.random(self.genome_length) < rate
        noise = rng.normal(0.0, self.sigma_m, size=self.genome_length)
        return np.clip(ind + mask * noise, -self.bound, self.bound)

    # --- wire format ---------------------------------------------------------------------------------------------
    def to_json(self, ind: Individual) -> list:
        return [float(x) for x in ind]

    def from_json(self, data: list) -> Individual:
        return np.asarray(data, dtype=float)

    def key(self, ind: Individual) -> bytes:
        return ind.tobytes()

    # --- metrics -------------------------------------------------------------------------------------------------
    @cached_property
    def w_ols(self) -> np.ndarray:
        return np.linalg.lstsq(self.X, self.y, rcond=None)[0]

    @cached_property
    def mse_ols(self) -> float:
        return self.mse(self.w_ols)

    def reference(self) -> dict[str, Any]:
        return {"mse_ols": self.mse_ols, "mse_true_w": self.mse(self.w_true), "w_ols": self.w_ols.tolist()}

    def reference_fitness(self) -> float:
        return -self.mse_ols

    def gap_pct(self, fitness: float) -> float:
        return fitness_gap_pct(fitness, self.reference_fitness())

    def objective(self, ind: Individual) -> dict[str, Any]:
        mse = self.mse(ind)
        return {
            "mse": mse,
            "gap_pct": (mse - self.mse_ols) / self.mse_ols * 100.0,
            "w_dist_ols": float(np.linalg.norm(ind - self.w_ols)),
        }

    def target_reached(self, ind: Individual, fitness: float, target: dict[str, Any]) -> bool:
        return self.gap_pct(fitness) <= float(target.get("gap_pct", 1.0))
