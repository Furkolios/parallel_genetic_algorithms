"""Problem-independent GA operators."""

from __future__ import annotations

import numpy as np


def tournament_select(fitness: np.ndarray, k: int, rng: np.random.Generator) -> int:
    """Return the index of the fittest of ``k`` individuals drawn uniformly with replacement (first on ties)."""
    contenders = rng.integers(0, len(fitness), size=k)
    return int(contenders[int(np.argmax(fitness[contenders]))])


def elite_indices(fitness: np.ndarray, n_elite: int) -> np.ndarray:
    """Indices of the ``n_elite`` best individuals (stable order, so ties are broken deterministically)."""
    if n_elite <= 0:
        return np.empty(0, dtype=np.int64)
    return np.argsort(-fitness, kind="stable")[:n_elite]


def top_n(fitness: np.ndarray, n: int) -> np.ndarray:
    """Indices of the ``n`` best individuals, best first, stable on ties (EFS merge and island migration)."""
    return np.argsort(-np.asarray(fitness, dtype=float), kind="stable")[:n]
