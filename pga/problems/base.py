"""Problem interface shared by the GA engine, the workers and the coordinator.

Fitness is always maximized internally (TSP = -length, linreg = -MSE). Individuals are numpy arrays inside a
problem and plain lists of numbers on the wire (``to_json`` / ``from_json``).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

Individual = np.ndarray


@runtime_checkable
class Problem(Protocol):
    """Protocol implemented by every optimization problem."""

    name: str
    maximize: bool
    genome_length: int

    def random_individual(self, rng: np.random.Generator) -> Individual:
        """A uniformly random genotype."""
        ...

    def fitness(self, ind: Individual) -> float:
        """Fitness to maximize (TSP: -length, linreg: -MSE, featsel: weighted accuracy and sparsity)."""
        ...

    def crossover(self, a: Individual, b: Individual, rng: np.random.Generator) -> Individual:
        """One child from two parents."""
        ...

    def mutate(self, ind: Individual, rate: float, rng: np.random.Generator) -> Individual:
        """A mutated copy; the meaning of ``rate`` is problem specific (D-006)."""
        ...

    def to_json(self, ind: Individual) -> list:
        """Wire format: a plain list of numbers."""
        ...

    def from_json(self, data: list) -> Individual:
        """Inverse of :meth:`to_json`."""
        ...

    def key(self, ind: Individual) -> bytes:
        """Hashable genotype key for memoization."""
        ...

    def objective(self, ind: Individual) -> dict[str, Any]:
        """Human-readable metrics (tour length, MSE, accuracy, ...)."""
        ...

    def reference(self) -> dict[str, Any]:
        """Known optimum or reference values."""
        ...

    def reference_fitness(self) -> float:
        """Fitness of the reference solution, used by :meth:`gap_pct`."""
        ...

    def gap_pct(self, fitness: float) -> float:
        """Relative gap to the reference fitness in percent (positive = worse)."""
        ...

    def target_reached(self, ind: Individual, fitness: float, target: dict[str, Any]) -> bool:
        """Whether a best-so-far individual meets the time-to-target criterion."""
        ...


def fitness_gap_pct(fitness: float, reference_fitness: float) -> float:
    """Relative gap (in %) of a maximized fitness to a reference fitness. Positive means worse than the reference."""
    return (reference_fitness - fitness) / abs(reference_fitness) * 100.0
