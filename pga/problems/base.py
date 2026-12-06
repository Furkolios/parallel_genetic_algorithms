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

    def random_individual(self, rng: np.random.Generator) -> Individual: ...

    def fitness(self, ind: Individual) -> float: ...

    def crossover(self, a: Individual, b: Individual, rng: np.random.Generator) -> Individual: ...

    def mutate(self, ind: Individual, rate: float, rng: np.random.Generator) -> Individual: ...

    def to_json(self, ind: Individual) -> list: ...

    def from_json(self, data: list) -> Individual: ...

    def key(self, ind: Individual) -> bytes: ...

    def objective(self, ind: Individual) -> dict[str, Any]: ...

    def reference(self) -> dict[str, Any]: ...

    def reference_fitness(self) -> float: ...

    def gap_pct(self, fitness: float) -> float: ...

    def target_reached(self, ind: Individual, fitness: float, target: dict[str, Any]) -> bool: ...


def fitness_gap_pct(fitness: float, reference_fitness: float) -> float:
    """Relative gap (in %) of a maximized fitness to a reference fitness. Positive means worse than the reference."""
    return (reference_fitness - fitness) / abs(reference_fitness) * 100.0
