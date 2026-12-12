"""Pydantic models of the ``POST /evolve`` request and response (design.md section 4.5)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ProblemSpec(BaseModel):
    """Problem name and parameters; enough for a worker to rebuild the instance."""

    name: Literal["tsp", "linreg", "featsel"]
    params: dict[str, Any] = {}


class GAParams(BaseModel):
    """GA engine parameters. ``memoize`` enables per-call fitness memoization (D-011, D-017)."""

    tournament_k: int = Field(3, ge=2)
    crossover_rate: float = Field(0.9, ge=0, le=1)
    elitism: int = Field(1, ge=0)
    memoize: bool = False


class EvolveRequest(BaseModel):
    """One evolve task. It carries everything the worker needs, so the worker keeps no state."""

    problem: ProblemSpec
    ga: GAParams = GAParams()
    population: list[list[float]] = Field(min_length=2)  # ints are sent as numbers too
    fitness: list[float] | None = None  # if given, length must equal population length
    mutation_rate: float = Field(ge=0, le=1)
    n_generations: int = Field(ge=1, le=10_000)
    seed: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_lengths(self) -> "EvolveRequest":
        if self.fitness is not None and len(self.fitness) != len(self.population):
            raise ValueError("fitness length must equal population length")
        lengths = {len(ind) for ind in self.population}
        if len(lengths) != 1:
            raise ValueError("all individuals must have the same length")
        return self


class EvolveResponse(BaseModel):
    """The evolved population with its fitness, per-generation best fitness and timing."""

    population: list[list[float]]
    fitness: list[float]
    best_per_generation: list[float]
    evaluations: int
    compute_seconds: float
    worker_id: str


class HealthResponse(BaseModel):
    status: str
    worker_id: str
