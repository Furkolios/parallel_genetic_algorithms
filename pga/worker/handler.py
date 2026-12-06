"""The pure function behind ``POST /evolve``.

Both the FastAPI worker and ``LocalExecutor`` call :func:`run_evolve`, so local and remote runs execute exactly
the same code (D-010). The function depends only on its request: no state survives between calls.
"""

from __future__ import annotations

import time

import numpy as np

from pga.ga.engine import evolve
from pga.problems.registry import build_problem
from pga.schemas import EvolveRequest, EvolveResponse


class InvalidTaskError(ValueError):
    """The request is well-formed JSON but does not fit the problem (for example, wrong genotype length)."""


def run_evolve(req: EvolveRequest, worker_id: str) -> EvolveResponse:
    """Evolve the request's population for ``req.n_generations`` and return the result."""
    t0 = time.perf_counter()
    problem = build_problem(req.problem.model_dump())
    bad = [i for i, ind in enumerate(req.population) if len(ind) != problem.genome_length]
    if bad:
        raise InvalidTaskError(
            f"individuals {bad[:5]} have the wrong length (expected {problem.genome_length} for {problem.name})"
        )
    population = [problem.from_json(ind) for ind in req.population]
    ga = req.ga.model_dump()
    memoize = bool(ga.pop("memoize", False))
    outcome = evolve(
        population,
        req.fitness,
        problem,
        req.mutation_rate,
        req.n_generations,
        ga,
        np.random.default_rng(req.seed),
        memoize=memoize,
    )
    return EvolveResponse(
        population=[problem.to_json(ind) for ind in outcome.population],
        fitness=[float(f) for f in outcome.fitness],
        best_per_generation=outcome.best_per_generation,
        evaluations=outcome.evaluations,
        compute_seconds=time.perf_counter() - t0,
        worker_id=worker_id,
    )
