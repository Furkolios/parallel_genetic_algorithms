"""Build problem instances from a small JSON spec, cached so a worker builds each instance once."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from pga.problems.base import Problem
from pga.problems.featsel import FeatSelProblem
from pga.problems.linreg import LinRegProblem
from pga.problems.tsp import TSPProblem

PROBLEMS: dict[str, type] = {"tsp": TSPProblem, "linreg": LinRegProblem, "featsel": FeatSelProblem}


def canonical_spec(spec: dict[str, Any]) -> str:
    """Canonical JSON of a problem spec (sorted keys), used as the cache key."""
    return json.dumps({"name": spec["name"], "params": dict(spec.get("params") or {})}, sort_keys=True)


@lru_cache(maxsize=32)
def _build_cached(key: str) -> Problem:
    spec = json.loads(key)
    name = spec["name"]
    if name not in PROBLEMS:
        raise ValueError(f"unknown problem {name!r}; available: {sorted(PROBLEMS)}")
    return PROBLEMS[name](**spec["params"])


def build_problem(spec: dict[str, Any]) -> Problem:
    """Return the (cached) problem instance described by ``spec = {"name": ..., "params": {...}}``."""
    return _build_cached(canonical_spec(spec))
