"""Phase 3 tests: worker endpoints through FastAPI's TestClient."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from pga.problems.registry import build_problem
from pga.worker.app import app

client = TestClient(app)
TSP = {"name": "tsp", "params": {"instance": "berlin52"}}


def _population(size: int = 6) -> list[list[float]]:
    p = build_problem(TSP)
    rng = np.random.default_rng(0)
    return [p.to_json(p.random_individual(rng)) for _ in range(size)]


def _body(**over):
    body = {"problem": TSP, "ga": {}, "population": _population(), "mutation_rate": 0.5, "n_generations": 3, "seed": 1}
    body.update(over)
    return body


def test_health_and_info() -> None:
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ready"
    info = client.get("/info").json()
    assert set(info["problems"]) == {"tsp", "linreg", "featsel"}
    assert info["pid"] > 0


def test_evolve_returns_a_valid_population() -> None:
    r = client.post("/evolve", json=_body())
    assert r.status_code == 200
    data = r.json()
    p = build_problem(TSP)
    assert len(data["population"]) == 6 and len(data["fitness"]) == 6
    assert all(p.is_valid(p.from_json(ind)) for ind in data["population"])
    assert len(data["best_per_generation"]) == 3
    assert data["evaluations"] == 6 + 3 * 5


def test_evolve_is_idempotent() -> None:
    a = client.post("/evolve", json=_body()).json()
    b = client.post("/evolve", json=_body()).json()
    assert a["population"] == b["population"] and a["fitness"] == b["fitness"]


def test_bad_requests_return_422() -> None:
    assert client.post("/evolve", json=_body(mutation_rate=2.0)).status_code == 422
    assert client.post("/evolve", json=_body(problem={"name": "nope"})).status_code == 422
    assert client.post("/evolve", json=_body(population=[[0, 1, 2]])).status_code == 422  # min_length=2
    assert client.post("/evolve", json=_body(fitness=[1.0])).status_code == 422  # length mismatch
    short = [[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]]
    assert client.post("/evolve", json=_body(population=short)).status_code == 422  # wrong genotype length


def test_openapi_schema_exposes_the_contract() -> None:
    schema = client.get("/openapi.json").json()
    assert "/evolve" in schema["paths"]
    assert "EvolveRequest" in schema["components"]["schemas"]


def test_power_throttling_opt_out_does_not_fail() -> None:
    import sys

    from pga.perf import disable_power_throttling

    assert disable_power_throttling() is (sys.platform == "win32")
