"""Phase 3 tests: RemoteExecutor fault handling with a mocked HTTP transport (no real processes)."""

from __future__ import annotations

import json

import httpx
import numpy as np
import pytest

from pga.executors.base import EvolveTask
from pga.executors.remote import NoHealthyWorkersError, RemoteExecutor, WorkerRequestError
from pga.problems.registry import build_problem
from pga.schemas import EvolveRequest
from pga.worker.handler import run_evolve

TSP = {"name": "tsp", "params": {"instance": "berlin52"}}
A, B = "http://worker-a:1", "http://worker-b:2"


def _task(lane: str = "fast") -> EvolveTask:
    p = build_problem(TSP)
    rng = np.random.default_rng(0)
    pop = [p.to_json(p.random_individual(rng)) for _ in range(6)]
    return EvolveTask(lane, pop, None, 0.5, 2, 123)


def _ok(request: httpx.Request) -> httpx.Response:
    req = EvolveRequest.model_validate(json.loads(request.content))
    return httpx.Response(200, json=run_evolve(req, request.url.host).model_dump())


class Scripted:
    """Per-host list of behaviours ("ok", "connect", "timeout", "drop", or an HTTP status); the last one repeats."""

    def __init__(self, plan: dict[str, list]) -> None:
        self.plan = plan
        self.calls: dict[str, int] = {h: 0 for h in plan}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        steps = self.plan[host]
        step = steps[min(self.calls[host], len(steps) - 1)]
        self.calls[host] += 1
        if step == "ok":
            return _ok(request)
        if step == "connect":
            raise httpx.ConnectError("connection refused", request=request)
        if step == "timeout":
            raise httpx.ReadTimeout("read timed out", request=request)
        if step == "drop":
            raise httpx.RemoteProtocolError("server disconnected", request=request)
        return httpx.Response(int(step), json={"detail": "scripted"})


def _executor(plan: dict[str, list]) -> tuple[RemoteExecutor, Scripted]:
    scripted = Scripted(plan)
    ex = RemoteExecutor([A, B], backoff=(0.01, 0.02, 0.04), transport=httpx.MockTransport(scripted))
    return ex, scripted


async def test_connect_error_reassigns_immediately() -> None:
    ex, s = _executor({"worker-a": ["connect"], "worker-b": ["ok"]})
    (res,) = await ex.evolve_many(TSP, {}, [_task()])
    assert res.worker == "worker-b"
    assert s.calls == {"worker-a": 1, "worker-b": 1}  # no retry on the dead worker
    assert ex.healthy == [B]
    assert [e["event"] for e in ex.events] == ["worker_unhealthy", "reassign"]
    await ex.close()


async def test_5xx_is_retried_with_backoff_then_succeeds() -> None:
    ex, s = _executor({"worker-a": [503, 500, "ok"], "worker-b": ["ok"]})
    (res,) = await ex.evolve_many(TSP, {}, [_task()])
    assert res.worker == "worker-a" and s.calls["worker-a"] == 3
    assert [e["event"] for e in ex.events] == ["retry", "retry"]
    await ex.close()


async def test_timeouts_exhaust_retries_then_reassign() -> None:
    ex, s = _executor({"worker-a": ["timeout"], "worker-b": ["ok"]})
    (res,) = await ex.evolve_many(TSP, {}, [_task()])
    assert res.worker == "worker-b"
    assert s.calls["worker-a"] == 4  # 1 try + 3 retries
    assert ex.healthy == [B]
    await ex.close()


async def test_dropped_connection_then_refused_reassigns() -> None:
    ex, s = _executor({"worker-a": ["drop", "connect"], "worker-b": ["ok"]})
    (res,) = await ex.evolve_many(TSP, {}, [_task()])
    assert res.worker == "worker-b" and s.calls["worker-a"] == 2
    await ex.close()


async def test_4xx_is_never_retried() -> None:
    ex, s = _executor({"worker-a": [422], "worker-b": ["ok"]})
    with pytest.raises(WorkerRequestError):
        await ex.evolve_many(TSP, {}, [_task()])
    assert s.calls == {"worker-a": 1, "worker-b": 0}
    await ex.close()


async def test_all_workers_dead_raises() -> None:
    ex, _ = _executor({"worker-a": ["connect"], "worker-b": ["connect"]})
    with pytest.raises(NoHealthyWorkersError):
        await ex.evolve_many(TSP, {}, [_task()])
    await ex.close()


async def test_round_robin_and_health_check() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            if request.url.host == "worker-b":
                raise httpx.ConnectError("down", request=request)
            return httpx.Response(200, json={"status": "ready", "worker_id": request.url.host})
        return _ok(request)

    ex = RemoteExecutor([A, B, "http://worker-c:3"], transport=httpx.MockTransport(handler))
    assert await ex.check_health() == [A, "http://worker-c:3"]
    results = await ex.evolve_many(TSP, {}, [_task("l0"), _task("l1"), _task("l2")])
    assert [r.worker for r in results] == ["worker-a", "worker-c", "worker-a"]
    await ex.close()
