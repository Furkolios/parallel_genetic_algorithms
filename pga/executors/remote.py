"""Remote executor: sends evolve tasks to FastAPI workers over HTTP with ``httpx.AsyncClient`` + ``asyncio.gather``.

Fault handling by error type (D-012):

* ConnectError / ConnectTimeout: the worker is down. Mark it unhealthy and reassign the task at once.
* ReadTimeout, other transport errors (connection dropped mid-request) or HTTP 5xx: retry on the same worker with
  exponential backoff (1, 2, 4 s by default), then mark it unhealthy and reassign (D-018).
* HTTP 4xx: a bug in the request. Never retried; raised immediately.

Reassignment is safe because a task is a pure function of its request (D-010).
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx

from pga.executors.base import EvolveResult, EvolveTask, build_payload

log = logging.getLogger("pga.remote")

CONNECT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout)
RETRYABLE_ERRORS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)


class WorkerRequestError(RuntimeError):
    """A worker rejected the request with a 4xx status (never retried)."""


class NoHealthyWorkersError(RuntimeError):
    """No worker is left to run a task."""


class ResponseValidationError(RuntimeError):
    """A worker's response does not match the task (wrong population size, genotype length or fitness count)."""


class _Reassign(Exception):
    """Internal: give up on this worker and move the task to another one."""


class RemoteExecutor:
    """Round-robin assignment of tasks (lane i -> healthy worker i mod W), all sent concurrently."""

    name = "remote"

    def __init__(
        self,
        urls: list[str],
        timeout_s: float = 120.0,
        connect_timeout_s: float = 2.0,
        backoff: tuple[float, ...] = (1.0, 2.0, 4.0),
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not urls:
            raise ValueError("RemoteExecutor needs at least one worker URL")
        self.urls = [u.rstrip("/") for u in urls]
        self.healthy: list[str] = list(self.urls)
        self.backoff = tuple(backoff)
        self.events: list[dict[str, Any]] = []
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s, connect=connect_timeout_s),
            transport=transport,
            limits=httpx.Limits(max_connections=max(16, 2 * len(self.urls))),
        )
        self._t0 = time.perf_counter()

    @property
    def n_workers(self) -> int:
        return len(self.urls)

    # --- lifecycle -----------------------------------------------------------------------------------------------
    async def __aenter__(self) -> "RemoteExecutor":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        await self.client.aclose()

    def _event(self, kind: str, url: str, lane: str, detail: str) -> None:
        ev = {"t": round(time.perf_counter() - self._t0, 3), "event": kind, "worker": url, "lane": lane, "detail": detail}
        self.events.append(ev)
        log.warning("%s worker=%s lane=%s %s", kind, url, lane, detail)

    def _mark_unhealthy(self, url: str, lane: str, reason: str) -> None:
        if url in self.healthy:
            self.healthy.remove(url)
            self._event("worker_unhealthy", url, lane, reason)

    async def check_health(self, timeout_s: float = 3.0) -> list[str]:
        """GET /health on every worker; drop the ones that do not answer. Raises if none is left."""

        async def probe(url: str) -> bool:
            try:
                r = await self.client.get(f"{url}/health", timeout=timeout_s)
                return r.status_code == 200 and r.json().get("status") == "ready"
            except (httpx.HTTPError, ValueError):
                return False

        ok = await asyncio.gather(*(probe(u) for u in self.urls))
        for url, alive in zip(self.urls, ok):
            if not alive:
                self._mark_unhealthy(url, "-", "failed health check")
        if not self.healthy:
            raise NoHealthyWorkersError(f"no healthy worker among {self.urls}")
        return list(self.healthy)

    async def warmup(self, problem_spec: dict[str, Any], ga_params: dict[str, Any], population: list[list[float]]) -> None:
        """Send one tiny task to every healthy worker so the problem instance is built before timing starts."""
        task = EvolveTask("warmup", population, None, 0.1, 1, 0)
        await asyncio.gather(*(self._run_task(problem_spec, ga_params, task, url) for url in list(self.healthy)))

    # --- execution -----------------------------------------------------------------------------------------------
    async def evolve_many(
        self, problem_spec: dict[str, Any], ga_params: dict[str, Any], tasks: list[EvolveTask]
    ) -> list[EvolveResult]:
        if not self.healthy:
            raise NoHealthyWorkersError("all workers are unhealthy")
        workers = list(self.healthy)
        assigned = [workers[i % len(workers)] for i in range(len(tasks))]
        return list(
            await asyncio.gather(*(self._run_task(problem_spec, ga_params, t, w) for t, w in zip(tasks, assigned)))
        )

    async def _run_task(
        self, problem_spec: dict[str, Any], ga_params: dict[str, Any], task: EvolveTask, first: str
    ) -> EvolveResult:
        payload = build_payload(problem_spec, ga_params, task)
        tried: list[str] = []
        url = first
        while True:
            tried.append(url)
            try:
                return await self._try_worker(url, payload, task)
            except _Reassign:
                candidates = [u for u in self.healthy if u not in tried]
                if not candidates:
                    raise NoHealthyWorkersError(f"task {task.lane_id} failed on every worker ({tried})") from None
                nxt = candidates[0]
                self._event("reassign", url, task.lane_id, f"-> {nxt}")
                url = nxt

    async def _try_worker(self, url: str, payload: dict[str, Any], task: EvolveTask) -> EvolveResult:
        attempts = len(self.backoff) + 1
        for attempt in range(attempts):
            t0 = time.perf_counter()
            try:
                resp = await self.client.post(f"{url}/evolve", json=payload)
            except CONNECT_ERRORS as exc:
                self._mark_unhealthy(url, task.lane_id, f"{type(exc).__name__}: {exc}")
                raise _Reassign from exc
            except RETRYABLE_ERRORS as exc:
                reason = f"{type(exc).__name__}: {exc}"
            else:
                rtt = time.perf_counter() - t0
                if resp.status_code < 300:
                    return self._to_result(resp.json(), task, rtt)
                if resp.status_code < 500:
                    raise WorkerRequestError(f"{url} returned {resp.status_code} for {task.lane_id}: {resp.text[:500]}")
                reason = f"HTTP {resp.status_code}"
            if attempt < attempts - 1:
                delay = self.backoff[attempt]
                self._event("retry", url, task.lane_id, f"attempt {attempt + 1} failed ({reason}); backoff {delay}s")
                await asyncio.sleep(delay)
            else:
                self._mark_unhealthy(url, task.lane_id, f"gave up after {attempts} attempts ({reason})")
        raise _Reassign

    @staticmethod
    def _to_result(data: dict[str, Any], task: EvolveTask, rtt: float) -> EvolveResult:
        pop, fit = data["population"], data["fitness"]
        length = len(task.population[0])
        if len(pop) != len(task.population) or len(fit) != len(pop):
            raise ResponseValidationError(f"{task.lane_id}: expected {len(task.population)} individuals and fitness values")
        if any(len(ind) != length for ind in pop):
            raise ResponseValidationError(f"{task.lane_id}: genotype length differs from {length}")
        if len(data["best_per_generation"]) != task.n_generations:
            raise ResponseValidationError(f"{task.lane_id}: expected {task.n_generations} best_per_generation values")
        return EvolveResult(
            lane_id=task.lane_id,
            population=pop,
            fitness=fit,
            best_per_generation=data["best_per_generation"],
            evaluations=int(data["evaluations"]),
            compute_seconds=float(data["compute_seconds"]),
            rtt_seconds=rtt,
            worker=str(data["worker_id"]),
        )
