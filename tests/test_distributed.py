"""Phase 3 tests with real worker processes: local == remote, and a worker killed mid-run."""

from __future__ import annotations

import asyncio

import pytest

from pga.algorithms import ALGORITHMS
from pga.algorithms.common import AlgoConfig
from pga.executors.local import LocalExecutor
from pga.executors.remote import RemoteExecutor
from pga.worker.spawn import spawn_workers, stop_workers

pytestmark = pytest.mark.slow

TSP = {"name": "tsp", "params": {"instance": "berlin52"}}
LINREG = {"name": "linreg", "params": {"n": 1000, "d": 10, "noise": 0.5, "seed": 42}}
BASE_PORT = 8711


@pytest.fixture(scope="module")
def workers():
    procs = spawn_workers(3, base_port=BASE_PORT)
    yield procs
    stop_workers(procs)


def _same(a, b) -> None:
    assert a.best_fitness == b.best_fitness
    assert a.best_individual == b.best_individual
    assert a.best_per_generation == b.best_per_generation
    assert [h["best_individual"] for h in a.history] == [h["best_individual"] for h in b.history]
    assert a.evaluations == b.evaluations


@pytest.mark.parametrize("spec", [TSP, LINREG], ids=["tsp", "linreg"])
async def test_efs_local_equals_remote(workers, spec) -> None:
    cfg = AlgoConfig(N=20, G_in=5, epochs=6)
    local = await ALGORITHMS["efs"](spec, cfg, LocalExecutor(), seed=11)
    async with RemoteExecutor([w.url for w in workers[:2]]) as ex:
        await ex.check_health()
        remote = await ALGORITHMS["efs"](spec, cfg, ex, seed=11)
    _same(local, remote)
    assert len(remote.workers_used) == 2


async def test_island_local_equals_remote(workers) -> None:
    cfg = AlgoConfig(N=12, G_in=4, epochs=5, islands=3, migrants=1)
    local = await ALGORITHMS["island"](TSP, cfg, LocalExecutor(), seed=5)
    async with RemoteExecutor([w.url for w in workers]) as ex:
        remote = await ALGORITHMS["island"](TSP, cfg, ex, seed=5)
    _same(local, remote)


async def test_killing_a_worker_mid_run_gives_identical_result() -> None:
    procs = spawn_workers(2, base_port=BASE_PORT + 10)
    victim = procs[1]
    try:
        cfg = AlgoConfig(N=50, G_in=100, epochs=6)  # each request takes a few hundred ms

        class KillOnThirdEpoch(RemoteExecutor):
            calls = 0

            async def evolve_many(self, spec, ga, tasks):
                self.calls += 1
                if self.calls == 3:  # kill while the epoch-3 requests are in flight
                    asyncio.get_running_loop().call_later(0.05, victim.kill)
                return await super().evolve_many(spec, ga, tasks)

        async with KillOnThirdEpoch([w.url for w in procs], backoff=(0.2, 0.4, 0.8)) as ex:
            await ex.check_health()
            remote = await ALGORITHMS["efs"](TSP, cfg, ex, seed=2)
            events = [e["event"] for e in ex.events]
            healthy = list(ex.healthy)
        local = await ALGORITHMS["efs"](TSP, cfg, LocalExecutor(), seed=2)
    finally:
        stop_workers(procs)
    _same(local, remote)
    assert victim.proc.poll() is not None
    assert healthy == [procs[0].url]
    assert "worker_unhealthy" in events and "reassign" in events


async def test_featsel_efs_local_equals_remote(workers) -> None:
    spec = {"name": "featsel", "params": {"n": 2000, "seed": 42}}
    cfg = AlgoConfig(N=6, G_in=2, epochs=2, ga={"memoize": True})
    local = await ALGORITHMS["efs"](spec, cfg, LocalExecutor(), seed=4)
    async with RemoteExecutor([w.url for w in workers[:2]]) as ex:
        remote = await ALGORITHMS["efs"](spec, cfg, ex, seed=4)
    _same(local, remote)
