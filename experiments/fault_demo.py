"""E4: fault-tolerance demo. Kill one worker while an EFS remote run is in flight, then show that the run completes
with a result identical to the local reference.

    python -m experiments.fault_demo                      # featsel, E1 settings, 2 spawned workers
    python -m experiments.fault_demo --problem tsp --kill-epoch 5

Writes the log to results/e4_fault_demo.log (and prints it).
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import asyncio  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

from pga.algorithms import ALGORITHMS  # noqa: E402
from pga.config import load_config  # noqa: E402
from pga.executors.local import LocalExecutor  # noqa: E402
from pga.executors.remote import RemoteExecutor  # noqa: E402
from pga.perf import disable_power_throttling  # noqa: E402
from pga.worker.spawn import WorkerProcess, spawn_workers, stop_workers  # noqa: E402

LOG = logging.getLogger("pga.fault_demo")


class DemoExecutor(RemoteExecutor):
    """RemoteExecutor that logs each epoch and kills a worker process during one epoch."""

    def __init__(self, urls: list[str], victim: WorkerProcess, kill_epoch: int, kill_delay_s: float, **kw) -> None:
        super().__init__(urls, **kw)
        self.victim, self.kill_epoch, self.kill_delay_s = victim, kill_epoch, kill_delay_s
        self.epoch = 0

    def _kill(self) -> None:
        LOG.warning(">>> KILLING worker %s (pid %d) while epoch %d requests are in flight", self.victim.url,
                    self.victim.proc.pid, self.epoch)
        self.victim.kill()

    async def evolve_many(self, spec, ga, tasks):
        self.epoch += 1
        if self.epoch == self.kill_epoch:
            asyncio.get_running_loop().call_later(self.kill_delay_s, self._kill)
        t0 = time.perf_counter()
        results = await super().evolve_many(spec, ga, tasks)
        lanes = ", ".join(f"{r.lane_id}->{r.worker} rtt={r.rtt_seconds:.2f}s" for r in results)
        LOG.info("epoch %2d done in %.2fs: %s | healthy=%d", self.epoch, time.perf_counter() - t0, lanes, len(self.healthy))
        return results


async def demo(args: argparse.Namespace, procs: list[WorkerProcess]) -> bool:
    exp = load_config(args.config)
    pcfg = next(p for p in exp.problems if p.key == args.problem)
    cfg = pcfg.algo_config("efs_remote")
    LOG.info("problem=%s N=%d G_in=%d epochs=%d seed=%d workers=%s", pcfg.key, cfg.N, cfg.G_in, cfg.epochs, args.seed,
             [w.url for w in procs])
    LOG.info("plan: kill %s %.1fs into epoch %d", procs[-1].url, args.kill_delay, args.kill_epoch)
    async with DemoExecutor([w.url for w in procs], procs[-1], args.kill_epoch, args.kill_delay) as ex:
        await ex.check_health()
        remote = await ALGORITHMS["efs"](pcfg.spec, cfg, ex, args.seed)
        for ev in ex.events:
            LOG.info("fault event: %s", ev)
    LOG.info("remote run finished: best fitness %r, wall %.2fs, objective %s", remote.best_fitness, remote.wall_s, remote.objective)
    LOG.info("running the local reference (same seed) ...")
    local = await ALGORITHMS["efs"](pcfg.spec, cfg, LocalExecutor(), args.seed)
    LOG.info("local  run finished: best fitness %r, wall %.2fs", local.best_fitness, local.wall_s)
    same = (
        local.best_fitness == remote.best_fitness
        and local.best_individual == remote.best_individual
        and local.best_per_generation == remote.best_per_generation
    )
    LOG.info("victim exit code: %s; identical final result (fitness, individual, per-generation curve): %s",
             procs[-1].proc.poll(), "YES" if same else "NO")
    return same


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="experiments/configs/e1_main.yaml")
    ap.add_argument("--problem", default="featsel")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kill-epoch", type=int, default=3)
    ap.add_argument("--kill-delay", type=float, default=0.5, help="seconds after the epoch's requests are sent")
    ap.add_argument("--base-port", type=int, default=8201)
    ap.add_argument("--log", default="results/e4_fault_demo.log")
    args = ap.parse_args(argv)
    disable_power_throttling()
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s.%(msecs)03d %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
    handlers = [logging.FileHandler(args.log, mode="w", encoding="utf-8"), logging.StreamHandler()]
    for h in handlers:
        h.setFormatter(fmt)
    logging.basicConfig(level=logging.INFO, handlers=handlers)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    LOG.info("E4 fault-tolerance demo, %s", datetime.now().isoformat(timespec="seconds"))
    procs = spawn_workers(2, base_port=args.base_port)
    try:
        ok = asyncio.run(demo(args, procs))
    finally:
        stop_workers(procs)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
