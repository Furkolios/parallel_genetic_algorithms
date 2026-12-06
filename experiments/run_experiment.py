"""Run an experiment: methods x problems x seeds, written to results/<experiment>/.

Examples::

    python -m experiments.run_experiment --config experiments/configs/smoke.yaml --spawn-workers 4
    python -m experiments.run_experiment --config experiments/configs/e1_main.yaml --workers http://10.0.0.2:8001 http://10.0.0.3:8001

Outputs: ``runs.csv`` (one row per run, appended as runs finish), ``histories/*.json`` and ``config.yaml``.
The runner is resumable: runs already in ``runs.csv`` are skipped. Use ``--fresh`` to start over.
"""

from __future__ import annotations

import os

# One BLAS/OpenMP thread in the coordinator too, so local and remote runs compute with the same resources (D-019).
# Must be set before numpy is imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import asyncio  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from pga.algorithms import ALGORITHMS  # noqa: E402
from pga.algorithms.common import RunResult  # noqa: E402
from pga.config import ExperimentConfig, RunSpec, load_config  # noqa: E402
from pga.executors.local import LocalExecutor  # noqa: E402
from pga.executors.remote import RemoteExecutor  # noqa: E402
from pga.perf import disable_power_throttling  # noqa: E402
from pga.problems.registry import build_problem  # noqa: E402
from pga.worker.spawn import WorkerProcess, spawn_workers, stop_workers  # noqa: E402

COLUMNS = [
    "experiment", "problem", "method", "executor", "n_workers", "seed", "N", "G_in", "epochs", "mu_slow", "mu_fast",
    "best_fitness", "objective_json", "gap_pct", "evaluations", "wall_s", "compute_s", "overhead_s",
    "time_to_target_s", "config_hash",
]

log = logging.getLogger("pga.runner")


def time_to_target(spec: RunSpec, result: RunResult) -> float | None:
    """First elapsed time at which the best-so-far individual meets the problem's target (None if never)."""
    problem = build_problem(spec.problem.spec)
    for h in result.history:
        ind = problem.from_json(h["best_individual"])
        if problem.target_reached(ind, h["best_fitness"], spec.problem.target):
            return float(h["elapsed_s"])
    return None


def completed_keys(csv_path: Path) -> set[tuple]:
    """Keys of the runs already written to runs.csv (for resuming)."""
    if not csv_path.exists():
        return set()
    keys = set()
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            keys.add((row["problem"], row["method"], int(row["n_workers"]), int(row["G_in"]), int(row["epochs"]), int(row["seed"])))
    return keys


def append_row(csv_path: Path, row: dict[str, Any]) -> None:
    """Append one run to runs.csv (header written on first use)."""
    new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def make_row(exp: ExperimentConfig, spec: RunSpec, result: RunResult, ttt: float | None) -> dict[str, Any]:
    """The runs.csv row of one finished run (columns of design.md §8)."""
    p = spec.problem
    problem = build_problem(p.spec)
    return {
        "experiment": exp.name,
        "problem": p.key,
        "method": spec.method,
        "executor": spec.executor,
        "n_workers": spec.n_workers,
        "seed": spec.seed,
        "N": p.N,
        "G_in": p.G_in,
        "epochs": p.epochs,
        "mu_slow": p.mu_slow,
        "mu_fast": p.mu_fast,
        "best_fitness": repr(result.best_fitness),
        "objective_json": json.dumps(result.objective, sort_keys=True),
        "gap_pct": problem.gap_pct(result.best_fitness),
        "evaluations": result.evaluations,
        "wall_s": round(result.wall_s, 6),
        "compute_s": round(result.compute_s, 6),
        "overhead_s": round(result.overhead_s, 6),
        "time_to_target_s": "" if ttt is None else round(ttt, 6),
        "config_hash": spec.config_hash(),
    }


async def warm_up(exp: ExperimentConfig, worker_urls: list[str]) -> None:
    """Build every problem locally and on every worker before any timed run (imports, datasets, caches)."""
    seen: set[str] = set()
    for p in exp.problems:
        key = json.dumps(p.spec, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        problem = build_problem(p.spec)
        rng = np.random.default_rng(0)
        pop = [problem.to_json(problem.random_individual(rng)) for _ in range(2)]
        problem.fitness(problem.from_json(pop[0]))
        if worker_urls:
            async with RemoteExecutor(worker_urls, timeout_s=exp.request_timeout_s) as ex:
                await ex.check_health()
                await ex.warmup(p.spec, p.ga, pop)


async def execute(spec: RunSpec, exp: ExperimentConfig, worker_urls: list[str]) -> tuple[RunResult, list[dict]]:
    """Run one spec on a fresh executor; returns the result and the remote fault events."""
    algo = ALGORITHMS[spec.algorithm]
    cfg = spec.problem.algo_config(spec.method)
    if spec.executor == "local":
        return await algo(spec.problem.spec, cfg, LocalExecutor(), spec.seed), []
    needed = spec.n_workers
    if len(worker_urls) < needed:
        raise RuntimeError(f"{spec.method} on {spec.problem.key} needs {needed} workers, only {len(worker_urls)} given")
    async with RemoteExecutor(worker_urls[:needed], timeout_s=exp.request_timeout_s) as ex:
        await ex.check_health()
        result = await algo(spec.problem.spec, cfg, ex, spec.seed)
        return result, list(ex.events)


async def run_all(exp: ExperimentConfig, worker_urls: list[str], limit: int | None) -> int:
    """Run every pending run of the experiment, writing results as they finish. Returns the number of runs done."""
    out = exp.output_dir
    (out / "histories").mkdir(parents=True, exist_ok=True)
    csv_path = out / "runs.csv"
    done = completed_keys(csv_path)
    runs = exp.runs()
    todo = [r for r in runs if r.key() not in done]
    if limit is not None:
        todo = todo[:limit]
    print(f"[{exp.name}] {len(runs)} runs in total, {len(runs) - len(todo)} already done, {len(todo)} to run", flush=True)
    needs_remote = any(r.executor == "remote" for r in todo)
    if needs_remote and not worker_urls:
        raise SystemExit("remote methods requested but no workers: pass --spawn-workers N or --workers URL ...")
    if todo:
        await warm_up(exp, worker_urls if needs_remote else [])
    t_start = time.perf_counter()
    for i, spec in enumerate(todo, 1):
        result, events = await execute(spec, exp, worker_urls)
        ttt = time_to_target(spec, result)
        row = make_row(exp, spec, result, ttt)
        history = {
            "run": {k: row[k] for k in ("experiment", "problem", "method", "executor", "n_workers", "seed", "G_in", "epochs")},
            "config": spec.config_dict(),
            "history": result.history,
            "best_per_generation": result.best_per_generation,
            "best_individual": result.best_individual,
            "objective": result.objective,
            "workers_used": result.workers_used,
            "events": events,
        }
        (out / "histories" / spec.history_name()).write_text(json.dumps(history, default=str), encoding="utf-8")
        append_row(csv_path, row)
        elapsed = time.perf_counter() - t_start
        eta = elapsed / i * (len(todo) - i)
        ttt_s = "-" if ttt is None else f"{ttt:.2f}s"
        label = f"[{spec.problem.label}]" if spec.problem.label else ""
        print(
            f"  [{i}/{len(todo)}] {spec.problem.key}{label} {spec.method:<14} seed={spec.seed} "
            f"best={result.best_fitness:.6g} gap={row['gap_pct']:.3f}% wall={result.wall_s:.2f}s ttt={ttt_s} "
            f"overhead={result.overhead_s:.2f}s{' faults=' + str(len(events)) if events else ''}  (eta {eta / 60:.1f} min)",
            flush=True,
        )
    print(f"[{exp.name}] finished {len(todo)} runs in {(time.perf_counter() - t_start) / 60:.2f} min -> {csv_path}", flush=True)
    return len(todo)


def write_config_copy(exp: ExperimentConfig, args: argparse.Namespace) -> None:
    """Save the raw and resolved configuration next to the results."""
    exp.output_dir.mkdir(parents=True, exist_ok=True)
    resolved = {
        **exp.raw,
        "resolved": {
            "output_dir": str(exp.output_dir),
            "problems": [dict(p.__dict__) for p in exp.problems],
            "command": " ".join(sys.argv),
            "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
        },
    }
    with (exp.output_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False, allow_unicode=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="experiment YAML file")
    ap.add_argument("--spawn-workers", type=int, default=0, metavar="N", help="start N local workers for this run")
    ap.add_argument("--base-port", type=int, default=8001, help="first port for --spawn-workers (default 8001)")
    ap.add_argument("--workers", nargs="*", default=[], metavar="URL", help="URLs of already running workers")
    ap.add_argument("--output", default=None, help="output folder (default: results/<experiment>)")
    ap.add_argument("--fresh", action="store_true", help="delete previous results in the output folder first")
    ap.add_argument("--limit", type=int, default=None, help="run at most this many pending runs (for timing)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entry point: load the config, optionally spawn workers, run, and always stop spawned workers."""
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    disable_power_throttling()
    exp = load_config(args.config, args.output)
    if args.fresh and exp.output_dir.exists():
        shutil.rmtree(exp.output_dir)
    write_config_copy(exp, args)
    procs: list[WorkerProcess] = []
    try:
        urls = list(args.workers)
        if args.spawn_workers:
            print(f"starting {args.spawn_workers} local workers from port {args.base_port} ...", flush=True)
            procs = spawn_workers(args.spawn_workers, base_port=args.base_port, log_dir=exp.output_dir / "worker_logs")
            urls += [w.url for w in procs]
        asyncio.run(run_all(exp, urls, args.limit))
    finally:
        if procs:
            stop_workers(procs)
            print(f"stopped {len(procs)} workers", flush=True)


if __name__ == "__main__":
    main()

