"""Config loading and the resumable runner (local methods only)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from experiments.run_experiment import COLUMNS, main
from pga.config import load_config

CONFIGS = sorted((Path(__file__).parent.parent / "experiments" / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_configs_load(path: Path) -> None:
    exp = load_config(path)
    runs = exp.runs()
    assert runs
    assert len({r.key() for r in runs}) == len(runs)  # resume keys are unique
    assert len({r.history_name() for r in runs}) == len(runs)


def test_gin_sweep_keeps_total_generations() -> None:
    exp = load_config("experiments/configs/e2_gin_sweep.yaml")
    totals = {(p.key, p.G_in): p.G_in * p.epochs for p in exp.problems}
    assert {v for (k, _), v in totals.items() if k == "tsp"} == {500}
    assert sorted(g for (k, g) in totals if k == "featsel") == [1, 5, 10, 25]


def test_runner_writes_results_and_resumes(tmp_path: Path) -> None:
    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(
        """
experiment: tiny
seeds: 2
methods: [ga_slow, efs_local, island_local]
problems:
  tsp:
    spec: {name: tsp, params: {instance: berlin52}}
    N: 8
    G_in: 2
    epochs: 3
    islands: {K: 2, migrants: 1}
    target: {gap_pct: 500}
""",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    main(["--config", str(cfg), "--output", str(out)])
    rows = list(csv.DictReader((out / "runs.csv").read_text(encoding="utf-8").splitlines()))
    assert len(rows) == 6
    assert list(rows[0].keys()) == COLUMNS
    assert all(r["time_to_target_s"] != "" for r in rows)  # 500 % gap is reached at once
    hist = json.loads((out / "histories" / "tsp_efs_local_0.json").read_text(encoding="utf-8"))
    assert len(hist["history"]) == 3 and len(hist["best_per_generation"]) == 6
    assert (out / "config.yaml").exists()
    main(["--config", str(cfg), "--output", str(out)])  # resume: nothing new
    assert len(list(csv.DictReader((out / "runs.csv").read_text(encoding="utf-8").splitlines()))) == 6
