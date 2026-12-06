"""Experiment configuration: YAML file -> resolved per-problem settings -> the list of runs to execute.

YAML layout (see ``experiments/configs/*.yaml``)::

    experiment: smoke            # name, also the default output folder results/<experiment>
    kind: main                   # main | gin_sweep | scaling (tells analyze.py which tables/figures to make)
    seeds: 2                     # R (seeds 0..R-1) or an explicit list
    methods: [ga_slow, ga_fast, efs_local, efs_remote, island_local, island_remote]
    ga: {tournament_k: 3, crossover_rate: 0.9, elitism: 1}
    problems:
      tsp:
        spec: {name: tsp, params: {instance: berlin52}}
        N: 50
        G_in: 10
        epochs: 50               # or `generations: 500` (then epochs = generations / G_in)
        mu_slow: 0.1
        mu_fast: 0.9
        islands: {K: 4, mu: 0.1, migrants: 2}
        target: {gap_pct: 10}
    variants:                    # optional; each entry overrides problem settings and yields its own runs
      - {label: gin5, G_in: 5}
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from pga.algorithms.common import AlgoConfig

# method -> (algorithm, executor kind)
METHODS: dict[str, tuple[str, str]] = {
    "ga_slow": ("standard", "local"),
    "ga_fast": ("standard", "local"),
    "efs_local": ("efs", "local"),
    "efs_remote": ("efs", "remote"),
    "island_local": ("island", "local"),
    "island_remote": ("island", "remote"),
}
EFS_REMOTE_WORKERS = 2


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass
class ProblemConfig:
    """Resolved settings of one problem (after merging global GA params and a variant)."""

    key: str
    spec: dict[str, Any]
    N: int
    G_in: int
    epochs: int
    mu_slow: float
    mu_fast: float
    islands: int
    mu_island: float
    migrants: int
    ga: dict[str, Any]
    target: dict[str, Any]
    seeds: list[int]
    label: str = ""
    methods: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, key: str, d: dict[str, Any], global_ga: dict[str, Any], seeds: list[int], methods: list[str]) -> "ProblemConfig":
        G_in = int(d.get("G_in", 10))
        if "generations" in d:
            total = int(d["generations"])
            if total % G_in:
                raise ValueError(f"{key}: generations {total} is not divisible by G_in {G_in}")
            epochs = total // G_in
        else:
            epochs = int(d.get("epochs", 10))
        isl = d.get("islands", {}) or {}
        mu_slow = float(d.get("mu_slow", 0.1))
        return cls(
            key=key,
            spec=d.get("spec", {"name": key, "params": {}}),
            N=int(d.get("N", 50)),
            G_in=G_in,
            epochs=epochs,
            mu_slow=mu_slow,
            mu_fast=float(d.get("mu_fast", 0.9)),
            islands=int(isl.get("K", 4)),
            mu_island=float(isl.get("mu", mu_slow)),
            migrants=int(isl.get("migrants", 2)),
            ga=deep_merge(global_ga, d.get("ga", {}) or {}),
            target=dict(d.get("target", {}) or {}),
            seeds=_seed_list(d.get("seeds", seeds)),
            label=str(d.get("label", "")),
            methods=list(d.get("methods", methods)),
        )

    def algo_config(self, method: str) -> AlgoConfig:
        rate = {"ga_slow": self.mu_slow, "ga_fast": self.mu_fast}.get(method)
        return AlgoConfig(
            N=self.N,
            G_in=self.G_in,
            epochs=self.epochs,
            mu_slow=self.mu_slow,
            mu_fast=self.mu_fast,
            ga=dict(self.ga),
            mutation_rate=rate,
            islands=self.islands,
            mu_island=self.mu_island,
            migrants=self.migrants,
        )

    def n_workers(self, method: str) -> int:
        algorithm, kind = METHODS[method]
        if kind == "local":
            return 1
        return EFS_REMOTE_WORKERS if algorithm == "efs" else self.islands


@dataclass
class RunSpec:
    """One run: a problem configuration, a method and a seed."""

    problem: ProblemConfig
    method: str
    seed: int

    @property
    def algorithm(self) -> str:
        return METHODS[self.method][0]

    @property
    def executor(self) -> str:
        return METHODS[self.method][1]

    @property
    def n_workers(self) -> int:
        return self.problem.n_workers(self.method)

    def key(self) -> tuple:
        """Identity used to skip runs already present in runs.csv (resume)."""
        p = self.problem
        return (p.key, self.method, self.n_workers, p.G_in, p.epochs, self.seed)

    def config_dict(self) -> dict[str, Any]:
        p = self.problem
        return {
            "problem": p.spec,
            "method": self.method,
            "algo": self.problem.algo_config(self.method).__dict__,
            "n_workers": self.n_workers,
            "target": p.target,
        }

    def config_hash(self) -> str:
        blob = json.dumps(self.config_dict(), sort_keys=True, default=str)
        return hashlib.sha1(blob.encode()).hexdigest()[:10]

    def history_name(self) -> str:
        label = f"_{self.problem.label}" if self.problem.label else ""
        return f"{self.problem.key}_{self.method}{label}_{self.seed}.json"


@dataclass
class ExperimentConfig:
    name: str
    kind: str
    raw: dict[str, Any]
    problems: list[ProblemConfig]
    output_dir: Path
    request_timeout_s: float

    def runs(self) -> list[RunSpec]:
        """All runs, ordered problem -> variant -> seed -> method (methods interleaved per seed)."""
        out: list[RunSpec] = []
        for p in self.problems:
            for seed in p.seeds:
                for m in p.methods:
                    out.append(RunSpec(p, m, seed))
        return out


def _seed_list(seeds: Any) -> list[int]:
    if isinstance(seeds, int):
        return list(range(seeds))
    return [int(s) for s in seeds]


def load_config(path: str | Path, output_dir: str | Path | None = None) -> ExperimentConfig:
    """Read a YAML experiment file and expand problems x variants."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    name = raw.get("experiment", Path(path).stem)
    seeds = _seed_list(raw.get("seeds", 1))
    methods = list(raw.get("methods", list(METHODS)))
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise ValueError(f"unknown methods {unknown}; available: {list(METHODS)}")
    global_ga = raw.get("ga", {}) or {}
    variants = raw.get("variants") or [{}]
    problems: list[ProblemConfig] = []
    for key, pdict in (raw.get("problems") or {}).items():
        for var in variants:
            if "problems" in var and key not in var["problems"]:
                continue
            over = {k: v for k, v in var.items() if k != "problems"}
            problems.append(ProblemConfig.from_dict(key, deep_merge(pdict, over), global_ga, seeds, methods))
    out = Path(output_dir or raw.get("output_dir") or f"results/{name}")
    return ExperimentConfig(
        name=name,
        kind=str(raw.get("kind", "main")),
        raw=raw,
        problems=problems,
        output_dir=out,
        request_timeout_s=float(raw.get("request_timeout_s", 120.0)),
    )
