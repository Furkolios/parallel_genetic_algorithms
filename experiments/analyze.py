"""Turn runs.csv files into Markdown tables, figures and results/summary.md.

    python -m experiments.analyze --results results/e1_main results/e2_gin_sweep results/e3_scaling --out results
    python -m experiments.analyze --results results/smoke --out results/smoke/analysis

Each results folder's ``config.yaml`` says which kind of experiment it holds (main | gin_sweep | scaling); the analysis
for that kind is applied. Every number comes from the runs.csv / history files; nothing is typed in by hand.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

# --- style (dataviz reference palette: fixed categorical order, recessive grid, text in text inks) -----------------
METHOD_ORDER = ["ga_slow", "ga_fast", "efs_local", "efs_remote", "island_local", "island_remote"]
COLORS = {
    "ga_slow": "#257de0",
    "ga_fast": "#f47230",
    "efs_local": "#00b894",
    "efs_remote": "#f2a600",
    "island_local": "#ee7fac",
    "island_remote": "#008a17",
}
MARKERS = {"ga_slow": "o", "ga_fast": "s", "efs_local": "^", "efs_remote": "D", "island_local": "v", "island_remote": "P"}
LABELS = {
    "ga_slow": "GA μ=slow",
    "ga_fast": "GA μ=fast",
    "efs_local": "EFS local",
    "efs_remote": "EFS remote (2 workers)",
    "island_local": "Island local",
    "island_remote": "Island remote (K workers)",
}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "legend.labelcolor": INK,
        "lines.linewidth": 2.0,
    }
)

PROBLEM_TITLES = {"tsp": "TSP (berlin52)", "linreg": "Linear-regression weights", "featsel": "Feature selection"}


# --- loading -----------------------------------------------------------------------------------------------------
def load_results(folder: Path) -> tuple[str, pd.DataFrame, dict[tuple, dict]]:
    """Read runs.csv (objective columns expanded), the experiment kind and all history files of a results folder."""
    cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    df = pd.read_csv(folder / "runs.csv")
    df["best_fitness"] = df["best_fitness"].astype(float)
    objs = df["objective_json"].apply(json.loads)
    for key in sorted({k for o in objs for k in o}):
        df[f"obj_{key}"] = objs.apply(lambda o, k=key: o.get(k))
    histories: dict[tuple, dict] = {}
    for path in (folder / "histories").glob("*.json"):
        h = json.loads(path.read_text(encoding="utf-8"))
        r = h["run"]
        histories[(r["problem"], r["method"], int(r["n_workers"]), int(r["G_in"]), int(r["epochs"]), int(r["seed"]))] = h
    return str(cfg.get("kind", "main")), df, histories


def hist_of(row: pd.Series, histories: dict[tuple, dict]) -> dict | None:
    """History file of one runs.csv row (None if missing)."""
    key = (row["problem"], row["method"], int(row["n_workers"]), int(row["G_in"]), int(row["epochs"]), int(row["seed"]))
    return histories.get(key)


# --- formatting --------------------------------------------------------------------------------------------------
def _decimals(value: float, digits: int) -> int:
    """Decimals that show ``digits`` significant digits of ``value`` (fixed notation, at most 6)."""
    if value == 0 or not np.isfinite(value):
        return 0
    return int(min(6, max(0, digits - 1 - np.floor(np.log10(abs(value))))))


def pm(series: pd.Series, digits: int = 4) -> str:
    """'mean ± std' in fixed notation, both with the same number of decimals."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return "–"
    mean = float(s.mean())
    if np.all(s.to_numpy() == np.round(s.to_numpy())) and abs(mean) >= 10:  # counts (evaluations, ...)
        d = 0 if mean == round(mean) else 1
        return f"{mean:.{d}f}" if len(s) == 1 else f"{mean:.{d}f} ± {float(s.std(ddof=1)):.{d}f}"
    d = _decimals(mean, digits)
    if len(s) == 1:
        return f"{mean:.{d}f}"
    std = float(s.std(ddof=1))
    if 0 < std < 10 ** (-d):  # keep at least one significant digit of the spread
        d = min(6, _decimals(std, 1))
    return f"{mean:.{d}f} ± {std:.{d}f}"


def md_table(header: list[str], rows: list[list[Any]]) -> str:
    """A Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def methods_in(df: pd.DataFrame) -> list[str]:
    """Methods present, in the fixed display order."""
    present = list(dict.fromkeys(df["method"]))
    return [m for m in METHOD_ORDER if m in present] + [m for m in present if m not in METHOD_ORDER]


def efs_reference(methods: list[str]) -> str | None:
    """The EFS method the baselines are tested against (remote if present)."""
    return "efs_remote" if "efs_remote" in methods else ("efs_local" if "efs_local" in methods else None)


def mwu_p(a: pd.Series, b: pd.Series) -> float | None:
    """Two-sided Mann-Whitney U p-value (None with fewer than 2 runs per side)."""
    a, b = a.dropna().to_numpy(), b.dropna().to_numpy()
    if len(a) < 2 or len(b) < 2:
        return None
    if np.array_equal(np.sort(a), np.sort(b)):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def fmt_p(p: float | None) -> str:
    """p-value with a star when significant at 0.05."""
    if p is None:
        return "–"
    star = " *" if p < 0.05 else ""
    return f"{p:.3g}{star}"


# --- main comparison (E1 / smoke) --------------------------------------------------------------------------------
OBJECTIVE_COLUMNS = {
    "tsp": [("obj_tour_length", "tour length", 5)],
    "linreg": [("obj_mse", "MSE", 4), ("obj_w_dist_ols", "‖w − w_ols‖", 3)],
    "featsel": [
        ("obj_accuracy", "CV accuracy", 4),
        ("obj_n_selected", "# features", 3),
        ("obj_recall_relevant", "recall (relevant)", 3),
        ("obj_precision_relevant", "precision (relevant)", 3),
    ],
}


def accuracy_table(df: pd.DataFrame, problem: str) -> str:
    """Accuracy table of one problem: fitness, objective metrics, gap and MWU vs EFS."""
    sub = df[df["problem"] == problem]
    methods = methods_in(sub)
    ref = efs_reference(methods)
    cols = [c for c in OBJECTIVE_COLUMNS.get(problem, []) if c[0] in sub]
    header = ["method", "runs", "best fitness"] + [c[1] for c in cols] + ["gap %", f"MWU p vs {ref or 'EFS'}"]
    rows = []
    for m in methods:
        g = sub[sub["method"] == m]
        p = None
        if ref and m != ref and {m, ref} != {"efs_local", "efs_remote"}:
            p = mwu_p(g["best_fitness"], sub[sub["method"] == ref]["best_fitness"])
        rows.append(
            [LABELS.get(m, m), len(g), pm(g["best_fitness"], 5)]
            + [pm(g[c], d) for c, _, d in cols]
            + [pm(g["gap_pct"], 3), "(reference)" if m == ref else fmt_p(p)]
        )
    return md_table(header, rows)


def speed_table(df: pd.DataFrame, problem: str) -> str:
    """Speed table of one problem: wall time, time-to-target, evaluations, compute, overhead, speedup."""
    sub = df[df["problem"] == problem]
    methods = methods_in(sub)
    base = sub[sub["method"] == "ga_slow"]["wall_s"].mean() if "ga_slow" in methods else np.nan
    header = ["method", "executor", "workers", "wall s", "time-to-target s", "reached", "evaluations", "worker compute s",
              "overhead s", "speedup vs GA μ=slow"]
    rows = []
    for m in methods:
        g = sub[sub["method"] == m]
        ttt = pd.to_numeric(g["time_to_target_s"], errors="coerce")
        speed = base / g["wall_s"].mean() if np.isfinite(base) else np.nan
        rows.append(
            [
                LABELS.get(m, m),
                g["executor"].iloc[0],
                int(g["n_workers"].iloc[0]),
                pm(g["wall_s"], 3),
                pm(ttt, 3),
                f"{int(ttt.notna().sum())}/{len(g)}",
                pm(g["evaluations"], 5),
                pm(g["compute_s"], 3),
                pm(g["overhead_s"], 2),
                "–" if not np.isfinite(speed) else f"{speed:.2f}×",
            ]
        )
    return md_table(header, rows)


def to_display(problem: str, fitness: np.ndarray) -> np.ndarray:
    """Fitness -> the natural objective for plots (tour length, MSE, or the featsel fitness itself)."""
    return -fitness if problem in ("tsp", "linreg") else fitness


Y_LABEL = {"tsp": "best tour length", "linreg": "best MSE (log scale)", "featsel": "best fitness"}


def style_axis(ax: plt.Axes, problem: str) -> None:
    """Y scale and label for a problem."""
    if problem == "linreg":
        ax.set_yscale("log")
    ax.set_ylabel(Y_LABEL.get(problem, "best fitness"))


def plot_convergence_generation(df: pd.DataFrame, hists: dict, problem: str, out: Path) -> Path:
    """Mean best-so-far objective against generation, one line per algorithm."""
    sub = df[df["problem"] == problem]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for m in methods_in(sub):
        if m == "efs_local" and "efs_remote" in set(sub["method"]):
            continue  # identical to efs_remote by construction (D-010)
        if m == "island_local" and "island_remote" in set(sub["method"]):
            continue
        curves = [np.asarray(h["best_per_generation"]) for _, r in sub[sub["method"] == m].iterrows() if (h := hist_of(r, hists))]
        if not curves:
            continue
        y = to_display(problem, np.mean(np.vstack(curves), axis=0))
        x = np.arange(1, len(y) + 1)
        label = LABELS.get(m, m).replace(" remote (2 workers)", "").replace(" remote (K workers)", "")
        local_twin = m.replace("_remote", "_local")
        label += " (local = remote)" if m.endswith("_remote") and local_twin in set(sub["method"]) else ""
        ax.plot(x, y, color=COLORS.get(m), label=label, marker=MARKERS.get(m), markevery=max(1, len(x) // 8), markersize=5)
    if problem == "tsp":
        ax.axhline(7542, color=INK2, linewidth=1, linestyle=":")
        ax.annotate("optimum 7542", (1, 7542), xytext=(4, 4), textcoords="offset points", color=INK2, fontsize=8)
    style_axis(ax, problem)
    ax.set_xlabel("generation")
    ax.set_title(f"{PROBLEM_TITLES.get(problem, problem)}: convergence by generation (mean of {sub['seed'].nunique()} seeds)")
    ax.legend(fontsize=8)
    path = out / f"convergence_generation_{problem}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_convergence_time(df: pd.DataFrame, hists: dict, problem: str, out: Path) -> Path:
    """Median best-so-far objective against wall time, one line per method."""
    sub = df[df["problem"] == problem]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    t_max = float(sub["wall_s"].max())
    grid = np.linspace(0, t_max, 300)
    for m in methods_in(sub):
        runs, starts = [], []
        for _, r in sub[sub["method"] == m].iterrows():
            h = hist_of(r, hists)
            if not h:
                continue
            t = np.array([e["elapsed_s"] for e in h["history"]])
            f = np.array([e["best_fitness"] for e in h["history"]])
            idx = np.searchsorted(t, grid, side="right") - 1
            vals = np.where(idx >= 0, f[np.clip(idx, 0, None)], np.nan)  # step function, carried after the run ends
            runs.append(vals)
            starts.append(t[0])
        if not runs:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            y = to_display(problem, np.nanmedian(np.vstack(runs), axis=0))
        y[grid < max(starts)] = np.nan  # start once every run has its first point, so the median is over all runs
        ax.plot(grid, y, color=COLORS.get(m), label=LABELS.get(m, m), marker=MARKERS.get(m), markevery=30, markersize=5)
    style_axis(ax, problem)
    ax.set_xlabel("wall-clock time (s)")
    ax.set_title(f"{PROBLEM_TITLES.get(problem, problem)}: convergence by wall time (median of {sub['seed'].nunique()} seeds)")
    ax.legend(fontsize=8)
    path = out / f"convergence_time_{problem}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_boxplot(df: pd.DataFrame, problem: str, out: Path) -> Path:
    """Final result of every run, per method."""
    sub = df[df["problem"] == problem]
    methods = methods_in(sub)
    data = [to_display(problem, sub[sub["method"] == m]["best_fitness"].to_numpy()) for m in methods]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops={"color": INK, "linewidth": 1.5})
    for patch, m in zip(bp["boxes"], methods):
        patch.set_facecolor(COLORS.get(m, "#999999"))
        patch.set_alpha(0.85)
        patch.set_edgecolor("white")
    for i, (vals, m) in enumerate(zip(data, methods), 1):
        jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else [0.0]
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=12, color=INK, alpha=0.6, zorder=3, linewidths=0)
    ax.set_xticks(range(1, len(methods) + 1), [LABELS.get(m, m).replace(" (", "\n(") for m in methods], fontsize=7)
    style_axis(ax, problem)
    ax.set_ylabel(Y_LABEL[problem].replace("best", "final"))
    ax.set_title(f"{PROBLEM_TITLES.get(problem, problem)}: final result per run ({sub['seed'].nunique()} seeds)")
    path = out / f"boxplot_{problem}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_time_breakdown(df: pd.DataFrame, out: Path, name: str = "time_breakdown.png") -> Path:
    """Stacked bars: wall time minus critical-path overhead, plus overhead, per method and problem."""
    problems = list(dict.fromkeys(df["problem"]))
    fig, axes = plt.subplots(1, len(problems), figsize=(3.6 * len(problems) + 1.2, 3.4), squeeze=False, sharey=True)
    for col, (ax, problem) in enumerate(zip(axes[0], problems)):
        sub = df[df["problem"] == problem]
        methods = methods_in(sub)
        wall = np.array([sub[sub["method"] == m]["wall_s"].mean() for m in methods])
        over = np.array([sub[sub["method"] == m]["overhead_s"].mean() for m in methods])
        y = np.arange(len(methods))
        ax.barh(y, wall - over, color="#257de0", height=0.6, edgecolor="white", linewidth=1.5, label="compute + coordinator")
        ax.barh(y, over, left=wall - over, color="#f47230", height=0.6, edgecolor="white", linewidth=1.5,
                label="communication overhead")
        for yi, w in zip(y, wall):
            ax.annotate(f"{w:.2f}s", (w, yi), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7, color=INK)
        if col == 0:
            ax.set_yticks(y, [LABELS.get(m, m) for m in methods], fontsize=7)
            ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.set_xlabel("mean wall time per run (s)")
        ax.set_title(PROBLEM_TITLES.get(problem, problem))
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, wall.max() * 1.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("Wall time split: critical-path overhead vs the rest", color=INK, fontsize=10, y=1.12)
    fig.tight_layout()
    path = out / name
    fig.savefig(path)
    plt.close(fig)
    return path


def analyze_main(df: pd.DataFrame, hists: dict, figs: Path, tables: Path, prefix: str) -> tuple[str, list[Path]]:
    """Tables and figures of a main-comparison experiment (E1 / smoke)."""
    parts, paths = [], []
    for problem in dict.fromkeys(df["problem"]):
        acc, spd = accuracy_table(df, problem), speed_table(df, problem)
        (tables / f"{prefix}accuracy_{problem}.md").write_text(acc + "\n", encoding="utf-8")
        (tables / f"{prefix}speed_{problem}.md").write_text(spd + "\n", encoding="utf-8")
        sub = df[df["problem"] == problem].iloc[0]
        parts.append(
            f"### {PROBLEM_TITLES.get(problem, problem)}\n\n"
            f"N = {sub['N']}, G_in = {sub['G_in']}, epochs = {sub['epochs']} "
            f"({sub['G_in'] * sub['epochs']} generations), seeds = {df[df['problem'] == problem]['seed'].nunique()}.\n\n"
            f"**Accuracy**\n\n{acc}\n\n**Speed**\n\n{spd}\n"
        )
        paths += [
            plot_convergence_generation(df, hists, problem, figs),
            plot_convergence_time(df, hists, problem, figs),
            plot_boxplot(df, problem, figs),
        ]
    paths.append(plot_time_breakdown(df, figs))
    return "\n".join(parts), paths


# --- E2: G_in sweep ----------------------------------------------------------------------------------------------
def analyze_gin(df: pd.DataFrame, figs: Path, tables: Path) -> tuple[str, list[Path]]:
    """Table and figure of the G_in sweep (E2)."""
    parts = []
    problems = list(dict.fromkeys(df["problem"]))
    fig, axes = plt.subplots(len(problems), 2, figsize=(9.0, 3.2 * len(problems)), squeeze=False)
    for row, problem in enumerate(problems):
        sub = df[df["problem"] == problem]
        gins = sorted(sub["G_in"].unique())
        rows = []
        walls, overs, gaps, gap_sd = [], [], [], []
        for g in gins:
            s = sub[sub["G_in"] == g]
            ttt = pd.to_numeric(s["time_to_target_s"], errors="coerce")
            share = (s["overhead_s"] / s["wall_s"] * 100).mean()
            rows.append(
                [g, int(s["epochs"].iloc[0]), len(s), pm(s["wall_s"], 3), pm(s["overhead_s"], 2), f"{share:.1f} %",
                 pm(s["compute_s"], 3), pm(s["gap_pct"], 3), pm(ttt, 3), f"{int(ttt.notna().sum())}/{len(s)}"]
            )
            walls.append(s["wall_s"].mean())
            overs.append(s["overhead_s"].mean())
            gaps.append(s["gap_pct"].mean())
            gap_sd.append(s["gap_pct"].std(ddof=1) if len(s) > 1 else 0.0)
        table = md_table(
            ["G_in", "epochs", "runs", "wall s", "overhead s", "overhead share", "worker compute s", "final gap %",
             "time-to-target s (epoch resolution)", "reached"],
            rows,
        )
        (tables / f"e2_gin_sweep_{problem}.md").write_text(table + "\n", encoding="utf-8")
        parts.append(
            f"### {PROBLEM_TITLES.get(problem, problem)} (EFS remote, {int(sub['G_in'].iloc[0] * sub['epochs'].iloc[0])} generations)\n\n"
            f"{table}\n\nTime-to-target is measured at epoch boundaries, so its resolution is G_in generations: compare it "
            "across G_in with care (D-022).\n"
        )
        x = np.arange(len(gins))
        walls, overs = np.array(walls), np.array(overs)
        ax = axes[row][0]
        ax.bar(x, walls - overs, color="#257de0", width=0.6, edgecolor="white", linewidth=1.5, label="compute + coordinator")
        ax.bar(x, overs, bottom=walls - overs, color="#f47230", width=0.6, edgecolor="white", linewidth=1.5,
               label="communication overhead")
        ax.set_xticks(x, [str(g) for g in gins])
        ax.set_xlabel("G_in (generations per request)")
        ax.set_ylabel("mean wall time (s)")
        ax.set_title(f"{PROBLEM_TITLES.get(problem, problem)}: time")
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        if row == 0:
            ax.legend(fontsize=7)
        ax = axes[row][1]
        ax.errorbar(gins, gaps, yerr=gap_sd, color="#00b894", marker="o", markersize=6, capsize=3, linewidth=2)
        ax.set_xscale("log")
        ax.set_xticks(gins, [str(g) for g in gins])
        ax.set_xlabel("G_in (log scale)")
        ax.set_ylabel("final gap % (mean ± std)")
        ax.set_title(f"{PROBLEM_TITLES.get(problem, problem)}: accuracy")
    fig.tight_layout()
    path = figs / "gin_sweep.png"
    fig.savefig(path)
    plt.close(fig)
    return "\n".join(parts), [path]


# --- E3: scaling -------------------------------------------------------------------------------------------------
def amdahl(n: np.ndarray, f: float) -> np.ndarray:
    """Amdahl's law: speedup on n workers with serial fraction f."""
    return 1.0 / (f + (1.0 - f) / n)


def analyze_scaling(df: pd.DataFrame, figs: Path, tables: Path) -> tuple[str, list[Path]]:
    """Table and figure of the worker-scaling experiment (E3), with an Amdahl fit.

    K islands keep K elites, so K islands evaluate fewer children per generation than one island (D-022). Speedup is
    therefore reported twice: raw wall time, and work-normalized (wall time per evaluation). The Amdahl fit uses the
    work-normalized speedup.
    """
    parts, paths = [], []
    for problem in dict.fromkeys(df["problem"]):
        sub = df[df["problem"] == problem]
        ks = sorted(sub["n_workers"].unique())
        walls = np.array([sub[sub["n_workers"] == k]["wall_s"].mean() for k in ks])
        evals = np.array([sub[sub["n_workers"] == k]["evaluations"].mean() for k in ks])
        computes = np.array([sub[sub["n_workers"] == k]["compute_s"].mean() for k in ks])
        overs = np.array([sub[sub["n_workers"] == k]["overhead_s"].mean() for k in ks])
        per_eval = walls / evals
        speed_raw = walls[0] / walls
        speed = per_eval[0] / per_eval  # work-normalized
        try:
            (f_serial,), _ = curve_fit(amdahl, np.array(ks, float), speed, p0=[0.1], bounds=(0.0, 1.0))
        except (RuntimeError, ValueError):
            f_serial = float("nan")
        rows = []
        for k, sr, s in zip(ks, speed_raw, speed):
            g = sub[sub["n_workers"] == k]
            rows.append([k, 2 * int(g["N"].iloc[0]) // k, len(g), pm(g["wall_s"], 3), pm(g["evaluations"], 4),
                         pm(g["wall_s"] / g["evaluations"] * 1000, 3), pm(g["overhead_s"], 2), pm(g["compute_s"], 3),
                         f"{sr:.2f}×", f"{s:.2f}×", f"{s / k * 100:.0f} %",
                         f"{amdahl(np.array([k]), f_serial)[0]:.2f}×", pm(g["gap_pct"], 3)])
        table = md_table(["K = workers", "island size", "runs", "wall s", "evaluations", "ms / evaluation", "overhead s",
                          "worker compute s", "raw speedup", "speedup per evaluation", "efficiency (per eval.)",
                          "Amdahl fit", "final gap %"], rows)
        (tables / f"e3_scaling_{problem}.md").write_text(table + "\n", encoding="utf-8")
        parts.append(
            f"### {PROBLEM_TITLES.get(problem, problem)} (island model, K = W)\n\n{table}\n\n"
            "Raw speedup = T(K=1) / T(K). Because each island keeps its own elite, K islands evaluate fewer children per "
            "generation (2N − K instead of 2N − 1, plus memoization differences), so the work-normalized speedup "
            "(T/evaluations at K=1) / (T/evaluations at K) is the fair one (D-022). Least-squares Amdahl fit on it, "
            f"S(n) = 1 / (f + (1 − f)/n): serial fraction f = {f_serial:.3f}.\n\n"
            f"Where the loss comes from: summed worker compute grows from {computes[0]:.1f} s (K = {ks[0]}) to "
            f"{computes[-1]:.1f} s (K = {ks[-1]}), i.e. {computes[-1] / evals[-1] * 1000:.1f} vs "
            f"{computes[0] / evals[0] * 1000:.1f} ms of worker CPU per evaluation, while the communication overhead stays at "
            f"most {max(overs):.3f} s per run. So the fitted f is mostly per-core slowdown when more cores are busy on one "
            "machine (shared turbo budget, hybrid performance/efficiency cores), not a serial part of the algorithm.\n"
        )
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
        ax = axes[0]
        ax.plot(ks, walls, color="#257de0", marker="o", markersize=6, label="measured")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("workers = islands (K)")
        ax.set_ylabel("mean wall time (s)")
        ax.set_title("Wall time")
        ax = axes[1]
        dense = np.linspace(1, max(ks), 100)
        ax.plot(ks, ks, color=INK2, linestyle=":", linewidth=1.2, label="ideal (linear)")
        if np.isfinite(f_serial):
            ax.plot(dense, amdahl(dense, f_serial), color="#f47230", linestyle="--", linewidth=1.5,
                    label=f"Amdahl fit, f = {f_serial:.3f}")
        ax.plot(ks, speed_raw, color="#00b894", marker="s", markersize=6, linewidth=1.5, label="measured, raw wall time")
        ax.plot(ks, speed, color="#257de0", marker="o", markersize=6, label="measured, per evaluation")
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("workers = islands (K)")
        ax.set_ylabel("speedup vs K = 1")
        ax.set_title("Speedup")
        ax.legend(fontsize=8)
        fig.suptitle(f"{PROBLEM_TITLES.get(problem, problem)}: worker scaling", color=INK, fontsize=10)
        fig.tight_layout()
        path = figs / ("scaling.png" if problem == "featsel" else f"scaling_{problem}.png")
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)
    return "\n".join(parts), paths


# --- driver ------------------------------------------------------------------------------------------------------
SECTION_TITLES = {
    "main": "Main comparison (accuracy and speed)",
    "gin_sweep": "E2: G_in sweep (communication granularity)",
    "scaling": "E3: worker scaling (island model)",
}


def main(argv: list[str] | None = None) -> None:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True, help="results folders (each with runs.csv and config.yaml)")
    ap.add_argument("--out", default="results", help="where figures/, tables/ and summary.md go (default: results)")
    ap.add_argument("--fault-log", default=None, help="E4 log to quote in the summary (default: <out>/e4_fault_demo.log)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    figs, tables = out / "figures", out / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    sections, all_figs = [], []
    for folder in map(Path, args.results):
        kind, df, hists = load_results(folder)
        name = folder.name
        if kind == "main":
            text, paths = analyze_main(df, hists, figs, tables, prefix="" if name.startswith("e1") else f"{name}_")
        elif kind == "gin_sweep":
            text, paths = analyze_gin(df, figs, tables)
        elif kind == "scaling":
            text, paths = analyze_scaling(df, figs, tables)
        else:
            raise SystemExit(f"unknown experiment kind {kind!r} in {folder}")
        sections.append(f"## {SECTION_TITLES[kind]}: `{folder.as_posix()}` ({len(df)} runs)\n\n{text}")
        all_figs += paths
    fault_log = Path(args.fault_log) if args.fault_log else out / "e4_fault_demo.log"
    if fault_log.exists():
        sections.append(f"## E4: fault-tolerance demo\n\nFrom `{fault_log.as_posix()}`:\n\n```\n{fault_log.read_text(encoding='utf-8').strip()}\n```\n")
    notes = (
        "Notes: mean ± sample std over seeds. `gap %` = (f_ref − f)/|f_ref|: TSP vs the optimum 7542, linreg vs the OLS MSE, "
        "featsel vs the fitness of the true 10-feature subset (negative = better than that subset). MWU = two-sided "
        "Mann–Whitney U on final best fitness (* = p < 0.05); EFS local and remote are identical by construction (D-010), "
        "so they are not tested against each other. Overhead = Σ over epochs of (max rtt − compute of that request). "
        "Time-to-target has epoch resolution; `reached` counts runs that hit the target (TSP gap ≤ 10 %, linreg gap ≤ 1 %, "
        "featsel CV accuracy ≥ all-features model)."
    )
    fig_list = "\n".join(f"- `{p.as_posix()}`" for p in all_figs)
    summary = "# Results summary\n\nGenerated by `python -m experiments.analyze` from the runs.csv files below.\n\n" + notes + "\n\n"
    summary += "\n".join(sections) + f"\n## Figures\n\n{fig_list}\n"
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(f"wrote {out / 'summary.md'}, {len(all_figs)} figures in {figs}, tables in {tables}")


if __name__ == "__main__":
    main()
