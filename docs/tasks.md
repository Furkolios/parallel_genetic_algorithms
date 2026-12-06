# Tasks

Legend: `[ ]` todo · `[~]` in progress · `[x]` done. Each phase ends with its **check**: do not tick a phase until its check passes.
Phases 0–7 are coding work (Claude Code). Phases 8–9 are writing and packaging.
Deadline: **Sat 12 Dec, 23:59**. Target: an acceptable, complete version (through Phase 7) **today, 6 Dec**.

## Phase 0: Setup
- [x] `requirements.txt` (fastapi, uvicorn, httpx, pydantic>=2, numpy, scikit-learn, scipy, pandas, matplotlib, pyyaml, pytest, pytest-asyncio)
- [x] Package skeleton as in design.md §9, `.gitignore` (venv, `__pycache__`, `results/*` except `.gitkeep`)
- [x] Download `berlin52.tsp` and `berlin52.opt.tour` into `data/tsp/` (TSPLIB95 or a GitHub mirror). If that fails, use the D-008 fallback and log it.
- **Check:** `python -m venv .venv` + `pip install -r requirements.txt` works; `pytest` runs (0 tests is fine).

## Phase 1: Problems and GA engine
- [x] `problems/base.py` (protocol), `registry.py` (`build_problem` with lru_cache)
- [x] `tsp.py`: loader, EUC_2D distances, OX1, inversion mutation, objective, reference 7542
- [x] `linreg.py`: synthetic data, BLX-α, Gaussian mutation, OLS reference
- [x] `featsel.py`: toy dataset, LogisticRegression 3-fold CV fitness, single-point crossover, bit-flip, relevant-feature recall and precision
- [x] `ga/engine.py`: `ga_step`, `evolve` (tournament k = 3, elitism 1, crossover rate, memoization flag, evaluation counting)
- [x] Tests: optimal tour length = 7542; OX1 and inversion always return valid permutations; linreg OLS has near-zero gap on the true model;
      featsel with only the first 10 features beats random subsets; `evolve` is deterministic for a given seed; elite fitness never decreases
- **Check:** `pytest tests/` green; a plain GA on TSP improves visibly within 100 generations.

## Phase 2: Algorithms with LocalExecutor
- [x] `executors/base.py` (EvolveTask, EvolveResult, Executor protocol), `executors/local.py`
- [x] `seeding.py` (SeedSequence derivation)
- [x] `algorithms/standard.py`, `algorithms/efs.py` (merge + top-N), `algorithms/island.py` (ring migration)
- [x] `RunResult` with history, evaluations, timings
- **Check:** all three algorithms run on all three problems locally with small settings; EFS history is non-decreasing (merge keeps the best).

## Phase 3: FastAPI worker and RemoteExecutor
- [x] `schemas.py` (pydantic contract, design.md §4.5), `worker/app.py` (`/health`, `/info`, `/evolve` as plain `def`)
- [x] `executors/remote.py`: AsyncClient, health check, round-robin assignment, `asyncio.gather`, response validation, rtt timing,
      error-type-aware retry and reassignment (D-012)
- [x] `scripts/start_workers.ps1`, `stop_workers.ps1`, `start_workers.sh`; `--spawn-workers N` support in the runner
- [x] Tests: worker endpoints via FastAPI TestClient (including a 422 on a bad request); **EFS local == EFS remote** (identical best fitness and
      population for the same seed); kill one worker mid-run, then the run completes with an identical result
- **Check:** 4 workers on 127.0.0.1:8001–8004; an EFS remote run on TSP completes; `/docs` shows the schema.

## Phase 4: Experiment runner
- [x] `config.py` + YAML configs: `smoke.yaml` (tiny, under 2 min), `e1_main.yaml`, `e2_gin_sweep.yaml`, `e3_scaling.yaml`
- [x] `experiments/run_experiment.py`: methods × problems × seeds, writes `runs.csv`, `histories/*.json`, `config.yaml`; resumable
      (skips runs already in the CSV); progress output
- **Check:** `python -m experiments.run_experiment --config experiments/configs/smoke.yaml --spawn-workers 4` finishes and writes results.

## Phase 5: Analysis
- [x] `experiments/analyze.py`: mean ± std tables per problem (accuracy and speed), Mann–Whitney U of EFS vs each baseline, time-to-target,
      speedup; figures (convergence by generation and by time, boxplots, compute vs overhead bars, G_in sweep, scaling) → `results/figures`,
      `results/tables/*.md`, `results/summary.md`
- **Check:** running it on the smoke results produces every figure and table without errors.

## Phase 6: Full runs
- [x] Time the smoke run and estimate the full runtime. Adjust E and R so that E1 takes ≤ about 60 min; log the change in decisions.md
- [x] Run E1 (main), E2 (G_in sweep), E3 (scaling), E4 (fault demo: save the log excerpt to `results/e4_fault_demo.log`)
- [x] Run `analyze.py` on all results
- **Check:** `results/summary.md` contains the accuracy and speed tables for 3 problems × all methods, plus the island bonus.
- Notes (measured, 6 Dec): E1 270 runs, 23.1 min of run time in the final sitting (featsel rerun after unstable timings, D-023); E2 40 runs, 2.6 min;
  E3 20 runs, 2.2 min; E4 identical result after killing a worker mid-epoch. Sizes: D-021.

## Phase 7: Documentation of the code
- [x] README: install, start workers (one machine and LAN), reproduce every experiment with one command each, layout
- [x] Docstrings on public functions; `ruff`/`black` pass if available (optional)
- [x] Update this file and decisions.md
- **Check:** a fresh clone, following the README, reproduces the smoke run.
- Notes (6 Dec): fresh `git clone` + venv + `pip install -r requirements.txt` → 53/53 tests pass; the smoke run gives bit-identical
  best fitness for all 36 runs compared with the original checkout. `ruff`/`black` are not installed (optional item, skipped).

## Phase 8: Report and presentation (with Claude in chat)
- [ ] Report (~8–12 pages): 1 Introduction · 2 Background (GA, EFS, island model) · 3 System design (architecture, API contract, statelessness and
      idempotency, fault handling, G_in and Amdahl's law; link each to course weeks) · 4 Problems · 5 Experimental setup ·
      6 Results (accuracy, speed, overhead, G_in sweep, scaling, fault demo) · 7 Bonus: island model vs EFS · 8 Discussion (when
      distribution pays off: computation/communication ratio) · 9 Conclusion · References
- [ ] Slides (~10–12) for 15 Dec; include a live or recorded demo (4 workers + EFS run + kill one worker)

## Phase 9: Packaging
- [ ] Clean `results/` (keep final CSVs, figures, tables), remove `.venv`
- [ ] Archive `INF443Project_22401994_22401985_22401981_23401069_23401092.zip` containing the report PDF, slides, and code (team: D-015)
- [ ] Submit before **12 Dec, 23:59**

## Stretch ("decorate later", only after Phase 7)
- [ ] Heterogeneous island model (fast and slow islands with migration)
- [ ] EFS-k (4 lanes: 2 fast + 2 slow) to use 4 workers
- [ ] Master–slave `/evaluate` variant as another distributed baseline
- [ ] Docker Compose file for the workers (simulates separate machines)
- [ ] Real multi-machine run on the LAN
- [ ] μ sweep (E5) replicating the paper's figure
- [ ] Live dashboard of convergence during a run
