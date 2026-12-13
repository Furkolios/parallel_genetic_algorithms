# Tasks

Our checklist for the project. `[ ]` todo, `[x]` done. A phase is ticked only after its check passes.
Phases 0-7 are the code and the experiments, phases 8-9 the report, the slides and the archive.
Deadline: Sun 13 Dec, 23:59.

## Phase 0: Setup
- [x] `requirements.txt` (fastapi, uvicorn, httpx, pydantic>=2, numpy, scikit-learn, scipy, pandas, matplotlib, pyyaml, pytest, pytest-asyncio)
- [x] Package skeleton as in design.md section 9, `.gitignore` (venv, `__pycache__`, `results/*` except `.gitkeep`)
- [x] `berlin52.tsp` and `berlin52.opt.tour` in `data/tsp/` (TSPLIB). Fallback if the download fails: D-008.
- Check: a new venv + `pip install -r requirements.txt` works and `pytest` runs.

## Phase 1: Problems and GA engine
- [x] `problems/base.py` (protocol), `registry.py` (`build_problem` with lru_cache)
- [x] `tsp.py`: loader, EUC_2D distances, OX1, inversion mutation, objective, reference 7542
- [x] `linreg.py`: synthetic data, BLX-alpha, Gaussian mutation, OLS reference
- [x] `featsel.py`: toy dataset, LogisticRegression 3-fold CV fitness, single-point crossover, bit flip, recall/precision of the relevant features
- [x] `ga/engine.py`: `ga_step`, `evolve` (tournament k = 3, 1 elite, crossover rate, memoization flag, evaluation count)
- [x] Tests: optimal tour = 7542; OX1 and inversion give valid permutations; OLS gap ~0 on the true model; the 10 relevant features
      beat random subsets; `evolve` is deterministic for a seed; the elite's fitness never drops
- Check: tests pass and a plain GA on TSP improves clearly within 100 generations.

## Phase 2: Algorithms with LocalExecutor
- [x] `executors/base.py` (EvolveTask, EvolveResult, Executor), `executors/local.py`
- [x] `seeding.py` (SeedSequence)
- [x] `algorithms/standard.py`, `algorithms/efs.py` (merge + top N), `algorithms/island.py` (ring migration)
- [x] `RunResult` with history, evaluations and timings
- Check: the three algorithms run on the three problems with small settings; the EFS best never gets worse.

## Phase 3: FastAPI worker and RemoteExecutor
- [x] `schemas.py` (pydantic contract), `worker/app.py` (`/health`, `/info`, `/evolve` as plain `def`)
- [x] `executors/remote.py`: AsyncClient, health check, round robin, `asyncio.gather`, response checks, rtt timing,
      retry/reassign by error type (D-012)
- [x] `scripts/start_workers.ps1`, `stop_workers.ps1`, `start_workers.sh`; `--spawn-workers N` in the runner
- [x] Tests: worker endpoints with TestClient (incl. 422 on a bad request); EFS local == EFS remote for the same seed;
      killing a worker mid-run still gives the same result
- Check: 4 workers on 127.0.0.1:8001-8004, an EFS remote run on TSP finishes, `/docs` shows the schema.

## Phase 4: Experiment runner
- [x] `config.py` and the YAML configs (`smoke`, `e1_main`, `e2_gin_sweep`, `e3_scaling`)
- [x] `experiments/run_experiment.py`: methods x problems x seeds -> `runs.csv`, `histories/*.json`, `config.yaml`; resumable
- Check: the smoke config finishes with `--spawn-workers 4` and writes results.

## Phase 5: Analysis
- [x] `experiments/analyze.py`: mean/std tables (accuracy, speed), Mann-Whitney U of EFS vs each baseline, time-to-target,
      speedup, figures -> `results/figures`, `results/tables/*.md`, `results/summary.md`
- Check: works on the smoke results without errors.

## Phase 6: Full runs
- [x] Time the smoke run, size E and R so that E1 takes about an hour at most (D-021)
- [x] E1 (main), E2 (G_in sweep), E3 (scaling), E4 (fault demo, log in `results/e4_fault_demo.log`), E5 (two-machine Wi-Fi LAN verification, `experiments/configs/lan.yaml`)
- [x] `analyze.py` on all results
- Check: `results/summary.md` has the accuracy and speed tables for the 3 problems and all methods, plus the island bonus.
- Notes (6 Dec): E1 270 runs, 23.1 min in the final sitting (featsel rerun after unstable timings, D-023); E2 40 runs, 2.6 min;
  E3 20 runs, 2.2 min; E4 same result after killing a worker mid-epoch.

## Phase 7: Code documentation
- [x] README: install, workers (one machine and LAN), one command per experiment, layout
- [x] Docstrings on the public functions
- [x] Update this file and decisions.md
- Check: a fresh clone following the README reproduces the smoke run.
- Notes (6 Dec): fresh clone + venv -> 54/54 tests pass, and the smoke run gives the same best fitness for all 36 runs.

## Phase 8: Report and presentation
- [x] Report: introduction, background (GA, EFS, island model), system design, problems, setup, results, island bonus,
      discussion, conclusion, references
- [x] Slides for 15 Dec, with a demo (4 workers + EFS run + kill one worker)

## Phase 9: Packaging
- [x] Archive `INF443Project_22401994_22401985_22401981_23401069_23401092.zip` with the report PDF, the slides, the code and the final results
- [x] Submit before 13 Dec, 23:59

## Not done (optional ideas)
- Heterogeneous island model (fast and slow islands with migration)
- EFS with more than 2 lanes, to use more workers
- Master-slave `/evaluate` variant
- Scaling the island model across 4+ physical machines on the LAN (2-machine EFS Wi-Fi verification is done in E5)
- Mutation-rate sweep like the paper's figure
