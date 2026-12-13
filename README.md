# Distributed "Evolving Fast and Slow" Genetic Algorithm

INF443 Distributed Systems and Applications, 2026–2027, Project 2: Parallel Genetic Algorithms.

| Student number | Name |
|---|---|
| 22401994 | Ahmet Cemil Yalçındağ |
| 22401985 | Ahmet Faruk Yetkin |
| 22401981 | Furkan Arda Karaman |
| 23401069 | Onur Kılıçaslan |
| 23401092 | Onur Deniz Özdemir |

A distributed implementation of Evolving Fast and Slow (EFS) ([arXiv 2005.05268](https://arxiv.org/abs/2005.05268)).
EFS runs two GAs from the same population, one with a high mutation rate and one with a low one, and merges them after every block of
G_in sub-generations. The two lanes run on FastAPI workers, and a coordinator (asyncio + httpx) sends them the work and merges the results.
We apply it to TSP (berlin52), linear-regression weights and feature selection, compare it with standard GAs (speed and accuracy)
and, for the bonus, with the island model.

- Design: [`docs/design.md`](docs/design.md), decisions: [`docs/decisions.md`](docs/decisions.md), checklist: [`docs/tasks.md`](docs/tasks.md)
- Results: `results/summary.md` (generated, see "Reproducing the experiments")

## Install

Python 3.10+ (developed with 3.12 on Windows 11).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q                      # 54 tests, 20-40 s (some start real worker processes on ports 8711-8722)
```

On Linux or macOS, activate with `source .venv/bin/activate`; everything else is the same.

## Running workers

Workers are stateless FastAPI services. `POST /evolve` takes a population, the GA parameters, a mutation rate, a generation count and
a seed, and returns the evolved population. `GET /health` and `GET /info` describe the worker. `/docs` shows the OpenAPI schema.

One machine: start four workers on 127.0.0.1:8001–8004:

```powershell
.\scripts\start_workers.ps1 -Count 4
.\scripts\stop_workers.ps1
```

(bash: `scripts/start_workers.sh 4`.) You can also skip the scripts and let the runner manage the workers with
`--spawn-workers N`: it starts them as subprocesses, waits for `/health`, and stops them at the end, even after an error.

A single worker by hand:

```powershell
python -m uvicorn pga.worker.app:app --host 127.0.0.1 --port 8001
```

Several machines (LAN): on each worker machine (same repository and venv), allow the port through the firewall and run:

```powershell
.\scripts\start_workers.ps1 -Count 1 -BindHost 0.0.0.0     # or: python -m uvicorn pga.worker.app:app --host 0.0.0.0 --port 8001
```

Then on the coordinator, replace `<ip1>` ... `<ip4>` with the worker machines' real LAN addresses:

```powershell
python -m experiments.run_experiment --config experiments/configs/e1_main.yaml --workers http://<ip1>:8001 http://<ip2>:8001 http://<ip3>:8001 http://<ip4>:8001
```

On one machine with workers already started by `start_workers.ps1`, point `--workers` at localhost instead
(or skip the script and use `--spawn-workers 4`):

```powershell
python -m experiments.run_experiment --config experiments/configs/e1_main.yaml --workers http://127.0.0.1:8001 http://127.0.0.1:8002 http://127.0.0.1:8003 http://127.0.0.1:8004
```

`efs_remote` uses the first 2 URLs and `island_remote` the first K (4 in E1).

## Reproducing the experiments

Each command writes `results/<experiment>/runs.csv`, `histories/*.json` and `config.yaml`. The runner is resumable: it skips runs that
are already in `runs.csv`. Add `--fresh` to start over.

| Experiment | Command | Run time measured on the dev laptop |
|---|---|---|
| Smoke test (all methods × 3 problems × 2 seeds) | `python -m experiments.run_experiment --config experiments/configs/smoke.yaml --spawn-workers 4` | < 1 min |
| E1 main comparison (6 methods × 3 problems × 15 seeds) | `python -m experiments.run_experiment --config experiments/configs/e1_main.yaml --spawn-workers 4` | 23 min |
| E2 G_in sweep (EFS remote, TSP + featsel, G_in ∈ {1, 5, 10, 25}) | `python -m experiments.run_experiment --config experiments/configs/e2_gin_sweep.yaml --spawn-workers 2` | 3 min |
| E3 worker scaling (island model on featsel, K = W ∈ {1, 2, 4, 8}) | `python -m experiments.run_experiment --config experiments/configs/e3_scaling.yaml --spawn-workers 8` | 2 min |
| E4 fault-tolerance demo (kill a worker mid-run) | `python -m experiments.fault_demo` | 35 s |
| E5 two-machine LAN verification (EFS local vs remote, 3 problems × 3 seeds) | `python -m experiments.run_experiment --config experiments/configs/lan.yaml --workers http://<ip1>:8001 http://<ip2>:8001` | ~2 min |
| Analysis (tables, figures, `results/summary.md`) | `python -m experiments.analyze --results results/e1_main results/e2_gin_sweep results/e3_scaling --out results` | < 1 min |

To analyze only the smoke run: `python -m experiments.analyze --results results/smoke --out results/smoke/analysis`.

Methods: `ga_slow` / `ga_fast` (standard GA, population 2N, μ = 0.1 / 0.9, in-process), `efs_local` (EFS, both lanes in-process,
one after the other), `efs_remote` (EFS, one lane per worker, 2 workers), `island_local` / `island_remote` (K islands of 2N/K with ring
migration; remote = one island per worker). All methods use the same GA engine and the same evaluation budget. For the same seed, local
and remote runs give bit-identical results (D-010), so any time difference comes from distribution alone.

## Repository layout

```
pga/
  schemas.py              pydantic contract of POST /evolve (shared by worker and coordinator)
  config.py               YAML experiment config -> runs
  seeding.py              SeedSequence([run_seed, epoch, lane]) seed derivation
  perf.py                 Windows EcoQoS opt-out for consistent worker timings
  problems/               base.py (protocol), registry.py (cached build_problem), tsp.py, linreg.py, featsel.py
  ga/                     engine.py (ga_step, evolve, memoization), operators.py (tournament, elitism, top-N)
  algorithms/             standard.py, efs.py (merge + top-N), island.py (ring migration), common.py (RunResult, bookkeeping)
  executors/              base.py (EvolveTask/EvolveResult/Executor), local.py, remote.py (httpx + asyncio.gather + fault handling)
  worker/                 app.py (FastAPI), handler.py (the pure /evolve function), spawn.py (start/stop local workers)
experiments/
  run_experiment.py       CLI runner (--spawn-workers, --workers, resumable)
  analyze.py              runs.csv -> results/tables/*.md, results/figures/*.png, results/summary.md
  fault_demo.py           E4
  configs/                smoke.yaml, e1_main.yaml, e2_gin_sweep.yaml, e3_scaling.yaml, lan.yaml (+ tiny smoke_gin / smoke_scaling)
scripts/                  start_workers.ps1, stop_workers.ps1, start_workers.sh
data/tsp/                 berlin52.tsp, berlin52.opt.tour (TSPLIB; optimal tour length 7542)
tests/                    problems, engine, algorithms, worker endpoints, fault handling, local == remote, runner
```

## Design notes

- Workers are stateless. Each request carries the population, the parameters and the seed, so it can be retried or sent to
  another worker without changing the result.
- Workers rebuild the problem instance from a small spec (cached per process), so only populations go over the network.
- One request covers G_in generations. E2 measures what this does to the communication/computation ratio.
- Fault handling depends on the error type (D-012, D-018): on ConnectError the task goes to another worker right away; a timeout,
  a dropped connection or a 5xx is retried with backoff (1, 2, 4 s) and then reassigned; a 4xx is never retried.
- The algorithms only see an `Executor`, so the same code runs on `LocalExecutor` or `RemoteExecutor`.
