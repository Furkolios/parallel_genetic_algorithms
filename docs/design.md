# Design: Distributed "Evolving Fast and Slow" Genetic Algorithm

INF443 Distributed Systems and Applications, 2026–2027, **Project 2: Parallel Genetic Algorithms**
Submission: Sat 12 Dec 2026, 23:59 (report + presentation + code, one archive) · Presentation: 15 Dec, 09:00–12:00
Team: Ahmet Cemil Yalçındağ (22401994), Ahmet Faruk Yetkin (22401985), Furkan Arda Karaman (22401981),
Onur Kılıçaslan (23401069), Onur Deniz Özdemir (23401092)

---

## 1. Goal and scope

Build a distributed implementation of **Evolving Fast and Slow (EFS)** (arXiv 2005.05268). EFS runs two genetic algorithms
in parallel, one with a high mutation rate and one with a low one. The work is spread across machines with **FastAPI**, and the results
are aggregated at the coordinator after every sub-generation block. We apply it to **three optimization problems**, compare it with **standard GAs** on speed and accuracy, and,
as the **bonus**, compare it with the **island model**.

| Proposal task | Where it is covered |
|---|---|
| 1. Implement Evolving Fast and Slow | §2.2, `pga/algorithms/efs.py` |
| 2. Distribute with FastAPI, aggregate every sub-generation | §3–§4, `pga/worker/app.py`, `pga/executors/remote.py` |
| 3. Three optimization problems | §5: TSP, linear-regression weights, feature selection |
| 4. Compare with standard GAs (speed and accuracy) | §7, `experiments/` |
| 5. BONUS: compare with island models | §2.3, `pga/algorithms/island.py`, §7 |

Out of scope: GPUs, message queues, authentication, persistent storage, and a web UI.

---

## 2. Algorithms

All three algorithms share one GA engine (§4.2), so any difference in results comes from the population structure, not the operators.

### 2.1 Standard GA (baseline)
- One population of size **2N**. The paper notes that one GA with 2N individuals costs the same as two GAs with N each.
- Each generation: evaluate, keep 1 elite, then produce 2N−1 children. Each child comes from tournament selection, then crossover, then mutation with rate μ.
- We run it twice per problem, at **μ = μ_slow** and at **μ = μ_fast**. This mirrors the paper's "GA μ=0.10" and "GA μ=0.90" baselines.
- It runs serially in one process. This is the "no distribution" reference for speed.

### 2.2 Evolving Fast and Slow (main method)
```
P ← random population of N individuals            (coordinator)
for epoch e = 1 .. E:
    send (P, μ_fast, G_in, seed_fast_e) to worker A   ┐ concurrently
    send (P, μ_slow, G_in, seed_slow_e) to worker B   ┘ (asyncio.gather)
    each worker runs G_in generations of the GA engine and returns its population with fitness
    M ← P_fast ∪ P_slow                     (2N individuals, fitness already computed)
    P ← top-N of M by fitness               (the aggregation step)
return best of P
```
- Both lanes start each epoch from the **same** population P, as in the paper.
- "Aggregated in each sub-generation" is implemented as the merge-and-truncate step after every block of G_in sub-generations.
  G_in is configurable. Setting **G_in = 1** gives literal per-generation aggregation (see D-003).
- Total generations: G = E × G_in. Evaluations per generation are about 2N, the same as the standard GA.
- **Generalized EFS-k** (optional, stretch): k lanes, half fast and half slow, merged to the top N. It lets EFS use more than two workers.

### 2.3 Island model (bonus)
```
K islands, each of size 2N/K, initialized independently       (coordinator holds all populations)
for epoch e = 1 .. E:
    send island_k (its own population, μ_island, G_in, seed_k_e) to worker k   (all concurrently)
    ring migration at the coordinator: the top-m of island k replace the worst-m of island (k+1) mod K
return best over all islands
```
- Same total population (2N) and the same evaluation budget as the other methods.
- Homogeneous islands use **μ_island**, set per problem in the config (default: μ_slow).
- **Heterogeneous islands** (optional, stretch): half of the islands use μ_fast and half use μ_slow. This sits between EFS and the island model:
  islands with different mutation rates, but with migration instead of a full merge.
- Key contrast with EFS: EFS **fully merges and truncates**, so diversity collapses to one population each epoch. Islands
  **keep separate populations** and only exchange m migrants, so they keep more diversity.

---

## 3. Architecture

```
                    ┌────────────────────────── coordinator machine ──────────────────────────┐
                    │  experiments/run_experiment.py  (CLI, config, CSV/JSON output)          │
                    │        │                                                                │
                    │        ▼                                                                │
                    │  Algorithm strategy: StandardGA | EFS | IslandModel   (async)           │
                    │        │  await executor.evolve_many(problem_spec, ga_params, tasks)    │
                    │        ▼                                                                │
                    │  Executor:  LocalExecutor (in-process)  |  RemoteExecutor (httpx)       │
                    └────────────────────────────────────────┬────────────────────────────────┘
                                                             │ HTTP + JSON (POST /evolve)
                        ┌────────────────────┬───────────────┴────┬────────────────────┐
                        ▼                    ▼                    ▼                    ▼
                  worker :8001         worker :8002         worker :8003         worker :8004
                  (FastAPI, uvicorn; same machine on different ports, or other machines on the LAN)
                  each one: builds the problem from its spec (cached) → runs G_in generations → returns the population
```

Design principles (each one ties back to course material):
1. **Stateless workers and idempotent tasks.** Each `/evolve` request carries everything it needs: the population, parameters and seed.
   The same request always gives the same response, so a request can be **retried or reassigned** safely (Week 1 and 3: idempotency).
2. **Send the computation, not the data.** Workers rebuild problem instances (the TSP file, synthetic datasets) from a small
   `problem_spec` with a seed, as the Monte Carlo worker generates its own points. Only populations travel over the network.
3. **Coarse-grained distribution.** One request covers G_in generations. This amortizes HTTP overhead, and G_in is our main
   knob for the trade-off between communication and computation (Amdahl's law: the serial part is the merge plus the network).
4. **The coordinator is I/O-bound, so it uses asyncio.** Workers are CPU-bound, so their endpoints are plain `def`. FastAPI runs them in its
   thread pool, so `/health` still answers while a worker is computing (Week 3, Figure 10).
5. **Error-type-aware fault handling** (Week 3 §6.4 table): ConnectError → reassign to another healthy worker at once;
   ReadTimeout or 5xx → retry with exponential backoff (1, 2, 4 s), then reassign; 4xx → never retry, raise immediately (a bug).
6. **The executor abstraction isolates the effect of distribution.** The same algorithm code runs with `LocalExecutor` or
   `RemoteExecutor`. For a given seed, both produce **identical** results, so any difference in time is pure distribution overhead or gain.

---

## 4. Components

### 4.1 Problem interface (`pga/problems/base.py`)
```python
class Problem(Protocol):
    name: str
    maximize: bool = True                       # internally we always maximize fitness
    def random_individual(self, rng: np.random.Generator) -> Individual: ...
    def fitness(self, ind: Individual) -> float: ...
    def crossover(self, a, b, rng) -> Individual: ...
    def mutate(self, ind, rate: float, rng) -> Individual: ...
    def to_json(self, ind) -> list: ...         # JSON-safe (lists of int/float)
    def from_json(self, data: list) -> Individual: ...
    def objective(self, ind) -> dict: ...       # human metrics: tour length, MSE, accuracy, n_features...
    def reference(self) -> dict: ...            # known optimum / reference values for the "accuracy" metric
```
`pga/problems/registry.py`: `build_problem(spec: dict) -> Problem`, with `functools.lru_cache` keyed on the canonical
JSON of the spec, so a worker builds each instance once. Datasets are generated deterministically from `spec["params"]["seed"]`.

### 4.2 GA engine (`pga/ga/engine.py`)
```python
def ga_step(pop, fit, problem, mutation_rate, params, rng) -> (pop, fit, n_evals)
def evolve(pop, fit|None, problem, mutation_rate, n_generations, params, rng) -> EvolveOutcome
    # EvolveOutcome: population, fitness, best_per_generation: list[float], evaluations: int
```
- Selection: **tournament, k = 3** (the paper does not specify one; see D-005).
- Crossover is applied with probability `crossover_rate` (default 0.9); otherwise the child copies parent 1.
- Mutation: the problem's own `mutate(rate)` (§5).
- Elitism: **1 elite** carried unchanged, as in the paper.
- Fitness is evaluated only for new children (the elite's fitness is reused). `n_evals` counts real evaluations.
- Optional per-call memoization of fitness by genotype for feature selection (see D-011). The same engine is used by every method, so the effect is equal across them.
- Never uses global RNG state. Every random call goes through the `rng: np.random.Generator` passed in.

### 4.3 Algorithms (`pga/algorithms/`)
`standard.py`, `efs.py`, `island.py`. Each one is `async def run(problem_spec, cfg, executor, seed) -> RunResult`.
`RunResult` holds: best individual and fitness, objective dict, total evaluations, wall seconds, summed worker compute seconds,
communication overhead seconds, and a history list of `{epoch, generation, elapsed_s, best_fitness}`.

The standard GA also goes through the executor (one task with population 2N and G generations, or epoch-by-epoch
calls with G_in so that its history granularity matches). By default it runs on `LocalExecutor`, since it is the serial reference.

Seed derivation (deterministic, independent of which worker runs the task):
`task_seed = np.random.SeedSequence([run_seed, epoch, lane_index]).generate_state(1)[0]`.

### 4.4 Executors (`pga/executors/`)
```python
@dataclass
class EvolveTask:   lane_id: str; population: list; fitness: list | None; mutation_rate: float; n_generations: int; seed: int
@dataclass
class EvolveResult: lane_id: str; population: list; fitness: list; best_per_generation: list[float];
                    evaluations: int; compute_seconds: float; rtt_seconds: float; worker: str

class Executor(Protocol):
    async def evolve_many(self, problem_spec: dict, ga_params: dict, tasks: list[EvolveTask]) -> list[EvolveResult]
```
- **LocalExecutor**: runs tasks one after another in-process, calling the exact same function that the worker endpoint calls.
  rtt = compute, worker = "local".
- **RemoteExecutor**: one `httpx.AsyncClient` with a timeout from the config. It assigns tasks to workers round-robin
  (lane i → worker i mod W), sends them all with `asyncio.gather`, and applies the fault handling in §3.5. Before a run it checks
  `/health` on every worker and drops the dead ones (it aborts if none are left). It validates responses (population size, genotype length,
  fitness count). It records rtt per request.
- Communication overhead per epoch = `max(rtt)` − compute time of that slowest request (the critical path), summed over epochs.

### 4.5 Worker service (`pga/worker/app.py`)
| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | `{"status": "ready", "worker_id": ...}` |
| `/info` | GET | worker_id, hostname, pid, cpu_count, available problems, version |
| `/evolve` | POST (`def`) | run G_in generations on the given population and return the result |
| `/evaluate` | POST (`def`) | *(stretch)* batch fitness evaluation, for a master–slave variant |

Pydantic schemas (`pga/schemas.py`, shared by worker and coordinator; this is the contract):
```python
class ProblemSpec(BaseModel):  name: Literal["tsp", "linreg", "featsel"]; params: dict = {}
class GAParams(BaseModel):     tournament_k: int = Field(3, ge=2); crossover_rate: float = Field(0.9, ge=0, le=1); elitism: int = Field(1, ge=0)
class EvolveRequest(BaseModel):
    problem: ProblemSpec; ga: GAParams
    population: list[list[float]] = Field(min_length=2)   # ints are sent as numbers too
    fitness: list[float] | None = None                    # if given, length must equal population length
    mutation_rate: float = Field(ge=0, le=1); n_generations: int = Field(ge=1, le=10_000); seed: int
class EvolveResponse(BaseModel):
    population: list[list[float]]; fitness: list[float]; best_per_generation: list[float]
    evaluations: int; compute_seconds: float; worker_id: str
```
Invalid requests return 422 (handled by FastAPI). Worker id = `f"{hostname}:{port}"`, read from an environment variable or the CLI.

### 4.6 Fault tolerance and reproducibility
- Tasks are pure functions of (spec, params, population, rate, generations, seed), so a retry or reassignment returns the identical result.
- A test kills a worker in the middle of a run and checks that the run still completes with the same final result (reassignment).
- Every run writes its full config and seed to the output, so any number in the report can be regenerated.

---

## 5. The three problems

| | **TSP** (`tsp`) | **Linear-regression weights** (`linreg`) | **Feature selection** (`featsel`) |
|---|---|---|---|
| Why | Classic combinatorial benchmark, suggested by the proposal | Continuous benchmark, suggested by the proposal | The paper's own application, and it has **expensive fitness** |
| Instance | TSPLIB **berlin52** (52 cities) | Synthetic: n = 1000, d = 10 (+ bias), true w ~ U(−5, 5), noise σ = 0.5, seed 42 | Paper's toy set: X ~ U(0, 1), 50 features, y = 1 if mean of first 10 > 0.5; n = 2000 (paper: 10 000), seed 42 |
| Encoding | permutation of 0..51 | real vector, length 11, genes in [−10, 10] | binary vector, length 50 |
| Fitness (maximized) | −tour length | −MSE | α·CV-accuracy + (1−α)(1 − n_sel/50), α = 0.9 |
| Crossover | Ordered crossover (OX1) | Blend crossover BLX-α (α = 0.5), clipped to bounds | Single-point (as in the paper) |
| Mutation, meaning of μ | per child: with probability μ apply one inversion (2-opt move) | per gene: with probability μ add N(0, σ_m = 0.5), clipped | per gene: flip with probability μ (as in the paper) |
| Reference ("accuracy") | known optimum **7542**; report gap % | OLS closed form (`numpy.linalg.lstsq`): MSE gap %, ‖w − w_ols‖₂ | CV accuracy, n_selected, recall and precision of the 10 relevant features; also accuracy with all features |
| Fitness cost | microseconds (numpy) | ~10 µs (numpy) | ~10–50 ms (LogisticRegression, 3-fold CV) |

The TSP distance follows the TSPLIB EUC_2D rule: `nint(sqrt(dx²+dy²))`. The loader must reproduce 7542 on `berlin52.opt.tour` (this is a test).
Empty feature subsets get fitness 0. CV uses `KFold(3, shuffle=False)` so it is deterministic.

The three problems were chosen to cover the **computation-to-communication spectrum**. TSP and linreg are cheap, so HTTP overhead
should dominate and distribution is expected to be *slower*. Featsel is expensive, so distribution should give a real speedup. This contrast is
the main distributed-systems result of the report.

---

## 6. Default parameters (`experiments/configs/*.yaml`)

| | TSP | linreg | featsel |
|---|---|---|---|
| N (per EFS lane); standard GA uses 2N | 50 | 50 | 20 (paper) |
| G_in (sub-generations per epoch) | 10 | 10 | 5 |
| Epochs E (G = E·G_in) | 50 (500 gens) | 30 (300 gens) | 10 (50 gens) |
| μ_slow / μ_fast | 0.1 / 0.9 | 0.1 / 0.9 | 0.1 / 0.9 (paper) |
| Islands K × size; μ_island; migrants m | 4 × 25; μ_slow; 2 | 4 × 25; μ_slow; 2 | 4 × 10; μ_slow; 1 |
| Runs per method (seeds 0..R−1) | 10 | 10 | 10 (lower to 5 if too slow) |

These are starting points. If a full sweep takes longer than about 60 minutes on the laptop, reduce E or R and log the change in `decisions.md`.

---

## 7. Experiments and metrics

**Methods per problem:** `ga_slow`, `ga_fast` (standard, local) · `efs_local` · `efs_remote` (2 workers) · `island_remote` (4 workers)
· optional: `island_local`, `island_hetero_remote`, `efs_k4_remote`.

**Accuracy metrics:** best fitness; the problem's objective (tour length / MSE / accuracy and features); gap to the reference.
**Speed metrics:** wall time; time-to-target (first elapsed_s at which the best fitness is within a target gap: TSP 10 %, linreg 1 %,
featsel: accuracy ≥ that of the all-features model, configurable); evaluations; summed worker compute; communication overhead;
speedup = T(ga, serial) / T(method) at an equal evaluation budget.

**Experiments:**
1. **E1, main comparison** (tasks 4 and 5): all methods × 3 problems × R seeds, at an equal evaluation budget.
2. **E2, G_in sweep** (communication granularity): EFS remote on TSP and featsel with G_in ∈ {1, 5, 10, 25}, at a fixed total G.
   Shows the overhead–accuracy trade-off, and G_in = 1 covers the literal "every sub-generation" reading.
3. **E3, worker scaling** (bonus depth): island model on featsel with K = W ∈ {1, 2, 4, 8}, measuring wall time and speedup against Amdahl.
4. **E4, fault-tolerance demo:** kill one worker during an EFS run, then show reassignment in the log and an unchanged final result.
5. *(optional)* **E5, μ sweep** for the standard GA on featsel (like the paper's Figure), to justify μ_slow and μ_fast.

**Statistics:** mean ± std over seeds. Mann–Whitney U test (two-sided, α = 0.05) of EFS against each baseline on final best
fitness, per problem.

**Figures:** convergence (best fitness against generation, and against wall time) per problem; boxplots of final fitness;
a stacked bar of wall time split into compute and overhead; the G_in sweep; the scaling curve. Tables: accuracy and speed per problem.

---

## 8. Output formats
- `results/<experiment>/runs.csv`: one row per run with columns
  `experiment, problem, method, executor, n_workers, seed, N, G_in, epochs, mu_slow, mu_fast, best_fitness, objective_json,
  gap_pct, evaluations, wall_s, compute_s, overhead_s, time_to_target_s, config_hash`
- `results/<experiment>/histories/<problem>_<method>_<seed>.json`: the history list
- `results/<experiment>/config.yaml`: a copy of the resolved config
- `results/figures/*.png`, `results/tables/*.md` (Markdown tables, ready to paste into the report), and `results/summary.md`

---

## 9. Repository layout
```
parallel_genetic_algorithms/
├── CLAUDE.md                 # instructions for Claude Code
├── README.md                 # how to install, run workers, run experiments
├── requirements.txt
├── docs/  design.md  tasks.md  decisions.md  claude_code_prompt.md
├── data/tsp/  berlin52.tsp  berlin52.opt.tour
├── pga/
│   ├── schemas.py  config.py  seeding.py
│   ├── problems/  base.py  registry.py  tsp.py  linreg.py  featsel.py
│   ├── ga/        engine.py  operators.py
│   ├── algorithms/ standard.py  efs.py  island.py
│   ├── executors/ base.py  local.py  remote.py
│   └── worker/    app.py
├── experiments/
│   ├── run_experiment.py     # python -m experiments.run_experiment --config ... [--spawn-workers 4]
│   ├── analyze.py            # runs.csv → tables, figures, summary.md
│   └── configs/  smoke.yaml  e1_main.yaml  e2_gin_sweep.yaml  e3_scaling.yaml
├── scripts/  start_workers.ps1  stop_workers.ps1  start_workers.sh
├── tests/
└── results/                  # generated
```

## 10. Running
- **One machine:** `scripts/start_workers.ps1 -Count 4` starts uvicorn on 127.0.0.1:8001–8004. Alternatively, run
  `run_experiment.py --spawn-workers 4`, which starts the workers as subprocesses, waits for `/health`, and stops them at the end.
- **Several machines (LAN):** on each worker machine run `uvicorn pga.worker.app:app --host 0.0.0.0 --port 8001`, then
  `run_experiment.py --workers http://<ip1>:8001 http://<ip2>:8001 ...`. The firewall must allow the port.

## 11. Risks
| Risk | Mitigation |
|---|---|
| Distributed slower than serial on cheap problems | Expected and reported. featsel and the G_in sweep show when distribution pays off. |
| featsel runtime too long | n = 2000, 3-fold CV, memoization; reduce R or E and log it |
| Paper underspecified (G_in, selection, termination) | Explicit choices in decisions.md |
| berlin52 download fails | Fallback: seeded random 52-city instance, with the reference = best of 2-opt restarts (D-008) |
| Windows process handling | PowerShell scripts plus a `--spawn-workers` subprocess path; `if __name__ == "__main__"` guards |
