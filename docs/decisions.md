# Decisions log

Format: **ID — title**, then status · context · decision · alternatives considered · consequences.
Add new entries at the end. Never silently change an accepted decision: add a new entry that supersedes it.

---

### D-001: Project choice: Project 2, Parallel Genetic Algorithms (including the bonus)
Accepted · We chose it for its well-defined scope, deterministic and free experiments, and low risk with about one week left. The island-model bonus is included.

### D-002: Language and stack
Accepted · Python 3.10+, **FastAPI + uvicorn** (workers), **httpx.AsyncClient + asyncio** (coordinator), **pydantic v2**
(contract), numpy, scikit-learn (featsel fitness), scipy (statistics), pandas and matplotlib (analysis), PyYAML (configs), pytest.
This mirrors the course's Week 3 Monte Carlo coordinator/worker code, so the report can point to course concepts directly.
Alternatives: Ray, Dask, gRPC, multiprocessing only. Rejected because the proposal requires FastAPI.

### D-003: Meaning of "aggregate the results in each sub-generation"
Accepted · The paper runs each GA for G_in sub-generations, then merges both populations (2N) and keeps the top N.
**Decision:** the coordinator aggregates (merge and truncate) after each block of G_in sub-generations. G_in is a parameter, and **G_in = 1**
gives aggregation after every single generation. Experiment E2 sweeps G_in ∈ {1, 5, 10, 25}, so both readings are covered and measured.

### D-004: Unit of distribution: one request = one lane × G_in generations (coarse-grained)
Accepted · Alternatives: (a) master–slave fitness evaluation, where the coordinator sends batches of individuals each generation (fine-grained,
heavy traffic); (b) workers that keep state between epochs. **Decision:** stateless `/evolve`, which receives a population and returns it evolved.
Consequences: idempotent and retry-safe; overhead amortized over G_in; EFS with 2 lanes uses only 2 workers (the island model and the optional EFS-k use more).
Master–slave `/evaluate` remains a stretch goal.

### D-005: GA operators not specified by the paper
Accepted · Selection = **tournament, k = 3**. Crossover probability 0.9. **1 elite** (as in the paper). Same engine for all methods.

### D-006: Mutation rate semantics per encoding
Accepted · μ_slow = 0.1 and μ_fast = 0.9 for all problems (the paper's real-dataset values). μ means:
featsel: per-gene bit-flip probability (as in the paper); linreg: per-gene probability of a Gaussian perturbation (σ = 0.5);
TSP: per-child probability of applying one inversion. Note: a per-gene flip rate of 0.9 is close to taking the complement of the bitstring. We keep it to replicate
the paper, and the optional μ sweep (E5) gives context.

### D-007: Fair comparison = equal evaluation budget
Accepted · Standard GA population = 2N, the same number of generations G = E·G_in as EFS. Island model total population = 2N (K islands of 2N/K).
Termination = fixed generation budget (the paper does not specify one). Speed is reported as wall time at an equal budget **and** as time-to-target.

### D-008: Problem instances
Accepted · TSP = TSPLIB berlin52 (optimum 7542, EUC_2D rounding), downloaded into `data/tsp/` and checked against `berlin52.opt.tour`.
Fallback if the download fails: a seeded random 52-city instance, with the reference = the best of 20 2-opt local-search restarts (logged in this file).
linreg = synthetic, d = 10 + bias, n = 1000, σ = 0.5, with the OLS optimum as reference. featsel = the paper's toy dataset with n = 2000 (paper: 10 000)
and 3-fold CV to keep runtime manageable; α = 0.9 (the value the paper found best).

### D-009: Island model details
Accepted · Ring topology, migration every epoch (every G_in generations), top-m emigrants replace the worst-m of the next island, homogeneous
μ_island = μ_slow by default. Migration happens at the coordinator (workers stay stateless), not peer to peer. Peer-to-peer migration is
noted in the report as an alternative design (it fits the Week 7 decentralization discussion).

### D-010: Executor abstraction and determinism
Accepted · Algorithms are async and talk only to an `Executor`. `LocalExecutor` and `RemoteExecutor` must give **bit-identical results** for
the same seed (enforced by a test). Seeds come from `SeedSequence([run_seed, epoch, lane_index])`, so results do not depend on which
worker runs a task or how many retries happened.

### D-011: Fitness memoization
Accepted · Within one `/evolve` call, the engine may cache fitness by genotype (mainly for featsel). The cache is per call, so the worker stays stateless across
requests. It applies to every method equally, and the reported `evaluations` counts cache misses only.

### D-012: Fault handling by error type (from the Week 3 notes)
Accepted · ConnectError → mark the worker unhealthy and reassign the task to the next healthy worker at once. ReadTimeout or 5xx → retry with backoff
1, 2, 4 s, then reassign. 4xx → never retry, raise immediately. Safe because tasks are idempotent (D-010).

### D-013: Environment
Accepted · Development machine: Windows. Provide PowerShell scripts (and a bash equivalent). Workers run locally on ports 8001–8004 by
default. A multi-machine LAN run is optional and documented in the README.

### D-014: Output language and style
Accepted · Code, comments, README and report in **English**. Type hints throughout; small modules; no global random state.

---

### D-015: Team and archive name
Accepted · Team of 5 (the maximum allowed):

| Student number | Name |
|---|---|
| 22401994 | Ahmet Cemil Yalçındağ |
| 22401985 | Ahmet Faruk Yetkin |
| 22401981 | Furkan Arda Karaman |
| 23401069 | Onur Kılıçaslan |
| 23401092 | Onur Deniz Özdemir |

Archive name: `INF443Project_22401994_22401985_22401981_23401069_23401092.zip`. The report cover and the title slide list all five members.

### D-016: Multi-machine run
Deferred · The two-laptop LAN run is a stretch goal, done only if time permits. The code must support it anyway (`--workers` with remote URLs,
`--host 0.0.0.0`), so it needs no code changes.

### D-017: `memoize` flag in `GAParams`, and a shared `run_evolve` handler module
Accepted (implementation) · Context: D-011 allows per-call memoization but design.md §4.5 does not say how a worker learns to turn it on.
**Decision:** `GAParams` gets an extra field `memoize: bool = False` (set to true for featsel in the configs). The pure function behind
`POST /evolve` lives in `pga/worker/handler.py` (`run_evolve`), so `LocalExecutor` and the FastAPI endpoint call literally the same code
(D-010). Consequences: one extra optional field in the contract; old requests without it stay valid.

### D-018: Classification of transport errors that design.md §3.5 does not list
Accepted (implementation) · Context: the D-012 table names ConnectError, ReadTimeout, 5xx and 4xx only. Killing a worker in the middle of a
request (E4) actually produces `httpx.ReadError` / `RemoteProtocolError` (connection reset), and on Windows connecting to a closed localhost
port often ends in `ConnectTimeout` (about 2 s of SYN retries) rather than `ConnectError`.
**Decision:** `ConnectTimeout` is handled like `ConnectError` (mark unhealthy, reassign at once). A dropped connection (any other
`httpx.NetworkError`, `RemoteProtocolError`) is handled like a timeout: retry with backoff. After the last retry the worker is marked
unhealthy and the task is reassigned, so later epochs skip it. Consequence: a crash mid-request costs one backoff step (1 s) before the
reconnect fails and the task moves (seen in the E4 log).

### D-019: One BLAS/OpenMP thread per process
Accepted (implementation) · Context: all workers share one 24-core laptop, and numpy/scikit-learn would otherwise start a BLAS
thread pool in every process. W workers would then oversubscribe the CPU, and the serial baseline would quietly use several cores,
which makes the speed comparison unfair.
**Decision:** spawned workers, the PowerShell/bash scripts, the runner (coordinator and `LocalExecutor`) and the tests set
`OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = 1`. One process = one core, so "W workers" really means W cores.
Consequence: speedups compare equal per-process resources, and local and remote numerics are identical (needed for D-010 on featsel).

### D-020: History granularity, time-to-target and featsel "gap"
Accepted (implementation) · Context: design.md §4.3/§7 ask for a history and a time-to-target, but wall-clock time is only known at epoch
boundaries (the coordinator does not see inside a worker's G_in generations).
**Decision:** (a) `history` has one entry per epoch `{epoch, generation, elapsed_s, best_fitness, best_individual}`, and the history file
also stores `best_per_generation` (max over lanes or islands, per generation) for convergence-by-generation plots. (b) Time-to-target is
computed after the run (outside the timed region) from the per-epoch best individual, so its resolution is one epoch. (c) The TSP and
linreg targets are the gaps of design.md §7 (10 %, 1 %). The featsel target is "CV accuracy ≥ accuracy of the all-features model", and the
accuracy is recovered exactly from the fitness and the number of selected features, with no extra CV call. (d) `gap_pct` in runs.csv is
`(f_ref − f) / |f_ref|` with f_ref = −7542 (TSP), −MSE_OLS (linreg), and for featsel the fitness of the true 10-feature subset
(it can be negative if the GA beats that subset on this CV split).
(e) History file names are `<problem>_<method>[_<variant>]_<seed>.json`. The variant label (for example `gin5`, `k4`) is added only for
sweep experiments, so that names stay unique.

### D-021: Final experiment sizes (resolves the open question on E and R)
Accepted · Measured on the dev laptop (i9-14900HX, 24 cores, Windows 11, Python 3.12, one BLAS thread per process):
the smoke run (36 runs) takes 0.46 min, and **one seed of E1 at the design.md §6 sizes (18 runs) takes 3.59 min**. TSP ≈ 22 s,
linreg ≈ 16 s and featsel ≈ 176 s per seed for the six methods; featsel dominates (~19 ms per CV fitness evaluation).
**Decision:** keep every design.md §6 parameter (N, G_in, E, μ, K, m) and **raise R from 10 to 15 seeds** for E1. The estimate is
15 × 3.59 ≈ 54 min, which is within the "about 60 minutes" budget and gives more statistical power for the Mann–Whitney tests.
E2: 5 seeds per G_in (TSP 500 generations, featsel 50). E3: 5 seeds per K. Both are outside the E1 budget (≈ 8 and 6 min estimated).
**Addendum (measured):** the estimate came from a period when the laptop ran featsel about 3× slower (D-023). In the final sitting,
E1's summed run time was **23.1 min** (TSP 5.5, linreg 3.9, featsel 13.6), E2 2.6 min and E3 2.2 min (plus a few seconds per experiment
to spawn and warm up workers). E1 was therefore well under the 60-minute budget. We did not resize and rerun it: R = 15 is already above
the design's 10, and the Mann–Whitney results that separate the methods are already clear (p < 0.001), so more seeds would not change
the conclusions. A rerun with more seeds is a one-line change to `seeds:` in e1_main.yaml (see the open issues).

### D-022: Evaluation-budget differences and how they are reported (from the pre-campaign review)
Accepted · Context: D-007 asks for an equal evaluation budget, but with 1 elite per population the counts differ slightly. A standard GA
makes 2N − 1 children per generation. EFS makes 2(N − 1) children, and both lanes evaluate the same initial P in epoch 1. K islands
make 2N − K children because every island keeps its own elite. Memoization (D-011) also skips more re-evaluations in small populations.
Measured on featsel (N = 20, G_in = 5, E = 10): GA 1987, EFS 1939, islands K=4 1838, K=8 1634 evaluations.
**Decision:** keep the algorithms as specified, since one elite per population is the standard island model and matches the paper's
EFS. Report evaluations next to every time: E1's speed table has an evaluations column, and E3 reports both the raw speedup T(1)/T(K) and the
**work-normalized speedup** (time per evaluation), with the Amdahl fit on the work-normalized one. Two more measurement caveats are
documented in the summary: (a) time-to-target has epoch resolution (D-020), so in E2 its resolution changes with G_in;
(b) a worker's rtt covers only the successful attempt, so retry backoff time appears in wall time but not in `overhead_s` (it only matters for E4).

### D-023: Unstable laptop timings, and the rerun of E1 featsel
Accepted · Context: in the first E1 attempt, the featsel wall times drifted between seeds. GA μ=slow took about 38 s for seeds 0–1, 25 s for seed 2,
about 10 s for seeds 3–4 and 20 s for seed 5. One EFS-local run took 2022 s, which means the machine slept during that run. The campaign was also cut off at
seed 6 when the session ended. TSP and linreg times were stable for all 15 seeds (TSP: mean wall time per run 3.63–3.75 s, seed by seed). A
benchmark afterwards gave about 5.8 ms per featsel evaluation, against about 19 ms earlier in the day, with or without Windows power throttling.
So the drift came from the machine's power state (sleep, idle or battery clocks), not from the code.
**Decision:** (a) The workers and the runner opt out of Windows "EcoQoS" background throttling (`pga/perf.py`), and the session keeps the
machine awake during campaigns. (b) All E1 featsel rows were discarded, and the old CSV and histories were kept outside the repository as a backup. All
15 featsel seeds were rerun in one sitting, followed by E2, E3 and E4. TSP and linreg E1 rows were kept. (c) Accuracy is unaffected
in every case, because runs are deterministic (D-010): the rerun featsel seeds reproduce the discarded rows exactly (checked: all 42 overlapping rows, seeds 0–6 × 6 methods, have identical best fitness and evaluation counts).
Consequence: absolute times differ between sessions, so compare methods within one table (the same sitting), not across experiments.

---

## Open questions (resolve before submission)
- [x] Team members and student numbers → D-015
- [x] Real multi-machine run → D-016 (only if time permits)
- [x] Final parameter sizes (E, R) after measuring how long the smoke run takes → D-021
