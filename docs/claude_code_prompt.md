# Kickoff prompt for Claude Code

Paste the text below into Claude Code, opened in the `parallel_genetic_algorithms` folder.

---

You are implementing my INF443 Distributed Systems course project in this repository: a distributed "Evolving Fast and Slow" genetic
algorithm (arXiv 2005.05268) that uses FastAPI workers. It is applied to three problems (TSP berlin52, linear-regression weights, feature selection),
compared with standard GAs on speed and accuracy, plus the bonus comparison with the island model.

First read `CLAUDE.md`, then `docs/design.md` (the spec), `docs/decisions.md` (accepted decisions) and `docs/tasks.md` (the phased checklist).
Treat design.md as the contract for interfaces, schemas, parameters and output formats.

Then work through `docs/tasks.md` **Phases 0 to 7, in order, without stopping to ask me** unless something is truly blocking (for example, a missing
Python install). For each phase:
1. Implement it.
2. Write the tests listed for it and run the phase's **Check**. Fix failures before moving on.
3. Tick the items in `docs/tasks.md`, log any deviation from the design as a new `D-0xx` in `docs/decisions.md`, and `git commit`.

Important requirements:
- Workers are stateless; `/evolve` is a plain `def` endpoint; the coordinator uses `httpx.AsyncClient` + `asyncio.gather`.
- `LocalExecutor` and `RemoteExecutor` must produce identical results for the same seed. Add the test.
- Error-type-aware fault handling (reassign on ConnectError, back off and retry on timeout/5xx, never retry 4xx), with a test that kills a worker mid-run.
- `run_experiment.py --spawn-workers N` must start and stop local workers itself, so that you can run everything end to end on this Windows machine.
- Develop with `smoke.yaml`. In Phase 6, time the smoke run first and size E1 so it finishes in about 60 minutes. Log the chosen sizes in decisions.md.
- Never invent numbers. Everything in `results/` must come from real runs.

When you finish, give me:
- the final contents of `results/summary.md` (accuracy and speed tables for the 3 problems × all methods, including the island model), the list of figures,
- what deviated from the design and why,
- any open issues, and how to reproduce each experiment (one command each).
