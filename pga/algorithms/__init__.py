"""Algorithm strategies. Each one is ``async def run(problem_spec, cfg, executor, seed) -> RunResult``."""

from pga.algorithms import efs, island, standard

ALGORITHMS = {"standard": standard.run, "efs": efs.run, "island": island.run}

__all__ = ["ALGORITHMS", "efs", "island", "standard"]
