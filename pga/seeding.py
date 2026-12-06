"""Deterministic seed derivation.

Every random stream in the project comes from ``SeedSequence([run_seed, epoch, lane_index])``, so a task's
result depends only on its inputs and never on which worker ran it or how many retries happened (D-010).

Epoch 0 is reserved for initial populations; evolution epochs are numbered from 1.
"""

from __future__ import annotations

import numpy as np

INIT_EPOCH = 0


def task_seed(run_seed: int, epoch: int, lane_index: int) -> int:
    """Return the integer seed of one task (one lane or island in one epoch)."""
    seq = np.random.SeedSequence([int(run_seed), int(epoch), int(lane_index)])
    return int(seq.generate_state(1)[0])


def make_rng(run_seed: int, epoch: int, lane_index: int) -> np.random.Generator:
    """Return a Generator seeded by :func:`task_seed`."""
    return np.random.default_rng(task_seed(run_seed, epoch, lane_index))


def init_rng(run_seed: int, lane_index: int = 0) -> np.random.Generator:
    """Generator used to build the initial population of one lane or island."""
    return make_rng(run_seed, INIT_EPOCH, lane_index)
