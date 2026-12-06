"""Travelling salesman problem on a TSPLIB instance (default: berlin52, optimum 7542).

Encoding: a permutation of 0..n-1. Fitness = -tour length (TSPLIB EUC_2D rounding).
Crossover: ordered crossover (OX1). Mutation: with probability ``rate`` per child, one inversion (2-opt move).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pga.problems.base import Individual, fitness_gap_pct

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "tsp"
KNOWN_OPTIMA = {"berlin52": 7542}


def load_tsplib_coords(path: Path) -> np.ndarray:
    """Read the NODE_COORD_SECTION of a TSPLIB file into an (n, 2) float array, in node order."""
    text = path.read_text()
    body = text.split("NODE_COORD_SECTION", 1)[1]
    rows: list[tuple[int, float, float]] = []
    for line in body.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "EOF":
            break
        rows.append((int(parts[0]), float(parts[1]), float(parts[2])))
    rows.sort(key=lambda r: r[0])
    return np.array([[x, y] for _, x, y in rows], dtype=float)


def load_tsplib_tour(path: Path) -> np.ndarray:
    """Read a TSPLIB .tour file and return the tour as 0-based city indices."""
    body = path.read_text().split("TOUR_SECTION", 1)[1]
    tour: list[int] = []
    for tok in body.split():
        if tok in ("-1", "EOF"):
            break
        tour.append(int(tok) - 1)
    return np.array(tour, dtype=np.int64)


def euc2d_matrix(coords: np.ndarray) -> np.ndarray:
    """TSPLIB EUC_2D distance matrix: nint(sqrt(dx^2 + dy^2)) = int(sqrt(d) + 0.5)."""
    diff = coords[:, None, :] - coords[None, :, :]
    d = np.sqrt((diff**2).sum(axis=-1))
    return np.floor(d + 0.5).astype(np.int64)


class TSPProblem:
    """TSP with OX1 crossover and inversion mutation."""

    name = "tsp"
    maximize = True

    def __init__(self, instance: str = "berlin52", optimum: float | None = None) -> None:
        self.instance = instance
        self.coords = load_tsplib_coords(DATA_DIR / f"{instance}.tsp")
        self.dist = euc2d_matrix(self.coords)
        self.n = len(self.coords)
        self.genome_length = self.n
        self.optimum = float(optimum if optimum is not None else KNOWN_OPTIMA[instance])
        self._next = (np.arange(self.n) + 1) % self.n  # position of the successor of each position

    # --- genotype operations -------------------------------------------------------------------------------------
    def random_individual(self, rng: np.random.Generator) -> Individual:
        return rng.permutation(self.n).astype(np.int64)

    def tour_length(self, tour: Individual) -> int:
        return int(self.dist[tour, tour[self._next]].sum())

    def fitness(self, ind: Individual) -> float:
        return -float(self.tour_length(ind))

    def crossover(self, a: Individual, b: Individual, rng: np.random.Generator) -> Individual:
        """Ordered crossover (OX1): copy a[i:j] from parent a, fill the rest in parent b's order starting after j."""
        n = self.n
        i, j = sorted(rng.choice(n + 1, size=2, replace=False))
        child = np.full(n, -1, dtype=np.int64)
        child[i:j] = a[i:j]
        used = np.zeros(n, dtype=bool)
        used[a[i:j]] = True
        order = np.concatenate((b[j:], b[:j]))  # b's genes starting at position j
        fill = order[~used[order]]
        positions = (np.arange(j, j + n - (j - i)) % n)
        child[positions] = fill
        return child

    def mutate(self, ind: Individual, rate: float, rng: np.random.Generator) -> Individual:
        """With probability ``rate``, reverse one random segment (an inversion / 2-opt move)."""
        out = ind.copy()
        if rng.random() < rate:
            i, j = sorted(rng.choice(self.n, size=2, replace=False))
            out[i : j + 1] = out[i : j + 1][::-1]
        return out

    # --- wire format ---------------------------------------------------------------------------------------------
    def to_json(self, ind: Individual) -> list:
        return [int(x) for x in ind]

    def from_json(self, data: list) -> Individual:
        return np.asarray(data, dtype=float).astype(np.int64)

    def key(self, ind: Individual) -> bytes:
        return ind.tobytes()

    def is_valid(self, ind: Individual) -> bool:
        return len(ind) == self.n and np.array_equal(np.sort(ind), np.arange(self.n))

    # --- metrics -------------------------------------------------------------------------------------------------
    def reference(self) -> dict[str, Any]:
        return {"optimum_length": self.optimum}

    def reference_fitness(self) -> float:
        return -self.optimum

    def gap_pct(self, fitness: float) -> float:
        return fitness_gap_pct(fitness, self.reference_fitness())

    def objective(self, ind: Individual) -> dict[str, Any]:
        length = self.tour_length(ind)
        return {"tour_length": length, "gap_pct": (length - self.optimum) / self.optimum * 100.0}

    def target_reached(self, ind: Individual, fitness: float, target: dict[str, Any]) -> bool:
        return self.gap_pct(fitness) <= float(target.get("gap_pct", 10.0))
