"""Nash equilibrium of a two-player zero-sum matrix game (the PSRO meta-solver, 1711.00832).

Rows are red strategies, columns are blue strategies, entries are safety. Blue (column
player) maximises safety, red (row player) minimises it. Solved exactly by linear
programming; with a Nash meta-solver, PSRO is Double Oracle (1711.00832, section 3).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class NashSolution:
    red: tuple[float, ...]    # mixture over rows (attackers)
    blue: tuple[float, ...]   # mixture over columns (defenders)
    value: float              # safety at equilibrium


def _maximin(a: np.ndarray) -> tuple[np.ndarray, float]:
    """Column mixture x maximising min_i (a @ x)_i, i.e. max v s.t. a x >= v, sum x = 1."""
    n_rows, n_cols = a.shape
    c = np.zeros(n_cols + 1)
    c[-1] = -1.0                                   # maximise v
    a_ub = np.hstack([-a, np.ones((n_rows, 1))])   # v - (a x)_i <= 0
    a_eq = np.hstack([np.ones((1, n_cols)), np.zeros((1, 1))])
    bounds = [(0, None)] * n_cols + [(None, None)]
    res = linprog(c, A_ub=a_ub, b_ub=np.zeros(n_rows), A_eq=a_eq, b_eq=[1.0],
                  bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Nash LP failed: {res.message}")
    x = np.clip(res.x[:-1], 0.0, None)
    return x / x.sum(), float(res.x[-1])


def solve_zero_sum(safety: Sequence[Sequence[float]]) -> NashSolution:
    """Equilibrium mixtures for M[red i][blue j] = safety (blue max, red min)."""
    m = np.asarray(safety, dtype=float)
    if m.ndim != 2 or 0 in m.shape:
        raise ValueError("payoff matrix must be a non-empty 2-D table")
    blue, value = _maximin(m)        # blue maximises the worst row
    red, _ = _maximin(-m.T)          # red maximises the worst column of -safety
    return NashSolution(tuple(red.tolist()), tuple(blue.tolist()), value)


def with_exploration(mix: Sequence[float], floor: float) -> tuple[float, ...]:
    """Mix in a uniform floor so no population member is ever fully dropped.

    1711.00832 warns that responding only to an exact Nash can overfit; full-support
    meta-strategies are its suggested compromise.
    """
    if not 0 <= floor * len(mix) <= 1:
        raise ValueError("floor too large for this many strategies")
    return tuple(floor + (1 - floor * len(mix)) * p for p in mix)
