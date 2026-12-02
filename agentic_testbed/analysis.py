"""Closed-form reliability model (Section 3.4) and statistics helpers."""

from __future__ import annotations

import math
from typing import Tuple


def step_success(epsilon: float, recall: float = 0.0, retries: int = 0) -> float:
    """Probability that one step eventually succeeds.

    Each attempt is correct w.p. (1-eps), silently wrong w.p. eps*(1-d), or
    detected and retried w.p. eps*d, for at most ``retries`` retries:
        s = (1-eps) * sum_{j=0..r} (eps*d)^j
    """
    q = epsilon * recall
    return (1.0 - epsilon) * sum(q ** j for j in range(retries + 1))


def task_success(k: int, epsilon: float, recall: float = 0.0, retries: int = 0) -> float:
    return step_success(epsilon, recall, retries) ** k


def half_life_horizon(epsilon: float, recall: float = 0.0, retries: int = 0) -> float:
    """Number of steps at which task success falls to 50%."""
    s = step_success(epsilon, recall, retries)
    if s >= 1.0:
        return math.inf
    return math.log(0.5) / math.log(s)


def success_ceiling(epsilon: float, recall: float) -> float:
    """Limit of per-step success as retries -> infinity: (1-eps)/(1-eps*d)."""
    return (1.0 - epsilon) / (1.0 - epsilon * recall)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
