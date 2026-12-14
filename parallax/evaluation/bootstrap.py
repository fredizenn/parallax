"""Percentile bootstrap over queries (fixed seed)."""
from __future__ import annotations

import random


def mean_ci(values: list, n: int = 1000, seed: int = 13, alpha: float = 0.05) -> tuple:
    vals = [v for v in values if v == v]              # drop NaN
    if not vals:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return sum(vals) / len(vals), means[int(alpha / 2 * n)], means[int((1 - alpha / 2) * n) - 1]


def paired_diff_ci(a: list, b: list, n: int = 1000, seed: int = 13, alpha: float = 0.05) -> tuple:
    """Mean of a - b over the same queries, with CI (are two systems really different?)."""
    pairs = [(x, y) for x, y in zip(a, b) if x == x and y == y]
    rng = random.Random(seed)
    diffs = sorted(sum(x - y for x, y in (rng.choice(pairs) for _ in pairs)) / len(pairs) for _ in range(n))
    return sum(x - y for x, y in pairs) / len(pairs), diffs[int(alpha / 2 * n)], diffs[int((1 - alpha / 2) * n) - 1]