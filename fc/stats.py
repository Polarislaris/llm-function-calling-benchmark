"""Statistics helpers. Bootstrap settings match the proposal: 10,000 resamples, 95% CI, seed 0.

(McNemar, paired bootstrap and Holm correction will be added here for the final comparisons.)
"""
from __future__ import annotations

import numpy as np

N_BOOT = 10_000
SEED = 0


def bootstrap_ci(x, n: int = N_BOOT, seed: int = SEED) -> list[float]:
    """95% percentile bootstrap CI of the mean of 0/1 (or real) values."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]
