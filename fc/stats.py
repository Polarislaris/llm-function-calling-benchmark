"""Statistics helpers. Bootstrap settings match the proposal: 10,000 resamples, 95% CI, seed 0.

    bootstrap_ci        CI of one run's mean (per-config accuracy)
    paired_bootstrap    CI of the paired difference between two runs on the same samples
    mcnemar_exact       exact McNemar test on the discordant pairs
    holm                Holm step-down correction for a family of p-values
    interaction_ci      2x2 difference-in-differences (does the LoRA gain depend on the prompt?)
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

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


def paired_bootstrap(a, b, n: int = N_BOOT, seed: int = SEED) -> dict:
    """Paired difference mean(b) - mean(a) with a 95% percentile bootstrap CI.

    a[i] and b[i] must be the same test sample. Samples are resampled as pairs, so the CI keeps
    the correlation between the two runs (which is what makes it narrower than two separate CIs).
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape and a.ndim == 1 and len(a) > 0, "need two aligned, non-empty vectors"
    d = b - a
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(d.mean()), "ci": [float(lo), float(hi)]}


def mcnemar_exact(a, b) -> dict:
    """Exact (binomial) McNemar test for two aligned 0/1 vectors.

    Only discordant pairs carry information: under H0 (both runs equally accurate) a discordant
    pair is "only a right" or "only b right" with probability 1/2 each. Two-sided p-value.
    """
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    assert a.shape == b.shape and a.ndim == 1, "need two aligned vectors"
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"only_a": only_a, "only_b": only_b, "both": int((a & b).sum()),
            "neither": int((~a & ~b).sum()), "p": float(p)}


def holm(pvals) -> list[float]:
    """Holm step-down adjusted p-values (controls the family-wise error rate), in input order.

    Sort ascending, multiply the k-th smallest by (m - k + 1), keep the running maximum so the
    adjusted values stay monotone, cap at 1.
    """
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return [float(x) for x in adj]


def interaction_ci(a, b, c, d, n: int = N_BOOT, seed: int = SEED) -> dict:
    """2x2 interaction (d - b) - (c - a): LoRA gain with demos minus LoRA gain without.

    Supplementary: not one of the four pre-planned comparisons, so it is not in the Holm family.
    """
    a, b, c, d = (np.asarray(x, dtype=float) for x in (a, b, c, d))
    v = (d - b) - (c - a)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(v.mean()), "ci": [float(lo), float(hi)]}
