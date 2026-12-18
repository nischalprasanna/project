"""Statistics for logical error rates: confidence intervals and paired comparisons.

A logical error rate is estimated from a binomial experiment: ``k`` failures in
``n`` shots. The naive estimate ``k / n`` has a naive error bar
``sqrt(p (1 - p) / n)``, but that bar is wrong exactly where we care most: when
``k`` is small (it gives a zero-width bar at ``k = 0``). We use the **Wilson score
interval** instead, which behaves well for small ``k``.

Comparing two decoders: both decoders see the *same* shots, so their errors are
correlated, and comparing two independent error bars is overly conservative.
The right test is a *paired* one: count the shots where only decoder A fails (``a_only``)
and where only decoder B fails (``b_only``). Shots where both or neither fail say
nothing about which is better. Under the null hypothesis "A and B are equally good",
``a_only`` ~ Binomial(a_only + b_only, 1/2). This is McNemar's exact test.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binomtest


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``k / n``.

    Args:
        k: Number of failures.
        n: Number of trials (shots). Must be > 0.
        z: Normal quantile. 1.96 gives a 95% interval.

    Returns:
        ``(low, high)`` bounds on the true failure probability.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    phat = k / n
    denom = 1 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def per_round_error_rate(p_shot: float, rounds: int) -> float:
    """Convert a per-shot logical error rate into a per-round rate.

    If each round independently flips the logical qubit with probability ``e``, then
    after ``r`` rounds the qubit is flipped an odd number of times with probability
    ``P = (1 - (1 - 2e)^r) / 2``. Solving for ``e`` gives this function. It is useful for
    comparing experiments with different numbers of rounds. Our main plots use the
    per-shot rate, since every experiment here uses ``rounds = d``.
    """
    if not 0 <= p_shot < 0.5:
        raise ValueError("per-shot rate must be in [0, 0.5)")
    return (1 - (1 - 2 * p_shot) ** (1 / rounds)) / 2


def paired_comparison(errors_a: np.ndarray, errors_b: np.ndarray) -> dict:
    """McNemar exact test on two decoders' per-shot failures over the same shots.

    Args:
        errors_a, errors_b: boolean arrays (same length), True where that decoder failed.

    Returns:
        dict with ``a_only``, ``b_only`` (disagreement counts) and ``p_value`` (two-sided).
        A small p-value means the difference between the decoders is unlikely to be
        sampling noise.
    """
    errors_a = np.asarray(errors_a, dtype=bool)
    errors_b = np.asarray(errors_b, dtype=bool)
    if errors_a.shape != errors_b.shape:
        raise ValueError("arrays must have the same shape")
    a_only = int(np.sum(errors_a & ~errors_b))
    b_only = int(np.sum(~errors_a & errors_b))
    return {"a_only": a_only, "b_only": b_only, "p_value": mcnemar_p_value(a_only, b_only)}


def paired_ratio_interval(only_a: int, only_b: int, both: int, z: float = 1.96) -> tuple[float, float, float]:
    """Ratio of two decoders' error counts on shared shots, with a paired confidence interval.

    With ``both`` shots where A and B both fail, ``only_a`` where only A fails and
    ``only_b`` where only B fails, the ratio of error rates is

        ratio = (both + only_a) / (both + only_b).

    All of the uncertainty about *which decoder is better* sits in how the
    ``n = only_a + only_b`` disagreements split. We put a Wilson interval on that split,
    ``theta = only_a / n``, and push its ends through
    ``(both + n * theta) / (both + n * (1 - theta))``. Treating ``both`` as fixed makes
    this an approximation, but it is much tighter (and fairer) than dividing two
    independent error bars, because the decoders agree on most shots.

    Returns:
        ``(ratio, low, high)``. If B never fails the ratio is ``inf``.
    """
    n = only_a + only_b
    if both + only_b == 0:
        return math.inf, math.inf, math.inf
    ratio = (both + only_a) / (both + only_b)
    if n == 0:
        return ratio, ratio, ratio
    lo_t, hi_t = wilson_interval(only_a, n, z)

    def to_ratio(theta: float) -> float:
        denom = both + n * (1 - theta)
        return math.inf if denom == 0 else (both + n * theta) / denom

    return ratio, to_ratio(lo_t), to_ratio(hi_t)


def mcnemar_p_value(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar p-value from the two disagreement counts."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    return float(binomtest(a_only, n, 0.5, alternative="two-sided").pvalue)
