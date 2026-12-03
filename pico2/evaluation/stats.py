"""Statistics: Wilson intervals, paired McNemar (exact), seed-level t intervals, Holm correction, effect sizes."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as st


def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar(a: np.ndarray, b: np.ndarray):
    """Paired binary outcomes on identical episodes. Returns (b_only, a_only, exact two-sided p)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01 = int((~a & b).sum())
    n10 = int((a & ~b).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else min(1.0, 2 * st.binom.cdf(min(n01, n10), n, 0.5))
    return n01, n10, float(p)


def paired_diff_ci(a: np.ndarray, b: np.ndarray, z: float = 1.959964):
    """Mean difference (b - a) of paired binary outcomes with a normal-approximation CI."""
    d = np.asarray(b, float) - np.asarray(a, float)
    m = d.mean()
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    return float(m), (float(m - z * se), float(m + z * se))


def seed_ci(values):
    """t-interval over independent training seeds (the replication unit)."""
    v = np.asarray(values, float)
    if len(v) < 2:
        return float(v.mean()), (float("nan"), float("nan"))
    m, s = v.mean(), v.std(ddof=1)
    h = st.t.ppf(0.975, len(v) - 1) * s / math.sqrt(len(v))
    return float(m), (float(m - h), float(m + h))


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def cohens_h(p1: float, p2: float) -> float:
    return 2 * math.asin(math.sqrt(p2)) - 2 * math.asin(math.sqrt(p1))
