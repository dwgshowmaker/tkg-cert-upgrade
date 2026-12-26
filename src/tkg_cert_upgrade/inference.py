"""Paired block-resampling inference and multiplicity adjustments (Section 5.1, Appendix S2).

Implements:
- Circular block bootstrap via prefix sums (`circular_block_bootstrap`).
- Pointwise percentile intervals via linear order-statistic interpolation (`percentile_interval`).
- Exact two-sided binomial sign test excluding ties (`exact_sign_test`).
- Non-overlapping time-block sign-flip permutation test (`block_sign_flip_pvalues`).
- Holm-Bonferroni (`holm_bonferroni`) and Benjamini-Hochberg (`benjamini_hochberg`) adjustments.
- Paired contrast effect metrics (`paired_contrast_metrics`).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def circular_block_bootstrap(
    y: np.ndarray,
    block_len: int,
    rng: np.random.Generator,
    n_draws: int = 5000,
) -> np.ndarray:
    """Draw circular block bootstrap sums along axis 0 using prefix sums."""
    arr = np.asarray(y, dtype=np.int64)
    t = len(arr)
    assert t > 0 and block_len >= 1
    starts = rng.integers(0, t, size=(n_draws, (t + block_len - 1) // block_len))
    wrapped = arr[np.arange(t + block_len) % t]
    prefix = np.concatenate((np.zeros_like(arr[:1]), wrapped.cumsum(axis=0)), axis=0)
    out = np.zeros((n_draws, *arr.shape[1:]), dtype=np.int64)
    for j, start in enumerate(starts.T):
        width = min(block_len, t - j * block_len)
        out += prefix[start + width] - prefix[start]
    return out


def percentile_interval(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float, int]:
    """Compute a pointwise (1 - alpha) percentile interval over finite draws."""
    arr = np.asarray(values, dtype=float)
    finite = np.sort(arr[np.isfinite(arr)])
    if len(finite) == 0:
        return float("nan"), float("nan"), 0

    def quantile(p: float) -> float:
        k = p * (len(finite) - 1)
        lo = math.floor(k)
        hi = math.ceil(k)
        return float(finite[lo] + (finite[hi] - finite[lo]) * (k - lo))

    return quantile(alpha / 2.0), quantile(1.0 - alpha / 2.0), int(len(finite))


def exact_sign_test(pos: int, neg: int) -> float:
    """Exact two-sided binomial sign test p-value excluding ties."""
    n = pos + neg
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(pos, neg) + 1))
    return min(1.0, 2.0 * tail / (1 << n))


def block_sign_flip_pvalues(
    domain_diffs: Sequence[np.ndarray],
    block_len: int,
    n_draws: int = 49999,
    seed: int | None = None,
) -> np.ndarray:
    """Two-sided sign-flip permutation p-values over non-overlapping time blocks.

    Each element of `domain_diffs` is an integer array of shape `(T_d, K)` giving
    daily paired differences for `K` endpoints in domain `d`. Blocks restart at
    each domain boundary and retain short final blocks.
    """
    chunks = []
    for values in domain_diffs:
        arr = np.asarray(values, dtype=np.int64)
        for j in range(0, len(arr), block_len):
            chunks.append(arr[j : j + block_len].sum(axis=0))
    z = np.stack(chunks, axis=0)
    assert np.abs(z).sum(axis=0).max() < 2**53
    rng = np.random.default_rng((190517 + block_len) if seed is None else seed)
    signs = rng.integers(0, 2, size=(n_draws, len(z)), dtype=np.int8)
    observed = np.abs(z.sum(axis=0))
    extreme = np.ones(len(observed), dtype=np.int64)
    for part in np.array_split(signs, min(20, max(1, n_draws))):
        outcomes = (part.astype(float) * 2.0 - 1.0) @ z
        extreme += (np.abs(outcomes) >= observed).sum(axis=0)
    return extreme / float(n_draws + 1)


def holm_bonferroni(pvalues: Mapping[Any, float]) -> dict[Any, float]:
    """Step-down Holm-Bonferroni adjusted p-values."""
    rank = sorted(pvalues, key=pvalues.__getitem__)
    m = len(rank)
    adjusted: dict[Any, float] = {}
    running = 0.0
    for i, key in enumerate(rank):
        running = max(running, min(1.0, (m - i) * float(pvalues[key])))
        adjusted[key] = running
    return adjusted


def benjamini_hochberg(pvalues: Mapping[Any, float]) -> dict[Any, float]:
    """Step-up Benjamini-Hochberg FDR-adjusted q-values."""
    rank = sorted(pvalues, key=pvalues.__getitem__)
    m = len(rank)
    adjusted: dict[Any, float] = {}
    running = 1.0
    for i, key in enumerate(reversed(rank)):
        running = min(running, m * float(pvalues[key]) / (m - i))
        adjusted[key] = running
    return adjusted


def paired_contrast_metrics(x: np.ndarray, scale: float = 5.0) -> dict[str, np.ndarray]:
    """Compute paired contrast metrics from integer-scaled left/right totals.

    Parameters
    ----------
    x : ndarray of shape (..., 2, 4)
        Last two axes index `(main/comparator, [certificate, gain, delta_first, unique_paid])`,
        stored as integer multiples of `scale` (default 5 to represent 5-seed averages exactly).
    """
    arr = np.asarray(x, dtype=float)
    dc, dg, df, dp = np.moveaxis(arr[..., 0, :] - arr[..., 1, :], -1, 0)
    gain = arr[..., 0, 1] / scale
    other = arr[..., 1, 1] / scale
    paid = arr[..., 0, 3] / scale
    fee = arr[..., 1, 3] / scale

    def safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        return np.divide(num, den, out=np.full_like(den, np.nan, dtype=float), where=den > 0)

    unit_main = safe_div(paid, gain)
    unit_other = safe_div(fee, other)
    return {
        "cert_diff": dc / scale,
        "vs_novel": dg / scale,
        "vs_first": df / scale,
        "vs_unique_paid": dp / scale,
        "unit_main": unit_main,
        "unit_other": unit_other,
        "unit_ratio": safe_div(unit_main, unit_other),
        "fee_ratio": safe_div(paid, fee),
        "marginal_cost": safe_div(dp / scale, dg / scale),
        "equal_cost_gain": gain * safe_div(fee, paid) - other,
        "slack_08": (4.0 * dg - 5.0 * dp) / (5.0 * scale),
    }
