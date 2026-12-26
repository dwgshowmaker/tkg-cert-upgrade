"""Offline minimum deployment certificates, release depth, and dormancy bounds.

Implements:
- Theorem 1(a): Totally unimodular linear program for the minimum full-horizon
  certificate size O of a fixed deployment trajectory.
- Theorem 1(c): Single-release worst-case query depth R_h.
- Theorem 2(a): Future-release feasibility and permanent-dormancy depth R_Q.
- Independent schedule verifier for release certification under hard or
  unconstrained per-step verification limits.
"""

from __future__ import annotations

import hashlib
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import linprog

SUPPORT_NOVEL = 0
SUPPORT_FIRST = 1
SUPPORT_COMMON = 2

# Six grouped outcome classes per step:
# (novel=0, novel=1, first=0, first=1, common=0, common=1)
TOUCH = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 1], [1, 1]], dtype=int)
ONE = TOUCH * (np.arange(6)[:, None] % 2)
ZERO = TOUCH - ONE


def hash_arrays(*arrays: Iterable[int] | np.ndarray) -> str:
    """Compute a deterministic SHA-256 digest of integer array shapes and bytes."""
    h = hashlib.sha256()
    for arr in arrays:
        a = np.asarray(arr, dtype="<i4")
        h.update(str(a.shape).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def relevant_classes(
    n: int, c: int, h: int, a: int, b: int, d: int
) -> tuple[bool, bool, bool]:
    """Return whether novel-only, first-interaction-only, and common keys are relevant."""
    return (n < h and n < c + b, c < h and c < n + a, min(n, c) < h)


def single_release_depth(n: int, c: int, h: int, a: int, b: int, d: int) -> int:
    """Worst-case adaptive query depth R_h for a single release (Theorem 1(c))."""
    rn, rc, rd = relevant_classes(n, c, h, a, b, d)
    return a * int(rn) + b * int(rc) + d * int(rd)


def dormancy_depth(
    n: int, c: int, a: int, b: int, d: int, q_n: int = 0, q_c: int = 0
) -> int:
    """Active/reactivatable key count R_Q under exclusive arrival bounds (Theorem 2(a)).

    Setting q_n = q_c = 0 yields R^infinity = lim_{h -> infinity} R_h.
    """
    return d + a * int(n < c + b + q_c) + b * int(c < n + a + q_n)


def _strict_prefix_cumsum(x: np.ndarray) -> np.ndarray:
    """Strict cumulative sum over earlier steps: sum_{tau < t} x[tau]."""
    return x.cumsum(axis=0) - x


def validate_omission_plan(
    balances: np.ndarray,
    releases: np.ndarray,
    caps: np.ndarray,
    group_counts: np.ndarray,
    omissions: np.ndarray,
) -> bool:
    """Check whether omitting `omissions` preserves every release across all completions."""
    lo = balances - _strict_prefix_cumsum(omissions @ ONE)
    hi = balances + _strict_prefix_cumsum(omissions @ ZERO)
    return all(
        np.array_equal(releases, np.minimum(caps, bound.min(axis=1)))
        for bound in (lo, hi)
    )


def minimum_certificate_lp(
    balances: np.ndarray,
    releases: np.ndarray,
    caps: np.ndarray,
    group_counts: np.ndarray,
    deadline: int | None = None,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Compute an integral maximum-omission plan via totally unimodular LP (Theorem 1(a)).

    Parameters
    ----------
    balances : ndarray of shape (T, 2)
        Realized full-information deployment balances (N_t^dep, C_t^dep) before each release.
    releases : ndarray of shape (T,)
        Realized baseline releases g_t = min(h_t, N_t^dep, C_t^dep).
    caps : ndarray of shape (T,)
        Release caps h_t at each step.
    group_counts : ndarray of shape (T, 6)
        Counts of support keys per step in the 6 classes:
        [novel_0, novel_1, first_0, first_1, common_0, common_1].
    deadline : int, optional
        If provided, disallow omissions at steps >= deadline.

    Returns
    -------
    omissions : ndarray of shape (T, 6), dtype int
        Optimal integral omission counts per step and support-outcome class.
    cuts : tuple[int, int]
        Last binding failure-exclusion step indices (u, v) for the two accounts.
    """
    b = np.asarray(balances, dtype=int)
    k = np.asarray(releases, dtype=int)
    cap = np.asarray(caps, dtype=int)
    g = np.asarray(group_counts, dtype=int)

    T = len(g)
    if T == 0:
        return np.zeros((0, 6), dtype=int), (0, 0)

    t = np.arange(T)
    binding = (k < cap)[:, None] & (b == k[:, None])
    last_n = int(max(t[binding[:, 0] & ~binding[:, 1]], default=0))
    last_c = int(max(t[binding[:, 1] & ~binding[:, 0]], default=0))
    last_tie = int(max(t[binding.all(axis=1)], default=0))

    # Order novel prefix constraints forward and first-interaction constraints backward
    # so every success column has the consecutive-ones property (totally unimodular).
    A = np.kron(np.tri(T, k=-1, dtype=int), ONE.T)
    order = np.r_[2 * t, 2 * t[::-1] + 1]
    A = A[order]
    assert np.all(np.abs(np.diff(A, axis=0, prepend=0, append=0)).sum(axis=0) <= 2)
    rhs = (b - k[:, None]).ravel()[order]

    best_sum = -1
    best_x: np.ndarray | None = None
    best_cut = (0, 0)

    candidate_cuts = sorted({(max(last_n, last_tie), last_c), (last_n, max(last_c, last_tie))})
    for u, v in candidate_cuts:
        forced_zero = ((t[:, None] < np.array([u, v])) @ TOUCH.T) > 0
        ub = np.where(forced_zero, 0, g).ravel()
        if deadline is not None:
            ub[6 * deadline :] = 0
        res = linprog(
            -np.ones(len(ub)),
            A_ub=A,
            b_ub=rhs,
            bounds=np.column_stack([np.zeros_like(ub), ub]),
            method="highs-ds",
        )
        assert res.success and np.abs(res.x - np.round(res.x)).max() < 1e-7
        x = np.round(res.x).astype(int).reshape(g.shape)
        assert validate_omission_plan(b, k, cap, g, x)
        assert (x <= g).all() and (x >= 0).all()
        total = int(x.sum())
        if total > best_sum:
            best_sum = total
            best_x = x
            best_cut = (u, v)

    assert best_x is not None
    return best_x, best_cut


def minimum_certificate_cost(
    balances: np.ndarray,
    releases: np.ndarray,
    caps: np.ndarray,
    group_counts: np.ndarray,
) -> int:
    """Return the offline minimum full-horizon certificate cost O (excluding step T-1)."""
    g = np.asarray(group_counts, dtype=int)
    if len(g) <= 1:
        return 0
    omissions, _ = minimum_certificate_lp(balances, releases, caps, g)
    return int(g[:-1].sum() - omissions[:-1].sum())


def reference_releases(
    trace: Sequence[tuple[int, int, Sequence[tuple[tuple[int, int], int, float, bool]]]],
    outcomes: Mapping[tuple[int, int], int],
    init_balances: tuple[int, int] = (8, 0),
) -> list[dict[str, int]]:
    """Compute realized full-information releases g_t along a trace."""
    n, c = init_balances
    ref: list[dict[str, int]] = []
    T = len(trace)
    for t, (h, _B, items) in enumerate(trace):
        k = min(n, c, h)
        ref.append({"k": k, "n": n, "c": c, "h": h})
        n -= k
        c -= k
        if t + 1 < T:
            for key, support, _p, _known in items:
                bit = int(outcomes[key])
                n += bit * int(support != SUPPORT_FIRST)
                c += bit * int(support != SUPPORT_NOVEL)
    return ref


def certify_schedule(
    trace: Sequence[tuple[int, int, Sequence[tuple[tuple[int, int], int, float, bool]]]],
    outcomes: Mapping[tuple[int, int], int],
    step_rows: Sequence[Mapping[str, int]],
    bills: Sequence[Sequence[tuple[int, int]]],
    ref_releases: Sequence[Mapping[str, int]],
    cap_mode: str | None = "I",
    init_balances: tuple[int, int] = (8, 0),
) -> bool:
    """Independently verify that a certificate schedule certifies every published release.

    Returns True iff the schedule completes all T steps without ambiguity or violation,
    and False iff it aborts cleanly at an ambiguous step whose lower and upper releases
    genuinely disagree.
    """
    low = [int(init_balances[0]), int(init_balances[1])]
    hi = low.copy()
    support_map: dict[tuple[int, int], int] = {}
    published = 0

    for t, (evt, bill) in enumerate(zip(step_rows, bills, strict=True)):
        h, B, items = trace[t]

        def settle_key(key: tuple[int, int]) -> None:
            bit = int(outcomes[key])
            kind = support_map.pop(key)
            for acc in (0, 1):
                if kind != 1 - acc:
                    low[acc] += bit
                    hi[acc] -= 1 - bit

        assert len(bill) == len(set(bill)) == int(evt["cost"])
        old_needed = int(evt["old_needed"])
        for key in bill[:old_needed]:
            assert key[0] < t
            settle_key(key)

        if evt["aborted"]:
            assert min(h, *low) != min(h, *hi)
            return False

        k = min(h, *low)
        assert k == min(h, *hi) == int(evt["k"]) == int(ref_releases[t]["k"])
        for acc in (0, 1):
            low[acc] -= k
            hi[acc] -= k

        for key, kind, _p, _known in items:
            support_map[key] = kind
            hi[0] += int(kind != SUPPORT_FIRST)
            hi[1] += int(kind != SUPPORT_NOVEL)

        for key in bill[old_needed:]:
            settle_key(key)

        assert all(0 <= lo_v <= hi_v for lo_v, hi_v in zip(low, hi))
        if cap_mode == "I":
            cap_limit = len(items)
        elif cap_mode == "B":
            cap_limit = B
        else:
            cap_limit = 10**9
        assert len(bill) <= cap_limit
        published += 1

    assert published == len(trace)
    return True
