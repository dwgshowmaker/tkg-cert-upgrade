"""Dual-ledger safe policy upgrades (Algorithm 1, Section 4.2, Theorem 3 and Proposition 1).

Implements:
- Exact directional score-maximizing swap solver (`solve_swaps`) with total swap
  cap K and cold-exit cap H.
- Validation shadow pricing (`shadow_price`) and coverage-aware two-pass nomination
  (`nominate_preferred`, `no_reuse_nom`, `c_interleave`).
- Reserve rules (`pair_surplus`, `pair_floor`, `pair_boot`, `pair_all`, `plain`).
- Feedback allocators (`point_expected`, `previous_point`, `cbm_alloc`, `rand_alloc`).
- Deterministic prefix-safety verification (Theorem 3(a)), shared check accounting
  (Eq. 4), and causal perturbation auditing (Supplementary Section S6).
- Retrospective spend-capped replay (Eq. S2), Combo-2 and Lite-All (Section S9).
"""

from __future__ import annotations

import itertools
import math
import random
from operator import index
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np

from .certificate import hash_arrays

N0: int = 8
CREDIT_LEVELS: tuple[int, ...] = (0, 1, 2, 4, 8)
RESERVE_GUARDS: tuple[str, ...] = ("plain", "pair_boot", "pair_floor", "pair_surplus", "pair_all")

UpgradeFrame = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, tuple[tuple[int, int], ...]
]
UpgradeStep = tuple[dict[str, Any], dict[str, int], np.ndarray, np.ndarray]


def top_indices(
    scores: np.ndarray, indices: np.ndarray, k: int, ascending: bool = False
) -> np.ndarray:
    """Return up to k indices sorted stably by score (descending by default)."""
    if len(indices) > k:
        key = scores[indices] if ascending else -scores[indices]
        pivot = np.partition(key, k - 1)[k - 1]
        strictly_better = indices[key < pivot]
        indices = np.r_[strictly_better, indices[key == pivot][: k - len(strictly_better)]]
    return indices[np.argsort(scores[indices] if ascending else -scores[indices], kind="stable")]


def solve_swaps(
    p: np.ndarray,
    selected: np.ndarray,
    cold: np.ndarray,
    direction: np.ndarray,
    K: int,
    H: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact score-maximizing disjoint swaps under total cap K and cold-exit cap H."""
    blank = np.empty(0, dtype=int)
    if not K:
        return blank, blank
    H = min(K, H)
    parts = []
    for dr in (False, True):
        g = direction == dr
        add = top_indices(p, np.flatnonzero(g & ~selected), K)
        warm_exits = top_indices(p, np.flatnonzero(g & selected & ~cold), K, ascending=True)
        cold_exits = (
            top_indices(p, np.flatnonzero(g & selected & cold), H, ascending=True) if H else blank
        )
        parts.append((warm_exits, cold_exits, add))

    best_val = 0.0
    best_pair = (blank, blank)
    for h in range(H + 1):
        xs = []
        ys = []
        for m_cap, (warm_exits, cold_exits, add) in zip((h, H - h), parts):
            exits = np.concatenate((warm_exits, cold_exits[:m_cap]))
            exits = exits[np.argsort(p[exits], kind="stable")[: len(add)]]
            xs.append(exits)
            ys.append(add[: len(exits)])
        u = np.concatenate(xs)
        v = np.concatenate(ys)
        margin = p[v] - p[u]
        order = np.argsort(-margin, kind="stable")[:K]
        order = order[margin[order] > 1e-12]
        val = float(margin[order].sum())
        if val > best_val:
            best_pair = (u[order], v[order])
            best_val = val
    return best_pair


def shadow_price(schedule: tuple[Sequence[float], int], available: int, remain: int) -> float:
    """Lookup validation-calibrated shadow price rho_t (Supplementary Section S3)."""
    if remain <= 0:
        return 0.0
    values, v_cal = schedule
    idx = min(len(values) - 1, int(max(0, available - 1) * v_cal / remain))
    return float(values[idx])


def base_moves(
    p: np.ndarray,
    selected: np.ndarray,
    cold: np.ndarray,
    direction: np.ndarray,
    paid: np.ndarray,
    K: int,
    H: int,
    spare: int,
    lam: float,
    aware: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-pass swap selection without coverage bonus."""
    u, v = solve_swaps(p, selected, cold, direction, K, H)
    if not aware or not K or not lam:
        return u, v
    covered = np.zeros(len(p), dtype=bool)
    covered[paid] = True
    extra = u[~covered[u]][:spare]
    covered[extra] = True
    z = np.where(covered, p * (1.0 + lam), p + selected * lam)
    return solve_swaps(z, selected, cold, direction, K, H)


def nominate_preferred(
    p: np.ndarray,
    selected: np.ndarray,
    cold: np.ndarray,
    direction: np.ndarray,
    paid: np.ndarray,
    K: int,
    H: int,
    spare: int,
    lam: float,
    aware: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Coverage-aware nomination with 0.0025 reuse bonus (Section 4.2)."""
    if not aware or not K or len(paid) == 0:
        return base_moves(p, selected, cold, direction, paid, K, H, spare, lam, aware)
    u, _v = solve_swaps(p, selected, cold, direction, K, H)
    covered = np.zeros(len(p), dtype=bool)
    covered[paid] = True
    bonus = np.zeros(len(p), dtype=float)
    eps = 0.0025
    bonus[paid] = np.where(selected[paid], -eps, eps)
    covered[u[~covered[u]][:spare]] = True
    z = np.where(covered, p * (1.0 + lam), p + selected * lam)
    a, b = solve_swaps(z + bonus, selected, cold, direction, K, H)
    valid = (z[b] - z[a]) > 1e-12
    return a[valid], b[valid]


def fund_cold_pairs(
    cold_exit: np.ndarray, inherited: np.ndarray, slots: int
) -> np.ndarray:
    """Greedily pack the maximum number of disjoint cold-exit pairs into `slots`."""
    keep = ~cold_exit
    need = 2 - inherited[0].astype(int) - inherited[1].astype(int)
    cold_ix = np.flatnonzero(cold_exit)
    order = cold_ix[np.argsort(need[cold_ix], kind="stable")]
    keep[order[np.cumsum(need[order]) <= slots]] = True
    return keep


def apply_pair_floor(
    cold_exit: np.ndarray,
    inherited: np.ndarray,
    slots: int,
    balance: int,
    reserve: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Floor reserve rule `pair_floor` (Theorem 3(c))."""
    if balance - int(cold_exit.sum()) >= reserve:
        return np.ones_like(cold_exit), np.zeros_like(cold_exit)
    keep = fund_cold_pairs(cold_exit, inherited, slots)
    promised = cold_exit & keep
    room = max(0, balance - int(promised.sum()) - reserve)
    keep[np.flatnonzero(~keep)[:room]] = True
    return keep, promised


def apply_pair_surplus(
    cold_exit: np.ndarray,
    inherited: np.ndarray,
    slots: int,
    balance: int,
    reserve: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Surplus reserve rule `pair_surplus` (Algorithm 1, Theorem 3(c))."""
    room = max(0, balance - reserve)
    tail = cold_exit.copy()
    tail[np.flatnonzero(cold_exit)[:room]] = False
    keep = fund_cold_pairs(tail, inherited, slots)
    return keep, keep & tail


class PaidRadius:
    """Empirical Bernstein radius r_n for `c_interleave` (Supplementary Section S3)."""

    def __init__(self) -> None:
        self.n = 0
        self.mu = 0.0
        self.ss = 0.0

    def add(self, residual: float) -> None:
        self.n += 1
        delta = residual - self.mu
        self.mu += delta / self.n
        self.ss += delta * (residual - self.mu)

    def value(self) -> float:
        n = self.n
        if n < 2:
            return 1.0
        h = math.log(2 * n + 2)
        return min(
            1.0,
            math.sqrt(2.0 * max(0.0, self.ss) / (n - 1) * h / n) + 14.0 * h / (3.0 * (n - 1)),
        )


def choose_expected(
    pool: Sequence[tuple[float, int, int, bool, bool]],
    budget: int,
    mode: str = "expected",
) -> tuple[list[tuple[float, int, int, bool, bool]], list[tuple[float, int, int, bool, bool]]]:
    """Select up to `budget` unpaid endpoints by Expected refund phi(i) or FIFO (`blind`).

    Pool items are tuples `(q_ref, step, row_idx, is_exit, is_cold)`.
    """
    take = min(budget, len(pool))
    if not take:
        return [], list(pool)
    if mode == "blind":
        order = sorted(range(len(pool)), key=lambda i: pool[i][1:3])
    else:
        assert mode == "expected"
        order = sorted(
            range(len(pool)),
            key=lambda i: (-pool[i][0] * (1 + int(pool[i][4])), *pool[i][1:3]),
        )
    chosen = [pool[i] for i in order[:take]]
    rest = [pool[i] for i in order[take:]]
    return chosen, rest


def choose_variant_allocation(
    pool: Sequence[tuple[float, int, int, bool, bool]],
    budget: int,
    mode: str,
    rng: random.Random | None,
) -> tuple[list[tuple[float, int, int, bool, bool]], list[tuple[float, int, int, bool, bool]]]:
    """Select up to `budget` unpaid endpoints under `cbm_alloc` (variance) or `rand_alloc`."""
    n = len(pool)
    take = min(budget, n)
    if not take:
        return [], list(pool)
    if mode == "cbm_alloc":
        order = sorted(
            range(n),
            key=lambda k: (-pool[k][0] * (1.0 - pool[k][0]), pool[k][1], pool[k][2]),
        )
        chosen_idx = order[:take]
    else:
        assert mode == "rand_alloc" and rng is not None
        chosen_idx = rng.sample(range(n), take)
    paid_set = set(chosen_idx)
    return [pool[k] for k in chosen_idx], [r for k, r in enumerate(pool) if k not in paid_set]


def plan_upgrade_step(
    t: int,
    frame: UpgradeFrame,
    account: np.ndarray,
    pending: list[tuple[float, int, int, bool, bool]],
    schedule: tuple[Sequence[float], int],
    remain: int,
    policy: str,
    c0: int,
    guard: str,
    tau: float = 0.0,
    variant: str = "point_expected",
    rng: random.Random | None = None,
    radius: PaidRadius | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[float, int, int, bool, bool]],
    list[tuple[float, int, int, bool, bool]],
    np.ndarray,
    int,
    int,
    dict[str, int],
]:
    """Plan one upgrade batch using only current public features and prior settled state."""
    ids, p, selected, cold, direction, B, cap, bill = frame
    slots = cap - len(bill)
    assert 0 <= slots <= cap <= B

    cur = {b for a, b in bill if a == t}
    j = np.flatnonzero(np.isin(ids, list(cur)))
    K = min(int(account[0]), B)
    H = min(int(account[1]), K)
    lam = shadow_price(schedule, K, remain)

    if variant == "no_reuse_nom":
        u, v = nominate_preferred(
            p, selected, cold, direction, np.empty(0, dtype=int), K, H, slots, lam, True
        )
    elif variant == "c_interleave":
        assert radius is not None
        u, v = solve_swaps(p, selected, cold, direction, K, H)
        keep_mask = np.zeros(len(u), dtype=bool)
        for dr in (False, True):
            dr_ids = np.flatnonzero(direction[u] == dr)
            order = dr_ids[np.argsort(-(p[v[dr_ids]] - p[u[dr_ids]]), kind="stable")]
            keep_mask[order[::2]] = True
        keep_mask &= (p[v] - p[u]) > 2.0 * radius.value()
        u, v = u[keep_mask], v[keep_mask]
    else:
        u, v = nominate_preferred(p, selected, cold, direction, j, K, H, slots, lam, True)

    raw = len(u)
    if tau > 0.0:
        good = (p[v] - p[u]) > tau
        u, v = u[good], v[good]
    roi_removed = raw - len(u)

    warm = int(np.count_nonzero(selected & ~cold))
    balance = int(account[1])
    proposed_c = int(cold[u].sum())
    inherited = np.isin(np.r_[u, v], j).reshape(2, len(u))

    floor_on = guard == "pair_floor" and bool(c0)
    surplus_on = guard == "pair_surplus" and bool(c0)
    reserve = c0 if (floor_on or surplus_on) else 0
    room = max(0, balance - reserve)
    active = bool(
        c0
        and (
            guard == "pair_all"
            or (guard == "pair_boot" and balance <= N0)
            or (floor_on and balance - proposed_c < reserve)
            or (surplus_on and proposed_c > room)
        )
    )

    removed = 0
    promised = np.zeros(len(u), dtype=bool)
    if active and proposed_c:
        if surplus_on:
            keep, promised = apply_pair_surplus(cold[u], inherited, slots, balance, reserve)
        elif floor_on:
            keep, promised = apply_pair_floor(cold[u], inherited, slots, balance, reserve)
        else:
            keep = fund_cold_pairs(cold[u], inherited, slots)
            promised = cold[u] & keep
        removed = int((~keep).sum())
        u, v = u[keep], v[keep]
        inherited = inherited[:, keep]
        promised = promised[keep]

    debit = np.array([len(u), int(cold[u].sum())], dtype=int)
    assert len(u) == len(v) <= K and debit[1] <= H
    assert selected[u].all() and not selected[v].any()
    assert np.array_equal(direction[u], direction[v])
    assert len(np.unique(u)) == len(u) and len(np.unique(v)) == len(v)

    endpoints = np.r_[u, v]
    inherited_flat = inherited.ravel()
    cold_pair = np.tile(cold[u], 2)
    pair_inherited = int((cold_pair & inherited_flat).sum())
    committed = np.tile(promised, 2)
    f = int(promised.sum())
    unfund = int(debit[1]) - f
    assert 0 <= unfund and int(debit[1]) + removed == proposed_c
    if surplus_on:
        assert unfund == min(room, proposed_c) and f <= min(balance, reserve)
        assert balance - unfund >= min(balance, reserve)
        assert slots < 2 * reserve or removed == 0
    if floor_on and unfund:
        assert balance - f - unfund >= reserve

    reserved = committed & ~inherited_flat
    prepay = int(reserved.sum())
    spare = slots - prepay
    assert spare >= 0
    credit = int((committed & inherited_flat).sum())
    effective = H
    if active:
        paid_limit = (slots + credit) // 2
        effective = min(
            H, room + paid_limit if surplus_on else max(paid_limit, room if floor_on else 0)
        )
    if surplus_on:
        assert prepay <= 2 * reserve
    assert int(debit[1]) <= effective

    pool_size = len(pending) + len(endpoints) - int(inherited_flat.sum())
    diagnostics: dict[str, int] = {
        "pool": pool_size,
        "saturated": int(pool_size >= slots),
        "K": K,
        "H": H,
        "pace_limit": B,
        "roi_removed": roi_removed,
        "raw_pairs": raw,
        "warm": warm,
        "start_n": int(account[0]),
        "start_c": int(account[1]),
        "guard_on": int(active),
        "guard_removed": removed,
        "H_eff": effective,
        "pair_promised": f,
        "pair_inherited": pair_inherited,
    }

    pending_work = list(pending)
    if policy == "point_expected":
        direct: list[int] = []
        for idx, is_paid in zip(endpoints, inherited_flat | reserved):
            if is_paid:
                direct.append(int(idx))
            else:
                q_ref = float(1.0 - p[idx] if selected[idx] else p[idx])
                pending_work.append((q_ref, t, int(idx), bool(selected[idx]), bool(cold[idx])))
        if variant in ("cbm_alloc", "rand_alloc"):
            chosen_pool, tail = choose_variant_allocation(pending_work, spare, variant, rng)
        else:
            chosen_pool, tail = choose_expected(pending_work, spare, mode="expected")
        late = [r for r in chosen_pool if r[1] < t]
        extra_ids = [r[2] for r in chosen_pool if r[1] == t]
        q_arr = np.asarray(direct + extra_ids, dtype=int)
        funded = np.isin(endpoints, q_arr)
    else:
        assert policy == "previous_point"
        avail = np.flatnonzero(~(inherited_flat | reserved))
        value = np.r_[
            (1.0 - p[u]) * (1 + cold[u].astype(float)),
            p[v] * (1 + cold[v].astype(float)),
        ]
        exits = avail[avail < len(u)]
        extra_pos = exits[np.argsort(p[u[exits]], kind="stable")[:spare]]
        left = spare - len(extra_pos)
        if left:
            extra_pos = np.r_[extra_pos, top_indices(value, avail[avail >= len(u)], left)]
        ok = inherited_flat | reserved
        ok[extra_pos] = True
        q_arr = endpoints[ok]
        funded = ok
        left = spare - len(extra_pos)
        old_sorted = sorted(pending_work, reverse=True)
        late, tail = old_sorted[:left], old_sorted[left:]
        for pos in np.flatnonzero(~ok):
            idx = endpoints[pos]
            tail.append((float(value[pos]), t, int(idx), bool(selected[idx]), bool(cold[idx])))
        extra_ids = list(extra_pos)

    assert len(tail) + prepay + len(extra_ids) + len(late) == pool_size
    assert prepay + len(extra_ids) + len(late) == min(slots, pool_size)

    fully = funded[: len(u)] & funded[len(u) :]
    cc = cold[u] & cold[v]
    diagnostics.update(
        pair_funded=int((cold[u] & fully).sum()),
        cc_pairs=int(cc.sum()),
        cc_funded=int((cc & fully).sum()),
        pair_new=int((cold_pair & ~inherited_flat & funded).sum()),
        reserve=reserve,
        proposed_c=proposed_c,
        unfund=unfund,
        prepay=prepay,
        promised_inherited=credit,
    )
    assert fully[promised].all() and diagnostics["pair_funded"] >= f
    assert 2 * f == prepay + credit and prepay <= diagnostics["pair_new"]
    if (floor_on or surplus_on) and slots == 0 and not f:
        assert balance - debit[1] >= min(balance, reserve)

    return np.sort(u), np.sort(v), q_arr, late, tail, debit, len(j), int(inherited_flat.sum()), diagnostics


def spend_capped_capacity(
    capacity: int,
    certificate: int,
    previous_spend: int,
    new_certificate: int,
    comparator_cumulative: int,
) -> int:
    """Return effective capacity |J_t| + s_t^eq for Eq. (S2).

    The full certificate consumes physical slots. Only its previously unseen
    keys count toward the cumulative distinct spend.
    """
    capacity, certificate, previous_spend, new_certificate, comparator_cumulative = map(
        index, (capacity, certificate, previous_spend, new_certificate, comparator_cumulative)
    )
    if not (0 <= new_certificate <= certificate <= capacity and min(previous_spend, comparator_cumulative) >= 0):
        raise ValueError("Expected nonnegative counts with new_certificate <= certificate <= capacity")
    slots = min(capacity - certificate, max(0, comparator_cumulative - previous_spend - new_certificate))
    return certificate + slots


def play_spend_capped_stream(
    frames: Iterable[UpgradeFrame],
    T: int,
    schedule: tuple[Sequence[float], int],
    receipt: Callable[[int, int], bool],
    comparator_cumulative: Iterable[int],
    **options: Any,
) -> Iterator[UpgradeStep]:
    """Replay a frozen certificate against a comparator's cumulative distinct cost.

    Supply one cumulative count per step, in order. The usual play_upgrade_stream
    options apply. Each diagnostics dict includes original_full, new_certificate,
    cumulative_unique_paid and comparator_cumulative. A cap below the mandatory
    certificate spend raises ValueError before any upgrade receipt is requested.
    """
    return play_upgrade_stream(
        frames, T, schedule, receipt, comparator_cumulative=iter(comparator_cumulative), **options
    )


def play_upgrade_stream(
    frames: Iterable[UpgradeFrame],
    T: int,
    schedule: tuple[Sequence[float], int],
    receipt: Callable[[int, int], bool],
    policy: str = "point_expected",
    strict: bool = False,
    c0: int = 8,
    guard: str = "pair_surplus",
    tau: float = 0.0,
    variant: str | None = None,
    seed: int = 0,
    *,
    comparator_cumulative: Iterable[int] | None = None,
) -> Iterator[UpgradeStep]:
    """Run Algorithm 1 over public frames, committing actions before receipts.

    Combine variant="no_reuse_nom" with policy="previous_point" for Blind
    nomination and exit-first allocation. Supply S2 bills for Combo-2 or
    cbm_query bills for Lite-All. Both reuse the actual bills at settlement.
    """
    assert np.isfinite(tau) and tau >= 0.0
    assert policy in ("point_expected", "previous_point")
    assert c0 in CREDIT_LEVELS and guard in RESERVE_GUARDS
    active_variant = variant or policy
    assert active_variant in (
        "point_expected",
        "previous_point",
        "cbm_alloc",
        "rand_alloc",
        "c_interleave",
        "no_reuse_nom",
    )

    account = np.array([N0, c0], dtype=int)
    charged: set[tuple[int, int]] = set()
    own: set[tuple[int, int]] = set()
    seen_union: set[tuple[int, int]] = set()
    pending: list[tuple[float, int, int, bool, bool]] = []
    history: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    rng = random.Random(seed)
    radius = PaidRadius() if active_variant == "c_interleave" else None

    if comparator_cumulative is None:
        stream = ((t, frame, None) for t, frame in enumerate(frames))
    else:
        stream = zip(range(T), frames, map(index, comparator_cumulative), strict=True)
    previous_limit = 0
    for t, frame, limit in stream:
        ids, p, selected, cold, direction, B, cap, bill = frame
        history.append((ids, p, selected, cold))
        old_bill = {(a, b) for a, b in bill if a < t}
        cur_bill = {b for a, b in bill if a == t}
        assert len(old_bill) + len(cur_bill) == len(bill) and charged.isdisjoint(bill)
        charged.update(bill)

        overlap = len(old_bill & own)
        if limit is not None:
            assert 0 <= len(bill) <= cap <= B
            if limit < previous_limit:
                raise ValueError(f"Comparator cumulative spend decreased at step {t}")
            previous_limit = limit
            original_cap = cap
            new_certificate = len(set(bill) - seen_union)
            assert new_certificate == len(bill) - overlap
            cap = spend_capped_capacity(cap, len(bill), len(seen_union), new_certificate, limit)
            if len(seen_union) + new_certificate > limit:
                raise ValueError(f"Comparator cap cannot cover the full certificate at step {t}")
            frame = (ids, p, selected, cold, direction, B, cap, bill)

        auto: list[tuple[float, int, int, bool, bool]] = []
        waiting: list[tuple[float, int, int, bool, bool]] = []
        for rec in pending:
            _, s_step, i_pos, _, _ = rec
            if (s_step, int(history[s_step][0][i_pos])) in old_bill:
                auto.append(rec)
            else:
                waiting.append(rec)
        assert not strict or (not old_bill and not waiting)

        out, add, q_arr, late, pending, debit, nj, inherited, info = plan_upgrade_step(
            t=t,
            frame=frame,
            account=account,
            pending=waiting,
            schedule=schedule,
            remain=T - 1 - t,
            policy=policy,
            c0=c0,
            guard=guard,
            tau=tau,
            variant=active_variant,
            rng=rng,
            radius=radius,
        )
        if strict:
            pending = []
        info["pending_c"] = sum(int(r[4]) for r in pending)
        # Theorem 3(a) bounds both prefix losses before any current refund.
        account -= debit
        assert int(account.min()) >= 0

        moves = [(t, int(i)) for i in q_arr] + [(s_step, i_pos) for _, s_step, i_pos, _, _ in late + auto]
        keys = {(s_step, int(history[s_step][0][i_pos])) for s_step, i_pos in moves}
        assert len(keys) == len(moves) and own.isdisjoint(keys)
        own.update(keys)

        new_count = len(q_arr) - inherited
        reuse = inherited + len(auto)
        extra = new_count + len(late)
        assert len(keys & set(bill)) == reuse and len(keys - charged) == extra

        cost = len(bill) + extra
        assert 0 <= overlap <= cost <= cap <= B
        week_union = set(bill) | keys
        assert len(week_union - seen_union) == cost - overlap

        yy = np.array([bool(receipt(s_step, i_pos)) for s_step, i_pos in moves], dtype=bool)
        xx = np.array([bool(history[s_step][2][i_pos]) for s_step, i_pos in moves], dtype=bool)
        cc = np.array([bool(history[s_step][3][i_pos]) for s_step, i_pos in moves], dtype=bool)
        account += np.array([int((yy ^ xx).sum()), int(((yy ^ xx) & cc).sum())], dtype=int)

        used_radius = radius.value() if radius is not None else 0.0
        if radius is not None:
            for s_step, phys_id in sorted(week_union - seen_union):
                h_ids, h_p, _, _ = history[s_step]
                pos = int(np.searchsorted(h_ids, phys_id))
                if pos < len(h_ids) and int(h_ids[pos]) == phys_id:
                    label = bool(receipt(s_step, pos))
                    radius.add(float(label) - float(h_p[pos]))
        seen_union.update(week_union)
        if limit is not None:
            assert len(seen_union) <= limit
            assert 0 <= cost - overlap <= cost <= cap <= original_cap <= B
            assert account[0] >= 0 and account[1] >= 0
            info.update(
                original_full=original_cap,
                new_certificate=new_certificate,
                cumulative_unique_paid=len(seen_union),
                comparator_cumulative=limit,
            )

        if info["reserve"]:
            assert account[1] >= min(info["start_c"], info["reserve"]) - info["pair_promised"]
            if guard == "pair_floor" and info["unfund"]:
                assert account[1] >= info["reserve"]
            if cap == len(bill) and not info["pair_promised"]:
                assert account[1] >= min(info["start_c"], info["reserve"])

        sig = hash_arrays(ids[out], ids[add], np.asarray(sorted(keys), dtype="<i4").reshape(-1, 2))
        row: dict[str, Any] = {
            "step": t,
            "full": cap,
            "certificate": len(bill),
            "old_calls": len(old_bill),
            "slots": cap - len(bill),
            "retained_menu": nj,
            "reused": reuse,
            "upgrade": extra,
            "new": new_count,
            "retry": len(late),
            "paid": cost,
            "overlap": overlap,
            "unique_paid": cost - overlap,
            "B": B,
            "swaps": len(out),
            "depart_c": int(debit[1]),
            "bal": int(account[0]),
            "bal_c": int(account[1]),
            "radius": used_radius,
            "sha": sig,
        }
        yield row, info, out, add


def overlay_trajectory(
    ws: Sequence[Mapping[str, Any]],
    menus: Sequence[tuple[Any, ...]],
    bills: Sequence[Sequence[tuple[int, int]]],
    policy: str = "point_expected",
    strict: bool = False,
    c0: int = 8,
    guard: str = "pair_surplus",
    tau: float = 0.0,
    variant: str | None = None,
    seed: int = 0,
    *,
    comparator_cumulative: Iterable[int] | None = None,
) -> Iterator[dict[str, Any]]:
    """Check realized prefix safety for ordinary or spend-capped replay (Theorem 3(a))."""
    assert len(ws) == len(menus)
    frames = ((*menus[t][:5], ws[t]["B"], len(ws[t]["i"]), tuple(b)) for t, b in enumerate(bills))

    def receipt(s_step: int, i_pos: int) -> bool:
        return bool(menus[s_step][5][i_pos])

    net = np.zeros(2, dtype=int)
    initial = 0
    trajectory = play_upgrade_stream(
        frames=frames,
        T=len(ws),
        schedule=ws[0]["price"]["point"],
        receipt=receipt,
        policy=policy,
        strict=strict,
        c0=c0,
        guard=guard,
        tau=tau,
        variant=variant,
        seed=seed,
        comparator_cumulative=comparator_cumulative,
    )
    for row, info, out, add in trajectory:
        t = row["step"]
        _, _, _, cold, _, y, meta, orig = menus[t]
        plus = int(y[add].sum())
        loss = int(y[out].sum())
        first = int((y[add] & cold[add]).sum() - (y[out] & cold[out]).sum())
        net += [plus - loss, first]
        initial += int(orig)
        assert np.all(net + np.array([N0, c0]) >= np.array([row["bal"], row["bal_c"]]))
        assert initial >= 0 and net[1] + initial >= -c0
        assert net[0] >= -N0 and net[1] >= -c0
        assert 0 <= row["unique_paid"] <= row["paid"] <= row["full"] <= row["B"]
        a_dep, b_dep, h_dep = ws[t]["totals"]["deploy"]
        yield {
            "step": t,
            "time": meta["time"],
            "full": row["full"],
            "certificate": row["certificate"],
            "old_calls": row["old_calls"],
            "slots": row["slots"],
            "retained_menu": row["retained_menu"],
            "reused": row["reused"],
            "upgrade": row["upgrade"],
            "new": row["new"],
            "retry": row["retry"],
            "paid": row["paid"],
            "overlap": row["overlap"],
            "unique_paid": row["unique_paid"],
            "B": row["B"],
            "swaps": row["swaps"],
            "depart_c": row["depart_c"],
            "wins": plus,
            "loss": loss,
            "gain": plus - loss,
            "delta_first": first,
            "prefix_n": int(net[0]),
            "prefix_all": int(net[0]),
            "prefix_c": int(net[1]),
            "prefix_orig": int(net[1] + initial),
            "novel": meta["novel"],
            "total": meta["total"],
            "fresh": meta["fresh"],
            "found": a_dep + plus - loss,
            "hits": b_dep + plus - loss,
            "first": h_dep + first,
            "bal": row["bal"],
            "bal_c": row["bal_c"],
            "radius": row["radius"],
            "sha": row["sha"],
            **info,
            "cold_exit_hits": int((y[out] & cold[out]).sum()),
            "cold_entry_hits": int((y[add] & cold[add]).sum()),
        }


def audit_upgrade_causality(
    frames: Sequence[UpgradeFrame],
    labels: Sequence[np.ndarray],
    schedule: tuple[Sequence[float], int],
    variant: str = "point_expected",
    strict: bool = False,
    c0: int = 8,
    guard: str | None = None,
    seed: int = 0,
    *,
    policy: str | None = None,
    comparator_cumulative: Sequence[int] | None = None,
) -> tuple[list[tuple[dict[str, Any], dict[str, int], tuple[int, ...], tuple[int, ...]]], set[tuple[int, int]]]:
    """Verify unpaid-endpoint label flip invariance and future-cutoff invariance (Appendix S6)."""
    guard_name = guard if guard is not None else ("pair_surplus" if c0 else "plain")
    if policy is None:
        policy = "previous_point" if variant == "previous_point" else "point_expected"
    T = len(frames)
    if comparator_cumulative is not None and len(comparator_cumulative) != T:
        raise ValueError("Expected one cumulative spend limit per frame")

    def run_once(
        active_frames: Sequence[Any], flip: set[tuple[int, int]], cut: int
    ) -> tuple[list[tuple[dict[str, Any], dict[str, int], tuple[int, ...], tuple[int, ...]]], set[tuple[int, int]]]:
        paid_keys: set[tuple[int, int]] = set()

        def receipt(s_step: int, i_pos: int) -> bool:
            paid_keys.add((s_step, i_pos))
            return bool(labels[s_step][i_pos]) ^ ((s_step, i_pos) in flip)

        gen = play_upgrade_stream(
            frames=iter(active_frames),
            T=T,
            schedule=schedule,
            receipt=receipt,
            policy=policy,
            strict=strict,
            c0=c0,
            guard=guard_name,
            variant=variant,
            seed=seed,
            comparator_cumulative=(
                None if comparator_cumulative is None else itertools.islice(comparator_cumulative, cut)
            ),
        )
        out = [(r, x, tuple(u.tolist()), tuple(v.tolist())) for r, x, u, v in itertools.islice(gen, cut)]
        return out, paid_keys

    ref, paid = run_once(frames, set(), T)
    all_positions = {(s, i) for s in range(T) for i in range(len(labels[s]))}
    unpaid = all_positions - paid
    alt, paid_alt = run_once(frames, unpaid, T)
    assert alt == ref and paid_alt == paid

    blank = (
        np.empty(0, dtype=int),
        np.empty(0, dtype=float),
        np.empty(0, dtype=bool),
        np.empty(0, dtype=bool),
        np.empty(0, dtype=bool),
        0,
        0,
        (),
    )
    for cut in range(1, T):
        truncated = list(frames[:cut]) + [blank] * (T - cut)
        prefix, _ = run_once(truncated, set(), cut)
        assert prefix == ref[:cut]

    return ref, paid
