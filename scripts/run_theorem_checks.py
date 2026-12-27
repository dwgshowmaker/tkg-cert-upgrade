"""Run finite-instance and exact synthetic verification checks for Theorems 1–3, Proposition 1, and Propositions S1–S2.

No external datasets, model checkpoints, or replay ledgers are required.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache, lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import comb, exp, prod
from pathlib import Path
from random import Random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tkg_cert_upgrade import (
    RESERVE_GUARDS,
    apply_pair_floor,
    apply_pair_surplus,
    bernstein_lcb,
    dormancy_depth,
    fund_cold_pairs,
    minimum_certificate_lp,
    nominate_preferred,
    overlay_trajectory,
    shadow_price,
    simulate_s2,
    single_release_depth,
    validate_omission_plan,
)

SUPPORT_VEC = ((1, 0), (0, 1), (1, 1))


@lru_cache(None)
def _det(mat: tuple[tuple[int, ...], ...]) -> int:
    if not mat:
        return 1
    return sum(
        ((-1) ** j) * val * _det(tuple(r[:j] + r[j + 1 :] for r in mat[1:]))
        for j, val in enumerate(mat[0])
        if val
    )


def _truth_table(n: int, c: int, h: int, types: tuple[int, ...]) -> list[int]:
    return [
        min(
            h,
            n + sum(int(v != 1) for i, v in enumerate(types) if (mask >> i) & 1),
            c + sum(int(v != 0) for i, v in enumerate(types) if (mask >> i) & 1),
        )
        for mask in range(1 << len(types))
    ]


def _bool_degree(vals: list[int], m: int) -> int:
    arr = vals.copy()
    for i in range(m):
        for j in range(1 << m):
            if (j >> i) & 1:
                arr[j] -= arr[j ^ (1 << i)]
    return max([j.bit_count() for j, v in enumerate(arr) if v] + [0])


def verify_theorem1() -> dict[str, int]:
    """Verify Theorem 1(a)-(d): TU-LP, delayed replies, R_h depth, and search bounds."""
    # 1(a) Total unimodularity on T=4 nontrivial columns
    tu_minors = 0
    for T in range(1, 5):
        order = [(t, 0) for t in range(T)] + [(t, 1) for t in reversed(range(T))]
        mat = [
            tuple(int(t > s and vec[j]) for t, j in order)
            for s in range(T)
            for vec in SUPPORT_VEC
        ]
        for col in mat:
            assert "101" not in "".join(map(str, col)).strip("0")
            assert sum(x != y for x, y in zip((0,) + col, col + (0,))) <= 2
        if T == 4:
            nontrivial = [row[1:-1] for row in mat if any(row)]
            for k in range(1, 7):
                for rows in combinations(nontrivial, k):
                    for cols in combinations(range(6), k):
                        sub = tuple(tuple(r[j] for j in cols) for r in rows)
                        assert abs(_det(sub)) <= 1
                        tu_minors += 1

    # 1(a) LP optimum vs. exhaustive counterfactual omission enumeration
    rng = Random(13107)
    lp_masks = 0
    for run in range(112):
        T = 1 + run % 5
        init = (rng.randrange(3), rng.randrange(3))
        h = [rng.randrange(4) for _ in range(T)]
        data = sorted((rng.randrange(T), rng.randrange(3), rng.randrange(2)) for _ in range(run % 7))
        m = len(data)

        def trace_fn(y: tuple[int, ...]) -> tuple[tuple[int, ...], list[tuple[int, int]]]:
            cash = list(init)
            b_hist: list[tuple[int, int]] = []
            k_hist: list[int] = []
            for t in range(T):
                b_hist.append((cash[0], cash[1]))
                k_val = min(h[t], cash[0], cash[1])
                k_hist.append(k_val)
                cash[0] -= k_val
                cash[1] -= k_val
                for i, (s, v, _) in enumerate(data):
                    if t == s and y[i]:
                        cash[0] += SUPPORT_VEC[v][0]
                        cash[1] += SUPPORT_VEC[v][1]
            return tuple(k_hist), b_hist

        truth = tuple(item[2] for item in data)
        target, b_hist = trace_fn(truth)
        g = np.zeros((T, 6), dtype=int)
        for t, v, z in data:
            g[t, 2 * v + z] += 1
        x, _ = minimum_certificate_lp(np.array(b_hist), np.array(target), np.array(h), g)
        assert validate_omission_plan(np.array(b_hist), np.array(target), np.array(h), g, x)

        alternatives = {y: trace_fn(y)[0] for y in product(range(2), repeat=m)}
        best = 0
        for omitted in product(range(2), repeat=m):
            feasible = all(
                path == target
                for y, path in alternatives.items()
                if all(omitted[i] or y[i] == truth[i] for i in range(m))
            )
            lp_masks += 1
            if feasible:
                best = max(best, sum(omitted))
        assert best == int(x.sum()) and (g[-1] == x[-1]).all()

    # 1(b) Delayed replies lower bound (T-1 vs O=1)
    delayed_masks = 0
    for T in range(2, 11):
        base_caps = [0, 1] + [0] * (T - 2)
        for p_idx in range(T - 1):
            caps = base_caps.copy()
            caps[p_idx + 1] = 1

            def run_stream(flip_step: int) -> list[int]:
                n_b, c_b = 8, 0
                out = []
                for t_i, cap_v in enumerate(caps):
                    k_v = min(n_b, c_b, cap_v)
                    out.append(k_v)
                    n_b -= k_v
                    c_b += int(t_i == flip_step) - k_v
                return out

            a_seq, b_seq = run_stream(-1), run_stream(p_idx)
            assert caps[: p_idx + 1] == base_caps[: p_idx + 1]
            assert a_seq[: p_idx + 1] == b_seq[: p_idx + 1]
            assert a_seq[p_idx + 1] == 0 and b_seq[p_idx + 1] == 1
        for keep in product(range(2), repeat=T - 1):
            offline = all(
                not z[0]
                for z in product(range(2), repeat=T - 1)
                if not any(u and v for u, v in zip(z, keep))
            )
            assert offline == bool(keep[0])
            delayed_masks += 1

    # 1(c) Single-release worst-case query depth R_h vs Boolean degree
    depth_checked = 0
    for a, b, d in product(range(6), repeat=3):
        m = a + b + d
        if m > 5:
            continue
        types = (0,) * a + (1,) * b + (2,) * d
        for n, c, h in product(range(5), range(5), range(5)):
            vals = _truth_table(n, c, h, types)
            rel = [i for i in range(m) if any(v != vals[x ^ (1 << i)] for x, v in enumerate(vals))]
            r = single_release_depth(n, c, h, a, b, d)
            assert r == len(rel)
            high_deg = max([_bool_degree([int(v >= th) for v in vals], m) for th in range(1, h + 1)] + [0])
            assert high_deg == r
            depth_checked += 1

    # 1(d) Search for sufficient successes (single-account Yao bound + dual-account error bound)
    yao_cases = 0
    for m in range(1, 7):
        for k in range(1, m + 1):
            for s in range(m + 1):
                @lru_cache(None)
                def opt_tree(remaining: int, successes: int) -> int:
                    rem_n = remaining.bit_count()
                    if not rem_n or successes >= k:
                        return 0
                    weight = comb(rem_n, s - successes) if 0 <= s - successes <= rem_n else 0
                    costs = []
                    for i in range(m):
                        if (remaining >> i) & 1:
                            nxt = remaining ^ (1 << i)
                            costs.append(weight + opt_tree(nxt, successes) + opt_tree(nxt, successes + 1))
                    assert min(costs) == max(costs)
                    return min(costs)

                expected_opt = Fraction(opt_tree((1 << m) - 1, 0), comb(m, s))
                formula = Fraction(k * (m + 1), s + 1) if s >= k else Fraction(m)
                assert expected_opt == formula
                yao_cases += 1

    dual_cases = 0
    rng2 = Random(13014)
    for m in range(5):
        for types in product(range(3), repeat=m):
            for n, c, h in ((0, 0, 0), (0, 0, 1), (0, 1, 2), (2, 1, 2), (1, 1, 3), (1, 0, 3), (1, 2, 2)):
                truth = _truth_table(n, c, h, types)

                @lru_cache(None)
                def active_bits(known: int, y_bits: int) -> tuple[int, ...]:
                    compat = [u for u in range(1 << m) if (u & known) == y_bits]
                    return tuple(
                        i
                        for i in range(m)
                        if not ((known >> i) & 1)
                        and any(truth[x] != truth[x ^ (1 << i)] for x in compat)
                    )

                initial = active_bits(0, 0)
                for actual, tgt in enumerate(truth):
                    good = lambda i: (actual >> i) & 1
                    opt_c = min(
                        mask.bit_count()
                        for mask in range(1 << m)
                        if not active_bits(mask, actual & mask)
                    )
                    true_sc = tuple(good(i) * 4 for i in range(m))
                    scores_list = [
                        true_sc,
                        tuple(4 - p for p in true_sc),
                        (2,) * m,
                        tuple(rng2.randrange(5) for _ in range(m)),
                    ]
                    for score in scores_list:
                        def rank_key(i: int, both: bool) -> tuple[int, int, int, int]:
                            return (-int(score[i] >= 2), -int(types[i] == 2 and both), -score[i], i)

                        known = j_plus = f_q = 0
                        lo = [n, c]
                        while remain := active_bits(known, actual & known):
                            both = max(lo) < h
                            counts = [
                                sum(types[i] == side and not ((known >> i) & 1) for i in range(m))
                                for side in (0, 1)
                            ]
                            side = min((0, 1), key=lambda a_i: (lo[a_i], counts[a_i], a_i))
                            cand = tuple(i for i in remain if types[i] in (2, side))
                            chosen = min(cand, key=lambda idx: rank_key(idx, both))
                            known |= 1 << chosen
                            if good(chosen):
                                j_plus += int(both and types[chosen] == 2)
                                lo[0] += SUPPORT_VEC[types[chosen]][0]
                                lo[1] += SUPPORT_VEC[types[chosen]][1]
                            else:
                                f_q += 1
                        spent = known.bit_count()
                        assert opt_c <= spent <= len(initial) and min(h, *lo) == tgt
                        dual_cases += 1
                        if tgt == h:
                            A = max(h - n, 0)
                            B = max(h - c, 0)
                            D_star = min(A, B, sum(good(i) for i, v in enumerate(types) if v == 2))
                            assert opt_c == A + B - D_star
                            assert spent == opt_c + f_q + (D_star - j_plus)
                            bad = [i for i in initial if not good(i)]
                            yes = [i for i in initial if good(i)]
                            e_f = sum(
                                any(
                                    rank_key(i, b_flag) < rank_key(t_i, b_flag)
                                    and (types[i] == 2 or types[t_i] == 2 or types[i] == types[t_i])
                                    for t_i in yes
                                    for b_flag in (False, True)
                                )
                                for i in bad
                            )
                            e_d = sum(
                                types[i] == 2
                                and any(types[t_i] != 2 and rank_key(t_i, True) < rank_key(i, True) for t_i in yes)
                                for i in yes
                            )
                            assert spent <= min(len(initial), opt_c + e_f + min(D_star, e_d))

    return {
        "thm1a_tu_minors": tu_minors,
        "thm1a_lp_masks": lp_masks,
        "thm1b_delayed_masks": delayed_masks,
        "thm1c_depth_tables": depth_checked,
        "thm1d_yao_strata": yao_cases,
        "thm1d_dual_instances": dual_cases,
    }


def verify_theorem2() -> dict[str, int]:
    """Verify Theorem 2(a)-(c): dormancy R_Q, finite games, conservation, and equal-cost timing."""
    @cache
    def baskets(limit: int) -> tuple[tuple[int, int, int], ...]:
        return tuple(
            (i, j, k)
            for i in range(limit + 1)
            for j in range(limit - i + 1)
            for k in range(limit - i - j + 1)
        )

    @cache
    def supports(lim: int, delta: int, equal: int, paired: int) -> tuple[tuple[int, int, int], ...]:
        return tuple(
            m
            for m in baskets(lim)
            if (sum(m) == lim or not equal) and max(m[0], m[1]) <= delta and m[2] >= paired
        )

    @cache
    def groups(arrival: tuple[int, int, int], left: int) -> tuple[tuple[int, int, int], ...]:
        return tuple(m for m in baskets(left) if all(i <= j for i, j in zip(m, arrival)))

    def paid_state(s: tuple[int, int, int, int, int], kind: int, bit: int) -> tuple[int, int, int, int, int]:
        n, c, a, b, d = s
        w = [a, b, d]
        w[kind] -= 1
        return n + bit * int(kind != 1), c + bit * int(kind != 0), w[0], w[1], w[2]

    def count_game(floor_v: int, ceil_v: int, delta: int, coupled: int, equal: int):
        @cache
        def win(s: tuple[int, int, int, int, int], rounds: int) -> bool:
            n, c, a, b, d = s
            high = min(n + a + d, c + b + d)
            return all(
                pre(s, rounds, L, h, L)
                for L in range(floor_v, ceil_v + 1)
                for h in range((min(L, high) if coupled else high) + 1)
            )

        @cache
        def pre(s: tuple[int, int, int, int, int], rounds: int, L: int, h: int, left: int) -> bool:
            n, c, a, b, d = s
            g = min(h, n, c)
            if g == min(h, n + a + d, c + b + d):
                if rounds == 1:
                    return True
                rem = (n - g, c - g, a, b, d)
                return all(post(rem, rounds, arr, left) for arr in supports(L, delta, equal, g if coupled else 0))
            return left > 0 and any(
                all(pre(paid_state(s, k, y), rounds, L, h, left - 1) for y in (0, 1))
                for k, cnt in enumerate((a, b, d))
                if cnt
            )

        @cache
        def post(s: tuple[int, int, int, int, int], rounds: int, arr: tuple[int, int, int], left: int) -> bool:
            n, c, a, b, d = s
            if left and any(
                all(post(paid_state(s, k, y), rounds, arr, left - 1) for y in (0, 1))
                for k, cnt in enumerate((a, b, d))
                if cnt
            ):
                return True
            for pick in groups(arr, left):
                wa, wb, wd = (old + fresh - bought for old, fresh, bought in zip((a, b, d), arr, pick))
                if all(
                    win((n + x + z, c + y + z, wa, wb, wd), rounds - 1)
                    for x, y, z in product(*(range(k + 1) for k in pick))
                ):
                    return True
            return False

        return win, lambda: (win.cache_clear(), pre.cache_clear(), post.cache_clear())

    game_states = 0
    for coupled, equal in product((0, 1), repeat=2):
        for floor_v in (0, 1, 2):
            ceil_v = min(2, floor_v + 1)
            for delta in range(ceil_v + 1):
                win, clear = count_game(floor_v, ceil_v, delta, coupled, equal)
                for steps in (1, 2, 3):
                    m_eff = max(1, floor_v) if coupled else floor_v
                    Q_bound = (steps - 1) * delta
                    for n, c in product(range(3), repeat=2):
                        for a, b, d in baskets(3):
                            s = (n, c, a, b, d)
                            exact = win(s, steps)
                            buffered = dormancy_depth(n, c, a, b, d, Q_bound, Q_bound) <= m_eff
                            assert not buffered or exact
                            if not coupled:
                                assert exact == buffered
                            game_states += 1
                clear()

    # Theorem 2(b) dormancy crossing threshold & 2(c) equal-cost timing
    crossing_cases = 0
    timing_cases = 0
    for size in range(1, 6):
        for n, c in product(range(3), repeat=2):
            for a, b, d in baskets(size):
                if a + b + d != size or c >= n + a or not b:
                    continue
                for pa, pb, pd in product(range(a + 1), range(b), range(d + 1)):
                    rem_a, rem_b, rem_d = a - pa, b - pb, d - pd
                    for x, y, z in product(range(pa + 1), range(pb + 1), range(pd + 1)):
                        u, v = n + x + z, c + y + z
                        rem_types = (0,) * rem_a + (1,) * rem_b + (2,) * rem_d
                        vals = _truth_table(u, v, 100, rem_types)
                        rel_ids = [
                            i
                            for i in range(len(rem_types))
                            if any(val != vals[m_bits ^ (1 << i)] for m_bits, val in enumerate(vals))
                        ]
                        dormant_c = not any(rem_types[i] == 1 for i in rel_ids)
                        assert dormant_c == (y + (pa - x) >= (n + a - c))
                        crossing_cases += 1
        for C in range(1, size):
            for a_new in range(1, C + 1):
                for d_new in range(C - a_new + 1):
                    b_new = C - a_new - d_new
                    for m_gap in range(a_new):
                        for x_succ in range(m_gap + 1):
                            # Buying old vs buying new batch at equal cost C < W=size
                            old_depth = single_release_depth(0, m_gap, 100, a_new, size - C + b_new, d_new)
                            new_depth = single_release_depth(x_succ, m_gap, 100, 0, size, 0)
                            assert old_depth == size and new_depth == 0
                            timing_cases += 1

    return {
        "thm2a_game_states": game_states,
        "thm2b_crossing_cases": crossing_cases,
        "thm2c_equal_cost_timing": timing_cases,
    }


def verify_theorem3_and_prop_s1() -> dict[str, int]:
    """Verify Theorem 3(a)-(c) and Proposition S1 exact ruin bounds."""
    # 3(a)-(b) Prefix bounds & zero initial credit
    prefix_checks = 0
    for k in range(1, 4):
        outcomes = list(product((0, 1), repeat=2 * k))
        for cold in product((0, 1), repeat=2 * k):
            for sign in product((0, 1), repeat=2 * k):
                out = [i for i in range(k) if sign[i]]
                inc = [i for i in range(k, 2 * k) if sign[i]]
                if len(out) != len(inc):
                    continue
                wn = min(sum(y[i] for i in inc) - sum(y[i] for i in out) for y in outcomes)
                wc = min(sum(cold[i] * y[i] for i in inc) - sum(cold[i] * y[i] for i in out) for y in outcomes)
                assert wn == -len(out) and wc == -sum(cold[i] for i in out)
                if all(cold[:k]):
                    assert (wc >= 0) == (len(out) == 0)
                prefix_checks += 1

    # 3(c) Reserve inclusion: pair_floor <= pair_surplus and exact packing vs all-subsets oracle
    reserve_checks = 0
    for m in range(5):
        for flags in product((False, True), repeat=2 * m):
            inherited = np.array(flags, dtype=bool).reshape(2, m)
            cold_exit = np.ones(m, dtype=bool)
            need = [2 - int(inherited[0, i]) - int(inherited[1, i]) for i in range(m)]
            for slots in range(2 * m + 1):
                for A in range(m, 10):
                    for R in (1, 2, 4, 8):
                        keep_f, prom_f = apply_pair_floor(cold_exit, inherited, slots, A, R)
                        keep_s, prom_s = apply_pair_surplus(cold_exit, inherited, slots, A, R)
                        assert (keep_s >= keep_f).all()
                        prepay_s = sum(need[i] for i in range(m) if prom_s[i])
                        assert prepay_s <= min(slots, 2 * R)
                        if slots == 0 and not any(need[i] == 0 for i in range(m)):
                            assert A - int(keep_s.sum()) >= min(A, R)
                            assert A - int(keep_f.sum()) >= min(A, R)
                        if A <= R:
                            keep_b = fund_cold_pairs(cold_exit, inherited, slots)
                            assert np.array_equal(keep_f, keep_s) and np.array_equal(keep_s, keep_b)
                        reserve_checks += 1

    # Proposition S1: exact rational supermartingale ruin bound r^c0
    p_u, p_v = Fraction(1, 4), Fraction(1, 2)
    r = (p_u * (1 - p_v)) / (p_v * (1 - p_u))
    assert r == Fraction(1, 3)

    @lru_cache(None)
    def ruin_prob(h: int, t: int) -> Fraction:
        if h == 0:
            return Fraction(1)
        if t == 0 or h > t:
            return Fraction(0)
        return (
            p_u * (1 - p_v) * ruin_prob(h - 1, t - 1)
            + (p_u * p_v + (1 - p_u) * (1 - p_v)) * ruin_prob(h, t - 1)
            + (1 - p_u) * p_v * ruin_prob(h + 1, t - 1)
        )

    ruin_checks = 0
    for c0 in range(1, 9):
        for t in (1, 2, 4, 8, 16, 32, 64):
            val = ruin_prob(c0, t)
            assert val <= r**c0
            ruin_checks += 1

    return {
        "thm3ab_prefix_checks": prefix_checks,
        "thm3c_reserve_checks": reserve_checks,
        "prop_s1_ruin_checks": ruin_checks,
    }


def verify_prop1_and_prop_s2() -> dict[str, int]:
    """Check Proposition 1(a)–(d), Proposition S2 and its overestimation counterexample."""
    # Proposition 1(a) Distinct cost identity: set union vs residual pool
    union_checks = 0
    old_keys = {4, 5}
    for status in product(range(3), repeat=2):
        pending = {4 + j for j, s in enumerate(status) if s == 1}
        seen = {4 + j for j, s in enumerate(status) if s == 2}
        for cost in range(5):
            for selected in combinations(range(6), cost):
                bill = set(selected)
                for L in range(max(1, cost), 5):
                    for q in range(min(2, L) + 1):
                        for moves in combinations(range(4), 2 * q):
                            endpoints = set(moves)
                            pool = (pending | endpoints) - bill
                            k_take = min(len(pool), L - cost)
                            for pay in combinations(sorted(pool), k_take):
                                actual = bill | set(pay)
                                e_cost = cost + min(len(pool), L - cost)
                                assert len(actual) == e_cost
                                assert len(actual - seen) == e_cost - len((old_keys & bill) & seen)
                                union_checks += 1

    # Proposition 1(b)–(c) Isolated singletons & fixed-set monotone slack vs revised warm-exit switch
    def make_frame(L=2, mask=(), p=(0.1, 0.9), S=(1, 0), cold=(1, 1), d=(0, 0), y=(0, 0), support=None):
        if support is None:
            support = tuple(sorted(mask + tuple(i for i in range(len(p)) if i not in mask)[: L - len(mask)]))
        return L, mask, p, S, cold, d, y, support

    def run_synthetic(steps, c0=8, guard="pair_surplus", policy="point_expected", strict=False, lam=0.0):
        ws, menus, bills = [], [], []
        for t, (L, mask, p, S, c, d, y, support) in enumerate([*steps, make_frame(0, p=(0.9, 0.1))]):
            ids = np.arange(len(p))
            S_a, c_a, d_a, y_a = (np.asarray(a, dtype=bool) for a in (S, c, d, y))
            h_cnt = int((S_a & y_a).sum())
            f_cnt = int((S_a & y_a & c_a).sum())
            ws.append(
                {
                    "i": np.array(support, dtype=int),
                    "B": max(1, L),
                    "price": {"point": ([lam], 1)},
                    "totals": {"deploy": (h_cnt, h_cnt, f_cnt)},
                }
            )
            meta = {"time": t, "novel": int(y_a.sum()), "total": int(y_a.sum()), "fresh": int((y_a & c_a).sum())}
            menus.append((ids, np.array(p, dtype=float), S_a, c_a, d_a, y_a, meta, 0))
            bills.append(tuple((t, i) for i in mask))
        rows = list(overlay_trajectory(ws, menus, bills, policy=policy, strict=strict, c0=c0, guard=guard))
        return rows[:-1]

    # Proposition 1(b), Eq. (13): 17 isolated single-slot steps yield zero cold swaps
    for guard in RESERVE_GUARDS[1:]:
        r17 = run_synthetic([make_frame(1)] * 17, guard=guard)
        assert sum(r["slots"] for r in r17) == 17 and all(r["swaps"] == 0 for r in r17)

    # Proposition 1(c), Eq. (14): monotone slack for a fixed set
    slack_checks = 0
    for n in range(4):
        for state in product(range(3), repeat=2 * n + 1):
            J = {k for k, st in enumerate(state) if st == 2}
            Jp = {k for k, st in enumerate(state) if st}
            if Jp == J:
                continue
            for take in product((False, True), repeat=n):
                E = {k for i, b in enumerate(take) if b for k in (2 * i, 2 * i + 1)}
                for L in range(len(Jp), 2 * n + 2):
                    g_J = L - len(E | J)
                    g_Jp = L - len(E | Jp)
                    assert g_Jp - g_J == -len((Jp - J) - E) <= 0
                    slack_checks += 1

    # Revised warm-exit nomination switch (Section S1.4, proof of Proposition 1(c))
    warm_cfg = dict(p=(0.1, 0.101, 0.2), S=(1, 1, 0), cold=(1, 0, 0), d=(0, 0, 0), y=(0, 0, 0), support=(1,))
    cheap_row, = run_synthetic([make_frame(1, (), **warm_cfg)], lam=0.2)
    costly_row, = run_synthetic([make_frame(1, (1,), **warm_cfg)], lam=0.2)
    assert cheap_row["swaps"] == 0 and costly_row["swaps"] == 1

    # Proposition 1(d) Same pre-commitment structure admits gains in {-1, 0, +1}
    gains = {run_synthetic([make_frame(2, y=y)])[0]["gain"] for y in product((0, 1), repeat=2)}
    assert gains == {-1, 0, 1}

    # Proposition S2: exact Bernoulli convolution vs one-sided Bernstein bound + overestimation counterexample
    bernstein_checks = 0
    for count in range(4, 13):
        for probs in ([0.99] * count, [0.7] * count, [0.96 - 0.03 * (j % 3) for j in range(count)]):
            dist = [1.0]
            for pr in probs:
                dist = [x * (1.0 - pr) + y * pr for x, y in zip(dist + [0.0], [0.0] + dist)]
            mu = sum(probs)
            var = sum(x * (1.0 - x) for x in probs)
            lcb = bernstein_lcb(mu, var, tier="bern")
            for k in range(1, count + 1):
                d_val = mu - k
                if d_val <= 0:
                    continue
                bound = exp(-d_val * d_val / (2.0 * (var + d_val / 3.0)))
                assert sum(dist[:k]) <= bound + 1e-12
                assert (lcb >= k) == (bound <= 0.01)
                bernstein_checks += 1

    # Overestimation counterexample (Supplementary Section S1, after Proposition S2)
    tr = [
        (0, 40, [((0, j), 1, 0.99, True) for j in range(40)]),
        (1, 16, [((1, j), 2, 0.5, True) for j in range(16)]),
    ]
    st_off, bills_off, _ = simulate_s2(tr, lambda _idx: 0, tier="off", cushion="base")
    st_bern, bills_bern, _ = simulate_s2(tr, lambda _idx: 0, tier="bern", cushion="base")
    assert len(bills_off[0]) == 24 and st_off[-1]["aborted"] == 0
    assert len(bills_bern[0]) == 13 and st_bern[-1]["aborted"] == 1

    return {
        "prop1a_union_checks": union_checks,
        "prop1c_monotone_slack_checks": slack_checks,
        "prop_s2_bernstein_checks": bernstein_checks,
    }


def main() -> None:
    assert __debug__, "Do not run with -O; assertions perform the verification."
    print("Theorems 1–3, Proposition 1, and Propositions S1–S2", flush=True)
    summary: dict[str, int] = {}
    for name, fn in (
        ("Theorem 1", verify_theorem1),
        ("Theorem 2", verify_theorem2),
        ("Theorem 3 & Proposition S1", verify_theorem3_and_prop_s1),
        ("Proposition 1 & Proposition S2", verify_prop1_and_prop_s2),
    ):
        res = fn()
        summary.update(res)
        print(f"[PASS] {name}: {res}", flush=True)
    print(f"All theorem and proposition checks passed ({sum(summary.values()):,} total checks).")


if __name__ == "__main__":
    main()
