"""Unit tests for dual-ledger safe policy upgrades, reserves, and allocators."""

from __future__ import annotations

from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tkg_cert_upgrade import (
    N0,
    RESERVE_GUARDS,
    SUPPORT_COMMON,
    SUPPORT_NOVEL,
    PaidRadius,
    apply_pair_floor,
    apply_pair_surplus,
    audit_certificate_causality,
    audit_upgrade_causality,
    choose_variant_allocation,
    fund_cold_pairs,
    overlay_trajectory,
    play_spend_capped_stream,
    play_upgrade_stream,
    reference_releases,
    spend_capped_capacity,
)


def _make_step(L=2, mask=(), p=(0.1, 0.9), S=(1, 0), cold=(1, 1), d=(0, 0), y=(0, 0), support=None):
    if support is None:
        support = tuple(sorted(mask + tuple(i for i in range(len(p)) if i not in mask)[: L - len(mask)]))
    return L, mask, p, S, cold, d, y, support


def _replay(steps, c0=8, guard="pair_surplus", policy="point_expected", strict=False, lam=0.0, limits=None):
    ws, menus, bills = [], [], []
    for t, (L, mask, p, S, c, d, y, support) in enumerate([*steps, _make_step(0, p=(0.9, 0.1))]):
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
    rows = overlay_trajectory(
        ws, menus, bills, policy=policy, strict=strict, c0=c0, guard=guard,
        comparator_cumulative=None if limits is None else [*limits, limits[-1]],
    )
    return list(rows)[:-1]


def _spend_frames():
    # Physical keys differ from menu positions. The two old calls respectively
    # revisit a paid exit and settle its still-pending entry.
    return [
        (
            np.array([10, 20]), np.array([0.05, 0.90] if t < 3 else [0.90, 0.05]),
            np.array([True, False]), np.full(2, t == 1), np.zeros(2, dtype=bool),
            cap, cap, bill,
        )
        for t, (cap, bill) in enumerate([
            (2, ()), (3, ((0, 10), (1, 10))), (2, ((0, 20),)), (2, ()),
        ])
    ]


class UpgradeTests(unittest.TestCase):
    def test_reserve_inclusion_and_single_step_equivalence(self) -> None:
        for m in range(4):
            for flags in product((False, True), repeat=2 * m):
                inherited = np.array(flags, dtype=bool).reshape(2, m)
                cold = np.ones(m, dtype=bool)
                for s in range(2 * m + 1):
                    for A in range(m, 10):
                        for R in (1, 4, 8):
                            kf, _ = apply_pair_floor(cold, inherited, s, A, R)
                            ks, _ = apply_pair_surplus(cold, inherited, s, A, R)
                            self.assertTrue((ks >= kf).all())
                            if A <= R:
                                kb = fund_cold_pairs(cold, inherited, s)
                                self.assertTrue(np.array_equal(kf, ks))
                                self.assertTrue(np.array_equal(ks, kb))

    def test_zero_credit_and_isolated_singletons(self) -> None:
        # Theorem 3(b): zero credit blocks all cold swaps regardless of slots
        r0 = _replay([_make_step(2)], c0=0, guard="plain")
        self.assertEqual(r0[0]["swaps"], 0)
        self.assertEqual(r0[0]["prefix_c"], 0)

        # Proposition 1(b): 17 isolated single-slot steps produce 0 cold swaps
        for guard in RESERVE_GUARDS[1:]:
            rows = _replay([_make_step(1)] * 17, c0=8, guard=guard)
            self.assertEqual(sum(r["slots"] for r in rows), 17)
            self.assertTrue(all(r["swaps"] == 0 for r in rows))

    def test_warm_exit_nomination_switch_and_label_ambiguity(self) -> None:
        # Proposition 1(c): extra check on warm exit switches nomination to warm pair
        warm_cfg = dict(p=(0.1, 0.101, 0.2), S=(1, 1, 0), cold=(1, 0, 0), d=(0, 0, 0), y=(0, 0, 0), support=(1,))
        cheap = _replay([_make_step(1, (), **warm_cfg)], lam=0.2)[0]
        costly = _replay([_make_step(1, (1,), **warm_cfg)], lam=0.2)[0]
        self.assertEqual(cheap["swaps"], 0)
        self.assertEqual(costly["swaps"], 1)

        # Proposition 1(d): identical pre-commitment structure admits gains {-1, 0, +1}
        gains = {_replay([_make_step(2, y=y)])[0]["gain"] for y in product((0, 1), repeat=2)}
        self.assertEqual(gains, {-1, 0, 1})

    def test_spend_cap_distinct_keys_and_sequential_access(self) -> None:
        frames = _spend_frames()
        labels = [np.array([True, False]) for _ in frames]
        limits = [1, 3, 4, 5]
        observed = []

        def caps():
            for t, limit in enumerate(limits):
                observed.append(t)
                yield limit

        stream = play_spend_capped_stream(
            frames, len(frames), ([0.0], 1), lambda t, i: labels[t][i], caps(),
        )
        spent = 0
        for t, (row, info, _, _) in enumerate(stream):
            self.assertEqual(observed, list(range(t + 1)))
            self.assertEqual(row["certificate"], len(frames[t][-1]))
            self.assertEqual(info["new_certificate"], [0, 1, 1, 0][t])
            self.assertEqual(row["overlap"], [0, 1, 0, 0][t])
            self.assertEqual(row["slots"], [1, 1, 0, 1][t])
            self.assertEqual(row["reused"], [0, 1, 1, 0][t])
            self.assertEqual(row["retry"], int(t == 3))
            self.assertTrue(row["paid"] <= row["full"] <= info["original_full"])
            spent += row["unique_paid"]
            self.assertEqual(spent, info["cumulative_unique_paid"])
            self.assertEqual(spent, limits[t])
            self.assertTrue(0 <= row["bal"] <= N0 - min(t + 1, 3))
            self.assertTrue(0 <= row["bal_c"] <= 8 - int(t >= 1))
        self.assertEqual(spent, 5)
        audited, _ = audit_upgrade_causality(frames, labels, ([0.0], 1), comparator_cumulative=limits)
        self.assertEqual(len(audited), len(frames))

    def test_spend_cap_prefix_bounds_for_adverse_outcomes(self) -> None:
        limits = [1] + list(range(2, 21, 2))
        for c0 in (4, 8):
            rows = _replay([_make_step(2, y=(1, 0))] * len(limits), c0=c0, limits=limits)
            self.assertEqual(rows[0]["swaps"], 0)
            self.assertEqual(rows[1]["swaps"], 1)
            self.assertEqual(rows[-1]["prefix_c"], -c0)
            spent = 0
            for row, limit in zip(rows, limits, strict=True):
                spent += row["unique_paid"]
                self.assertLessEqual(spent, limit)
                self.assertGreaterEqual(row["prefix_n"], -N0)
                self.assertGreaterEqual(row["prefix_c"], -c0)

    def test_nonbinding_spend_cap_matches_ordinary_replay(self) -> None:
        frames = _spend_frames()
        args = (frames, len(frames), ([0.1], 1), lambda t, i: i == 1)
        ordinary = play_upgrade_stream(*args)
        capped = play_spend_capped_stream(*args, comparator_cumulative=[2, 5, 7, 9])
        for (row, info, u, v), (other, diag, x, y) in zip(ordinary, capped, strict=True):
            self.assertEqual(row, other)
            self.assertEqual(info, {k: diag[k] for k in info})
            np.testing.assert_array_equal(u, x)
            np.testing.assert_array_equal(v, y)

    def test_spend_cap_boundaries_and_invalid_paths(self) -> None:
        self.assertEqual(spend_capped_capacity(5, 2, 7, 1, 7), 2)
        self.assertEqual(spend_capped_capacity(5, 2, 7, 1, 9), 3)
        self.assertEqual(spend_capped_capacity(5, 2, 7, 1, 11), 5)
        self.assertEqual(spend_capped_capacity(5, 2, 7, 1, 12), 5)
        frames = _spend_frames()
        calls = []
        args = (frames, len(frames), ([0.0], 1), lambda t, i: calls.append((t, i)))
        with self.assertRaisesRegex(ValueError, "full certificate"):
            list(play_spend_capped_stream(*args, [1, 1, 4, 5]))
        self.assertEqual(calls, [(0, 0)])
        for limits in ([1, 3, 2, 5], [1, 3, 4], [1, 3, 4, 5, 6]):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                list(play_spend_capped_stream(*args, limits))
        with self.assertRaisesRegex(ValueError, "per frame"):
            audit_upgrade_causality(
                frames, [np.zeros(2, dtype=bool) for _ in frames], ([0.0], 1),
                comparator_cumulative=[1, 3, 4, 5, 6],
            )

    def test_combo_2_and_lite_all(self) -> None:
        # The common key is covered. Blind still picks the slightly cheaper warm
        # exit at step 0, then reuses coverage when the cold exit wins at step 1.
        scores = [(0.01, 0.011, 0.9), (0.011, 0.01, 0.9), (0.01, 0.011, 0.9)]
        trace = [
            (1, 2, [((t, 0), SUPPORT_NOVEL, p[0], True), ((t, 1), SUPPORT_COMMON, p[1], True)])
            for t, p in enumerate(scores)
        ]
        labels = [np.array([True, True, False]) for _ in trace]
        outcomes = {(t, i): int(y[i]) for t, y in enumerate(labels) for i in (0, 1)}
        ref = reference_releases(trace, outcomes)
        selected = np.array([True, True, False])
        cold = np.array([False, True, True])
        for name, query in (("Combo-2", "prev_S2_obs"), ("Lite-All", "cbm_query")):
            steps, bills, audit = audit_certificate_causality(
                trace, outcomes, ref, policy=query, cap="I", seed=17, full_cuts=True
            )
            self.assertFalse(steps[-1]["aborted"])
            self.assertEqual(audit["audit_violations"], 0)
            frames = [
                (np.arange(3), np.array(p), selected, cold, np.zeros(3, dtype=bool), 2, 2, bill)
                for p, bill in zip(scores, bills, strict=True)
            ]
            for c0 in (4, 8):
                with self.subTest(combination=name, c0=c0):
                    rows, paid = audit_upgrade_causality(
                        frames, labels, ([0.1], 1),
                        variant="no_reuse_nom", policy="previous_point", c0=c0,
                    )
                    # Exit-first spends the only free slot on the warm exit, even
                    # though the cold entry offers a larger expected refund.
                    self.assertIn((0, 0), paid)
                    self.assertNotIn((0, 2), paid)
                    self.assertEqual(len(rows), len(trace))
                    self.assertEqual(rows[1][0]["reused"], 1)
                    prefix_n = prefix_c = 0
                    for t, (row, _, exits, entries) in enumerate(rows):
                        self.assertEqual(exits, (1,) if t == 1 else (0,))
                        self.assertEqual(entries, (2,))
                        self.assertEqual(row["certificate"], len(bills[t]))
                        self.assertEqual(row["unique_paid"], 2)
                        self.assertLessEqual(row["paid"], row["full"])
                        # Each selected exit is a hit and each entry a miss.
                        prefix_n -= 1
                        prefix_c -= int(cold[exits[0]])
                        self.assertTrue(0 <= row["bal"] <= N0 + prefix_n)
                        self.assertTrue(0 <= row["bal_c"] <= c0 + prefix_c)

    def test_allocators_paid_radius_and_causality(self) -> None:
        # Variance allocator prefers p=0.5 over p=0.9
        chosen, _ = choose_variant_allocation([(0.9, 0, 0, False, False), (0.5, 0, 1, False, False)], 1, "cbm_alloc", None)
        self.assertEqual(chosen[0][2], 1)

        # PaidRadius decays below 0.05 with constant small residuals
        radius = PaidRadius()
        self.assertEqual(radius.value(), 1.0)
        for _ in range(1000):
            radius.add(0.1)
        self.assertLess(radius.value(), 0.05)

        frames = [
            (
                np.arange(4),
                np.array([0.01, 0.02, 0.90, 0.87]),
                np.array([True, True, False, False]),
                np.array([False, True, False, True]),
                np.array([False, False, False, False]),
                2,
                cap,
                (),
            )
            for cap in (0, 1, 2)
        ]
        labels = [np.array([False, False, True, True]) for _ in range(3)]
        for variant in ("point_expected", "previous_point", "cbm_alloc", "rand_alloc", "c_interleave", "no_reuse_nom"):
            for c0 in (0, 4, 8):
                for strict in (False, True):
                    audit_upgrade_causality(
                        frames=frames,
                        labels=labels,
                        schedule=([0.1], 1),
                        variant=variant,
                        strict=strict,
                        c0=c0,
                        seed=2,
                    )


if __name__ == "__main__":
    unittest.main()
