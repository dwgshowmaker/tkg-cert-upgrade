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
    RESERVE_GUARDS,
    PaidRadius,
    apply_pair_floor,
    apply_pair_surplus,
    audit_upgrade_causality,
    choose_variant_allocation,
    fund_cold_pairs,
    overlay_trajectory,
)


def _make_step(L=2, mask=(), p=(0.1, 0.9), S=(1, 0), cold=(1, 1), d=(0, 0), y=(0, 0), support=None):
    if support is None:
        support = tuple(sorted(mask + tuple(i for i in range(len(p)) if i not in mask)[: L - len(mask)]))
    return L, mask, p, S, cold, d, y, support


def _replay(steps, c0=8, guard="pair_surplus", policy="point_expected", strict=False, lam=0.0):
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
    return list(overlay_trajectory(ws, menus, bills, policy=policy, strict=strict, c0=c0, guard=guard))[:-1]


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

        # Theorem 4(b): 17 isolated single-slot steps produce 0 cold swaps
        for guard in RESERVE_GUARDS[1:]:
            rows = _replay([_make_step(1)] * 17, c0=8, guard=guard)
            self.assertEqual(sum(r["slots"] for r in rows), 17)
            self.assertTrue(all(r["swaps"] == 0 for r in rows))

    def test_warm_exit_nomination_switch_and_label_ambiguity(self) -> None:
        # Theorem 4(c): extra check on warm exit switches nomination to warm pair
        warm_cfg = dict(p=(0.1, 0.101, 0.2), S=(1, 1, 0), cold=(1, 0, 0), d=(0, 0, 0), y=(0, 0, 0), support=(1,))
        cheap = _replay([_make_step(1, (), **warm_cfg)], lam=0.2)[0]
        costly = _replay([_make_step(1, (1,), **warm_cfg)], lam=0.2)[0]
        self.assertEqual(cheap["swaps"], 0)
        self.assertEqual(costly["swaps"], 1)

        # Theorem 4(d): identical pre-commitment structure admits gains {-1, 0, +1}
        gains = {_replay([_make_step(2, y=y)])[0]["gain"] for y in product((0, 1), repeat=2)}
        self.assertEqual(gains, {-1, 0, 1})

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
