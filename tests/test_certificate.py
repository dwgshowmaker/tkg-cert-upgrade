"""Unit tests for offline minimum certificates, release depth R_h, and dormancy R_Q."""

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
    ONE,
    certify_schedule,
    dormancy_depth,
    minimum_certificate_cost,
    minimum_certificate_lp,
    reference_releases,
    single_release_depth,
    validate_omission_plan,
)


class CertificateTests(unittest.TestCase):
    def test_minimum_certificate_lp_matches_exhaustive_masks(self) -> None:
        rng = np.random.default_rng(917)
        for _ in range(80):
            T = int(rng.integers(2, 6))
            g = np.zeros((T, 6), dtype=int)
            ids = rng.integers(0, 6 * T, size=int(rng.integers(1, 9)))
            np.add.at(g.ravel(), ids, 1)
            caps = rng.integers(0, 4, size=T)
            bal_list = [rng.integers(0, 4, size=2)]
            rels = []
            for cap_t, g_t in zip(caps, g):
                k_t = int(min(cap_t, bal_list[-1][0], bal_list[-1][1]))
                rels.append(k_t)
                bal_list.append(bal_list[-1] + g_t @ ONE - k_t)
            b = np.array(bal_list[:-1], dtype=int)
            k = np.array(rels, dtype=int)
            omissions, _cuts = minimum_certificate_lp(b, k, caps, g)
            self.assertTrue(validate_omission_plan(b, k, caps, g, omissions))
            self.assertTrue(np.array_equal(omissions[-1], g[-1]))

            # Exhaustive check that no strictly larger omission mask is valid
            opt_omitted = int(omissions.sum())
            for mask in product((0, 1), repeat=len(ids)):
                if sum(mask) <= opt_omitted:
                    continue
                cand = np.zeros_like(g)
                np.add.at(cand.ravel(), ids, mask)
                self.assertFalse(validate_omission_plan(b, k, caps, g, cand))

            cost_o = minimum_certificate_cost(b, k, caps, g)
            self.assertEqual(cost_o, int(g[:-1].sum() - omissions[:-1].sum()))

    def test_single_release_depth_matches_pivotal_variables(self) -> None:
        for a, b, d in product(range(4), repeat=3):
            m = a + b + d
            if m > 4:
                continue
            types = (0,) * a + (1,) * b + (2,) * d
            for n, c, h in product(range(4), range(4), range(4)):
                vals = [
                    min(
                        h,
                        n + sum(int(v != 1) for i, v in enumerate(types) if (mask >> i) & 1),
                        c + sum(int(v != 0) for i, v in enumerate(types) if (mask >> i) & 1),
                    )
                    for mask in range(1 << m)
                ]
                pivotal = sum(
                    any(v != vals[x ^ (1 << i)] for x, v in enumerate(vals)) for i in range(m)
                )
                self.assertEqual(single_release_depth(n, c, h, a, b, d), pivotal)

    def test_dormancy_depth_and_reactivation(self) -> None:
        # Without future arrivals, first-interaction keys are dormant when c >= n + a
        self.assertEqual(dormancy_depth(n=0, c=2, a=0, b=5, d=0, q_n=0, q_c=0), 0)
        # With q_n = 3 possible novel-only arrivals, they can reactivate
        self.assertEqual(dormancy_depth(n=0, c=2, a=0, b=5, d=0, q_n=3, q_c=0), 5)
        # Single novel-only arrival reactivates all dormant first-interaction keys at n=0, c=1
        self.assertEqual(single_release_depth(0, 0, 1, 10, 0, 0), 0)
        self.assertEqual(single_release_depth(0, 1, 1, 10, 0, 0), 10)

    def test_certify_schedule_accepts_valid_and_detects_clean_abort(self) -> None:
        trace = [
            (0, 2, [((0, 0), 1, 0.2, True), ((0, 1), 1, 0.2, True)]),
            (1, 1, [((1, 0), 1, 0.2, True)]),
        ]
        outcomes = {(0, 0): 0, (0, 1): 0, (1, 0): 0}
        ref = reference_releases(trace, outcomes)
        # Paying 1 key at t=0 and 1 old key at t=1 certifies the full stream
        rows_ok = [
            {"cost": 1, "old_needed": 0, "aborted": 0, "k": 0},
            {"cost": 1, "old_needed": 1, "aborted": 0, "k": 0},
        ]
        bills_ok = [((0, 0),), ((0, 1),)]
        self.assertTrue(certify_schedule(trace, outcomes, rows_ok, bills_ok, ref, cap_mode="I"))

        # Paying 0 keys at t=0 leaves 2 unknown keys when cap=1 at t=1 -> clean abort
        rows_abort = [
            {"cost": 0, "old_needed": 0, "aborted": 0, "k": 0},
            {"cost": 1, "old_needed": 1, "aborted": 1, "k": -1},
        ]
        bills_abort = [(), ((0, 0),)]
        self.assertFalse(certify_schedule(trace, outcomes, rows_abort, bills_abort, ref, cap_mode="I"))


if __name__ == "__main__":
    unittest.main()
