"""Unit tests for online certification controllers, probes, and causal audits."""

from __future__ import annotations

from itertools import product
from pathlib import Path
import sys
import unittest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tkg_cert_upgrade import (
    LA_WEIGHTS,
    IsotonicAdviser,
    audit_certificate_causality,
    bernstein_lcb,
    build_synthetic_stress_streams,
    reference_releases,
    reverse_scores,
    simulate_legacy_certificate,
    simulate_s2,
)


class ControllerTests(unittest.TestCase):
    def test_isotonic_adviser_is_nonincreasing_and_capped(self) -> None:
        adv = IsotonicAdviser("pool64")
        # Feed noisy non-monotone observations across 8 bins
        for b in range(8):
            for _ in range(10):
                adv.update(1, (b + 0.5) / 8.0, int(b % 2 == 1))
        curve = adv.curve(1)
        self.assertEqual(len(curve), 8)
        for i in range(7):
            self.assertGreaterEqual(curve[i], curve[i + 1])
        self.assertTrue(all(0.0 < val < 0.5 for val in curve))

    def test_la_query_100_matches_s2_and_causal_audits_pass(self) -> None:
        for h in (0, 1, 2):
            for bits in product((0, 1), repeat=4):
                trace = [
                    (
                        0,
                        4,
                        [
                            ((0, 0), 0, 0.85, True),
                            ((0, 1), 1, 0.50, False),
                            ((0, 2), 1, 0.25, True),
                            ((0, 3), 2, 0.37, True),
                        ],
                    ),
                    (h, 1, [((1, 0), 2, 0.70, True)]),
                    (1, 1, [((2, 0), 2, 0.40, True)]),
                ]
                outcomes = {(0, i): b for i, b in enumerate(bits)}
                outcomes[(1, 0)] = 0
                outcomes[(2, 0)] = 0
                ref = reference_releases(trace, outcomes)

                st_s2, bills_s2, info_s2 = audit_certificate_causality(
                    trace, outcomes, ref, policy="prev_S2_obs", cap="I", seed=17, full_cuts=True
                )
                self.assertEqual(info_s2["audit_violations"], 0)
                for policy in ("la_query_100", "la_query_50", "la_query_0", "cbm_query", "cbm_lazy", "rand_hedge", "delay_partial", "prev_L_obs"):
                    st, bills, info = audit_certificate_causality(
                        trace, outcomes, ref, policy=policy, cap="I", seed=17, full_cuts=True
                    )
                    self.assertEqual(info["audit_violations"], 0)
                    if policy == "la_query_100":
                        self.assertEqual((st, bills), (st_s2, bills_s2))

    def test_bernstein_probe_counterexample(self) -> None:
        # Supplementary Section S1: miscalibrated 0.99 scores cause high-width probe to abort
        trace = [
            (0, 40, [((0, j), 1, 0.99, True) for j in range(40)]),
            (1, 16, [((1, j), 2, 0.50, True) for j in range(16)]),
        ]
        st_off, bills_off, _ = simulate_s2(trace, lambda _k: 0, tier="off", cushion="base")
        st_bern, bills_bern, _ = simulate_s2(trace, lambda _k: 0, tier="bern", cushion="base")
        self.assertEqual(len(bills_off[0]), 24)
        self.assertEqual(st_off[-1]["aborted"], 0)
        self.assertEqual(len(bills_bern[0]), 13)
        self.assertEqual(st_bern[-1]["aborted"], 1)
        self.assertLess(bernstein_lcb(13 * 0.99, 13 * 0.99 * 0.01, tier="bern"), 13 * 0.99)

    def test_synthetic_stress_reversal_counts(self) -> None:
        expected_reversed = {
            "la_query_0": 48,
            "la_query_25": 43,
            "la_query_50": 38,
            "la_query_75": 28,
            "la_query_100": 23,
        }
        counts_native = {p: 0 for p in LA_WEIGHTS}
        counts_rev = {p: 0 for p in LA_WEIGHTS}
        for _tag, trace, outcomes in build_synthetic_stress_streams():
            ref = reference_releases(trace, outcomes)
            rev = reverse_scores(trace)
            for policy in LA_WEIGHTS:
                st_n, _, _ = audit_certificate_causality(trace, outcomes, ref, policy=policy, cap="I", seed=17)
                st_r, _, _ = audit_certificate_causality(rev, outcomes, ref, policy=policy, cap="I", seed=17)
                counts_native[policy] += int(not st_n[-1]["aborted"])
                counts_rev[policy] += int(not st_r[-1]["aborted"])
        for policy in LA_WEIGHTS:
            self.assertEqual(counts_native[policy], 48)
            self.assertEqual(counts_rev[policy], expected_reversed[policy])

    def test_legacy_u_prior_vs_u_obs_and_r_reactivation(self) -> None:
        # Downward capacity shock: U_obs aborts, U_prior completes
        shock_tr = [
            (0, 2, [((0, 0), 1, 0.1, True), ((0, 1), 1, 0.1, True)]),
            (1, 1, [((1, 0), 1, 0.1, True)]),
        ]
        shock_y = {(0, 0): 0, (0, 1): 0, (1, 0): 0}
        st_obs, _ = simulate_legacy_certificate(shock_tr, shock_y, "prev_U_obs", cap="I")
        st_prior, _ = simulate_legacy_certificate(shock_tr, shock_y, "prev_U_prior", cap="I", prior=1)
        self.assertEqual(st_obs[-1]["aborted"], 1)
        self.assertEqual(st_prior[-1]["aborted"], 0)

        # Dormant cold reactivation counterexample for prev_R_prior
        awake_tr = [
            (0, 13, [((0, j), 1, 0.9 if j < 10 else 0.1, True) for j in range(13)]),
            (0, 24, [((1, j), 1, 0.1, True) for j in range(24)]),
            (8, 16, [((2, j), 2 if j < 8 else 0, 0.2 if j < 8 else 0.9, True) for j in range(16)]),
            (3, 3, [((3, 0), 2, 0.2, True), ((3, 1), 2, 0.2, True), ((3, 2), 0, 0.9, True)]),
        ]
        awake_y = {
            **{(0, j): int(j < 10) for j in range(13)},
            **{(1, j): 0 for j in range(24)},
            **{(2, j): int(j >= 8) for j in range(16)},
            (3, 0): 0,
            (3, 1): 0,
            (3, 2): 1,
        }
        st_r, _ = simulate_legacy_certificate(awake_tr, awake_y, "prev_R_prior", cap="I", prior=3)
        st_u, _ = simulate_legacy_certificate(awake_tr, awake_y, "prev_U_prior", cap="I", prior=3)
        self.assertEqual(st_r[-1]["aborted"], 1)
        self.assertEqual(st_u[-1]["aborted"], 0)


if __name__ == "__main__":
    unittest.main()
