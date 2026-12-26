"""Unit tests for circular block bootstrap, permutation tests, and multiplicity adjustments."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tkg_cert_upgrade import (
    benjamini_hochberg,
    block_sign_flip_pvalues,
    circular_block_bootstrap,
    exact_sign_test,
    holm_bonferroni,
    paired_contrast_metrics,
    percentile_interval,
)


class InferenceTests(unittest.TestCase):
    def test_circular_block_bootstrap_matches_explicit_index_sums(self) -> None:
        seed = 90517
        for t in (1, 3, 8, 17):
            y = np.arange(t * 2, dtype=np.int64).reshape(t, 2)
            for b in (2, 4, 8):
                z = circular_block_bootstrap(y, b, np.random.default_rng(seed), n_draws=25)
                starts = np.random.default_rng(seed).integers(0, t, size=(25, math.ceil(t / b)))
                for i, row in enumerate(starts):
                    days = [(int(s) + j) % t for s in row for j in range(b)][:t]
                    np.testing.assert_array_equal(z[i], y[days].sum(axis=0))

    def test_percentile_interval_and_exact_sign_test(self) -> None:
        vals = np.array([np.nan, 1.0, 8.0, 2.0, 9.0, 1.0, -4.0, 3.0])
        lo, hi, n_valid = percentile_interval(vals)
        np.testing.assert_allclose([lo, hi], np.nanpercentile(vals, [2.5, 97.5]))
        self.assertEqual(n_valid, 7)

        lo0, hi0, n0 = percentile_interval(vals[:1])
        self.assertTrue(math.isnan(lo0) and math.isnan(hi0) and n0 == 0)
        self.assertEqual(percentile_interval(vals[:2]), (1.0, 1.0, 1))

        self.assertEqual(exact_sign_test(0, 0), 1.0)
        self.assertEqual(exact_sign_test(3, 0), 0.25)
        self.assertEqual(exact_sign_test(4, 1), 0.375)

    def test_holm_bh_and_block_sign_flip(self) -> None:
        raw = {0: 0.03, 1: 0.02, 2: 0.02, 3: 0.70}
        h = holm_bonferroni(raw)
        q = benjamini_hochberg(raw)
        np.testing.assert_allclose([h[i] for i in range(4)], [0.08, 0.08, 0.08, 0.70])
        np.testing.assert_allclose([q[i] for i in range(4)], [0.04, 0.04, 0.04, 0.70])

        zeros = [np.zeros((5, 3), dtype=np.int64) for _ in range(4)]
        p_zero = block_sign_flip_pvalues(zeros, block_len=2, n_draws=999, seed=42)
        np.testing.assert_allclose(p_zero, [1.0, 1.0, 1.0])

        strong = [np.full((8, 1), 10, dtype=np.int64) for _ in range(3)]
        p_strong = block_sign_flip_pvalues(strong, block_len=2, n_draws=999, seed=42)
        self.assertLess(p_strong[0], 0.01)

    def test_paired_contrast_metrics(self) -> None:
        x = np.array(
            [
                [[40, 15, 5, 90], [30, 10, 6, 88]],
                [[10, 0, -1, 0], [20, -5, 2, 0]],
            ]
        )
        m = paired_contrast_metrics(x, scale=5.0)
        np.testing.assert_allclose(m["cert_diff"], [2.0, -2.0])
        np.testing.assert_allclose(m["vs_novel"], [1.0, 1.0])
        np.testing.assert_allclose(m["vs_first"], [-0.2, -0.6])
        np.testing.assert_allclose(m["vs_unique_paid"], [0.4, 0.0])
        np.testing.assert_allclose(m["slack_08"], [0.4, 0.8])
        np.testing.assert_allclose(m["marginal_cost"], [0.4, 0.0])
        self.assertTrue(np.isnan(m["unit_ratio"][1]))
        self.assertTrue(np.isnan(m["equal_cost_gain"][1]))


if __name__ == "__main__":
    unittest.main()
