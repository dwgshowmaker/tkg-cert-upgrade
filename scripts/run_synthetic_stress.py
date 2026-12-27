"""Run the 48-stream synthetic score-reversal stress test and causal perturbation audits.

Reproduces the synthetic cohort in Section 6.2 and Supplementary Section S3
(Figure S1 and Table S11, Panel B) without external datasets.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tkg_cert_upgrade import (
    LA_WEIGHTS,
    audit_certificate_causality,
    audit_upgrade_causality,
    build_synthetic_stress_streams,
    reference_releases,
    reverse_scores,
)
import numpy as np


def run_synthetic_reversal_grid() -> dict[tuple[str, str], int]:
    """Evaluate LA-Query and guarded variance under native and reversed scores."""
    policies = (*LA_WEIGHTS, "cbm_query")
    completed: Counter[tuple[str, str]] = Counter()
    total_streams = 0
    for _tag, trace, outcomes in build_synthetic_stress_streams():
        total_streams += 1
        ref = reference_releases(trace, outcomes)
        for scenario, tape in (("native", trace), ("reversed", reverse_scores(trace))):
            for policy in policies:
                st, bills, audit_info = audit_certificate_causality(
                    tape, outcomes, ref, policy=policy, cap="I", seed=17, full_cuts=True
                )
                assert audit_info["audit_violations"] == 0
                for row, bill in zip(st, bills, strict=True):
                    assert row["cost"] == len(bill) <= row["I"]
                if policy == "cbm_query":
                    # Variance orders the keys, but the probe still uses directional scores.
                    assert st[0]["probe_attempt"]
                completed[(scenario, policy)] += int(not st[-1]["aborted"])

    assert total_streams == 48
    expected_reversed = {
        "la_query_0": 48,
        "la_query_25": 43,
        "la_query_50": 38,
        "la_query_75": 28,
        "la_query_100": 23,
        "cbm_query": 30,
    }
    for policy in policies:
        assert completed[("native", policy)] == 48
        assert completed[("reversed", policy)] == expected_reversed[policy]
    return dict(completed)


def run_upgrade_causality_grid() -> int:
    """Audit all upgrade variants across credit levels and contracts for causal invariance."""
    checked = 0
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
                    seed=17,
                )
                checked += 1
    return checked


def main() -> None:
    assert __debug__, "Do not run with -O; assertions perform the verification."
    grid = run_synthetic_reversal_grid()
    print("[PASS] 48-stream synthetic score-reversal grid (native vs. reversed completion / 48):")
    for policy, lam in LA_WEIGHTS.items():
        print(
            f"  lambda={lam:4.2f} ({policy:12s}): "
            f"native={grid[('native', policy)]:2d}/48, reversed={grid[('reversed', policy)]:2d}/48"
        )
    print(
        f"  Guarded variance (cbm_query): native={grid[('native', 'cbm_query')]}/48, "
        f"reversed={grid[('reversed', 'cbm_query')]}/48"
    )
    print("[PASS] Certificate budget and causal audits: 0 violations.")
    upgrade_runs = run_upgrade_causality_grid()
    print(f"[PASS] Upgrade unpaid-label and future-cutoff causal audits: {upgrade_runs} configurations.")


if __name__ == "__main__":
    main()
