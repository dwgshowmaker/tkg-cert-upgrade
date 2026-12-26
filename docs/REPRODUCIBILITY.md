# Reproducibility Guide

## 1. Deterministic Environment Settings

All numerical checks, simulations, and statistical resampling use single-threaded deterministic execution:

```bash
export LC_ALL=C
export LANG=C
export TZ=UTC
export PYTHONUTF8=1
export PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

Reference configuration:
- Python 3.11+ (`numpy>=1.26`, `scipy>=1.11`)
- Randomization seeds for `rand_hedge` and `rand_alloc`: `(17, 43, 97, 131, 211)`
- Circular block bootstrap seed: `90517` (`n_draws=5000`, block lengths `b=4` primary, `2` and `8` sensitivity)
- Block sign-flip permutation seed: `190517 + b` (`n_draws=49999`, two-sided `p = (1 + e) / 50000`)

## 2. Out-of-the-Box Verification

Three self-contained verification entry points run immediately after installing `numpy` and `scipy`:

1. **Unit tests across all core modules:**
   ```bash
   python -m unittest discover -s tests -v
   ```
2. **Exact finite-instance verification for Theorems 1–4 and Propositions S1–S2:**
   ```bash
   python scripts/run_theorem_checks.py
   ```
   Verifies 221,798 exact assertions covering total unimodularity minors, exhaustive counterfactual LP masks, delayed-reply lower bounds, Boolean threshold degree equality ($R_h$), Yao search bounds, dual-account error bounds, Theorem 2 finite games and dormancy crossings, Theorem 3 prefix bounds and `pair_floor` $\subseteq$ `pair_surplus` inclusion, Proposition S1 exact rational ruin bounds, Theorem 4 distinct-cost union identities, isolated single-slot barriers, fixed-set slack monotonicity, warm-exit nomination switching, label-gain ambiguity, and Proposition S2 Bernstein tails plus the miscalibrated overestimation example.
3. **48-stream synthetic score-reversal benchmark and causal audits:**
   ```bash
   python scripts/run_synthetic_stress.py
   ```
   Reproduces the 48 two-step synthetic streams across widths `{24, 40, 64, 96}`, success patterns `{none, all, even, late}`, and terminal capacities `{1, 8, 16}` under native and reversed scores, confirming completion counts `(48, 48, 48, 48, 48)` native and `(48, 43, 38, 28, 23)` reversed for $\lambda \in \{0, 0.25, 0.50, 0.75, 1.0\}$, while checking sequential stream isolation, unpaid-label flip invariance, future-cutoff invariance, and score-erasure invariance.

## 3. End-to-End 12-Domain Replay Pipeline

Follow these six steps to run the complete 44-configuration replay across all 12 benchmark domains from official upstream sources:

1. **Fetch datasets and verify checksums:** Download the 12 replay benchmarks from their official providers listed in [DATA_PROVENANCE.md](DATA_PROVENANCE.md) and confirm integrity with `scripts/verify_upstream_data.py`.
2. **Chronological preprocessing:** Construct rolling one-step snapshots using the time bins and split boundaries in `DATA_PROVENANCE.md`. Deduplicate current query keys within each prediction direction and keep simultaneous inverse queries strictly outside feature inputs (preserving repeated target rows in `WIKI` scoring).
3. **Backbone training & candidate export:** Train `RE-GCN` and `TiRGN` from strictly earlier snapshots with seeds `{17, 43, 97}` (selecting checkpoints by validation filtered MRR; `WIKI` with `TiRGN` seed `0` uses the public checkpoint). At each step and direction, build up to 32 neural and 32 historical candidates per distinct query with list budget $4 \times |\text{queries}|$ per direction, preserving each neural top choice and recurrent-fact selections.
4. **Validation calibration & menu construction:** Fit point probability scores on the early validation split and shadow prices $\rho_t$ from the top 8 positive warm-exit margins per late validation step. Construct the shared candidate menu (top $B_t$ entries and lowest $2B_t$ exits per direction and cold/warm group, plus all common/novel-only support items and the full initial support batch) with nominal budget $B_t = \lceil 0.001 m_t \rceil$.
5. **Certification & safe upgrade replay:**
   - Compute offline minimum certificate $O$ using `tkg_cert_upgrade.minimum_certificate_lp`.
   - Generate certificate schedules under `II-B/I`, `II-B/B`, `I-strict`, and `II-Free` using `tkg_cert_upgrade.simulate_s2`, `simulate_query_policy`, `simulate_prev_l`, and `simulate_legacy_certificate`.
   - Replay safe policy upgrades using `tkg_cert_upgrade.play_upgrade_stream` / `overlay_trajectory` with `n0 = 8`, `c0 in {0, 4, 8}`, `guard = "pair_surplus"` (or `"plain"` at `c0 = 0`), and comparators `point_expected`, `previous_point`, `cbm_alloc`, `rand_alloc`, `c_interleave`, and `no_reuse_nom`.
   - Confirm causal isolation via `audit_certificate_causality` and `audit_upgrade_causality`.
6. **Paired statistical inference:** Compute pointwise 95% circular block bootstrap intervals (`circular_block_bootstrap`, `percentile_interval`), exact two-sided sign tests (`exact_sign_test`), non-overlapping block sign-flip permutation $p$-values (`block_sign_flip_pvalues`), and Holm/BH adjustments (`holm_bonferroni`, `benjamini_hochberg`).

## 4. Verification Scope

- **Self-contained checks:** All unit tests, finite-instance theorem checks (`221,798` assertions), and the 48-stream synthetic stress & causality suite run deterministically across platforms with Python 3.11+, `numpy`, and `scipy`.
- **Full benchmark replay:** The 44-configuration empirical replay follows the exact protocol in Section 3 using the pinned commits and SHA-256 digests in [DATA_PROVENANCE.md](DATA_PROVENANCE.md). When retraining neural backbones on different GPU/CUDA environments, compare aggregate effects using the paired block-bootstrap intervals and statistical tolerances in Section 1 rather than raw checkpoint hashes.
