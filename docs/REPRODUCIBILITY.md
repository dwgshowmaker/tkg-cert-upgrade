# Reproducibility Guide

## 1. Deterministic Environment Settings

Use a single CPU thread for the numerical checks, replay and statistical resampling.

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

The reference configuration uses the following versions and seeds.

- Python 3.11+ (`numpy>=1.26`, `scipy>=1.11`). The manuscript checks used Python 3.12.4, NumPy 2.5.5 and SciPy 1.18.1.
- Randomization seeds for `rand_hedge` and `rand_alloc`: `(17, 43, 97, 131, 211)`
- Circular block bootstrap seed: `90517` (`n_draws=5000`, block lengths `b=4` primary, `2` and `8` sensitivity)
- Block sign-flip permutation seed: `190517 + b` (`n_draws=49999`, two-sided `p = (1 + e) / 50000`)

## 2. Out-of-the-Box Verification

Run all three commands with Python assertions enabled after installing `numpy` and `scipy`.

1. **Unit tests across all core modules**
   ```bash
   python -m unittest discover -s tests -v
   ```
2. **Exact finite-instance verification for Theorems 1–3, Proposition 1, and Propositions S1–S2**
   ```bash
   python scripts/run_theorem_checks.py
   ```
   The expected total is **221,798 exact checks**. Theorems 1–3 cover the certificate LP, query depth, delayed replies, search bounds, dormancy, prefix safety and reserve inclusion. Proposition 1 covers distinct-cost identities, pair feasibility, fixed-set slack, warm-exit nomination and realized gains. Propositions S1–S2 cover exact rational ruin bounds and Bernstein tails.
3. **48-stream synthetic score-reversal benchmark and causal audits**
   ```bash
   python scripts/run_synthetic_stress.py
   ```
   The 48 two-step streams cross widths `{24, 40, 64, 96}`, success patterns `{none, all, even, late}` and terminal capacities `{1, 8, 16}`. For LA-Query with $\lambda \in \{0, 0.25, 0.50, 0.75, 1.0\}$ in order, expect 48/48 native completions at every weight and `(48, 43, 38, 28, 23)` of 48 after reversing known scores. Guarded variance (`cbm_query`) retains the directional probe and completes **48/48 native and 30/48 reversed** (Section 6.2 and Table S11, Panel B).

   Expect zero budget or causal violations. The script checks sequential access, flips unpaid labels, truncates future inputs and erases scores for zero trust. It also audits 36 upgrade configurations.

## 3. End-to-End 12-Domain Replay Pipeline

The replay covers 44 configurations across 12 benchmark domains.

1. **Fetch datasets and verify checksums:** Download the 12 replay benchmarks from their official providers listed in [DATA_PROVENANCE.md](DATA_PROVENANCE.md) and confirm integrity with `scripts/verify_upstream_data.py`.
2. **Chronological preprocessing:** Construct rolling one-step snapshots using the time bins and split boundaries in `DATA_PROVENANCE.md`. Deduplicate current query keys within each prediction direction and keep simultaneous inverse queries strictly outside feature inputs (preserving repeated target rows in `WIKI` scoring).
3. **Backbone training & candidate export:** Train `RE-GCN` and `TiRGN` from strictly earlier snapshots with seeds `{17, 43, 97}` (selecting checkpoints by validation filtered MRR; `WIKI` with `TiRGN` seed `0` uses the public checkpoint). At each step and direction, build up to 32 neural and 32 historical candidates per distinct query with list budget $4 \times |\text{queries}|$ per direction, preserving each neural top choice and recurrent-fact selections.
4. **Validation calibration and menu construction (Section S3).** For the four external-test domains (POLECAT, AMZ_IND, ML1M and TORONTO18), fit the auxiliary scoring models on the first $\lfloor 0.7V \rfloor$ of $V$ chronological validation snapshots. Use the remaining snapshots for both point-probability calibration and the shadow-price schedule $\rho_t$. At each of these calibration steps, take up to eight of the largest positive warm-exit margins. Pool them, sort in descending order and append zero. Pass this sequence and the number of calibration steps to `shadow_price`.

   Set $B_t = \lceil 0.001 m_t \rceil$. Within each direction and cold/warm group, retain the top $B_t$ entries and the lowest $2B_t$ exits. Add all common and novel-only support items and the full initial support batch to form the shared menu.
5. **Certification and safe upgrade replay**
   - Compute offline minimum certificate $O$ using `tkg_cert_upgrade.minimum_certificate_lp`.
   - Generate certificate schedules under `II-B/I`, `II-B/B`, `I-strict`, and `II-Free` using `tkg_cert_upgrade.simulate_s2`, `simulate_query_policy`, `simulate_prev_l`, and `simulate_legacy_certificate`.
   - Replay safe policy upgrades using `tkg_cert_upgrade.play_upgrade_stream` / `overlay_trajectory` with `n0 = 8`, `c0 in {0, 4, 8}`, `guard = "pair_surplus"` (or `"plain"` at `c0 = 0`), and comparators `point_expected`, `previous_point`, `cbm_alloc`, `rand_alloc`, `c_interleave`, and `no_reuse_nom`.
   - **Retrospective spend-capped diagnostic (Section S9, Table S10, Panel B).** Under II-B/I at $c_0=8$, replay Expected against Variance and each Random seed with S2 fixed. For S2 against Marginal, hold Expected fixed. Accumulate the comparator's per-step `unique_paid` counts within each trajectory. Supply one cumulative count per step to `play_spend_capped_stream`.

     For certificate bill $J_t$ and previously paid physical keys $P_{<t}$, let $C_t^{\mathrm{new}}=|J_t\setminus P_{<t}|$ and $U_{t-1}^{\mathrm{eq}}=|P_{<t}|$. Eq. (S2) sets the number of upgrade slots

     $$s_t^{\mathrm{eq}}=\min\left(L_t-|J_t|,\max\left(0,\bar U_t^{\mathrm{comp}}-U_{t-1}^{\mathrm{eq}}-C_t^{\mathrm{new}}\right)\right).$$

     The controller receives capacity $|J_t|+s_t^{\mathrm{eq}}$ with the original certificate bill, candidate menu and dual ledgers. It checks the prefix bounds and $U_t^{\mathrm{eq}}\leq\bar U_t^{\mathrm{comp}}$ after each step. For offline checks of realized gains, pass the same cumulative counts to `overlay_trajectory`.

     ```python
     from itertools import accumulate
     from tkg_cert_upgrade import play_spend_capped_stream

     limits = accumulate(row["unique_paid"] for row in comparator_rows)
     for row, info, exits, entries in play_spend_capped_stream(
         frames, T, schedule, receipt, comparator_cumulative=limits, c0=8
     ):
         assert info["cumulative_unique_paid"] <= info["comparator_cumulative"]
     ```
   - **Combo-2 and Lite-All (Table S11, Panel A).** Use II-B/I with $c_0\in\{4,8\}$. Both combinations use Blind nomination (`no_reuse_nom`) and exit-first allocation (`previous_point`). Blind uses the actual spare slots and the allocator reuses covered endpoints. Combo-2 uses S2 bills and Lite-All uses guarded-variance bills. Given the frozen snapshots `ws`, shared `menus` and the two schedules from Step 5, run

     ```python
     from tkg_cert_upgrade import overlay_trajectory

     for c0 in (4, 8):
         options = dict(c0=c0, guard="pair_surplus", variant="no_reuse_nom", policy="previous_point")
         combo_2 = list(overlay_trajectory(ws, menus, s2_bills, **options))
         lite_all = list(overlay_trajectory(ws, menus, cbm_query_bills, **options))
     ```
   - Confirm causal isolation via `audit_certificate_causality` and `audit_upgrade_causality`.
6. **Paired statistical inference:** Compute pointwise 95% circular block bootstrap intervals (`circular_block_bootstrap`, `percentile_interval`), exact two-sided sign tests (`exact_sign_test`), non-overlapping block sign-flip permutation $p$-values (`block_sign_flip_pvalues`), and Holm/BH adjustments (`holm_bonferroni`, `benjamini_hochberg`).

## 4. Verification Scope

- **Self-contained checks.** The unit tests exercise Eq. (S2), Combo-2 and Lite-All alongside the core algorithms. The scripts run 221,798 exact checks and the 48-stream reversal and causality suite.
- **Exact replay.** For each of the 44 configurations, reuse the frozen candidate and certificate ledgers, calibration schedule and seeds. Check the dual balances, cumulative distinct spend and prefix gains step by step. For Eq. (S2), use the frozen comparator spend path for the same configuration and seed.
- **Cross-environment comparison.** When retraining or exporting candidates on different GPU/CUDA systems, scatter reductions such as `index_add_` can vary slightly in floating-point summation order. Small rounding differences can reorder nearly tied candidates. Compare aggregate paired effects using the 95% circular block-bootstrap intervals from Step 6 with 5,000 draws, primary block length 4 and sensitivity checks at 2 and 8.
