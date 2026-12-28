# Minimum Verification Certificates and Safe Reranking for Neural Temporal Knowledge Graph Forecasting

This repository implements minimum verification certificates, online preventive checks and prefix-safe reranking for neural temporal knowledge graph forecasts. It includes paired block-resampling tools and self-contained verification scripts.

**v1.1.0** follows the revised manuscript numbering (Figures 1–5, Tables 1–6, Sections S1–S9 and Tables S1–S11). It adds the retrospective spend-capped diagnostic in Eq. (S2), verifies the Combo-2 and Lite-All combinations, and extends the Section 6.2 reversal benchmark to guarded variance. Supplementary Section S7 cites **v1.1.0** (commit [`f29d715a74`](https://github.com/dwgshowmaker/tkg-cert-upgrade/commit/f29d715a749ed216d66ec0e640882f4cae45eae1)) as reference [6].

## Key Highlights

- **Offline certificates and query depth.** A totally unimodular linear program computes the full-horizon minimum certificate $O$ (Theorem 1(a)). The package also computes single-release query depth $R_h$ (Theorem 1(c)) and permanent-dormancy depth $R_Q$ (Theorem 2(a)).
- **Preventive online certification.** Guarded S2 (`prev_S2_obs`) uses isotonic `pool64` estimates for missing scores and a Bernstein dormancy probe (Proposition S2). Comparators include `LA-Query`, `cbm_query`, `cbm_lazy`, `rand_hedge`, `delay_partial`, `prev_L_obs` and `lazy_cap_fifo`.
- **Prefix-safe upgrades.** Algorithm 1 tracks novel and first-interaction losses on separate ledgers (Theorem 3). The replay engine counts distinct checks across both layers (Proposition 1) and supports reserve rules, nomination variants and feedback allocators.
- **Verification.** Run 221,798 exact finite-instance checks for Theorems 1–3, Proposition 1, and Propositions S1–S2, plus a 48-stream score-reversal benchmark with causal audits.

## Repository Layout

```text
.
├── src/tkg_cert_upgrade/
│   ├── certificate.py        # Minimum certificate TU-LP (Thm 1a), R_h (Thm 1c), R_Q (Thm 2a), schedule verifier
│   ├── controllers.py        # Guarded S2, pool64 adviser, Bernstein probe (Prop S2), LA-Query, comparators, causal audits
│   ├── upgrade.py            # Dual-ledger safe policy upgrade engine (Alg 1), reserve rules, and feedback allocators
│   └── inference.py          # Circular block bootstrap, block sign-flip permutation, exact sign test, Holm & BH adjustments
├── scripts/
│   ├── run_theorem_checks.py     # Theorems 1–3, Proposition 1, and Propositions S1–S2
│   ├── run_synthetic_stress.py   # 48-stream score reversal (Section 6.2, Table S11 Panel B) and causal audits
│   └── verify_upstream_data.py   # Offline SHA-256 checksum verifier for downloaded benchmark files
├── tests/                    # Self-contained unit test suite (Python standard library unittest)
└── docs/
    ├── DATA_PROVENANCE.md    # Official dataset/backbone links, pinned commits, chronological splits, and SHA-256 digests
    └── REPRODUCIBILITY.md    # Deterministic environment settings and end-to-end 12-domain replay pipeline
```

## Quick Start

Requires Python 3.11+ with `numpy` and `scipy`.

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e .
```

### 1. Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

### 2. Verify Theorems 1–3, Proposition 1, and Propositions S1–S2

The script checks total unimodularity, LP optimality, query depth ($R_h$), dormancy ($R_Q$), prefix loss bounds, reserve inclusion, rational ruin bounds, distinct costs, pair feasibility, nomination and Bernstein tails. The expected total is **221,798 checks**.

```bash
python scripts/run_theorem_checks.py
```

### 3. Run the 48-Stream Synthetic Score-Reversal Benchmark & Causal Audits

The script runs each two-step stream twice, first with native scores and then with $p \mapsto 1-p$ for known scores. Outcomes stay fixed. Expected completions follow Section 6.2, Figure S1 and Table S11, Panel B.

| Policy | Native | Reversed |
| --- | ---: | ---: |
| LA-Query, $\lambda=0$ | 48/48 | 48/48 |
| LA-Query, $\lambda=0.25$ | 48/48 | 43/48 |
| LA-Query, $\lambda=0.50$ | 48/48 | 38/48 |
| LA-Query, $\lambda=0.75$ | 48/48 | 28/48 |
| LA-Query, $\lambda=1$ (S2) | 48/48 | 23/48 |
| Guarded variance (`cbm_query`) | 48/48 | 30/48 |

The suite checks budgets, sequential access, unpaid-label flips, future cutoffs and score erasure for zero trust. The expected result is zero budget or causal violations.

```bash
python scripts/run_synthetic_stress.py
```

Run the scripts with Python assertions enabled to check safety, budgets and causality.

### 4. Replay the Section S9 diagnostics

- **Retrospective spend cap (Table S10, Panel B).** Pass the comparator's cumulative distinct counts to `play_spend_capped_stream`. Each step retains the full certificate and uses Eq. (S2) to set the upgrade slots.
- **Combo-2 and Lite-All (Table S11, Panel A).** Set `variant="no_reuse_nom"` for Blind nomination and `policy="previous_point"` for exit-first allocation. Use S2 certificate bills for Combo-2 and guarded-variance bills for Lite-All. The [replay guide](docs/REPRODUCIBILITY.md#3-end-to-end-12-domain-replay-pipeline) shows both calls.

## Benchmarks & Full 12-Domain Replay

The 12-domain replay uses the official benchmark sources and the `RE-GCN` and `TiRGN` forecasting backbones.

See [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) for download URLs, pinned commits, chronological splits and SHA-256 checksums. After downloading the files, run the local integrity check.

```bash
python scripts/verify_upstream_data.py --data-dir /path/to/downloaded_datasets
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for deterministic environment settings and the complete 6-step replay pipeline.

## Acknowledgments & Third-Party Notices

- **MovieLens 1M.** This independent study used MovieLens 1M from GroupLens Research at the University of Minnesota (F. M. Harper and J. A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS, 2015, doi:10.1145/2827872).
- **Bike Share Toronto (2018).** Contains information licensed under the [Open Government Licence – Toronto](https://open.toronto.ca/open-data-licence/).

## License

Released under the [MIT License](LICENSE).

## Citation

Haoyuan Song · School of Future Technology, Northeastern University · [haoyuan_song@outlook.com](mailto:haoyuan_song@outlook.com)

Software version **1.1.0**, released **2026-12-27**. See [CITATION.cff](CITATION.cff) for the software citation.

```bibtex
@misc{song2026tkgcertupgrade,
  title   = {Minimum Verification Certificates and Safe Reranking for Neural Temporal Knowledge Graph Forecasting},
  author  = {Haoyuan Song},
  version = {1.1.0},
  year    = {2026},
  url     = {https://github.com/dwgshowmaker/tkg-cert-upgrade/releases/tag/v1.1.0}
}
```
