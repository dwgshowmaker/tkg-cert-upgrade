# Minimum Deployment Certificates and Safe Policy Upgrades for Temporal Knowledge Graphs under Verification Limits

Reference implementation of the offline minimum-certificate linear program, online preventive verification controllers, dual-ledger safe policy upgrade engine, paired block-resampling inference utilities, and exact verification suites accompanying the paper:

> **Minimum Deployment Certificates and Safe Policy Upgrades for Temporal Knowledge Graphs under Verification Limits**

## Key Highlights

- **Exact Offline Certificates & Query Depth:** Totally unimodular linear program for the full-horizon minimum certificate $O$ (Theorem 1a), single-release worst-case query depth $R_h$ (Theorem 1c), and permanent-dormancy feasibility $R_Q$ (Theorem 2a).
- **Preventive Online Certification:** Guarded S2 controller (`prev_S2_obs`) with isotonic `pool64` missing-score estimation, Bernstein dormancy probing (Proposition S2), and full comparator suite (`LA-Query`, `cbm_query`, `cbm_lazy`, `rand_hedge`, `delay_partial`, `prev_L_obs`, `lazy_cap_fifo`).
- **Deterministic Prefix-Safe Upgrades:** Dual-ledger safe policy upgrade engine (Algorithm 1) guaranteeing cumulative novel and first-interaction loss bounds across all unobserved label completions (Theorem 3), with reserve rules (`pair_surplus`, `pair_floor`, `pair_boot`) and feedback allocators (`point_expected`, `previous_point`, `cbm_alloc`, `rand_alloc`, `c_interleave`, `no_reuse_nom`).
- **Built-in Causal & Theoretical Verification:** Zero-dependency test and verification suite running 221,798 exact finite-instance checks (Theorems 1–4, Propositions S1–S2) and the 48-stream synthetic score-reversal & causal perturbation benchmarks out of the box.

## Repository Layout

```text
.
├── src/tkg_cert_upgrade/
│   ├── certificate.py        # Minimum certificate TU-LP (Thm 1a), R_h (Thm 1c), R_Q (Thm 2a), schedule verifier
│   ├── controllers.py        # Guarded S2, pool64 adviser, Bernstein probe (Prop S2), LA-Query, comparators, causal audits
│   ├── upgrade.py            # Dual-ledger safe policy upgrade engine (Alg 1), reserve rules, and feedback allocators
│   └── inference.py          # Circular block bootstrap, block sign-flip permutation, exact sign test, Holm & BH adjustments
├── scripts/
│   ├── run_theorem_checks.py     # Exact finite-instance verification suite for Theorems 1–4 and Propositions S1–S2
│   ├── run_synthetic_stress.py   # 48-stream native vs. reversed score stress test (Section 5.2) + causal audits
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

### 2. Verify Theorems 1–4 and Propositions S1–S2

Runs 221,798 exact finite-instance checks covering total unimodularity minors, counterfactual LP optimality, single-release Boolean degree equality ($R_h$), permanent-dormancy games ($R_Q$), deterministic prefix loss bounds, reserve set inclusion, exact rational ruin bounds (Proposition S1), distinct-cost identities, isolated single-slot barriers, warm-exit nomination switching, and Proposition S2 Bernstein tails:

```bash
python scripts/run_theorem_checks.py
```

### 3. Run the 48-Stream Synthetic Score-Reversal Benchmark & Causal Audits

Reproduces the 48 two-step synthetic streams under native and reversed scores across all five `LA-Query` trust weights ($\lambda \in \{0, 0.25, 0.50, 0.75, 1.0\}$), verifying completion counts (`48/48` native; `48, 43, 38, 28, 23` of `48` reversed) alongside sequential access, unpaid-label flip invariance, future-cutoff invariance, and score-erasure audits:

```bash
python scripts/run_synthetic_stress.py
```

> **Tip:** Run verification scripts without Python's `-O` flag so that all runtime safety, budget, and causality assertions remain active.

## Benchmarks & Full 12-Domain Replay

This repository is kept lightweight and self-contained by shipping all original algorithms, verification suites, and reproducible setup guides, while referencing all 12 benchmark datasets and forecasting backbones (`RE-GCN`, `TiRGN`) directly at their official upstream sources.

Full download URLs, pinned commit hashes, chronological split boundaries, and SHA-256 checksums are documented in [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md). After downloading benchmark files from their official providers, verify integrity locally with:

```bash
python scripts/verify_upstream_data.py --data-dir /path/to/downloaded_datasets
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for deterministic environment settings and the complete 6-step replay pipeline.

## Acknowledgments & Third-Party Notices

- **MovieLens 1M:** This study used MovieLens 1M from GroupLens Research at the University of Minnesota (F. M. Harper and J. A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS, 2015, doi:10.1145/2827872). This project is independent of and not endorsed by GroupLens or the University of Minnesota.
- **Bike Share Toronto (2018):** Contains information licensed under the [Open Government Licence – Toronto](https://open.toronto.ca/open-data-licence/).

## License

Released under the [MIT License](LICENSE).

## Citation

```bibtex
@article{anonymous2026certificates,
  title   = {Minimum Deployment Certificates and Safe Policy Upgrades for Temporal Knowledge Graphs under Verification Limits},
  author  = {Anonymous},
  journal = {Knowledge-Based Systems},
  year    = {2026},
  note    = {Under review}
}
```
