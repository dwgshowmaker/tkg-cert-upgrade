# Data and Software Provenance

This guide documents the official sources, pinned versions, chronological splits, and SHA-256 verification checksums for all benchmark datasets and forecasting backbones used in the paper. Fetching each external benchmark directly from its official provider keeps this repository lightweight while ensuring full compliance with upstream terms of use.

## 1. Benchmark Datasets

The empirical evaluation spans **12 temporal graph domains** (8 development domains and 4 sequential external test domains), alongside **2 earlier Stage I benchmarks** documented for completeness.

| Dataset | Role | Entities / Relations | Time Bin | Split Snapshots (Train / Valid / Test) | Official Source & Version | License & Access Guide |
|---|---|---:|---|---|---|---|
| `ASK` | Replay (Dev) | 159,316 / 3 | UTC weekly | 212 / 46 / 46 | [SNAP Ask Ubuntu](https://snap.stanford.edu/data/sx-askubuntu.html) (`a2q`, `c2q`, `c2a`) | Obtain from SNAP; cite SNAP and Paranjape et al. (WSDM 2017). Stack Exchange posts follow CC BY-SA. |
| `FinDKG` | Replay (Dev) | 13,645 / 15 | Weekly | 100 / 13 / 13 | [FinDKG](https://github.com/xiaohui-victor-li/FinDKG/tree/bd75205b7ca15681fb071b2f7ac3d1cdf2044118/FinDKG_dataset) (`bd75205b7c`) | Obtain from the FinDKG repository (GPL-3.0 code; noncommercial academic research use per project FAQ). |
| `ICEWS14` | Replay (Dev) | 7,128 / 230 | Original daily | 304 / 30 / 31 | [NEC Split](https://github.com/nec-research/TKG-Forecasting-Evaluation/tree/4dcfa2154bc6076dcb3bcf9ab8c4989a47210262/data/ICEWS14) (`4dcfa2154b`) / [ICEWS DOI](https://doi.org/10.7910/DVN/28075) | Obtain directly from Harvard Dataverse (ICEWS) and the pinned NEC benchmark split in accordance with upstream terms. |
| `LINK` | Replay (Dev) | 4,096 / 2 | UTC weekly | 122 / 26 / 27 | [SNAP Reddit Hyperlinks](https://snap.stanford.edu/data/soc-RedditHyperlinks.html) (`body` + `title`) | Obtain from SNAP (top 4,096 communities in training; graph edges only); cite Kumar et al. (WWW 2018). |
| `MO` | Replay (Dev) | 24,818 / 3 | UTC weekly | 235 / 51 / 51 | [SNAP MathOverflow](https://snap.stanford.edu/data/sx-mathoverflow.html) (`a2q`, `c2q`, `c2a`) | Obtain from SNAP; cite SNAP and Paranjape et al. (WSDM 2017). Stack Exchange posts follow CC BY-SA. |
| `RFA` | Replay (Dev) | 10,707 / 3 | 14-day bin | 148 / 32 / 32 | [SNAP Wiki-RfA](https://snap.stanford.edu/data/wiki-RfA.html) | Obtain from SNAP (signed voting graph edges); cite West et al. (TACL 2014). |
| `SUPER` | Replay (Dev) | 194,085 / 3 | UTC weekly | 277 / 59 / 60 | [SNAP Super User](https://snap.stanford.edu/data/sx-superuser.html) (`a2q`, `c2q`, `c2a`) | Obtain from SNAP; cite SNAP and Paranjape et al. (WSDM 2017). Stack Exchange posts follow CC BY-SA. |
| `WIKI` | Replay (Dev) | 12,554 / 24 | Original index | 211 / 11 / 10 | [TiRGN WIKI](https://github.com/Liyyy2122/TiRGN/tree/4b74c98b24b200a138e22b7e69f948f0f8d0232a/data/WIKI) (`4b74c98b24`) | Obtain from the pinned TiRGN repository (Wikidata source statements carry CC0); cite Li et al. (IJCAI 2022). |
| `POLECAT` | Replay (Ext. 1) | 150,931 / 16 | UTC weekly | 183 / 39 / 40 | [TGB 2.0 Zenodo](https://zenodo.org/records/11480522) (`tkgl-polecat` v2.0) | TGB 2.0 data under CC0 1.0; Zenodo metadata under CC BY 4.0. Daily events aggregated into UTC weeks. Cite TGB 2.0, POLECAT, and PLOVER. |
| `AMZ_IND` | Replay (Ext. 2) | 76,833 / 5 | UTC weekly | 690 / 64 / 51 (+352 empty train weeks) | [Amazon Reviews 2023 5-Core Pure IDs](https://amazon-reviews-2023.github.io/data_processing/5core.html) (`Industrial_and_Scientific`) | Obtain directly from McAuley Lab for research use; cite Hou et al. (2024). |
| `ML1M` | Replay (Ext. 3) | 9,746 / 5 | UTC 2-day | 106 / 9 / 405 | [GroupLens MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) | Obtain directly from GroupLens under the MovieLens 1M research license (`ml-1m-README.txt`). |
| `TORONTO18` | Replay (Ext. 4) | 359 / 2 | `America/Toronto` half-day | 502 / 78 / 150 | [City of Toronto Open Data](https://open.toronto.ca/dataset/bike-share-toronto-ridership-data/) (`2018`, resource `1fa0882f-39d1-45a1-8d46-9d64eb454477`) | [Open Government Licence – Toronto](https://open.toronto.ca/open-data-licence/) (attribution required). |
| `CollegeMsg` | Stage I | 1,899 / 1 | Daily | — | [SNAP CollegeMsg](https://snap.stanford.edu/data/CollegeMsg.html) | Obtain from SNAP; cite Panzarasa et al. (JASIST 2009). |
| `Bitcoin OTC` | Stage I | 5,881 / 2 | Weekly | — | [SNAP Bitcoin OTC](https://snap.stanford.edu/data/soc-sign-bitcoin-otc.html) | Obtain from SNAP; cite Kumar et al. (ICDM 2016, WSDM 2018). |

## 2. Forecasting Backbones

Full replay experiments pair `tkg_cert_upgrade` with standard temporal knowledge graph forecasting backbones obtained from their official repositories at the pinned commits below:

| Software | Role | Official Repository & Pinned Commit | Reference |
|---|---|---|---|
| `RE-GCN` | Prediction backbone (30 configurations) | [`Lee-zix/RE-GCN` @ `bc64211e3346f3fbc8988990969f4809fcca2977`](https://github.com/Lee-zix/RE-GCN/tree/bc64211e3346f3fbc8988990969f4809fcca2977) | Li et al., SIGIR 2021 |
| `TiRGN` | Prediction backbone (14 configurations) | [`Liyyy2122/TiRGN` @ `4b74c98b24b200a138e22b7e69f948f0f8d0232a`](https://github.com/Liyyy2122/TiRGN/tree/4b74c98b24b200a138e22b7e69f948f0f8d0232a) | Li et al., IJCAI 2022 |
| `DyHist` | Provenance record only | [`PANPANKK/DyHist` @ `614650d1402833dbc6897d98492abcd124853f70`](https://github.com/PANPANKK/DyHist/tree/614650d1402833dbc6897d98492abcd124853f70) | Findings of EMNLP 2026 |

## 3. Verifying Downloaded Upstream Files

After downloading upstream dataset files directly from the links above under their applicable terms, verify file integrity locally against all 22 recorded SHA-256 digests:

```bash
python scripts/verify_upstream_data.py --data-dir /path/to/downloaded_datasets
```

## 4. Third-Party Attributions

- **MovieLens 1M:** This research used the MovieLens 1M dataset provided by GroupLens Research, University of Minnesota. Citation: F. Maxwell Harper and Joseph A. Konstan (2015), *The MovieLens Datasets: History and Context*, ACM Transactions on Interactive Intelligent Systems (TiiS), 5(4), Article 19, `doi:10.1145/2827872`. Neither GroupLens nor the University of Minnesota endorses this project.
- **Bike Share Toronto Ridership Data (2018):** Contains information licensed under the [Open Government Licence – Toronto](https://open.toronto.ca/open-data-licence/).
