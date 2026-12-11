# KA-UBGRN: Coverage-Aware Kolmogorov–Arnold Prior Fusion for Unseen Transcription Factors in Single-Cell Regulatory Networks

[![License (code): MIT](https://img.shields.io/badge/License%20(code)-MIT-blue.svg)](LICENSE)
[![Python: 3.10–3.12](https://img.shields.io/badge/Python-3.10--3.12-green.svg)](requirements.txt)
[![Version: v1.0.1](https://img.shields.io/badge/Version-v1.0.1-blue.svg)](CITATION.cff)
[![DOI: 10.5281/zenodo.25082951](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25082951-blue.svg)](https://doi.org/10.5281/zenodo.25082951)

Official implementation of KA-UBGRN, including source code, benchmark resources, experimental results, and scripts for data preparation, experimental reproduction, and figure generation.

> **KA-UBGRN: Coverage-Aware Kolmogorov–Arnold Prior Fusion for Unseen Transcription Factors in Single-Cell Regulatory Networks**    
> Meng Zhao<sup>1,3,#</sup>, Yuhan Sun<sup>2,#</sup>, Zhigang Wang<sup>1,3</sup>, and Haohua Wang<sup>1,3,*</sup>  
> <sup>1</sup>School of Mathematics and Statistics, Hainan University, Haikou, 570228, Hainan, People's Republic of China  
> <sup>2</sup>School of Economics and Management, Tongji University, Shanghai 200092, People's Republic of China  
> <sup>3</sup>Key Laboratory of Engineering Modeling and Statistical Computation of Hainan Province, Hainan University, Haikou, 570228, Hainan, People's Republic of China  
> <sup>#</sup>Equal contribution · <sup>*</sup>Correspondence: `huazi8112@hainanu.edu.cn`

---

## Overview

<p align="center">
  <img src="figures/KA-UBGRN_Graphical_Abstract.png" alt="Graphical abstract of KA-UBGRN" width="100%">
</p>

[Graphical Abstract (PDF)](figures/KA-UBGRN_Graphical_Abstract.pdf)

**KA-UBGRN** addresses single-cell gene regulatory network (GRN) inference for **unseen transcription factors (TFs)** under **uneven promoter-prior coverage** via a decoupled dual-branch design:

- **Expression branch (`IndExprKAN`)**: Extracts 24 strictly label-free, directional pairwise expression descriptors (plus leave-one-TF-out smoothed target rate for within-tissue tasks) and scores candidate `(TF, Target)` pairs using an additive 1D-KAN spline layer with a low-rank interaction residual and training-fold adaptive heterogeneity blending.
- **Prior-transfer & 1D-KAN fusion branch (`ScaleLockKAUBF28p`)**: Transfers co-binding residuals across promoter-covered TFs via row-normalized softmax over prior cosine similarity and fuses direct/co-binding evidence through a 28-parameter scale-locked orthogonal-residual 1D-KAN head with within-TF centering.
- **Exact Zero-Perturbation Fallback (Proposition 1)**: Whenever a queried TF lacks promoter-prior coverage ($m(u) = 0$), the fusion perturbation vanishes identically ($\hat{z}_{uv} \equiv z^{(1)}_{uv}$, verified numerically to $< 10^{-12}$ drift).

---

## Repository Structure

```text
KA-UBGRN/
├── run_pipeline.py                     # Unified quick/full pipeline entrypoint
├── ka_ubgrn/                           # Standalone Python package
│   ├── features.py                     # 24D unsupervised directional pairwise expression descriptors
│   ├── backbone.py                     # IndExprKAN, MLP-Backbone, 2L-KAN, adaptive heterogeneity blend
│   ├── prior_transfer.py               # Prior cosine similarity, strict LOTO transfer, degree-preserving rewire
│   ├── fusion.py                       # OrthogonalResidualSpline1D, ScaleLockKAUBF28p, linear/MLP controls
│   ├── evaluation.py                   # 5 metrics, TF-clustered permutation & bootstrap tests, BH-FDR, Wilson CI
│   ├── perturbations.py                # Expression dropout & prior-edge replacement stress tests
│   ├── data_utils.py                   # Official BEELINE raw loader, CellOracle parquet aligner, HillSDE loader
│   └── pipeline.py                     # End-to-end 5-fold TF-disjoint unseen-TF runner (25D/24D)
├── scripts/                            # Modular CLI scripts (100% relative paths)
│   ├── 00_prepare_data.py              # Schema/SHA-256 verification, CellOracle prior builder, GEO cancer prep
│   ├── 01_run_beeline_benchmarks.py    # KA-UBGRN BEELINE unseen-TF benchmarks, ablations & rewired prior null
│   ├── 02_run_backbone_and_ablations.py# IndExprKAN vs MLP-Backbone vs 2L-KAN paired TF permutation tests
│   ├── 03_run_robustness_scalability.py# Bundled HillSDE demo, prior/dropout sweeps, TFs+1000 wall-clock timing
│   ├── 04_run_dev_and_cancer.py        # mHSC Top-500 precision audit & full zero-shot cancer transfer
│   └── 05_build_figures.py             # Reproduces Figures 2–5 directly from locked results/
├── data/                               # Synthetic benchmark, mHSC inputs, BEELINE inputs (large matrices fetched externally)
│   └── MHSC_PROVENANCE_AND_LICENSE.md  # mHSC attribution and withheld-prior limitations
├── configs/                            # Unmodified original V2 run configuration
├── results/                            # 45 locked source CSVs, SHA manifest and restored edge predictions
├── figures/                            # Publication-ready manuscript Figures 1–5 (PDF & PNG)
├── DATA_SOURCES.md                     # Upstream versions, preprocessing steps, and scope breakdown
├── VERIFICATION.md                     # Live standalone verification report against locked manuscript numbers
├── REPRODUCIBILITY_MATRIX.md           # Current v1.0.1 experiment status
├── THIRD_PARTY_NOTICES.md              # Asset-level provenance and rights review
├── FILE_MANIFEST.csv                   # SHA-256 for each release payload file
├── requirements.txt                    # Exact verified package versions (including pyarrow)
└── LICENSE                             # MIT License (original software code and documentation)
```

---

## Installation

```bash
git clone https://github.com/huazi8112/KA-UBGRN.git
cd KA-UBGRN
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

All scripts run on standard multi-core CPUs (no GPU required).

---

## 1. Out-of-the-Box Verification (Zero External Downloads Required)

Run the quick verification pipeline to verify all 45 locked-table SHA-256 checksums, train five-fold KA-UBGRN on bundled `HillSDE_Synthetic`, check the exact fallback, and recompute Top-500 precision and Wilson intervals. To restore Fig. 5f from the official GEO source, first run `python scripts/prepare_hnf4a_data.py --fetch`; this writes ignored local files only. To restore Fig. 4 prior-uncovered TF outlines from the pinned official CellOracle mm10 file, run `python scripts/prepare_fig4_coverage.py --fetch`; without this step the public Fig. 4 redraw and supplied PDF omit those outlines. Both scripts verify source SHA-256. These steps do not re-run all seven real cohorts or external methods. CPU runtime varies with the system.

```bash
python run_pipeline.py --mode quick
```

Or execute individual steps directly:

```bash
python scripts/00_prepare_data.py --check
python scripts/03_run_robustness_scalability.py --demo
python scripts/03_run_robustness_scalability.py --mode stress
python scripts/02_run_backbone_and_ablations.py --mode demo-compare
python scripts/04_run_dev_and_cancer.py --mode run-dev
python scripts/05_build_figures.py --out-dir figures_reproduced
```

---

## 2. Re-Running KA-UBGRN on Upstream Public Cohorts

The paper's `mESC`, `mDC`, `hESC`, and `hHep` inputs are **byte-identical to the official BEELINE-data v3 archive** (`ExpressionData.csv`, `GeneOrdering.csv`, `PseudoTime.csv`; Zenodo [10.5281/zenodo.3701939](https://doi.org/10.5281/zenodo.3701939)), and the ChIP-seq reference networks are byte-identical to BEELINE-Networks v3. `mDC` and `hHep` are bundled here; the two larger expression matrices (`mESC` 108.5 MB, `hESC` 125.6 MB) and the two TF reference lists are **not bundled** (GitHub's 100 MiB single-file limit / per-source database-rights review). Restore them byte-for-byte with:

```bash
python scripts/prepare_external_data.py --fetch --data-root data
python scripts/prepare_external_data.py --verify --data-root data
```

The three standardized mHSC lineage expression, candidate-edge and GSP inputs remain bundled, but **four CellOracle-derived binary prior files and three frozen rewired-prior files are intentionally absent** pending file-level redistribution evidence. Consequently their exact paper-prior and frozen-null arms are not directly runnable from this package. See [`DATA_SOURCES.md`](DATA_SOURCES.md), [`data/MHSC_PROVENANCE_AND_LICENSE.md`](data/MHSC_PROVENANCE_AND_LICENSE.md), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

`python scripts/00_prepare_data.py --check` distinguishes external inputs that are **not yet downloaded** (`NOT STAGED`) from staged files that are **corrupted or from a different version** (`CORRUPTED/different version`), and never marks a missing file as verified.

```bash
python scripts/01_run_beeline_benchmarks.py --mode summary
```

| Scope | Live KA-UBGRN Re-Execution Command (writes to `results/reproduced_*/`) | Locked Manuscript Table Inspection (runs out of the box) |
| :--- | :--- | :--- |
| **BEELINE unseen-TF KA-UBGRN, ablations & rewired null** | `python scripts/01_run_beeline_benchmarks.py --mode run --datasets mDC mESC ...` | `python scripts/01_run_beeline_benchmarks.py --mode summary` |
| **Backbone controls (IndExprKAN vs MLP vs 2L-KAN)** | `python scripts/02_run_backbone_and_ablations.py --mode run --datasets mESC mDC hESC hHep` | `python scripts/02_run_backbone_and_ablations.py --mode summary` |
| **TFs+1000 CPU wall-clock scalability** | `python scripts/03_run_robustness_scalability.py --mode scalability --datasets mHSC-E hHep` | `python scripts/03_run_robustness_scalability.py --mode summary` |
| **Zero-shot hHep -> HCC or PDAC transfer** | `python scripts/04_run_dev_and_cancer.py --mode run-cancer --cohort Human_Liver_HCC --out-predictions transfer_hcc.csv` (use `Pancreas_PDAC` for PDAC) | `python scripts/04_run_dev_and_cancer.py --mode summary` |

> **Scope note**: Frozen edge-level predictions for the six third-party baselines and V2/nested runs are restored into `results/predictions/`. The CellOracle-derived coverage columns (`tf_has_prior`, `is_direct_prior`) are **stripped** from those predictions and eight locked result tables because their file-level redistribution rights are unverified; all retained field values, scores, folds/seeds and row order are unchanged. The four directly copied GSE199068 columns in two HNF4A tables are also omitted and recoverable locally from the official source. Retained reference `Label` fields remain subject to BEELINE/CSGRN or other applicable source terms and support metric recomputation. The scalar `Top100_DirectPrior_Frac` in two cancer summary tables is an author-calculated aggregate, not a list of prior edges. The third-party algorithms, their installed environments, and independent bulk/perturbation cohort pipelines are **not** reimplemented in `ka_ubgrn`. The 45 locked tables in [`results/MANIFEST.csv`](results/MANIFEST.csv) support numerical inspection and Figure 2–5 regeneration after the documented local recoveries; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for creators, source terms and field-level changes, and [REPRODUCIBILITY_MATRIX.md](REPRODUCIBILITY_MATRIX.md) for live-rerun status.

See [`VERIFICATION.md`](VERIFICATION.md) for measured agreement and remaining differences. Live analyses write separate outputs. Figures 2–5 use the locked source tables, and the strict nested analysis in Table S4 and pooled backbone tests in Table S5 are provided as locked outputs.

---

## Citation

Software archive v1.0.1: reserved Zenodo Version DOI [10.5281/zenodo.25082951](https://doi.org/10.5281/zenodo.25082951). It becomes registered and the ZIP becomes publicly accessible only after Zenodo Publish. This is a software archive DOI, not a paper DOI. The [historical v1.0.0 DOI](https://doi.org/10.5281/zenodo.25031066) identifies the previous archive only.

```bibtex
@misc{zhao2026kaubgrn,
  title  = {KA-UBGRN: Coverage-Aware Kolmogorov--Arnold Prior Fusion for Unseen Transcription Factors in Single-Cell Regulatory Networks},
  author = {Zhao, Meng and Sun, Yuhan and Wang, Zhigang and Wang, Haohua},
  year   = {2026},
  version = {v1.0.1},
  doi    = {10.5281/zenodo.25082951},
  url    = {https://doi.org/10.5281/zenodo.25082951}
}
```
