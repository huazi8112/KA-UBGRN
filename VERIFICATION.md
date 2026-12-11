# Standalone Verification Report

> **Historical test record.** The measurements below were obtained before the local v1.0.1 candidate withheld seven CellOracle-derived/frozen-prior files. They document tests of the original, fully staged research inputs; they are **not** proof that the same mHSC prior/null experiments run from the current candidate. Current candidate-specific commands and outcomes are recorded in `REPRODUCIBILITY_MATRIX.md` and the separate `RELEASE_BUILD_HANDOFF.md`.

This report records independent end-to-end verification checks executed strictly inside the standalone `KA-UBGRN` repository (`PYTHONPATH=<repo_root>`, zero imports from external research directories).

---

## 1. Environment

- **OS / Hardware**: Windows x86_64, CPU-only
- **Core Packages** (exact pins in `requirements.txt`):
  `numpy==2.2.6`, `pandas==2.3.3`, `pyarrow==24.0.0`, `scipy==1.15.3`, `scikit-learn==1.7.2`, `torch==2.12.0`, `matplotlib==3.10.9`, `networkx==3.4.2`, `seaborn==0.13.2`

---

## 2. Out-of-the-Box Quick Pipeline (`python run_pipeline.py --mode quick`)

| Step | Command | Result |
| :--- | :--- | :--- |
| **1. Data & Manifest Integrity** | `python scripts/00_prepare_data.py --check` | **PASS** — Verified `HillSDE_Synthetic` schema, TF lists, and SHA-256 + row counts for **45/45** locked CSVs in `results/MANIFEST.csv`. |
| **2. Bundled HillSDE Training & Fallback** | `python scripts/03_run_robustness_scalability.py --demo --seeds 6` | **PASS** — Trained 5-fold TF-disjoint `IndExprKAN` + `ScaleLockKAUBF28p` + ablations; Proposition 1 uncovered-TF drift verified at **`0.00e+00`** (`< 1e-12`). |
| **3. Live mHSC Top-500 Precision Audit** | `python scripts/04_run_dev_and_cancer.py --mode run-dev` | **PASS** — Recomputed Top-500 ChIP-seq precision & Wilson 95% CIs (`mHSC-E`: 92.2%, `mHSC-GM`: 96.0%, `mHSC-L`: 74.0%) and uncovered hub TFs (`SATB1`, `NOTCH1`, `CBX7`, `RAG2`). |
| **4. Figure Regeneration** | `python scripts/05_build_figures.py` | **PASS** — Regenerated **8/8** vector PDF and 300 DPI PNG files for Figures 2–5 directly from locked tables in `results/`. |

---

## 3. Zero-Leakage Inner-Fold Audit & Live Verification Across Both Regimes (`mDC` & `mHSC-L`)

### A. Inner-Fold Zero-Leakage Label-Flip Audit (`ka_ubgrn.pipeline.build_inner_fold_features`)
- Flipping 100% of labels in the inner stopping (`st_k`), inner validation (`va_k`), and outer test (`ote`) folds changed **`0 / 1,080`** training-edge 25D feature rows (`0` inner-fold leakage).

### B. Regime 1 — Neural-Active Cohort (`mDC`: 27 TFs, 2,258 edges, raw BEELINE-data v3 + CellOracle `mm10` parquet)
Command: `python scripts/01_run_beeline_benchmarks.py --mode run --datasets mDC --seeds 6 7 8 9 10`

| Arm / Metric (`mDC`, All Unseen TFs) | Standalone Live Re-Run | Locked Manuscript (`TableS3a`) | Difference |
| :--- | :---: | :---: | :---: |
| **KA-UBGRN Macro-TF-AP** | `0.7357` | `0.7357` | `0.0000` |
| **KA-UBGRN Global AUROC** | `0.6695` | `0.6695` | `0.0000` |
| **KA-UBGRN Binary NLL** | `0.6483` | `0.6483` | `0.0000` |
| **ExprOnly (NoPrior) Macro-TF-AP** | `0.7021` | `0.7021` | `0.0000` |
| **Prior Gain (`KA-UBGRN - ExprOnly`)** | `+0.0336` | `+0.0336` | `0.0000` |
| **No-CoBind (21p) Macro-TF-AP** | `0.7167` | `0.7166` | `+0.0001` |
| **Mean-Transfer (28p) Macro-TF-AP** | `0.7301` | `0.7301` | `0.0000` |
| **Balanced-Fusion (28p, m=1) Macro-TF-AP** | `0.7348` | `0.7348` | `0.0000` |
| **UB-Linear (5p) Macro-TF-AP** | `0.7357` | `0.7357` | `0.0000` |
| **Matched-MLP (34p) Macro-TF-AP** | `0.7353` | `0.7353` | `0.0000` |
| **Null 5xRew (5 degree-preserving graphs)** | `0.7071` | `0.7071` | `0.0000` |
| **Uncovered TF Max Drift (`m(u)=0`)** | `0.00e+00` | `0.00e+00` | Exact `0.0` |

### C. Regime 2 — High-Heterogeneity Adaptive-Blending Cohort (`mHSC-L`: 16 TFs, 8,400 edges, GSP graph `edges1.csv` + CellOracle `mm10` parquet)
Command: `python scripts/01_run_beeline_benchmarks.py --mode run --datasets mHSC-L --edges-csv <candidate_edges.csv> --seeds 6 7 8 9 10`

| Arm / Metric (`mHSC-L`, All Unseen TFs) | Standalone Live Re-Run | Locked Manuscript (`TableS3a` / `Fig. 4`) | Difference |
| :--- | :---: | :---: | :---: |
| **KA-UBGRN Macro-TF-AP** | `0.6620` | `0.6620` | `0.0000` |
| **KA-UBGRN Global AUROC** | `0.6483` | `0.6483` | `0.0000` |
| **KA-UBGRN Binary NLL** | `0.6654` | `0.6654` | `0.0000` |
| **ExprOnly (NoPrior) Macro-TF-AP** | `0.6500` | `0.6500` | `0.0000` |
| **No-CoBind (21p) Macro-TF-AP** | `0.6621` | `0.6621` | `0.0000` |
| **Mean-Transfer (28p) Macro-TF-AP** | `0.6613` | `0.6613` | `0.0000` |
| **Balanced-Fusion (28p, m=1) Macro-TF-AP** | `0.6698` | `0.6698` | `0.0000` |
| **UB-Linear (5p) Macro-TF-AP** | `0.6636` | `0.6636` | `0.0000` |
| **Matched-MLP (34p) Macro-TF-AP** | `0.6627` | `0.6627` | `0.0000` |
| **Null 5xRew (5 degree-preserving graphs)** | `0.6585` | `0.6593` | `-0.0008`* |
| **Top-500 ChIP-seq Precision (Fig. 4c,d)** | **`370/500 (74.0%)`** | **`370/500 (74.0%)`** | **Exact `0` edges** |
| **Uncovered TF Max Drift (`m(u)=0`)** | `0.00e+00` | `0.00e+00` | Exact `0.0` |

*\*This run used newly generated rewires. The original preparation used a different random seed schedule and swap count. The CLI now also accepts the archived graphs and labels which input it used.*

---

## 4. Git Checkout & Static Hygiene Audit

- **`.gitattributes` SHA-256 preservation**: Verified with both `core.autocrlf=true` and `core.autocrlf=false` that `results/**/*.csv -text` and `data/**/*.csv -text` preserve **45/45** SHA-256 checksums identically upon clean Git checkout.

## 5. Release candidate follow-up

- **Historical mHSC input staging (not the current candidate)**. The original research test matched all three candidate edge/label sets and TF coverage flags (20,039, 13,596 and 8,400 edges). Expression and CellOracle prior hashes matched frozen backbone caches; the curated mHSC-E prior was required. All 15 archived graphs preserved the exact in- and out-degrees of their corresponding priors. The current release candidate **does not bundle** the CellOracle-derived matrices, archived rewired graphs or direct coverage columns. This historical result does not grant rights to distribute them; consult `data/MHSC_PROVENANCE_AND_LICENSE.md` and `THIRD_PARTY_NOTICES.md`.
- **mHSC-E with the archived graphs**. The refitted full model and five-graph null had Macro-TF-AP 0.6995 and 0.6987, respectively, matching the paper at the displayed precision. The unseen-TF run used the staged expression, GSP, labeled candidates, curated CellOracle prior, and five archived rewires.
- **mHSC-GM with the archived graphs**. All 13,596 edge keys, labels, folds and coverage flags matched. The refitted full model and five-graph null had Macro-TF-AP 0.6395 and 0.6405, respectively, matching the paper at the displayed precision.
- **mHSC-L with the archived graphs**. All 8,400 edge keys, labels, folds and coverage flags matched. Macro-TF-AP was 0.6620 for the full model and 0.6593 for the five-graph null, matching the paper at the displayed precision. All 500 full-model Top-500 edges matched. This archived-graph run supersedes the regenerated-null comparison for exact paper reproduction.
- **Fig. 3a, mDC**. Reran all three backbones with five independently trained backbone seeds. The largest absolute discrepancy from the locked five-seed mean Macro-TF-AP was 0.0000234. The other three Fig. 3a datasets and the pooled Table S5 tests have not been verified by this run.
- **Primary HCC, 25D**. Ran all five seeds on the same hHep and primary HCC expression inputs and Enrichr TRRUST GMT. All 17,164 edge keys, labels and coverage flags match the locked predictions. The full model gave AUROC 0.6108 and Same-TF AUC 0.6115. The largest absolute difference in full-model logits was approximately 0.000058, and fallback drift was exactly zero on the 3,678 prior-uncovered edges. This verification covers the primary HCC 25D transfer, not the other cohorts or their sensitivity analyses.
- **Quick verification after the changes**. The complete quick command returned exit code 0, checked all 45 table hashes, confirmed zero HillSDE fallback drift and wrote four PDFs and four PNGs from the frozen source tables.
