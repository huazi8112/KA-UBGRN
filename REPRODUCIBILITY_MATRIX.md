# Reproducibility matrix for the unpublished v1.0.1 candidate

This matrix reports only checks actually performed on the isolated candidate as of 2026-12-10. Statuses have exactly these meanings: **FULLY REPRODUCED** = rerun from the required inputs and compared with the paper result; **RUNNABLE NOT VERIFIED** = an execution path worked, but full paper-level agreement was not established; **LOCKED OUTPUT ONLY** = original outputs can be inspected/recomputed, but the complete upstream computation was not rerun; **BLOCKED** = an essential input, executable workflow, or distribution right remains missing.

| Paper analysis / material | Status | Candidate evidence and actual limit |
| --- | --- | --- |
| Seven BEELINE datasets: external comparison and Table 2 summary | **LOCKED OUTPUT ONLY** | The 42 six-method external predictions (byte-identical) and 7 KA-UBGRN V2 prediction files (coverage columns stripped) are restored under `results/predictions/`; their AUROC/AP/Macro-TF-AP/Same-TF AUC recompute matched `V2_Table2_ColdStart_External_Summary.csv` to within `5.551115123125783e-17`. This does **not** rerun external methods. |
| mDC KA-UBGRN single-seed smoke run | **RUNNABLE NOT VERIFIED** | The candidate's mDC processed input and a separately staged, SHA-matched research copy of the pinned mm10 parquet produced a new aligned prior outside the ZIP. `01_run_beeline_benchmarks.py --mode run --datasets mDC --seeds 6` completed; Macro-TF-AP `0.7357`, AUROC `0.6695`, NLL `0.6483`, zero uncovered drift. The test did not repeat all five seeds. It regenerated the null graph; matched-MLP `0.7351` differs from the locked `0.7353` and therefore is not a full exact reproduction. The test prior is **not bundled**. |
| mESC, hESC and hHep KA-UBGRN new training | **BLOCKED** | `mDC`/`hHep` expression inputs are bundled; `mESC`/`hESC` expression matrices are **not bundled** (GitHub 100 MiB limit) but are restored byte-identically from BEELINE-data v3 via `prepare_external_data.py --fetch` (all 16 BEELINE input files verified byte-identical). Aligned CellOracle priors are not distributed in this candidate, so no fresh prior-guided training is claimed. |
| mHSC-E, mHSC-GM, mHSC-L prior-guided and frozen-rewire arms | **BLOCKED** | Exact labeled candidates and GSP/expression inputs remain bundled. Four CellOracle-derived binary prior files and three frozen five-graph controls were withheld pending file-level rights evidence. Rebuilding from a parquet does not automatically reproduce the curated mHSC-E prior or frozen graphs. |
| Strict-nested seven-dataset comparison | **LOCKED OUTPUT ONLY** | The 14 final nested prediction arms are restored with coverage columns stripped; their AUROC/AP/Macro-TF-AP recompute matched the locked `V2_Step2_StrictNested_7DS.csv` values to within `5.6e-17`. No nested training was rerun in this isolated environment. |
| Synthetic HillSDE end-to-end demonstration | **RUNNABLE NOT VERIFIED** | With bundled `data/HillSDE_Synthetic/`, seed 6 completed a five-fold run: Macro-TF-AP `0.4527`, AUROC `0.8158`, NLL `0.2668`, uncovered fallback drift `0.00e+00`. This proves the code/input path runs; it is not the entire five-seed prior-noise/dropout paper sweep. |
| HillSDE/mESC dropout, prior-noise and TFs+1000 wall-clock sweeps | **LOCKED OUTPUT ONLY** | Locked CSVs and Fig. 3 source tables are supplied. The original full sweep, all seeds and hardware timing conditions were not rerun here. |
| mHSC Top-500 ChIP precision | **LOCKED OUTPUT ONLY** | `04_run_dev_and_cancer.py --mode run-dev` recalculates `461/500` (E), `480/500` (GM), `370/500` (L) and Wilson intervals from the bundled locked edge table. It does not retrain the networks. `prepare_fig4_coverage.py --fetch` locally restores all 1,500 withheld markers from the pinned official CellOracle mm10 file; restored Fig. 4 PNG matched the locked research PNG. The public supplied PDF omits these markers. |
| hESC stage dynamics and lineage concentric GRNs | **LOCKED OUTPUT ONLY** | Stage and lineage tables are retained, permitting Fig. 4 rendering. The complete upstream stage selection, regulatory training and enrichment workflow was not rerun. |
| Primary HCC/PDAC transfer, GSE149614 sensitivity, TRRUST, paired bulk and siHNF4A | **LOCKED OUTPUT ONLY** | Locked summary tables are bundled; historical HCC/PDAC V2 edge predictions are restored under `results/predictions/v2/` (coverage column stripped); primary/independent cancer processed inputs, the full upstream validation pipeline and the TRRUST snapshot are **not bundled**. No fresh downstream cohort rerun is claimed. |
| Six third-party baseline algorithms | **LOCKED OUTPUT ONLY** | Their original 42 edge-prediction CSVs are restored byte-identically under `results/predictions/external_baselines/`; locked metrics remain in the bundled summary tables. Third-party executable code, training environments and all method run commands were not copied or rerun. |
| Figures 2–5 | **LOCKED OUTPUT ONLY** | Fig. 5f requires local `prepare_hnf4a_data.py --fetch` recovery of four GSE199068 columns; Fig. 4 prior outlines require optional local `prepare_fig4_coverage.py --fetch`. Both source hashes and restored values were verified. This is figure **redrawing**, not independent generation of all source data. |
| Figure 1 and Graphical Abstract | **LOCKED OUTPUT ONLY** | Publication PDFs/PNG from current GitHub main are retained unchanged. The Graphical Abstract was absent from v1.0.0. Editable source files were not found in the public main snapshot and are not claimed to be bundled. |
| Supplementary figures | **BLOCKED** | The latest `KA_UBGRN_Supplement.tex` contains nine supplementary tables but no `\includegraphics` entries. Five older `FigS1`–`FigS5` PDFs exist in the manuscript directory; the located legacy generator describes a 29-parameter head, whereas the present paper uses 28 parameters. They were **not** copied as if they belonged to the latest submitted supplement. The team should decide whether these are intended submission assets before release. |

## Reproduction commands actually run

All used an isolated Python 3.11 virtual environment created **outside** the ZIP (at `<audit>/candidate_test_env`), with the working directory set to the candidate root. Logs are kept in the separate audit directory, not the candidate ZIP.

```text
python scripts/00_prepare_data.py --check
python scripts/prepare_external_data.py --fetch --data-root data   # restores large matrices + TF lists from BEELINE v3
python scripts/prepare_external_data.py --verify --data-root data  # verifies 18 external files against paper SHA-256
python scripts/05_build_figures.py --out-dir <audit>/figures_test_20261210
python scripts/01_run_beeline_benchmarks.py --mode summary
python scripts/03_run_robustness_scalability.py --demo --seeds 6
python scripts/04_run_dev_and_cancer.py --mode run-dev
python scripts/01_run_beeline_benchmarks.py --mode run --datasets mDC --seeds 6
python scripts/00_prepare_data.py --build-prior --dataset mDC --data-root data --prior-table <explicitly-staged-mm10-parquet> --out <audit>/test_priors_20261210/mDC_celloracle_prior.npz
python scripts/01_run_beeline_benchmarks.py --mode run --datasets mDC --seeds 6 --prior-dir <audit>/test_priors_20261210 --out-dir <audit>/mdc_test_20261210
python <audit>/verify_locked_predictions_20261210.py
```

The first mDC run without a prior **failed as expected** with `FileNotFoundError: ... mDC_celloracle_prior.npz`; the second run with a separately staged prior succeeded. See the handoff for exact log names and file hashes. No absent experiment has been marked as passing.
