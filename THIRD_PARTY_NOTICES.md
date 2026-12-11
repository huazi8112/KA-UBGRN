# Third-party sources and rights: unpublished candidate

This file records source and rights boundaries for the local release candidate. It is **not** a grant of rights to any third-party material. The root `LICENSE` covers original KA-UBGRN software and associated documentation only, subject to the team's ownership confirmation. Third-party data and retained reference labels are not relicensed under MIT.

**Required source attribution.** BEELINE-data v3 and BEELINE-Networks v3: Aditya Pratapa, Amogh Jalihal, Jeffrey Law, Aditya Bharadwaj, and T M Murali, [Zenodo 10.5281/zenodo.3701939](https://doi.org/10.5281/zenodo.3701939), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). CSGRN v1.0.0: creator recorded by Zenodo as **Li GuoJie**, [Zenodo 10.5281/zenodo.19328289](https://doi.org/10.5281/zenodo.19328289), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CSGRN grant does not override the applicable BEELINE non-commercial condition for BEELINE-origin content. GEO datasets are identified by accession below; [NCBI's GEO disclaimer](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html) states that NCBI imposes no distribution restriction but cannot grant rights retained by submitters.

| Candidate files | Direct source and transformation | Rights evidence / current decision |
| --- | --- | --- |
| `data/{mDC,hHep}/ExpressionData.csv`, `GeneOrdering.csv`, `PseudoTime.csv`; `data/{mESC,hESC}/GeneOrdering.csv`, `PseudoTime.csv` | **Verified byte-identical, unmodified** copies of the official BEELINE-data v3 archive (`BEELINE-data/inputs/scRNA-Seq/<ds>/…`). | **CONDITIONAL — BEELINE v3 CC BY-NC 4.0.** Credit the creators above, link to the record and license, and retain non-commercial terms. Archive identity is verified, not pending. |
| `data/{mESC,hESC}/ExpressionData.csv` | **Not bundled** (108.5 MB / 125.6 MB; exceed GitHub 100 MiB limit). Byte-identical to BEELINE-data v3. | **CONDITIONAL — BEELINE v3 CC BY-NC 4.0.** Restored via `scripts/prepare_external_data.py --fetch`; do not commit to Git. |
| `data/{mESC,mDC,hESC,hHep}/*ChIP-seq-network.csv` | Copied from the paper's original study folders; all four were verified **byte-identical, unmodified** to `BEELINE-Networks.zip`. | **CONDITIONAL — BEELINE v3 CC BY-NC 4.0.** Credit BEELINE and the upstream ChIP contributors identified by the source record. |
| `data/mHSC-{E,GM,L}/ExpressionData.csv`, `edges1.csv` | **Byte-identical, unmodified** lineage files from [CSGRN v1.0.0](https://doi.org/10.5281/zenodo.19328289). Original hematopoietic study: Nestorowa et al., [GEO GSE81682](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81682). The CSGRN resource table's `GSE98664` refers instead to the separate mESC RamDA-seq study. | **CONDITIONAL.** Credit Li GuoJie / CSGRN, Nestorowa et al. and applicable BEELINE origin. The CSGRN CC BY 4.0 record does not remove applicable BEELINE non-commercial terms. |
| `data/mHSC-{E,GM,L}/candidate_edges.csv` | Study-specific labeled candidate/negative partitions, with positive links aligned to CSGRN reference networks and BEELINE ChIP. **Modified/derived** relative to those sources. | **CONDITIONAL.** Credit CSGRN and BEELINE with the record/license links above; the exact negative-partition recipe is not yet independently reconstructable from the public package. |
| `data/human-tfs.csv`, `data/mouse-tfs.csv` | Byte-identical to BEELINE-Networks v3 lists. The lists compile RegNetwork, TRRUST, DoRothEA and ESCAPE contributions. | **UNKNOWN** for all underlying list/database rights. **Not bundled** in this candidate; restored from BEELINE-Networks v3 via `scripts/prepare_external_data.py --fetch` with expected hashes, pending a source-by-source review or an approved official-download replacement. |
| `results/predictions/` (74 CSV + 42 `.meta.json`) | Author-run output: 42 external-baseline CSVs and 42 metadata files are unchanged; 18 V2 and 14 strict-nested CSVs have the CellOracle-derived `tf_has_prior` / `is_direct_prior` columns **removed**. All retained field strings, edge order and scores are unchanged. | **CONDITIONAL / field-level split.** Scores, folds, seeds and identifiers are study output. The retained `Label` uses BEELINE/CSGRN/GEO or other paper reference labels as applicable; credit the record and license for each source. The removed coverage columns remain unavailable, not relicensed. External method code is not copied. |
| Eight locked result tables listed below | The direct per-TF/per-edge CellOracle coverage columns were **removed**. All other column values and row order remain unchanged. | The released columns retain their own upstream label terms. The exact eight-column change log is in the local handoff; the original research tables are unchanged. |
| `results/cancer/REAL_DISEASE_TRRUST_MASTER_SUMMARY.csv`, `results/cancer/V2_TableS7b_Real_Cancer_2x2_TRRUST.csv` | `Top100_DirectPrior_Frac` is an author-calculated **single mean** of binary prior membership across each method's top 100 scored pairs, not copied adjacency rows. See the research computation `v2_release/run_v2_official_all.py` (`_compute_trrust_metrics`). | Retained as an aggregate study statistic; it does not identify the 100 individual prior edges. Underlying TRRUST and CellOracle sources are credited; this is not a sublicense of either database. |
| `results/cancer/hnf4a_assay_control.csv`, `results/cancer/hnf4a_locked_edge_evidence.csv` | Described in the HNF4A provenance section below. | Mixed author-calculated statistics and externally supplied GEO processed values; source-by-source attribution applies. No raw GEO matrix or BED is bundled. |
| `data/HillSDE_Synthetic/` | Generated by the study's `build_hillsde_synthetic_dataset` (seed 2026), copied from the public main snapshot. | Team-generated data; the team should explicitly state the data license. Do not infer that the software MIT grant covers it. |
| `figures/` and summary `results/` | Paper team output; some figures and tables visualize third-party reference labels. | The team has not granted a new blanket CC BY license to all original result/figure assets. Source citations and embedded-content terms remain applicable. |

### Exact field-level changes in eight locked tables

Only the named column was removed; other field values and experimental numbers were not changed:

| Path | Removed column |
| --- | --- |
| `results/ablations_and_kan/V2_TableS5_4DS_PerTF_Scores.csv` | `tf_has_prior` |
| `results/cancer/V2_HCC_BeyondPrior_Top20_PerTF.csv` | `tf_has_prior` |
| `results/development/FIG4_mHSC_Top500_Edges.csv` | `tf_has_prior` |
| `results/development/V2_HESC_REGULON_ACTIVITY_SUMMARY.csv` | `CellOracle_Covered` |
| `results/development/V2_hESC_Stage_TargetSet_ZScore.csv` | `tf_has_prior` |
| `results/development/V2_mHSC_Lineage_Core_Edges.csv` | `tf_has_prior` |
| `results/development/V2_mHSC_Lineage_Hub_TFs.csv` | `tf_has_prior` |
| `results/development/V2_MHSC_LINEAGE_TOP500_EDGES.csv` | `CellOracle_Prior` |

The public `figures/Fig4_Developmental_GRN_v2.pdf` omits CellOracle coverage outlines. `scripts/prepare_fig4_coverage.py --fetch` downloads the pinned official mm10 parquet, checks SHA-256, and reconstructs all 1,500 original per-row coverage indicators in ignored `data/.external_celloracle/`. The Fig. 4 drawing script uses this local table when present and restores the outlines and legend. In the verification run, all 1,500 indicators matched the original locked table and the locally restored Fig. 4 PNG matched the original research PNG byte-for-byte. **The manuscript's locked Fig. 4 remains in the research archive and was not changed.**

### HNF4A evidence provenance

The study's `analyze_hcc_hnf4a_case.py` generated both tables by joining its locked HNF4A candidates to public inputs. `KD_Log2_Delta_1/2`, `KD_Direction` and `Probe_Count` are study-computed from [GSE29084](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE29084) expression and GPL570 probe annotation. Four `log2FoldChange_siHNF_1/2` and `padj_siHNF_1/2` columns were **selected unchanged** from the processed differential-expression file of [GSE199068](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE199068) and are now **excluded from the public two CSVs**. `scripts/prepare_hnf4a_data.py --fetch` downloads the exact GEO file, verifies SHA-256 and restores these four columns in ignored `data/.external_hnf4a/`; the 1-row and 20-row restored tables matched every original locked value. `RNASeq_Concordant_Response` is a study-computed summary and remains. The antibody identifiers (`ab41898`, `sc8987`, `H1415`) originate from the selected [GSE206240](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE206240) sample/peak filenames. `Peak_Chrom`, `Peak_TSS`, `Shared_Start/End`, `Peak_Antibodies`, `Shared_Peak_Antibodies` and the selected `Antibodies` label combinations were computed by intersecting study-called promoter windows with those public peaks and NCBI RefSeq/gene annotation; source peak/BED files are **not** bundled. `Patient_Replicates` comes from the study's separately summarized paired-cohort analysis. Fig. 5f uses the locally restored GSE199068 values. GEO submitter-specific rights assertions must still be respected under the [GEO disclaimer](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html).

## Withheld exact CellOracle-derived assets

The following seven v1.0.0 files are intentionally **absent**. Their original SHA-256 values are in the internal build handoff. They must not be described as bundled, or relabeled to ordinary Apache-2.0/MIT without specific upstream evidence:

- `data/mHSC-E/celloracle_prior_edges.csv`
- `data/priors/mHSC-E_celloracle_prior.npz`
- `data/priors/mHSC-GM_celloracle_prior.npz`
- `data/priors/mHSC-L_celloracle_prior.npz`
- `data/priors/mHSC-E_rewired_priors.npz`
- `data/priors/mHSC-GM_rewired_priors.npz`
- `data/priors/mHSC-L_rewired_priors.npz`

The official [CellOracle repository license at the research-pinned commit](https://github.com/morris-lab/CellOracle/blob/7948870a3b70f7d228e54734e1fa9ed3291fc23b/LICENSE) is a modified Apache-2.0 license with non-commercial academic-use language. That software text does not by itself establish the redistribution rights for the specific promoter-motif parquet, filtered binary edges, or stored rewired derivatives. The pinned upstream `mm10` parquet file is named `mm10_TFinfo_dataframe_gimmemotifsv5_fpr2_threshold_10_20210630.parquet`. See `DATA_SOURCES.md` for the preparation command and the internal `FINAL_HANDOFF.md` audit for the remaining rights questions.

## Historical DOI and copyright

The [Zenodo v1.0.0 DOI](https://doi.org/10.5281/zenodo.25031066) identifies the previous archive, not this unpublished candidate. The root `LICENSE` and `CITATION.cff`/`README.md`/`.zenodo.json` now consistently name the manuscript-confirmed authors, including Yuhan Sun.
