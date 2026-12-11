# Data Sources and Preprocessing

Public source datasets and the exact inputs required for the paper's analyses are listed below.

1. **Bundled in the v1.0.1 package** (`data/` and `results/`):
   - `data/HillSDE_Synthetic/` (1.4 MB): complete synthetic benchmark (`ExpressionData.csv`, ground-truth network, uneven noisy promoter prior `A_prior_noisy_base.npz`) for immediate out-of-the-box training and Proposition 1 fallback verification.
   - `data/mHSC-{E,GM,L}/`: standardized expression, candidate edges, GSP graphs and updated per-lineage `SHA256.json`. The four CellOracle-derived binary-prior files and three archived rewired-prior files are **withheld from the v1.0.1 package** pending file-level rights confirmation. Exact prior and frozen-null mHSC experiments are therefore blocked from an out-of-the-box rerun. See [`data/MHSC_PROVENANCE_AND_LICENSE.md`](data/MHSC_PROVENANCE_AND_LICENSE.md).
   - `data/{mDC,hHep}/`: `ExpressionData.csv`, `GeneOrdering.csv`, `PseudoTime.csv` and the ChIP reference network, **byte-identical to BEELINE-data v3 / BEELINE-Networks v3** ([10.5281/zenodo.3701939](https://doi.org/10.5281/zenodo.3701939), CC BY-NC 4.0).
   - `data/{mESC,hESC}/`: `GeneOrdering.csv`, `PseudoTime.csv` and the ChIP reference network are bundled; the two large `ExpressionData.csv` matrices (mESC 108.5 MB, hESC 125.6 MB) are **not bundled** because they exceed GitHub's 100 MiB single-file limit. Restore them byte-for-byte from the official archive with `scripts/prepare_external_data.py --fetch` (they were verified byte-identical to BEELINE-data v3).
   - `data/human-tfs.csv` & `data/mouse-tfs.csv`: **not bundled** pending per-source database-rights review; restored from BEELINE-Networks v3 via `scripts/prepare_external_data.py --fetch`.
   - `results/` (45 locked CSV tables + `results/MANIFEST.csv`): manuscript source tables, figure/table links and SHA-256 checksums. The V2, strict-nested and external-baseline **edge predictions are restored under `results/predictions/`** with the CellOracle-derived coverage columns (`tf_has_prior`, `is_direct_prior`) **stripped**. Eight locked tables have likewise had only their direct CellOracle coverage column removed; all retained field strings, scores and row order are unchanged. Two cancer tables retain `Top100_DirectPrior_Frac`, a study-calculated mean of binary prior membership across a method's top 100 pairs, not an edge list. Retained reference `Label` fields remain under source terms. See `THIRD_PARTY_NOTICES.md` for exact paths, field-level changes, creators and license links.
2. **Retrieved from upstream public archives**:
   - Raw GEO reads/counts, CellOracle promoter-motif parquets, TRRUST v2, and GEO cancer cohorts are obtained from their official sources below. The public-input preparation instructions and available conversion functions are in `scripts/00_prepare_data.py`; that script alone does not recreate every paper-specific cohort selection or the withheld frozen prior graphs.

---

## 1. Upstream Public Datasets, Exact Archive Versions, and Filenames

| Cohort / Resource | Species | Official Accession / Version | Expected Raw Filenames |
| :--- | :--- | :--- | :--- |
| **BEELINE 4 scRNA-seq benchmarks** (`mESC`, `mDC`, `hESC`, `hHep`) | Mouse / Human | Zenodo v3 exact release [10.5281/zenodo.3701939](https://doi.org/10.5281/zenodo.3701939) (concept DOI [10.5281/zenodo.3378975](https://doi.org/10.5281/zenodo.3378975), Specific ChIP-seq networks); GEO: `GSE98664`, `GSE48968`, `GSE75748`, `GSE81252` | Per dataset folder `data/<ds>/`: `ExpressionData.csv`, `GeneOrdering.csv`, `<net>-ChIP-seq-network.csv` (`HepG2-ChIP-seq-network.csv` for `hHep`) |
| **mHSC 3 hematopoietic lineages** (`mHSC-E`, `mHSC-GM`, `mHSC-L`) | Mouse | Original hematopoietic study: [GEO GSE81682](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81682) (Nestorowa et al.); **direct standardized input archive**: [CSGRN v1.0.0](https://doi.org/10.5281/zenodo.19328289). `GSE98664` is the separate mESC RamDA-seq accession, not the mHSC lineage source. | Per lineage: `ExpressionData.csv`, `candidate_edges.csv`, and the GSP graph `edges1.csv`, all on the same gene index. |
| **CellOracle base promoter-motif GRNs** | Mouse (`mm10`) / Human (`hg19`) | CellOracle `gimmemotifsv5` release `20210630` | `mm10_TFinfo_dataframe_gimmemotifsv5_fpr2_threshold_10_20210630.parquet`, `hg19_TFinfo_dataframe_gimmemotifsv5_fpr2_threshold_10_20210630.parquet` |
| **TRRUST human regulons** | Human | `TRRUST_Transcription_Factors_2019.gmt` from Enrichr, as used in the paper | Stage under `data/priors/`. The transfer CLI can also accept a TRRUST TSV for a separate comparison. |
| **Primary Cancer scRNA-seq** | Human | GEO `GSE125449` (HCC), `GSE149614` (Independent HCC), `GSE154778` (PDAC) | Preprocessed to `ExpressionData.csv` via `scripts/00_prepare_data.py --prepare-cancer` |
| **Paired HCC Bulk & siHNF4A Perturbation** | Human | GEO `GSE14520`, `GSE76427` (paired bulk HCC), `GSE29084` (HepG2 siHNF4A microarray), `GSE199068` (processed HepG2 siHNF4A differential-expression values), `GSE206240` (HNF4A ChIP peaks) | Author-computed results remain in `results/cancer/hnf4a_*.csv`; four directly copied GSE199068 columns were removed from two public tables and are restored into ignored `data/.external_hnf4a/` by `python scripts/prepare_hnf4a_data.py --fetch`. Original GEO matrices and BED files are not bundled. |

---

## 2. Public Data -> Paper Input Conversion (`scripts/00_prepare_data.py`)

The `mDC` and `hHep` processed BEELINE folders (plus `GeneOrdering.csv`, `PseudoTime.csv` and ChIP networks for `mESC`/`hESC`) are already staged in the v1.0.1 package. The two large expression matrices and the two TF lists are restored from the official archive with the dedicated fetch script:

```bash
# Download BEELINE-data.zip + BEELINE-Networks.zip (MD5-verified) and stage inputs
python scripts/prepare_external_data.py --fetch --data-root data

# Verify staged inputs against the paper's exact SHA-256 (distinguishes missing vs corrupted)
python scripts/prepare_external_data.py --verify --data-root data
```

Official archive layout used by the fetch script:

| Archive | Internal path | Local target |
| :--- | :--- | :--- |
| `BEELINE-data.zip` (MD5 `52581e7e27aa699310384238daac4751`) | `BEELINE-data/inputs/scRNA-Seq/<ds>/ExpressionData.csv` / `GeneOrdering.csv` / `PseudoTime.csv` | `data/<ds>/…` |
| `BEELINE-Networks.zip` (MD5 `a7dca84d302bb127bad962ae52815662`) | `Networks/<species>/<net>-ChIP-seq-network.csv`; `human-tfs.csv`; `mouse-tfs.csv` | `data/<ds>/…`; `data/…` |

The tree below shows expected locations, **not** a guarantee that every listed external file is already bundled:

```text
data/
├── HillSDE_Synthetic/             # Bundled directly
├── human-tfs.csv                  # NOT bundled -> prepare_external_data.py --fetch
├── mouse-tfs.csv                  # NOT bundled -> prepare_external_data.py --fetch
├── mDC/                           # Bundled (ExpressionData + GeneOrdering + PseudoTime + ChIP)
├── mHSC-{E,GM,L}/                 # Bundled (ExpressionData + candidate_edges + edges1)
├── mESC/                          # GeneOrdering + PseudoTime + ChIP bundled; ExpressionData -> --fetch
├── hESC/                          # GeneOrdering + PseudoTime + ChIP bundled; ExpressionData -> --fetch
├── hHep/                          # Bundled (ExpressionData + GeneOrdering + PseudoTime + ChIP)
├── priors/
│   ├── mm10_TFinfo_dataframe_gimmemotifsv5_fpr2_threshold_10_20210630.parquet
│   ├── hg19_TFinfo_dataframe_gimmemotifsv5_fpr2_threshold_10_20210630.parquet
│   └── TRRUST_Transcription_Factors_2019.gmt
└── cancer/
    ├── Human_Liver_HCC/ExpressionData.csv
    ├── Pancreas_PDAC/ExpressionData.csv
    └── GSE149614_HCC/ExpressionData.csv
```

### Exact mHSC inputs

The three standardized `mHSC-E`, `mHSC-GM`, and `mHSC-L` lineage folders include their expression matrices, exact labeled candidate pairs, GSP graphs and hashes. The paper's exact CellOracle-derived binary priors and frozen rewired controls are withheld from the v1.0.1 package. A locally obtained upstream CellOracle parquet can be used to generate a **new** prior for some comparisons; this does not guarantee bitwise reproduction of the curated mHSC-E prior or the stored five-graph null. For exact paper-prior arms the exact rerun is blocked until the exact inputs can be distributed with adequate rights evidence or recreated and verified. See [`data/MHSC_PROVENANCE_AND_LICENSE.md`](data/MHSC_PROVENANCE_AND_LICENSE.md).

If re-assembling custom candidate partitions from raw files, pass the ordered expression matrix, GSP graph, and labeled candidate parts in concatenation order:

```bash
python scripts/00_prepare_data.py --stage-mhsc --dataset mHSC-L --data-root data --expression /path/to/ExpressionData.csv --gsp-csv /path/to/edges1.csv --candidate-part /path/to/labeled_train.csv --candidate-part /path/to/labeled_test.csv
python scripts/00_prepare_data.py --build-prior --dataset mHSC-L --data-root data --prior-table data/priors/mm10_TFinfo_dataframe_gimmemotifsv5_fpr2_threshold_10_20210630.parquet --out data/priors/mHSC-L_celloracle_prior.npz
python scripts/01_run_beeline_benchmarks.py --mode run --datasets mHSC-L --data-root data
```

Expected paper inputs are 29 TFs and 20,039 edges for mHSC-E, 22 TFs and 13,596 edges for mHSC-GM, and 16 TFs and 8,400 edges for mHSC-L. A positive reference network alone does not determine the paper's evaluated negative edges. The benchmark and prior builder both use `candidate_edges.csv`.

mHSC-E also requires the paper's curated `celloracle_prior_edges.csv` in its lineage directory, with the columns `TF_index,Target_index`. It is the binary, non-self CellOracle edge list for the project's ordered expression matrix. Use the same `--build-prior` command, omitting `--prior-table` when using that list.

For the paper's exact rewire controls, the original withheld `<dataset>_rewired_priors.npz` contains `seed_6` through `seed_10` on the same gene order. The CLI can generate a **different** degree-preserving null comparison and labels that row `regenerated`; it is not a substitute for the frozen published values.

Build dataset-aligned binary CellOracle prior matrices (`.npz`) and preprocess raw GEO cancer expression matrices:

```bash
# Example: align mm10 CellOracle parquet onto mDC (TFs+500)
python scripts/00_prepare_data.py --build-prior \
    --prior-table data/priors/mm10_TFinfo_dataframe_gimmemotifsv5_fpr2_threshold_10_20210630.parquet \
    --dataset mDC --data-root data --scale TFs+500 \
    --out data/priors/mDC_celloracle_prior.npz

# Example: preprocess raw GEO cancer scRNA-seq count/expression matrix
python scripts/00_prepare_data.py --prepare-cancer \
    --raw-expr raw_geo_counts.csv --top-hvg 1000 \
    --out data/cancer/Pancreas_PDAC/ExpressionData.csv
```

---

## 3. Scope Distinction: Directly Recomputed vs. Locked External / Downstream Tables

To avoid overclaiming, [`results/MANIFEST.csv`](results/MANIFEST.csv) labels every one of the 45 locked CSV files with its exact `reproduction_scope`, `consumer_figure_script`, and `live_recompute_command`:

- **`recomputed_by_repo_ka_ubgrn`**: KA-UBGRN unseen-TF metrics, 6-arm KA-UBGRN ablations & degree-preserving rewired null (`01_run_beeline_benchmarks.py --mode run`), 3-backbone controls (`02_run_backbone_and_ablations.py --mode run`), HillSDE prior/dropout stress tests & `TFs+1000` CPU wall-clock timing (`03_run_robustness_scalability.py`), mHSC Top-500 precision/CI audit (`04_run_dev_and_cancer.py --mode run-dev`), and zero-shot `hHep` -> cancer KA-UBGRN transfer (`04_run_dev_and_cancer.py --mode run-cancer`).
- **`locked_external_baselines`**: Comparative tables combining KA-UBGRN with six third-party external baseline tools (`GENIE3`, `GRNBoost2`, `CEFCON`, `GENELink`, `scMGATGRN`, `CSGRN`) run on identical TF-disjoint and edge-completion splits via their original upstream software packages.
- **`locked_downstream_cohorts`**: Locked independent validation tables (paired HCC bulk cohorts `GSE14520`/`GSE76427`, DESeq2 `GSE199068` siHNF4A knockdown, `hESC` stage Z-scores, and `GO/KEGG` enrichment) provided for transparent inspection and direct Figure 4–5 regeneration (`05_build_figures.py`).
- **`locked_paper_analysis`**: Paper analysis table provided for inspection, including its locked comparison when a separate live script is available.
- **`live_comparison_available`**: A script can run the indicated comparison and produce a new output file. Consult the verification report for the datasets, metrics, and conditions tested. A live command does not regenerate the locked table in place.

See [`VERIFICATION.md`](VERIFICATION.md) for the live standalone execution report comparing freshly recomputed KA-UBGRN metrics against the locked manuscript tables.

### Local recovery of non-bundled validation fields (2026-12-11)

- `python scripts/prepare_hnf4a_data.py --fetch` downloads the exact GSE199068 processed differential-expression file from NCBI GEO, checks SHA-256 `357aff2b03251df0d7ebebd7d96b4393c6071abffc5d13ce406857f87ecbfe1a`, and restores four directly copied values for each Target in ignored `data/.external_hnf4a/`. The two public HNF4A CSVs retain all author-computed fields, including GSE29084 effects and study-derived GSE206240 promoter-peak overlaps. Fig. 5f consumes the local restored tables; this source-recovery step does not rerun DESeq2.
- `python scripts/prepare_fig4_coverage.py --fetch` downloads the exact pinned CellOracle mm10 promoter parquet (SHA-256 `32de319419199f53bbdbf7c8545394a70052c7d14918d59b54c96593000dea40`), then aligns it to the three paper mHSC lineages and writes 1,500 TF coverage markers in ignored `data/.external_celloracle/`. With these local markers, Fig. 4's prior-uncovered outlines can be redrawn. The public supplied Fig. 4 PDF intentionally omits those outlines.
- Both official-source downloads and local restored tables are excluded from `FILE_MANIFEST.csv`, the public ZIP and Git by path. The original research tables and manuscript figures remain unchanged.
