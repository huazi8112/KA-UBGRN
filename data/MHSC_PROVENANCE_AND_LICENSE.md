# Provenance and Rights Review for mHSC Lineage Inputs (Local Candidate)

This unpublished candidate contains the standardized `mHSC-E`, `mHSC-GM`, and `mHSC-L` expression matrices, labeled candidate edges and GSP graphs. It **does not include** the four CellOracle-derived prior files or the three frozen rewired-prior files from v1.0.0. The original research files remain in the internal study directory. Consequently the exact prior-dependent benchmark and frozen-null arms cannot be run solely from this candidate.

Each lineage directory contains a revised `SHA256.json` for only the files present in this candidate. The hashes of withheld originals are retained in the private build handoff, not as a false claim that they are bundled here.

---

## Upstream Sources, Transformations, and License Terms

| Bundled File(s) | Upstream Public Source | Transformation Applied | License / Usage Terms |
| :--- | :--- | :--- | :--- |
| `data/mHSC-{E,GM,L}/ExpressionData.csv` | Direct, byte-identical copies of CSGRN v1.0.0 standardized lineage files. Original hematopoietic study: Nestorowa et al., GEO `GSE81682`; `GSE98664` identifies the separate mESC RamDA-seq study. | Fixed `TFs+500` gene ordering (`mHSC-E`: 704; `mHSC-GM`: 632; `mHSC-L`: 560) | Credit both the direct CSGRN archive and applicable BEELINE/original contributors; retain their respective terms. |
| `data/mHSC-{E,GM,L}/candidate_edges.csv` | Study-specific candidate partitions; positive pairs align with CSGRN `refNetwork.csv` and BEELINE ChIP | Exact directed `(TF_index, Target_index, Label)` sets (20,039 / 13,596 / 8,400 edges) | Conditional on BEELINE, CSGRN and underlying reference terms; see `THIRD_PARTY_NOTICES.md`. |
| `data/mHSC-{E,GM,L}/edges1.csv` | Byte-identical to CSGRN v1.0.0 lineage `edges1.csv`, not newly generated in this repo | GSP index graph used for unsupervised activity scaling | Attribute CSGRN directly; CSGRN CC BY covers only rights its depositor may grant; underlying sources still apply. |
| Four CellOracle-derived binary prior files, **withheld** | CellOracle `mm10` promoter-base GRN and one curated internal mHSC-E edge list | Binary and index-aligned; exact files remain internal | **UNKNOWN** for these files' public redistribution. CellOracle's source-tree license is modified Apache-2.0 for non-commercial academic use, not proof that these derived files may be openly mirrored. |
| Three frozen five-graph rewired-prior files, **withheld** | Derived from the CellOracle-aligned graphs | Fixed seed 6–10 adjacency arrays | **UNKNOWN**. Rewiring does not justify applying the project's MIT code license to the graphs. |

---

## Candidate Package Boundary

- **KA-UBGRN source code** (`ka_ubgrn/`, `scripts/`, `run_pipeline.py`) is licensed under the **MIT License** (see [`../LICENSE`](../LICENSE)).
- **Bundled mHSC expression, candidate and GSP files** require attribution to their verified direct source [CSGRN v1.0.0](https://doi.org/10.5281/zenodo.19328289), original hematopoietic [GEO GSE81682](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81682), and applicable [BEELINE-data v3](https://doi.org/10.5281/zenodo.3701939) source. `GSE98664` is an mESC accession. CSGRN CC BY does not relax applicable upstream restrictions.
- The candidate's eight locked edge/summary tables and restored predictions have had direct CellOracle prior-coverage fields removed; retained reference labels remain subject to their BEELINE/CSGRN source terms. The two scalar Top-100 prior fractions are study-calculated aggregates, not prior edge lists. See `THIRD_PARTY_NOTICES.md` for field-level changes and attribution.
