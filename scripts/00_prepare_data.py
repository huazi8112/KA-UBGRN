"""Data verification, BEELINE/cancer preprocessing, and CellOracle prior-matrix construction.

Usage:
  1. Full repository integrity, schema, and SHA-256 MANIFEST check:
       python scripts/00_prepare_data.py --check
  2. Build a dataset-aligned binary CellOracle prior matrix (.npz) directly from raw BEELINE + CellOracle parquet:
       python scripts/00_prepare_data.py --build-prior \
           --prior-table data/priors/mm10_TFinfo_dataframe_gimmemotifsv5_fpr2_threshold_10_20210630.parquet \
           --dataset mDC --data-root data --scale TFs+500 \
           --out data/priors/mDC_celloracle_prior.npz
  3. Standardize a raw GEO single-cell cancer expression CSV (log1p + HVG + TF retention):
       python scripts/00_prepare_data.py --prepare-cancer \
           --raw-expr raw_counts.csv --top-hvg 1000 --out data/cancer/Custom_Cohort/ExpressionData.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ka_ubgrn.data_utils import (
    BEELINE_CHIP_FILENAMES,
    CANDIDATE_COLUMNS,
    MHSC_PAPER_COUNTS,
    build_celloracle_prior_matrix,
    load_beeline_dataset,
    load_hillsde_synthetic,
    load_paper_mhsc_dataset,
)

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
from prepare_external_data import EXPECTED as BEELINE_EXPECTED, TF_LISTS as BEELINE_TF_LISTS  # noqa: E402

BEELINE_7 = ["mESC", "mDC", "mHSC-E", "mHSC-GM", "mHSC-L", "hESC", "hHep"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_workspace(data_root: Path) -> None:
    print(f"Repository root: {ROOT}")

    # 1. Schema & numerical check on bundled HillSDE_Synthetic
    edges, x_raw, A_prior, out_deg, genes = load_hillsde_synthetic()
    assert len(genes) == x_raw.shape[0] == A_prior.shape[0] == A_prior.shape[1], "HillSDE dimension mismatch"
    assert not np.isnan(x_raw).any() and not np.isinf(x_raw).any(), "HillSDE expression contains NaN/Inf"
    assert set(edges.columns) == {"TF_index", "Target_index", "Label"}, "HillSDE edge schema mismatch"
    assert set(edges["Label"].unique()).issubset({0, 1}), "HillSDE labels must be binary"
    tfs = edges["TF_index"].unique()
    n_cov = int((out_deg[tfs] > 0).sum())
    print(
        f"[OK] Bundled HillSDE_Synthetic schema verified: {len(genes)} genes, {x_raw.shape[1]} cells, "
        f"{len(edges)} edges, {len(tfs)} TFs ({n_cov}/{len(tfs)} prior-covered)"
    )

    # 2. Schema check on TF reference lists. These are external (BEELINE-Networks v3):
    #    report a clear NOT-STAGED state instead of failing, and flag any hash mismatch as corruption.
    for fn, want_sha in BEELINE_TF_LISTS.items():
        p = ROOT / "data" / fn
        if not p.exists():
            print(f"[SKIP] data/{fn}: NOT STAGED (external). Run: python scripts/prepare_external_data.py --fetch")
            continue
        df_tf = pd.read_csv(p)
        actual_sha = sha256_file(p).upper()
        if actual_sha != want_sha:
            print(f"[FAIL] data/{fn}: CORRUPTED/different version (sha {actual_sha[:16]}... != expected {want_sha[:16]}...)")
        else:
            print(f"[OK] data/{fn}: {len(df_tf)} rows, columns={list(df_tf.columns)}")

    # 3. Verify SHA-256 and row counts for every locked CSV in results/MANIFEST.csv
    manifest_path = ROOT / "results" / "MANIFEST.csv"
    assert manifest_path.exists(), f"Missing results provenance manifest: {manifest_path}"
    manifest = pd.read_csv(manifest_path)
    verified = 0
    for _, row in manifest.iterrows():
        fp = ROOT / row["file_path"]
        assert fp.exists(), f"Manifest file missing: {fp}"
        actual_sha = sha256_file(fp)
        assert actual_sha == row["sha256"], f"SHA-256 mismatch for {row['file_path']}"
        df_r = pd.read_csv(fp)
        assert len(df_r) == int(row["rows"]), f"Row count mismatch for {row['file_path']}"
        verified += 1
    print(f"[OK] Verified SHA-256 & row counts for {verified}/{len(manifest)} locked CSVs in results/MANIFEST.csv")

    # 4. Schema check for the four upstream BEELINE datasets (mESC/mDC/hESC/hHep).
    #    Distinguish NOT STAGED (external, fetchable) from CORRUPTED/different version (hash mismatch).
    found_beeline = 0
    beeline_issues = 0
    for ds in BEELINE_7:
        ds_dir = data_root / ds
        if ds in MHSC_PAPER_COUNTS:
            if all((ds_dir / name).is_file() for name in ("ExpressionData.csv", "candidate_edges.csv", "edges1.csv")):
                load_paper_mhsc_dataset(ds, data_root)
                found_beeline += 1
            continue
        net_f = ds_dir / BEELINE_CHIP_FILENAMES[ds]
        expected_map = BEELINE_EXPECTED.get(ds, {})
        if not (ds_dir / "ExpressionData.csv").exists():
            print(f"[SKIP] data/{ds}: NOT STAGED (external). Run: python scripts/prepare_external_data.py --fetch --datasets {ds}")
            continue
        if not ((ds_dir / "GeneOrdering.csv").exists() and net_f.exists()):
            print(f"[FAIL] data/{ds}: incomplete staging (GeneOrdering/network missing) despite present expression matrix.")
            beeline_issues += 1
            continue
        for fn, want_sha in expected_map.items():
            fp = ds_dir / fn
            if not fp.is_file():
                continue
            actual_sha = sha256_file(fp).upper()
            if actual_sha != want_sha:
                print(f"[FAIL] data/{ds}/{fn}: CORRUPTED/different version (sha {actual_sha[:16]}... != expected {want_sha[:16]}...)")
                beeline_issues += 1
        found_beeline += 1
    print(f"[INFO] Optional upstream BEELINE datasets staged under {data_root}: {found_beeline}/{len(BEELINE_7)}")
    if found_beeline < len(BEELINE_7):
        print("       See DATA_SOURCES.md to stage BEELINE v3 (Zenodo 10.5281/zenodo.3701939) via scripts/prepare_external_data.py --fetch.")
    if beeline_issues:
        print(f"[FAIL] {beeline_issues} staged BEELINE file(s) differ from the paper's expected inputs; re-fetch or inspect before running.")


def build_prior_cmd(prior_table: Path | None, dataset: str | None, scale: str, data_root: Path, target_csv: Path | None, out_npz: Path) -> None:
    if dataset is not None:
        if dataset in MHSC_PAPER_COUNTS and scale == "TFs+500":
            edges, _, genes_upper, _ = load_paper_mhsc_dataset(dataset, data_root)
        else:
            edges, _, genes_upper = load_beeline_dataset(dataset=dataset, scale=scale, data_root=data_root)
        active_tfs = sorted(edges["TF_index"].unique().tolist())
    elif target_csv is not None:
        tdf = pd.read_csv(target_csv)
        col = "Gene" if "Gene" in tdf.columns else tdf.columns[0]
        genes_upper = [str(g).strip().upper() for g in tdf[col]]
        active_tfs = None
    else:
        raise ValueError("Provide either --dataset (with raw BEELINE under --data-root) or --target-csv.")

    frozen_edges = data_root / dataset / "celloracle_prior_edges.csv" if dataset in MHSC_PAPER_COUNTS and scale == "TFs+500" else None
    if frozen_edges is not None and frozen_edges.is_file():
        pairs = pd.read_csv(frozen_edges)[["TF_index", "Target_index"]].to_numpy()
        n = len(genes_upper)
        if pairs.dtype.kind not in "iu" or (pairs < 0).any() or (pairs >= n).any() or (pairs[:, 0] == pairs[:, 1]).any():
            raise ValueError(f"{frozen_edges}: invalid indices for the ordered expression matrix.")
        A = np.zeros((n, n), dtype=np.float32)
        A[pairs[:, 0], pairs[:, 1]] = 1
    else:
        if dataset == "mHSC-E" and scale == "TFs+500":
            raise FileNotFoundError(f"mHSC-E requires the paper's curated {frozen_edges}. See DATA_SOURCES.md.")
        if prior_table is None:
            raise ValueError("Provide --prior-table when no frozen prior edge list is staged.")
        A = build_celloracle_prior_matrix(prior_table, genes_upper, active_tf_indices=active_tfs)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, A_prior=A)
    cov_genes = int((A.sum(axis=1) > 0).sum())
    print(f"[OK] Saved aligned prior {out_npz} | shape={A.shape} | edges={int(A.sum())} | covered_TFs={cov_genes}")


def stage_mhsc(dataset: str, expression: Path, gsp: Path, parts: list[Path], data_root: Path) -> None:
    """Assemble a portable copy from the labeled candidate files used by the paper."""
    dest = data_root / dataset
    if dest.exists():
        raise FileExistsError(f"Choose a staging root without an existing {dataset} directory: {dest}")
    frames = []
    for path in parts:
        frame = pd.read_csv(path)
        for old, new in (("TF", "TF_index"), ("Target", "Target_index")):
            if new not in frame.columns:
                frame = frame.rename(columns={old: new})
        frames.append(frame[CANDIDATE_COLUMNS])
    edges = pd.concat(frames, ignore_index=True).drop_duplicates()
    if edges.duplicated(["TF_index", "Target_index"]).any():
        raise ValueError("Candidate files disagree on labels for the same edge.")
    expected_tfs, expected_edges = MHSC_PAPER_COUNTS[dataset]
    if (edges["TF_index"].nunique(), len(edges)) != (expected_tfs, expected_edges):
        raise ValueError(f"{dataset}: expected {expected_tfs} TFs and {expected_edges} paper candidate edges.")
    for path in (expression, gsp):
        if not path.is_file():
            raise FileNotFoundError(path)
    data_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mhsc-stage-", dir=data_root) as temporary:
        pending = Path(temporary) / dataset
        pending.mkdir()
        shutil.copyfile(expression, pending / "ExpressionData.csv")
        shutil.copyfile(gsp, pending / "edges1.csv")
        edges.to_csv(pending / "candidate_edges.csv", index=False, lineterminator="\n")
        load_paper_mhsc_dataset(dataset, pending.parent)
        manifest = {name: sha256_file(pending / name) for name in ("ExpressionData.csv", "edges1.csv", "candidate_edges.csv")}
        (pending / "SHA256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        pending.rename(dest)
    print(f"[OK] {dataset}: staged {expected_tfs} TFs and {expected_edges} candidate edges in {dest}")


def prepare_cancer_cmd(raw_expr: Path, tf_list_csv: Path, top_hvg: int, max_cells: int | None, out_csv: Path) -> None:
    """Standardize a raw GEO single-cell expression CSV (deduplicate genes, log1p if count-scale, HVG + TF filter)."""
    df = pd.read_csv(raw_expr, index_col=0)
    df.index = df.index.astype(str).str.strip().str.upper()
    df = df.groupby(df.index, sort=False).mean()
    if max_cells is not None and df.shape[1] > max_cells:
        rng = np.random.default_rng(2026)
        cols = rng.choice(df.columns, size=max_cells, replace=False)
        df = df[cols]
    vals = df.to_numpy(dtype=np.float32)
    if float(np.nanmax(vals)) > 30.0:
        lib = np.maximum(vals.sum(axis=0, keepdims=True), 1.0)
        vals = np.log1p(vals / lib * 1e4)
        df = pd.DataFrame(vals, index=df.index, columns=df.columns)

    tf_df = pd.read_csv(tf_list_csv)
    tf_set = set(tf_df.iloc[:, 0].astype(str).str.strip().str.upper())
    var = df.var(axis=1)
    top_genes = set(var.sort_values(ascending=False).head(top_hvg).index)
    keep = sorted((top_genes | (tf_set & set(df.index))))
    df_out = df.loc[keep]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv)
    print(f"[OK] Prepared standardized cancer matrix {out_csv} | genes={df_out.shape[0]} | cells={df_out.shape[1]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify data schemas, build CellOracle priors, or standardize GEO expression.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify bundled data, MANIFEST SHA-256 checksums, and staged upstream files.")
    mode.add_argument("--build-prior", action="store_true", help="Build a dataset-aligned binary prior .npz from CellOracle parquet/csv.")
    mode.add_argument("--prepare-cancer", action="store_true", help="Preprocess a raw GEO scRNA-seq expression matrix.")
    mode.add_argument("--stage-mhsc", action="store_true", help="Assemble a standardized mHSC input package from labeled paper inputs.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data", help="Root folder containing BEELINE dataset subfolders.")
    parser.add_argument("--dataset", type=str, help="BEELINE dataset name (e.g., mDC, mESC, hHep) for --build-prior.")
    parser.add_argument("--scale", type=str, default="TFs+500", choices=["TFs+500", "TFs+1000"])
    parser.add_argument("--prior-table", type=Path, help="Path to CellOracle mm10/hg19 base GRN (.parquet or .csv).")
    parser.add_argument("--target-csv", type=Path, help="Alternative gene-order CSV if not using --dataset.")
    parser.add_argument("--raw-expr", type=Path, help="Raw expression CSV for --prepare-cancer.")
    parser.add_argument("--expression", type=Path, help="Ordered expression CSV for --stage-mhsc.")
    parser.add_argument("--gsp-csv", type=Path, help="GSP graph CSV for --stage-mhsc.")
    parser.add_argument("--candidate-part", type=Path, action="append", help="Labeled candidate CSV. Repeat in the original concatenation order.")
    parser.add_argument("--tf-list", type=Path, default=ROOT / "data" / "human-tfs.csv")
    parser.add_argument("--top-hvg", type=int, default=1000)
    parser.add_argument("--max-cells", type=int, default=None)
    parser.add_argument("--out", type=Path, help="Output file path (.npz or .csv).")
    args = parser.parse_args()

    if args.stage_mhsc:
        if args.dataset not in MHSC_PAPER_COUNTS or not (args.expression and args.gsp_csv and args.candidate_part):
            parser.error("--stage-mhsc requires --dataset mHSC-E/GM/L, --expression, --gsp-csv, and --candidate-part.")
        stage_mhsc(args.dataset, args.expression, args.gsp_csv, args.candidate_part, args.data_root)
    elif args.build_prior:
        if not (args.out and (args.dataset or args.target_csv)):
            parser.error("--build-prior requires --out and either --dataset or --target-csv.")
        build_prior_cmd(args.prior_table, args.dataset, args.scale, args.data_root, args.target_csv, args.out)
    elif args.prepare_cancer:
        if not (args.raw_expr and args.out):
            parser.error("--prepare-cancer requires --raw-expr and --out.")
        prepare_cancer_cmd(args.raw_expr, args.tf_list, args.top_hvg, args.max_cells, args.out)
    else:
        check_workspace(args.data_root)


if __name__ == "__main__":
    main()
