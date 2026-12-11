"""Recover the exact Fig. 4 TF coverage annotations locally from CellOracle mm10.

Run: python scripts/prepare_fig4_coverage.py --fetch
The downloaded parquet and derived coverage table stay in ignored data/.external_celloracle/.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ka_ubgrn.data_utils import build_celloracle_prior_matrix, load_paper_mhsc_dataset  # noqa: E402

OUT = ROOT / "data" / ".external_celloracle"
NAME = "mm10_TFinfo_dataframe_gimmemotifsv5_fpr2_threshold_10_20210630.parquet"
URL = ("https://raw.githubusercontent.com/morris-lab/CellOracle/"
       "7948870a3b70f7d228e54734e1fa9ed3291fc23b/"
       "celloracle/data/promoter_base_GRN/" + NAME)
SHA256 = "32de319419199f53bbdbf7c8545394a70052c7d14918d59b54c96593000dea40"
LINEAGES = ("mHSC-E", "mHSC-GM", "mHSC-L")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    source = OUT / NAME
    if args.fetch and not source.exists():
        tmp = OUT / (NAME + ".part")
        try:
            urllib.request.urlretrieve(URL, tmp)
            if sha256(tmp) != SHA256:
                raise ValueError("CellOracle source SHA-256 mismatch")
            tmp.replace(source)
        finally:
            tmp.unlink(missing_ok=True)
    if not source.exists():
        ap.error(f"Missing {source}; run with --fetch")
    if sha256(source) != SHA256:
        raise ValueError("CellOracle source SHA-256 mismatch")

    public = pd.read_csv(ROOT / "results" / "development" / "FIG4_mHSC_Top500_Edges.csv")
    if "tf_has_prior" in public.columns:
        raise ValueError("Direct prior marker must not be present in the public table")
    pieces = []
    for ds in LINEAGES:
        edges, _, genes, _ = load_paper_mhsc_dataset(ds, ROOT / "data")
        active = edges.TF_index.unique().tolist()
        A = build_celloracle_prior_matrix(source, genes, active)
        coverage = {genes[i]: int(A[i].sum() > 0) for i in active}
        part = public.loc[public.Lineage.eq(ds), ["Lineage", "TF"]].copy()
        part["tf_has_prior"] = part.TF.map(coverage)
        if part.tf_has_prior.isna().any() or len(part) != 500:
            raise ValueError(f"Invalid Fig. 4 coverage for {ds}")
        pieces.append(part)
        print(f"RESTORED {ds}: {len(part)} rows")
    result = pd.concat(pieces, ignore_index=True)
    result.to_csv(OUT / "Fig4_TF_coverage.csv", index=False)
    print(f"Local-only coverage: {OUT / 'Fig4_TF_coverage.csv'}")


if __name__ == "__main__":
    main()
