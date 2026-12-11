"""Restore GEO GSE199068 processed siHNF4A columns locally; never distribute them here.

Run: python scripts/prepare_hnf4a_data.py --fetch
Outputs are written only under ignored data/.external_hnf4a/.
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / ".external_hnf4a"
URL = ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE199nnn/GSE199068/suppl/"
       "GSE199068_DEGs_expression_HepG2_processed_data.txt.gz")
SOURCE_NAME = "GSE199068_DEGs_expression_HepG2_processed_data.txt.gz"
SHA256 = "357aff2b03251df0d7ebebd7d96b4393c6071abffc5d13ce406857f87ecbfe1a"
FIELDS = ["log2FoldChange_siHNF_1", "padj_siHNF_1", "log2FoldChange_siHNF_2", "padj_siHNF_2"]
TABLES = ("hnf4a_assay_control.csv", "hnf4a_locked_edge_evidence.csv")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true", help="Download the exact GEO processed file")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    source = OUT / SOURCE_NAME
    if args.fetch and not source.exists():
        tmp = OUT / (SOURCE_NAME + ".part")
        try:
            urllib.request.urlretrieve(URL, tmp)
            if sha256(tmp) != SHA256:
                raise ValueError("GEO download SHA-256 does not match the paper's source")
            tmp.replace(source)
        finally:
            tmp.unlink(missing_ok=True)
    if not source.exists():
        ap.error(f"Missing {source}; run with --fetch")
    if sha256(source) != SHA256:
        raise ValueError("GEO source SHA-256 mismatch")

    geo = pd.read_csv(source, sep="\t", index_col=0)[FIELDS]
    geo.index = geo.index.astype(str).str.upper()
    if geo.index.duplicated().any():
        geo = geo.loc[~geo.index.duplicated(keep=False)]
    for name in TABLES:
        public = pd.read_csv(ROOT / "results" / "cancer" / name)
        if any(f in public.columns for f in FIELDS):
            raise ValueError(f"Public table still includes GEO processed columns: {name}")
        if public.Target.duplicated().any():
            raise ValueError(f"Duplicate target in {name}")
        full = public.join(geo, on="Target", validate="one_to_one")
        if full[FIELDS].isna().all(axis=1).any():
            raise ValueError(f"Missing GEO target in {name}")
        dest = OUT / name
        full.to_csv(dest, index=False)
        print(f"RESTORED {name}: {len(full)} rows, source SHA-256 {SHA256}")
    print(f"Local-only recovery directory: {OUT}")


if __name__ == "__main__":
    main()
