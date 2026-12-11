"""Fetch and verify external BEELINE v3 inputs for KA-UBGRN (mESC/mDC/hESC/hHep).

The four benchmark expression matrices, gene orderings and pseudotime files used by
the paper are byte-identical to the official BEELINE-data v3 archive, and the
ChIP-seq reference networks and TF lists are byte-identical to BEELINE-Networks v3
(Zenodo record 10.5281/zenodo.3701939, both under CC BY-NC 4.0 with attribution).

Two expression matrices (mESC 108.5 MB, hESC 125.6 MB) exceed GitHub's 100 MiB
single-file limit and are intentionally NOT bundled; this script restores them
byte-for-byte from the official archive. The TF lists are also restored here
because their underlying database rights require per-source review before mirroring.

Usage:
  # Download archives, verify MD5, and stage all four datasets + TF lists:
  python scripts/prepare_external_data.py --fetch --data-root data

  # Verify already-staged external files against the paper's expected SHA-256:
  python scripts/prepare_external_data.py --verify --data-root data
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ZENODO_BASE = "https://zenodo.org/api/records/3701939/files"
ARCHIVES = {
    "BEELINE-data.zip": {
        "url": f"{ZENODO_BASE}/BEELINE-data.zip/content",
        "size": 262310064,
        "md5": "52581e7e27aa699310384238daac4751",
    },
    "BEELINE-Networks.zip": {
        "url": f"{ZENODO_BASE}/BEELINE-Networks.zip/content",
        "size": 16824176,
        "md5": "a7dca84d302bb127bad962ae52815662",
    },
}

# dataset -> (zip name, archive-internal path, local target path, expected SHA-256)
DATASETS = ["mESC", "mDC", "hESC", "hHep"]
NET_FILES = {
    "mESC": "mESC-ChIP-seq-network.csv",
    "mDC": "mDC-ChIP-seq-network.csv",
    "hESC": "hESC-ChIP-seq-network.csv",
    "hHep": "HepG2-ChIP-seq-network.csv",
}
SPECIES = {"mESC": "mouse", "mDC": "mouse", "hESC": "human", "hHep": "human"}

# Expected SHA-256 of the paper's exact input files (== BEELINE v3 originals).
EXPECTED = {
    "mESC": {
        "ExpressionData.csv": "6701AE9880C8DB6D480ECD21C14F551055D8686B4E68A482BBDC2DC8C3CC03C4",
        "GeneOrdering.csv": "F3FD656FF662828D03CA174B6EED96A1F791FF8EEA32682CF88A7BAE01FE2F87",
        "PseudoTime.csv": "34BC2DE1EB5431188047776FE69F8FF727AFB9ABA848E095A0C1B5C75A28DE65",
        "mESC-ChIP-seq-network.csv": "4AA8C675780D05B00CF4CB7800B688DA7F0DAD04111231DB6259CC5BC992141C",
    },
    "mDC": {
        "ExpressionData.csv": "C0010D5C8D3A6520F3B114302AF6258A252987056BA2E2788CF528C5BACC1A7B",
        "GeneOrdering.csv": "83155218FDD63423CD03DC79FD6B168EF8E56FA69C4A5426AB9C7CFE688C6F96",
        "PseudoTime.csv": "FED5139C0D0FFBB96D425395E373905F6364F7DE0ADE8B9078045DDFDED4338F",
        "mDC-ChIP-seq-network.csv": "A4CEAF22693D8BBB7D32DFB77ED6BA7F55621446D7929A8B0B4B012CC5072AEE",
    },
    "hESC": {
        "ExpressionData.csv": "6C3D342D253DEFABC96795634B1B88409B30E24D3814FD3830A33292769E35E7",
        "GeneOrdering.csv": "2EA378FCFBAF7928CEDE47074A4E1CCEFC935AEE468CA3FC67839538702591D3",
        "PseudoTime.csv": "FEB67B4C998B649603EC9E876EAE6943EF8A1E0602709B8E14F91EF069A87380",
        "hESC-ChIP-seq-network.csv": "4484A32AB1A83ED1F37083C6F0FA510384B4005A4FC0BCCF33FF9919D44968C2",
    },
    "hHep": {
        "ExpressionData.csv": "CDB9879CB1B3A807C690317BF95410F66C1DE6567766F9DF2C2A4992AA681494",
        "GeneOrdering.csv": "BB671EFED79C048F26EF56A4ED85B1962DC62CC356B9358A3F811EAEDE0B1739",
        "PseudoTime.csv": "3D0640907479BDA4ED7E2065E49BD5B780197697F0E9BDC19B83844D58BEA989",
        "HepG2-ChIP-seq-network.csv": "6B9D361AB05CA918D486EC470D932B4EAA3052E60BF1BE843CA1C721B893CAB9",
    },
}
TF_LISTS = {
    "human-tfs.csv": "8F7D29D0CD4EE3C365CCA33A9E52D0FD48431E70E5D64BE2EE3971954936B03E",
    "mouse-tfs.csv": "2E8CD7C02B3F603E665EF0B9310A06680AD824182E82BB2B7AF528DAB024C18E",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, expected_md5: str, expected_size: int) -> None:
    if dest.exists() and dest.stat().st_size == expected_size and md5_file(dest) == expected_md5:
        print(f"[OK] {dest.name} already present and verified.")
        return
    print(f"[..] downloading {dest.name} ({expected_size:,} bytes) ...")
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    if dest.stat().st_size != expected_size:
        raise RuntimeError(f"{dest.name}: size mismatch {dest.stat().st_size} != {expected_size}")
    got = md5_file(dest)
    if got != expected_md5:
        raise RuntimeError(f"{dest.name}: MD5 mismatch {got} != {expected_md5}")
    print(f"[OK] {dest.name} downloaded and MD5-verified.")


def fetch(cache_dir: Path, data_root: Path, datasets: list[str]) -> None:
    data_zip = cache_dir / "BEELINE-data.zip"
    net_zip = cache_dir / "BEELINE-Networks.zip"
    download(ARCHIVES["BEELINE-data.zip"]["url"], data_zip,
             ARCHIVES["BEELINE-data.zip"]["md5"], ARCHIVES["BEELINE-data.zip"]["size"])
    download(ARCHIVES["BEELINE-Networks.zip"]["url"], net_zip,
             ARCHIVES["BEELINE-Networks.zip"]["md5"], ARCHIVES["BEELINE-Networks.zip"]["size"])

    with zipfile.ZipFile(data_zip) as zd, zipfile.ZipFile(net_zip) as zn:
        for ds in datasets:
            ds_dir = data_root / ds
            ds_dir.mkdir(parents=True, exist_ok=True)
            for fn in ("ExpressionData.csv", "GeneOrdering.csv", "PseudoTime.csv"):
                member = f"BEELINE-data/inputs/scRNA-Seq/{ds}/{fn}"
                (ds_dir / fn).write_bytes(zd.read(member))
            net = NET_FILES[ds]
            member = f"Networks/{SPECIES[ds]}/{net}"
            (ds_dir / net).write_bytes(zn.read(member))
            print(f"[OK] staged {ds}: 3 input files + {net}")
        for fn in TF_LISTS:
            (data_root / fn).write_bytes(zn.read(fn))
            print(f"[OK] staged TF list {fn}")
    verify(data_root, datasets)


def verify(data_root: Path, datasets: list[str]) -> None:
    missing = []
    mismatch = []
    ok = 0
    for ds in datasets:
        for fn, want in EXPECTED[ds].items():
            p = data_root / ds / fn
            if not p.is_file():
                missing.append(str(p.relative_to(data_root)))
                continue
            got = sha256_file(p)
            if got != want:
                mismatch.append((str(p.relative_to(data_root)), got, want))
            else:
                ok += 1
    for fn, want in TF_LISTS.items():
        p = data_root / fn
        if not p.is_file():
            missing.append(fn)
            continue
        got = sha256_file(p)
        if got != want:
            mismatch.append((fn, got, want))
        else:
            ok += 1
    print(f"[VERIFY] ok={ok} missing={len(missing)} mismatched={len(mismatch)}")
    for m in missing:
        print(f"  MISSING (not downloaded): {m}  -> run: python scripts/prepare_external_data.py --fetch")
    for path, got, want in mismatch:
        print(f"  CORRUPTED/DIFFERENT: {path}\n      got  {got}\n      want {want}")
    if missing or mismatch:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch/verify external BEELINE v3 inputs for KA-UBGRN.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fetch", action="store_true", help="Download official archives, MD5-verify, and stage inputs.")
    mode.add_argument("--verify", action="store_true", help="Verify staged inputs against expected SHA-256.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data" / ".beeline_cache")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    args = parser.parse_args()
    if args.fetch:
        fetch(args.cache_dir, args.data_root, args.datasets)
    else:
        verify(args.data_root, args.datasets)


if __name__ == "__main__":
    main()
