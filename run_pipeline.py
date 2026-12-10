"""Top-level unified pipeline entrypoint for KA-UBGRN.

Modes:
  - `--mode quick` (default, no external downloads required):
      1. Schema & SHA-256 verification of bundled HillSDE_Synthetic, TF lists, and results/MANIFEST.csv
      2. End-to-end 5-fold TF-disjoint KA-UBGRN training + Proposition 1 exact-fallback test on HillSDE_Synthetic
      3. Live recomputation of mHSC Top-500 ChIP-seq precision & Wilson 95% CIs
      4. Regeneration of Figures 2–5 (vector PDF + 300 DPI PNG) from locked results/
  - `--mode full` (requires upstream BEELINE + CellOracle staged per DATA_SOURCES.md):
      Runs BEELINE unseen-TF benchmarks, backbone comparisons, stress sweeps, and figure regeneration.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(cmd: list[str], title: str) -> None:
    print(f"\n==================== {title} ====================")
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        raise SystemExit(f"Step failed ({title}) with exit code {res.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified KA-UBGRN verification and reproduction entrypoint.")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--out-figs", type=Path, default=ROOT / "figures_reproduced")
    parser.add_argument("--seeds", type=int, nargs="+", default=[6])
    args = parser.parse_args()

    py = sys.executable
    seed_args = [str(s) for s in args.seeds]

    run_step([py, str(ROOT / "scripts/00_prepare_data.py"), "--check"], "Step 1: Data & SHA-256 Manifest Check")
    run_step(
        [py, str(ROOT / "scripts/03_run_robustness_scalability.py"), "--demo", "--seeds", *seed_args],
        "Step 2: Bundled HillSDE_Synthetic End-to-End Training & Proposition 1 Fallback Audit",
    )
    run_step(
        [py, str(ROOT / "scripts/04_run_dev_and_cancer.py"), "--mode", "run-dev"],
        "Step 3: Live mHSC Top-500 ChIP-seq Precision & Hub Audit",
    )
    if args.mode == "full":
        run_step(
            [py, str(ROOT / "scripts/01_run_beeline_benchmarks.py"), "--mode", "run", "--datasets", "all"],
            "Step 4a: Full 7-BEELINE Unseen-TF Benchmarks & Ablations",
        )
        run_step(
            [py, str(ROOT / "scripts/02_run_backbone_and_ablations.py"), "--mode", "run"],
            "Step 4b: 4-Dataset Backbone Controls (IndExprKAN vs MLP vs 2L-KAN)",
        )
    run_step(
        [py, str(ROOT / "scripts/05_build_figures.py"), "--out-dir", str(args.out_figs)],
        "Final Step: Reproduce Figures 2–5 from Locked Source Tables",
    )
    print("\n[SUCCESS] KA-UBGRN pipeline completed cleanly.")


if __name__ == "__main__":
    main()
