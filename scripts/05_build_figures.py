"""Reproduce Figures 2–5 directly from bundled curated CSVs in results/ using relative paths."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG_MOD_DIR = ROOT / "scripts" / "figures"
if str(FIG_MOD_DIR) not in sys.path:
    sys.path.insert(0, str(FIG_MOD_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce manuscript Figures 2–5 from results/.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "figures_reproduced",
        help="Destination folder for regenerated PDF and PNG figures.",
    )
    parser.add_argument(
        "--figs",
        nargs="+",
        choices=["2", "3", "4", "5", "all"],
        default=["all"],
        help="Which figures to build (default: all).",
    )
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = ["2", "3", "4", "5"] if "all" in args.figs else args.figs

    if "2" in targets:
        import build_fig2
        build_fig2.OUT_EN = str(out_dir)
        build_fig2.build_fig2("en", build_fig2.compute_v2_nll_cluster_ci())
    if "3" in targets:
        import build_fig3
        build_fig3.OUT_EN = str(out_dir)
        build_fig3.build_fig3("en")
    if "4" in targets:
        import build_fig4
        build_fig4.OUT_EN = str(out_dir)
        build_fig4.build_fig4("en")
    if "5" in targets:
        import build_fig5
        build_fig5.OUT_EN = str(out_dir)
        build_fig5.build_fig5("en")

    print(f"\n[DONE] Figures {', '.join(targets)} saved to {out_dir}")


if __name__ == "__main__":
    main()
