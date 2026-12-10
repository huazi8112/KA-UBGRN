"""Robustness stress tests, TFs+1000 scalability benchmarks, and out-of-the-box HillSDE_Synthetic demo.

Quick verification (zero external downloads required, ~15 seconds on CPU):
    python scripts/03_run_robustness_scalability.py --demo
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ka_ubgrn.data_utils import load_beeline_dataset, load_hillsde_synthetic
from ka_ubgrn.perturbations import corrupt_prior_matrix, inject_expression_dropout
from ka_ubgrn.pipeline import run_tf_disjoint_ka_ubgrn


def run_demo(seeds: tuple[int, ...]) -> None:
    print("=== KA-UBGRN Out-of-the-Box Verification on Bundled HillSDE_Synthetic ===")
    edges, x_raw, A_prior, out_deg, genes = load_hillsde_synthetic()
    tfs = edges["TF_index"].unique()
    cov_frac = float((out_deg[tfs] > 0).mean())
    print(
        f"Loaded HillSDE_Synthetic: {len(genes)} genes, {x_raw.shape[1]} cells, "
        f"{len(edges)} edges, {len(tfs)} TFs ({100.0 * cov_frac:.1f}% prior-covered)."
    )

    _, summary = run_tf_disjoint_ka_ubgrn(
        edges,
        x_raw,
        A_prior,
        backbone_name="IndExprKAN",
        seeds=seeds,
        include_ablations=True,
        verbose=True,
    )
    print("\n--- Clean HillSDE 5-Fold Unseen-TF Metrics ---")
    for arm, vals in summary.items():
        if arm == "_audit":
            continue
        print(
            f"  {arm:18s} | Macro-TF-AP={vals['macro_tf_ap']:.4f} | "
            f"Global AUROC={vals['auroc']:.4f} | Same-TF AUC={vals['same_tf_pair_auc']:.4f} | NLL={vals['nll']:.4f}"
        )
    print(
        f"Proposition 1 exact zero-perturbation fallback verified: "
        f"max |z_KA_UBGRN - z_ExprOnly| on uncovered TFs = {summary['_audit']['uncovered_max_abs_drift']:.2e}"
    )


def run_stress_sweep(seeds: tuple[int, ...], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    edges, x_raw, A_base, _, _ = load_hillsde_synthetic()

    prior_rows = []
    for nl in [0.0, 0.25, 0.50, 0.75, 1.0]:
        A_corr = corrupt_prior_matrix(A_base, nl, seed=2026 + int(nl * 100))
        _, s = run_tf_disjoint_ka_ubgrn(edges, x_raw, A_corr, seeds=seeds, verbose=False)
        prior_rows.append(
            dict(
                prior_replacement=f"+{int(nl * 100)}%",
                ka_macro_tf_ap=s["KA-UBGRN"]["macro_tf_ap"],
                expr_macro_tf_ap=s["ExprOnly"]["macro_tf_ap"],
                ka_auroc=s["KA-UBGRN"]["auroc"],
                ka_nll=s["KA-UBGRN"]["nll"],
                uncov_drift=s["_audit"]["uncovered_max_abs_drift"],
            )
        )
    df_prior = pd.DataFrame(prior_rows)
    df_prior.to_csv(out_dir / "hillsde_prior_replacement_sweep.csv", index=False)
    print("\n=== HillSDE Prior-Edge Replacement Sweep ===")
    print(df_prior.round(4).to_string(index=False))

    drop_rows = []
    for dp in [0.0, 0.25, 0.50]:
        x_dp = inject_expression_dropout(x_raw, dp, seed=2026 + int(dp * 100))
        _, s = run_tf_disjoint_ka_ubgrn(edges, x_dp, A_base, seeds=seeds, verbose=False)
        drop_rows.append(
            dict(
                dropout_rate=f"{int(dp * 100)}%",
                ka_macro_tf_ap=s["KA-UBGRN"]["macro_tf_ap"],
                ka_auroc=s["KA-UBGRN"]["auroc"],
                ka_nll=s["KA-UBGRN"]["nll"],
            )
        )
    df_drop = pd.DataFrame(drop_rows)
    df_drop.to_csv(out_dir / "hillsde_dropout_sweep.csv", index=False)
    print("\n=== HillSDE Expression Dropout Sweep ===")
    print(df_drop.round(4).to_string(index=False))


def run_scalability_tfs1000(datasets: list[str], data_root: Path, prior_dir: Path, out_dir: Path, seeds: tuple[int, ...]) -> None:
    """Run live timed 5-fold end-to-end CPU wall-clock profiling on staged TFs+1000 networks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in datasets:
        edges, x_raw, genes = load_beeline_dataset(ds, scale="TFs+1000", data_root=data_root)
        prior_npz = prior_dir / f"{ds}_TFs1000_celloracle_prior.npz"
        if not prior_npz.exists():
            raise FileNotFoundError(
                f"TFs+1000 prior matrix not found: {prior_npz}. Run scripts/00_prepare_data.py --build-prior first."
            )
        npz = np.load(prior_npz)
        A_prior = npz[npz.files[0]].astype(np.float32)
        t0 = time.perf_counter()
        _, summary = run_tf_disjoint_ka_ubgrn(edges, x_raw, A_prior, seeds=seeds, verbose=True)
        elapsed = time.perf_counter() - t0
        rows.append(
            dict(
                dataset=f"{ds} (TFs+1000)",
                n_genes=len(genes),
                n_edges=len(edges),
                wall_clock_sec=round(elapsed, 2),
                macro_tf_ap=summary["KA-UBGRN"]["macro_tf_ap"],
                auroc=summary["KA-UBGRN"]["auroc"],
                nll=summary["KA-UBGRN"]["nll"],
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "reproduced_tfs1000_scalability.csv", index=False)
    print(df.round(4).to_string(index=False))


def print_curated_summary() -> None:
    rob_dir = ROOT / "results" / "robustness_and_scalability"
    print("=== Curated TFs+1000 Scalability Benchmark (Table S7 / Fig. 3f) ===")
    print(pd.read_csv(rob_dir / "V2_Scalability_TFs1000_Bench.csv").to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Robustness, scalability, and HillSDE demo for KA-UBGRN.")
    parser.add_argument("--demo", action="store_true", help="Run fast out-of-the-box HillSDE verification.")
    parser.add_argument("--mode", choices=["summary", "stress", "scalability", "all"], default="summary")
    parser.add_argument("--datasets", nargs="+", default=["mHSC-E", "hHep"])
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--prior-dir", type=Path, default=ROOT / "data" / "priors")
    parser.add_argument("--seeds", type=int, nargs="+", default=[6, 7])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "reproduced_robustness")
    args = parser.parse_args()

    if args.demo:
        run_demo(tuple(args.seeds))
    elif args.mode == "summary":
        print_curated_summary()
    elif args.mode == "stress":
        run_stress_sweep(tuple(args.seeds), args.out_dir)
    elif args.mode == "scalability":
        run_scalability_tfs1000(args.datasets, args.data_root, args.prior_dir, args.out_dir, tuple(args.seeds))
    else:
        run_demo(tuple(args.seeds))
        run_stress_sweep(tuple(args.seeds), args.out_dir)
        print_curated_summary()


if __name__ == "__main__":
    main()
