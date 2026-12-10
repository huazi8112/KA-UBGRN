"""Reproduce 7-BEELINE unseen-TF benchmarks, paired significance tests, and rewired prior nulls.

Supports:
  - `--mode summary`: inspect and verify curated 7-BEELINE benchmark tables in `results/benchmarks/`.
  - `--mode run --datasets mESC ...`: execute end-to-end 5-fold TF-disjoint KA-UBGRN on locally staged BEELINE data.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ka_ubgrn.data_utils import MHSC_PAPER_COUNTS, load_beeline_dataset, load_paper_mhsc_dataset
from ka_ubgrn.evaluation import add_bh_fdr, full_sig_test
from ka_ubgrn.pipeline import run_tf_disjoint_ka_ubgrn

ALL_BEELINE = ["mESC", "mDC", "mHSC-E", "mHSC-GM", "mHSC-L", "hESC", "hHep"]


def print_curated_summary() -> None:
    bench_dir = ROOT / "results" / "benchmarks"
    cs_path = bench_dir / "V2_Table2_ColdStart_External_Summary.csv"
    sig_path = bench_dir / "V2_TableS2_External_Paired_Sig_BH.csv"
    df_cs = pd.read_csv(cs_path)
    df_sig = pd.read_csv(sig_path)

    print("=== Curated 7-BEELINE Unseen-TF Benchmark Mean Summary (Table 1 / Fig. 2) ===")
    grp = (
        df_cs.groupby("method")[["macro_tf_ap", "auroc", "nll"]]
        .mean()
        .sort_values("macro_tf_ap", ascending=False)
    )
    print(grp.round(4).to_string())
    print(f"\nPaired TF-clustered permutation tests loaded: {len(df_sig)} dataset-method comparisons.")


def run_beeline(
    datasets: list[str],
    data_root: Path,
    prior_dir: Path,
    out_dir: Path,
    seeds: tuple[int, ...],
    edges_csv: Path | None = None,
    gsp_csv: Path | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in datasets:
        A_gsp = None
        if ds in MHSC_PAPER_COUNTS:
            edges, x_raw, genes, A_gsp = load_paper_mhsc_dataset(ds, data_root, edges_csv, gsp_csv)
        else:
            edges, x_raw, genes = load_beeline_dataset(ds, data_root=data_root)

        prior_npz = prior_dir / f"{ds}_celloracle_prior.npz"
        if not prior_npz.exists():
            raise FileNotFoundError(
                f"Prior matrix not found: {prior_npz}. Run scripts/00_prepare_data.py --build-prior first."
            )
        with np.load(prior_npz) as archive:
            A_prior = archive["A_prior" if "A_prior" in archive else archive.files[0]].astype(np.float32)
        if A_prior.shape != (len(genes), len(genes)):
            raise ValueError(f"{ds}: prior matrix shape does not match the expression gene order: {prior_npz}")
        rewired_graphs = None
        frozen_null = prior_dir / f"{ds}_rewired_priors.npz"
        if frozen_null.is_file():
            with np.load(frozen_null) as archive:
                rewired_graphs = {s: archive[f"seed_{s}"] for s in seeds}
            for s, graph in rewired_graphs.items():
                if graph.shape != A_prior.shape or not np.isin(graph, [0, 1]).all() or not all(
                    np.array_equal(graph.sum(axis=axis), A_prior.sum(axis=axis)) for axis in (0, 1)
                ):
                    raise ValueError(f"{ds}: frozen rewire {s} is not a degree-preserving binary prior.")

        pred_df, summary = run_tf_disjoint_ka_ubgrn(
            edges,
            x_raw,
            A_prior,
            backbone_name="IndExprKAN",
            seeds=seeds,
            A_gsp=A_gsp,
            include_ablations=True,
            include_rewired_null=True,
            rewired_graphs=rewired_graphs,
        )
        pred_df.to_csv(out_dir / f"pred_unseen_tf_{ds}.csv", index=False)

        sig = full_sig_test(pred_df, "z_ExprOnly", "z_KA_UBGRN", B_boot=1000, B_perm=2000)
        rows.append(
            dict(
                dataset=ds,
                n_tfs=summary["_audit"]["n_tfs"],
                n_edges=summary["_audit"]["n_edges"],
                macro_tf_ap=summary["KA-UBGRN"]["macro_tf_ap"],
                expr_only_map=summary["ExprOnly"]["macro_tf_ap"],
                nocobind_map=summary["No-CoBind"]["macro_tf_ap"],
                mean_transfer_map=summary["Mean-Transfer"]["macro_tf_ap"],
                balanced_map=summary["Balanced"]["macro_tf_ap"],
                lin5_map=summary["Linear-5p"]["macro_tf_ap"],
                mlp34_map=summary["Matched-MLP-34p"]["macro_tf_ap"],
                rewired_5x_map=summary["Null-5xRew"]["macro_tf_ap"],
                rewired_input="frozen" if rewired_graphs is not None else "regenerated",
                auroc=summary["KA-UBGRN"]["auroc"],
                nll=summary["KA-UBGRN"]["nll"],
                dMAP_vs_ExprOnly=sig["dMAP"],
                p_perm_map=sig["p_perm_map"],
                uncov_drift=summary["_audit"]["uncovered_max_abs_drift"],
            )
        )

    out_df = add_bh_fdr(pd.DataFrame(rows), ["p_perm_map"])
    out_df.to_csv(out_dir / "reproduced_beeline_unseen_tf_summary.csv", index=False)
    print(out_df.round(4).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="7-BEELINE unseen-TF benchmarks and KA-UBGRN ablations.")
    parser.add_argument("--mode", choices=["summary", "run"], default="summary")
    parser.add_argument("--datasets", nargs="+", default=ALL_BEELINE)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--prior-dir", type=Path, default=ROOT / "data" / "priors")
    parser.add_argument("--edges-csv", type=Path, default=None, help="Optional candidate-edge CSV for standardized mHSC benchmarks.")
    parser.add_argument("--gsp-csv", type=Path, default=None, help="Optional GSP graph CSV (edges1.csv) for mHSC benchmarks.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "reproduced_benchmarks")
    parser.add_argument("--seeds", type=int, nargs="+", default=[6, 7, 8, 9, 10])
    args = parser.parse_args()

    if args.mode == "summary":
        print_curated_summary()
    else:
        ds_list = ALL_BEELINE if args.datasets == ["all"] else args.datasets
        if (args.edges_csv is not None or args.gsp_csv is not None) and (
            len(ds_list) != 1 or ds_list[0] not in MHSC_PAPER_COUNTS
        ):
            parser.error("--edges-csv and --gsp-csv require a single mHSC dataset.")
        run_beeline(ds_list, args.data_root, args.prior_dir, args.out_dir, tuple(args.seeds), args.edges_csv, args.gsp_csv)


if __name__ == "__main__":
    main()
