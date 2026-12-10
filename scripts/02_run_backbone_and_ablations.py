"""Reproduce Table 2 / Fig. 3a–b ablations, KAN vs MLP/2L-KAN backbone controls, and paired TF tests.

Modes:
  - `--mode summary`: inspect curated 4-dataset backbone & 7-dataset fusion-head ablation tables.
  - `--mode demo-compare`: run live IndExprKAN vs MLP-Backbone vs 2L-KAN comparison on bundled HillSDE_Synthetic.
  - `--mode run --datasets mESC mDC hESC hHep`: run live multi-seed backbone comparison and paired TF permutation
    tests on locally staged BEELINE datasets + CellOracle priors.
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

from ka_ubgrn.data_utils import load_beeline_dataset, load_hillsde_synthetic
from ka_ubgrn.evaluation import add_bh_fdr, fast_metric_values, full_sig_test
from ka_ubgrn.pipeline import BACKBONE_REGISTRY, run_tf_disjoint_ka_ubgrn

NEURAL_ACTIVE_4DS = ["mESC", "mDC", "hESC", "hHep"]


def print_curated_ablations() -> None:
    ab_dir = ROOT / "results" / "ablations_and_kan"
    p_fig3a = ab_dir / "V2_Fig3a_4DS_5Seed_Backbones.csv"
    p_sig = ab_dir / "V2_TableS5_4DS_PairedSig_417TFs.csv"
    p_s3a = ab_dir / "V2_TableS3a_ColdStart_Ablations_7DS.csv"

    print("=== Curated 4-Dataset Neural-Active Backbone Comparison (Fig. 3a, 5 Seeds) ===")
    df3a = pd.read_csv(p_fig3a)
    print(df3a.groupby("arm")[["seed_map_mean", "seed_map_std"]].mean().round(4).to_string())

    print("\n=== Pooled 417-TF Paired Permutation Test (Table S5 Panel B) ===")
    df_sig = pd.read_csv(p_sig)
    cols = [c for c in ["comparison", "dataset", "n_tfs", "win_tfs_ap", "delta_map", "p_map", "q_fdr_map", "p_nll"] if c in df_sig.columns]
    print(df_sig[cols].round(4).to_string(index=False))

    print("\n=== Curated 7-BEELINE Fusion-Head & Gate Ablations (Table 2 / Table S5) ===")
    df_s3a = pd.read_csv(p_s3a)
    if "subgroup" in df_s3a.columns:
        df_s3a = df_s3a[df_s3a["subgroup"] == "all_TF"]
    print(df_s3a.groupby("method")[["macro_tf_ap", "auroc", "nll"]].mean().round(4).to_string())


def run_hillsde_backbone_comparison(seeds: tuple[int, ...]) -> None:
    edges, x_raw, A_prior, _, _ = load_hillsde_synthetic()
    preds = {}
    for backbone in ["IndExprKAN", "MLP-Backbone", "2L-KAN"]:
        pred_df, _ = run_tf_disjoint_ka_ubgrn(
            edges, x_raw, A_prior, backbone_name=backbone, seeds=seeds, include_ablations=False
        )
        preds[backbone] = pred_df

    merged = preds["IndExprKAN"][["TF_index", "Target_index", "Label", "z_KA_UBGRN"]].rename(
        columns={"z_KA_UBGRN": "z_kan"}
    )
    merged["z_mlp"] = preds["MLP-Backbone"]["z_KA_UBGRN"].to_numpy()
    merged["z_2l"] = preds["2L-KAN"]["z_KA_UBGRN"].to_numpy()

    sig_mlp = full_sig_test(merged, "z_mlp", "z_kan", B_boot=500, B_perm=1000)
    sig_2l = full_sig_test(merged, "z_2l", "z_kan", B_boot=500, B_perm=1000)
    print(f"HillSDE paired test vs MLP-Backbone: dMAP={sig_mlp['dMAP']:+.4f}, p={sig_mlp['p_perm_map']:.4f}")
    print(f"HillSDE paired test vs 2L-KAN:       dMAP={sig_2l['dMAP']:+.4f}, p={sig_2l['p_perm_map']:.4f}")


def run_beeline_backbones(datasets: list[str], data_root: Path, prior_dir: Path, out_dir: Path, seeds: tuple[int, ...]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sig_rows = []
    fig3a_rows = []
    for ds in datasets:
        edges, x_raw, _ = load_beeline_dataset(ds, data_root=data_root)
        prior_npz = prior_dir / f"{ds}_celloracle_prior.npz"
        if not prior_npz.exists():
            raise FileNotFoundError(
                f"Prior matrix not found: {prior_npz}. Run scripts/00_prepare_data.py --build-prior first."
            )
        npz = np.load(prior_npz)
        A_prior = npz[npz.files[0]].astype(np.float32)

        preds = {}
        for backbone in ["IndExprKAN", "MLP-Backbone", "2L-KAN"]:
            edge_keys = ["TF_index", "Target_index", "Label", "fold", "tf_has_prior"]
            seed_maps, seed_aucs, seed_logits = [], [], []
            for s in seeds:
                pred, s_sum = run_tf_disjoint_ka_ubgrn(
                    edges, x_raw, A_prior, backbone_name=backbone, seeds=(s,), backbone_seed=s,
                    include_ablations=False, verbose=False,
                )
                if not seed_logits:
                    pred_df = pred[edge_keys].copy()
                elif not pred[edge_keys].equals(pred_df[edge_keys]):
                    raise ValueError(f"{ds}: edge keys changed between seeds for {backbone}.")
                seed_logits.append(pred["z_KA_UBGRN"].to_numpy())
                seed_maps.append(s_sum["KA-UBGRN"]["macro_tf_ap"])
                seed_aucs.append(s_sum["KA-UBGRN"]["auroc"])
            pred_df["z_KA_UBGRN"] = np.mean(seed_logits, axis=0)
            preds[backbone] = pred_df
            summary = fast_metric_values(pred_df.Label, pred_df.TF_index, pred_df.z_KA_UBGRN)
            row = dict(
                dataset=ds,
                arm=backbone,
                backbone_params=sum(p.numel() for p in BACKBONE_REGISTRY[backbone](25).parameters()),
                backbone_seeds=len(seeds),
                macro_tf_ap=summary["macro_tf_ap"],
                seed_map_mean=float(np.mean(seed_maps)),
                seed_map_std=float(np.std(seed_maps, ddof=1)) if len(seeds) > 1 else 0.0,
                global_auroc=summary["auroc"],
                seed_auc_std=float(np.std(seed_aucs, ddof=1)) if len(seeds) > 1 else 0.0,
                nll=summary["nll"],
            )
            for s, mv in zip(seeds, seed_maps):
                row[f"map_s{s}"] = mv
            fig3a_rows.append(row)

        merged = preds["IndExprKAN"][edge_keys + ["z_KA_UBGRN"]].rename(
            columns={"z_KA_UBGRN": "z_kan"}
        )
        for model, column in (("MLP-Backbone", "z_mlp"), ("2L-KAN", "z_2l")):
            if not preds[model][edge_keys].equals(merged[edge_keys]):
                raise ValueError(f"{ds}: edge keys differ across backbones.")
            merged[column] = preds[model]["z_KA_UBGRN"].to_numpy()

        for cname, col_a in [("KA_UBGRN_vs_MLP_Backbone", "z_mlp"), ("KA_UBGRN_vs_2L_KAN", "z_2l")]:
            st = full_sig_test(merged, col_a, "z_kan", B_boot=1000, B_perm=2000, B_tf_perm=5000)
            sig_rows.append(
                dict(
                    comparison=cname,
                    dataset=ds,
                    delta_map=st["dMAP"],
                    p_map=st["p_perm_map"],
                    delta_nll=st["dNLL"],
                    p_nll=st["p_perm_nll"],
                )
            )
    fig3a_df = pd.DataFrame(fig3a_rows)
    fig3a_df.to_csv(out_dir / "reproduced_fig3a_5seed_backbones.csv", index=False)
    out_df = add_bh_fdr(pd.DataFrame(sig_rows), ["p_map", "p_nll"])
    out_df.to_csv(out_dir / "reproduced_backbone_paired_sig.csv", index=False)
    print(fig3a_df[["dataset", "arm", "seed_map_mean", "seed_map_std", "nll"]].round(4).to_string(index=False))
    print("\n", out_df.round(4).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Backbone & fusion-head ablation runner for KA-UBGRN.")
    parser.add_argument("--mode", choices=["summary", "demo-compare", "run"], default="summary")
    parser.add_argument("--datasets", nargs="+", default=NEURAL_ACTIVE_4DS)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--prior-dir", type=Path, default=ROOT / "data" / "priors")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "reproduced_ablations")
    parser.add_argument("--seeds", type=int, nargs="+", default=[6, 7, 8, 9, 10])
    args = parser.parse_args()

    if args.mode == "summary":
        print_curated_ablations()
    elif args.mode == "demo-compare":
        run_hillsde_backbone_comparison(tuple(args.seeds[:2]))
    else:
        run_beeline_backbones(args.datasets, args.data_root, args.prior_dir, args.out_dir, tuple(args.seeds))


if __name__ == "__main__":
    main()
