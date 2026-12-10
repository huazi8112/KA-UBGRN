"""Developmental GRN verification (Fig. 4) and full zero-shot primary cancer transfer (Fig. 5).

Modes:
  - `--mode summary`: inspect locked developmental and cancer summary tables in `results/`.
  - `--mode run-dev`: recompute mHSC Top-500 ChIP-seq precision (with exact Wilson 95% CI),
    hub TF out-degrees, and uncovered-TF counts directly from predicted Top-500 edges.
  - `--mode run-cancer`: train zero-shot KA-UBGRN (both IndExprKAN expression branch AND
    ScaleLock 1D-KAN direct-prior fusion head with T_uv=0, alpha_het=0) on staged hHep + hg19 prior,
    and evaluate on a staged primary cancer expression matrix against TRRUST v2.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ka_ubgrn.backbone import InductivePhysKAN, fit_1d_cal, train_inductive_backbone
from ka_ubgrn.data_utils import build_celloracle_prior_matrix, load_beeline_dataset
from ka_ubgrn.evaluation import fast_metric_values, wilson_ci95
from ka_ubgrn.features import compute_inductive_physics_matrices, extract_pair_physics
from ka_ubgrn.fusion import ScaleLockKAUBF28p, fit_unbal_lin6p_exact, train_scalelock
from ka_ubgrn.prior_transfer import compute_transfer_tables, get_loto_tgt_rate


def summarize_development() -> None:
    dev_dir = ROOT / "results" / "development"
    print("=== mHSC Top-500 ChIP-seq Precision (Fig. 4d / Table S8) ===")
    print(pd.read_csv(dev_dir / "V2_mHSC_Top500_External_Precision.csv").to_string(index=False))

    hubs = pd.read_csv(dev_dir / "V2_mHSC_Lineage_Hub_TFs.csv")
    print(f"\nLoaded {len(hubs)} mHSC lineage hub TF records from results/development/V2_mHSC_Lineage_Hub_TFs.csv")

    hesc = pd.read_csv(dev_dir / "V2_hESC_Stage_TargetSet_ZScore.csv")
    print(f"Loaded {len(hesc)} hESC developmental stage target-set z-score entries.")


def run_dev_audit() -> None:
    """Recompute Top-500 ChIP-seq precision, Wilson 95% CIs, and uncovered hub counts directly from edges."""
    dev_dir = ROOT / "results" / "development"
    df_top = pd.read_csv(dev_dir / "FIG4_mHSC_Top500_Edges.csv")
    rows = []
    for lineage in ["mHSC-E", "mHSC-GM", "mHSC-L"]:
        sub = df_top[df_top["Lineage"] == lineage]
        n_ver = int(sub["Label"].sum())
        p = n_ver / float(len(sub))
        lo, hi = wilson_ci95(p, n=len(sub))
        ver = sub[sub["Label"] == 1]
        uncov_tfs = sorted(ver[ver["tf_has_prior"] == 0]["TF"].unique().tolist())
        top_hubs = ver.groupby("TF").size().sort_values(ascending=False).head(6).index.tolist()
        rows.append(
            dict(
                Lineage=lineage,
                Verified_Top500=f"{n_ver}/{len(sub)}",
                Precision_Pct=round(100.0 * p, 2),
                Wilson_CI95=f"[{100.0 * lo:.1f}%, {100.0 * hi:.1f}%]",
                Uncovered_Hubs=",".join(uncov_tfs[:5]),
                Top6_Hubs=",".join(top_hubs),
            )
        )
    print("=== Recomputed mHSC Top-500 ChIP-seq Precision & Hub Audit ===")
    print(pd.DataFrame(rows).to_string(index=False))


def summarize_cancer() -> None:
    can_dir = ROOT / "results" / "cancer"
    print("\n=== Zero-Shot Cancer Transfer TRRUST Validation (Fig. 5b / Table S9) ===")
    df_c = pd.read_csv(can_dir / "V2_TableS7b_Real_Cancer_2x2_TRRUST.csv")
    cols = [c for c in ["dataset", "feat_mode", "subgroup", "arm", "auroc", "macro_tf_ap", "same_tf"] if c in df_c.columns]
    print(df_c[cols].head(12).to_string(index=False))

    print("\n=== Independent HCC Cohort GSE149614 Zero-Shot Sensitivity (Fig. 5c) ===")
    print(pd.read_csv(can_dir / "V2_GSE149614_ZERO_SHOT_SENSITIVITY.csv").to_string(index=False))

    print("\n=== HNF4A Non-Prior Candidate Multi-Cohort Validation (Fig. 5e–f) ===")
    df_hnf = pd.read_csv(can_dir / "hnf4a_locked_edge_evidence.csv")
    print(f"Loaded {len(df_hnf)} locked HNF4A non-prior candidate targets with GSE14520/GSE76427/GSE199068 evidence.")


def run_zero_shot_cancer(
    cohort: str,
    feat_mode: str,
    data_root: Path,
    hg19_prior: Path,
    trrust_tsv: Path,
    cancer_expr: Path,
    seeds: tuple[int, ...],
    out_predictions: Path | None = None,
) -> None:
    """Train full zero-shot KA-UBGRN (IndExprKAN + ScaleLock direct-prior fusion) on hHep -> cancer cohort."""
    for p in (hg19_prior, trrust_tsv, cancer_expr):
        if not p.exists():
            raise FileNotFoundError(f"Missing required upstream file: {p}. See DATA_SOURCES.md.")

    hhep_edges, hhep_x, hhep_genes = load_beeline_dataset("hHep", data_root=data_root)
    hhep_phys = compute_inductive_physics_matrices(hhep_x)
    A_hhep = build_celloracle_prior_matrix(hg19_prior, hhep_genes, sorted(hhep_edges["TF_index"].unique().tolist()))
    hhep_out = A_hhep.sum(axis=1)

    edf = pd.read_csv(cancer_expr, index_col=0)
    genes_c = [str(g).strip().upper() for g in edf.index]
    g2i_c = {g: i for i, g in enumerate(genes_c)}
    phys_c = compute_inductive_physics_matrices(edf.to_numpy(np.float32))

    tf_pos: dict[str, set[str]] = {}
    with trrust_tsv.open(encoding="utf-8-sig") as source:
        for line in source:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < 2:
                continue
            if trrust_tsv.suffix.lower() == ".gmt":
                if "human" not in fields[0].lower():
                    continue
                tf_s, targets = fields[0].split()[0], fields[2:]
            else:
                tf_s, targets = fields[0], fields[1:2]
            u_s = tf_s.strip().upper()
            if u_s in g2i_c:
                matched = {v for t in targets if (v := t.strip().upper()) in g2i_c and v != u_s}
                if matched:
                    tf_pos.setdefault(u_s, set()).update(matched)
    if not tf_pos:
        raise ValueError("No human TRRUST regulator-target pairs match the chosen expression matrix.")
    erows = [
        (g2i_c[tf_s], vi, 1 if tg_s in pos_tgs else 0)
        for tf_s, pos_tgs in sorted(tf_pos.items())
        for vi, tg_s in enumerate(genes_c)
        if vi != g2i_c[tf_s]
    ]
    df_c = pd.DataFrame(erows, columns=["TF_index", "Target_index", "Label"])
    A_c = build_celloracle_prior_matrix(hg19_prior, genes_c, sorted(df_c["TF_index"].unique().tolist()))
    out_c = A_c.sum(axis=1)

    # Strictly leak-free inner-fold feature assembly: 25D target rate fitted ONLY on tr_k inside each fold!
    use_25d = feat_mode.upper() == "25D"
    X_h24 = extract_pair_physics(hhep_phys, hhep_edges)
    X_c24 = extract_pair_physics(phys_c, df_c)
    X_c = X_c24
    if use_25d:
        _, _, _, _, obs, pos, rate, _ = compute_transfer_tables(hhep_edges, len(hhep_genes))
        target_rate = dict(zip(hhep_genes, (pos + 3.0 * rate) / (obs + 3.0)))
        r_c = np.array([target_rate.get(genes_c[v], rate) for v in df_c.Target_index], dtype=np.float32)
        X_c = np.column_stack([X_c24, r_c]).astype(np.float32)

    hhep_tfs = np.sort(hhep_edges["TF_index"].unique())
    splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=2026).split(hhep_tfs, (hhep_out[hhep_tfs] > 0).astype(int)))
    y_h = hhep_edges["Label"].to_numpy(np.float32)

    # Use the source and target logits for the same seed throughout fusion.
    uh, vh = hhep_edges["TF_index"].to_numpy(np.int64), hhep_edges["Target_index"].to_numpy(np.int64)
    uc, vc = df_c["TF_index"].to_numpy(np.int64), df_c["Target_index"].to_numpy(np.int64)
    rh, rc = hhep_phys["R"][uh, vh], phys_c["R"][uc, vc]
    ah, ac = A_hhep[uh, vh].astype(np.float32), A_c[uc, vc].astype(np.float32)
    cov_idx = np.flatnonzero(hhep_out[uh] > 0)
    cov_c = (out_c[uc] > 0).astype(np.float32)
    fusion_splits = list(GroupKFold(n_splits=5).split(cov_idx, y_h[cov_idx], groups=uh[cov_idx]))
    te_expr_list, fusion_preds = [], []
    for s in seeds:
        oof = np.zeros(len(hhep_edges), dtype=np.float32)
        te_f = []
        for k in range(5):
            va_s = set(hhep_tfs[splits[k][1]].tolist())
            st_s = set(hhep_tfs[splits[(k + 1) % 5][1]].tolist())
            tr_s = set(hhep_tfs.tolist()) - va_s - st_s
            tr_m = hhep_edges["TF_index"].isin(tr_s).to_numpy()
            st_m = hhep_edges["TF_index"].isin(st_s).to_numpy()
            va_m = hhep_edges["TF_index"].isin(va_s).to_numpy()
            tr_k = hhep_edges[tr_m].reset_index(drop=True)
            st_k = hhep_edges[st_m].reset_index(drop=True)
            va_k = hhep_edges[va_m].reset_index(drop=True)

            if use_25d:
                _, tf2r_k, Yp_k, Yo_k, tobs_k, tpos_k, gr_k, _ = compute_transfer_tables(tr_k, len(hhep_genes))
                r_tr = get_loto_tgt_rate(tr_k, tf2r_k, Yp_k, Yo_k, tobs_k, tpos_k, gr_k, is_train=True)
                r_st = get_loto_tgt_rate(st_k, tf2r_k, Yp_k, Yo_k, tobs_k, tpos_k, gr_k, is_train=False)
                r_va = get_loto_tgt_rate(va_k, tf2r_k, Yp_k, Yo_k, tobs_k, tpos_k, gr_k, is_train=False)
                X_tr_k = np.column_stack([X_h24[tr_m], r_tr]).astype(np.float32)
                X_st_k = np.column_stack([X_h24[st_m], r_st]).astype(np.float32)
                X_va_k = np.column_stack([X_h24[va_m], r_va]).astype(np.float32)
            else:
                X_tr_k, X_st_k, X_va_k = X_h24[tr_m], X_h24[st_m], X_h24[va_m]

            validation_logits, transfer_logits = train_inductive_backbone(
                InductivePhysKAN, X_tr_k, y_h[tr_m], X_st_k, y_h[st_m], X_va_k, X_c, seed=s * 100 + k
            )
            oof[va_m] = validation_logits
            te_f.append(transfer_logits)
        z1_h, z1_c = fit_1d_cal(oof.reshape(-1, 1), y_h, np.mean(te_f, axis=0).reshape(-1, 1))
        z1_h, z1_c = z1_h.astype(np.float32), z1_c.astype(np.float32)
        te_expr_list.append(z1_c.astype(np.float64))
        te_t = (torch.tensor(z1_c), torch.tensor(cov_c), torch.tensor(ac), torch.tensor(rc), torch.zeros(len(df_c)), torch.tensor(uc))
        fold_p = []
        for k, (tri_l, vai_l) in enumerate(fusion_splits):
            tri, vai = cov_idx[tri_l], cov_idx[vai_l]
            zeros_tr, zeros_va = np.zeros(len(tri), np.float32), np.zeros(len(vai), np.float32)
            w6 = fit_unbal_lin6p_exact(z1_h[tri], ah[tri], rh[tri], zeros_tr, y_h[tri], reg=1e-2)
            tr_t = (torch.tensor(z1_h[tri]), torch.ones(len(tri)), torch.tensor(ah[tri]), torch.tensor(rh[tri]), torch.tensor(zeros_tr), torch.tensor(uh[tri]))
            va_t = (torch.tensor(z1_h[vai]), torch.ones(len(vai)), torch.tensor(ah[vai]), torch.tensor(rh[vai]), torch.tensor(zeros_va), torch.tensor(uh[vai]))
            m = ScaleLockKAUBF28p(use_cobind=False)
            m.init_from_linear6p(w6)
            fold_p.append(train_scalelock(m, tr_t, va_t, te_t, torch.tensor(y_h[tri]), torch.tensor(y_h[vai]), 1.5e-2, s * 100 + k, alpha_het=0.0))
        fusion_preds.append(np.mean(fold_p, axis=0, dtype=np.float64))
    z1_c = np.mean(te_expr_list, axis=0)
    z_ka = np.mean(fusion_preds, axis=0)

    # Assert Proposition 1 exact fallback on uncovered cancer TFs
    uncov_mask = cov_c < 0.5
    if uncov_mask.any():
        drift = float(np.max(np.abs(z_ka[uncov_mask] - z1_c[uncov_mask])))
        assert drift < 1e-12, f"Zero-shot fallback drift violated: {drift}"

    if out_predictions is not None:
        out_predictions.parent.mkdir(parents=True, exist_ok=True)
        df_c.assign(
            TF_symbol=[genes_c[i] for i in uc], Target_symbol=[genes_c[i] for i in vc],
            tf_has_prior=cov_c.astype(int), score_B1=z1_c, score_V2=z_ka,
        ).to_csv(out_predictions, index=False)

    for label, mask in [("all_TF", np.ones(len(df_c), bool)), ("prior_covered", cov_c > 0.5), ("prior_uncovered", uncov_mask)]:
        if mask.sum() == 0:
            continue
        m_ex = fast_metric_values(df_c["Label"].to_numpy()[mask], uc[mask], z1_c[mask])
        m_ka = fast_metric_values(df_c["Label"].to_numpy()[mask], uc[mask], z_ka[mask])
        print(
            f"[Zero-Shot hHep -> {cohort} | {feat_mode} | {label:15s}] "
            f"KA-UBGRN AUROC={m_ka['auroc']:.4f} Same-TF={m_ka['same_tf_pair_auc']:.4f} | "
            f"ExprOnly AUROC={m_ex['auroc']:.4f} Same-TF={m_ex['same_tf_pair_auc']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Developmental GRN & zero-shot cancer validation runner.")
    parser.add_argument("--mode", choices=["summary", "run-dev", "run-cancer"], default="summary")
    parser.add_argument("--cohort", default="Pancreas_PDAC")
    parser.add_argument("--feat-mode", choices=["24D", "25D"])
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--hg19-prior", type=Path)
    parser.add_argument("--trrust-tsv", "--trrust", dest="trrust", type=Path, help="Human TRRUST TSV or the Enrichr TRRUST GMT used by the paper.")
    parser.add_argument("--cancer-expr", type=Path)
    parser.add_argument("--out-predictions", type=Path, help="Optional CSV of predictions for this transfer run.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[6, 7, 8, 9, 10])
    args = parser.parse_args()

    if args.mode == "summary":
        summarize_development()
        summarize_cancer()
    elif args.mode == "run-dev":
        run_dev_audit()
    else:
        run_zero_shot_cancer(
            args.cohort, args.feat_mode or ("25D" if args.cohort in {"Human_Liver_HCC", "GSE149614_HCC"} else "24D"),
            args.data_root,
            args.hg19_prior or args.data_root / "priors" / "hg19_TFinfo_dataframe_gimmemotifsv5_fpr2_threshold_10_20210630.parquet",
            args.trrust or args.data_root / "priors" / "TRRUST_Transcription_Factors_2019.gmt",
            args.cancer_expr or args.data_root / "cancer" / args.cohort / "ExpressionData.csv",
            tuple(args.seeds), args.out_predictions,
        )


if __name__ == "__main__":
    main()
