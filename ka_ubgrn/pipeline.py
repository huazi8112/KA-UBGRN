"""End-to-end 5-fold TF-disjoint unseen-TF KA-UBGRN pipeline and ablation runner.

Strictly enforces zero leakage at both outer and inner cross-validation levels:
  - Within each outer training fold, inner-fold target-rate features (25th dim)
    are fitted strictly on `tr_k` (excluding inner stopping `st_k` and inner
    validation `va_k` TF labels).
  - Adaptive heterogeneity blending uses the exact locked formulation
    `0.65 * (logit(p_v) - mean_train_logit) + 0.14 * z_act[u]` fitted strictly
    on each inner pool `otr[~va_mask]`.
  - Uncovered TFs (`m(u) == 0`) are guaranteed exact zero-perturbation fallback
    (Proposition 1, verified to `< 1e-12` drift).
"""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold, StratifiedKFold

from .backbone import (
    InductivePhysKAN,
    InductivePhysMLP,
    True2LayerKAN,
    compute_heterogeneity_alpha,
    fit_1d_cal,
    train_inductive_backbone,
)
from .evaluation import fast_metric_values
from .features import compute_inductive_physics_matrices, extract_pair_physics
from .fusion import (
    ScaleLockKAUBF28p,
    ScaleLockLinear5p,
    ScaleLockMatchedMLP34p,
    fit_unbal_lin6p_exact,
    train_scalelock,
)
from .prior_transfer import (
    compute_prior_cosine_sim,
    compute_transfer_tables,
    directed_degree_preserving_rewire,
    get_loto_tgt_rate,
    score_weighted_transfer,
)

BACKBONE_REGISTRY = {
    "IndExprKAN": InductivePhysKAN,
    "MLP-Backbone": InductivePhysMLP,
    "2L-KAN": True2LayerKAN,
}


def build_inner_fold_features(
    phys: dict[str, np.ndarray],
    tr_k: pd.DataFrame,
    st_k: pd.DataFrame,
    va_k: pd.DataFrame,
    ote: pd.DataFrame,
    n_nodes: int,
    use_target_rate: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble strictly leak-free inner-fold feature matrices.

    When `use_target_rate=True`, the 25th feature (LOTO target positive rate)
    is fitted strictly on `tr_k` alone, so neither `st_k`, `va_k`, nor `ote`
    labels can influence `X_tr`, `X_st`, `X_va`, or `X_te`.
    """
    if not use_target_rate:
        return (
            extract_pair_physics(phys, tr_k),
            extract_pair_physics(phys, st_k),
            extract_pair_physics(phys, va_k),
            extract_pair_physics(phys, ote),
        )

    _, tf2r_k, Yp_k, Yo_k, tobs_k, tpos_k, gr_k, _ = compute_transfer_tables(tr_k, n_nodes)

    def _mk(df_part: pd.DataFrame, is_tr: bool) -> np.ndarray:
        trt_d = get_loto_tgt_rate(df_part, tf2r_k, Yp_k, Yo_k, tobs_k, tpos_k, gr_k, is_train=is_tr)
        return np.column_stack([extract_pair_physics(phys, df_part), trt_d]).astype(np.float32)

    return _mk(tr_k, True), _mk(st_k, False), _mk(va_k, False), _mk(ote, False)


def run_tf_disjoint_ka_ubgrn(
    all_edges: pd.DataFrame,
    x_raw: np.ndarray,
    A_prior: np.ndarray,
    backbone_name: str = "IndExprKAN",
    seeds: tuple[int, ...] = (6, 7, 8, 9, 10),
    n_splits: int = 5,
    use_target_rate: bool = True,
    A_gsp: np.ndarray | None = None,
    include_ablations: bool = False,
    include_rewired_null: bool = False,
    rewired_graphs: dict[int, np.ndarray] | None = None,
    verbose: bool = True,
    backbone_seed: int | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Run TF-disjoint unseen-TF KA-UBGRN training and evaluation."""
    t0 = time.perf_counter()
    model_cls = BACKBONE_REGISTRY[backbone_name]
    n_nodes = x_raw.shape[0]
    out_deg = A_prior.sum(axis=1).astype(np.float32)

    phys = compute_inductive_physics_matrices(x_raw)
    R = phys["R"]
    S_prior = compute_prior_cosine_sim(A_prior)
    S_uniform = np.ones((n_nodes, n_nodes), dtype=np.float32)
    np.fill_diagonal(S_uniform, 0.0)

    A_rews: dict[int, np.ndarray] = {}
    S_rews: dict[int, np.ndarray] = {}
    if include_rewired_null:
        if rewired_graphs is not None:
            A_rews = {int(s): np.asarray(rewired_graphs[s], dtype=np.float32) for s in seeds}
        else:
            u_p, v_p = np.nonzero(A_prior > 0.5)
            pe_real = torch.tensor(np.stack([u_p, v_p], axis=0), dtype=torch.long)
            for s in seeds:
                rei, _ = directed_degree_preserving_rewire(pe_real, n_nodes, seed=int(s), mult=15)
                Ar = np.zeros((n_nodes, n_nodes), dtype=np.float32)
                Ar[rei[0].numpy(), rei[1].numpy()] = 1.0
                A_rews[int(s)] = Ar
        S_rews = {s: compute_prior_cosine_sim(Ar) for s, Ar in A_rews.items()}

    # Unsupervised TF activity descriptor z_act used only when alpha_het > 0
    xm = x_raw.mean(axis=1)
    z_xm = (xm - xm.mean()) / (xm.std() + 1e-6)
    if A_gsp is not None:
        gsp_o = np.asarray(A_gsp, dtype=np.float32).sum(axis=1)
        z_gsp = (gsp_o - gsp_o.mean()) / (gsp_o.std() + 1e-6)
    else:
        absR = np.abs(R.copy())
        np.fill_diagonal(absR, 0.0)
        gsp_o = absR.mean(axis=1)
        z_gsp = (gsp_o - gsp_o.mean()) / (gsp_o.std() + 1e-6)
    z_act_all = (z_xm + z_gsp).astype(np.float32)

    tfs = np.sort(all_edges["TF_index"].unique())
    tf_cov = (out_deg[tfs] > 0).astype(int)
    n_out = (
        min(n_splits, max(3, int(min(tf_cov.sum(), (1 - tf_cov).sum()))))
        if (1 - tf_cov).sum() >= 3 and len(tfs) < 30
        else n_splits
    )
    skf_out = StratifiedKFold(n_splits=n_out, shuffle=True, random_state=2026)

    fold_records = []
    for fold_idx, (tr_tf_i, te_tf_i) in enumerate(skf_out.split(tfs.reshape(-1, 1), tf_cov)):
        outer_tr_tfs = tfs[tr_tf_i]
        outer_tr_cov = tf_cov[tr_tf_i]
        otr = all_edges[all_edges["TF_index"].isin(set(outer_tr_tfs.tolist()))].reset_index(drop=True)
        ote = all_edges[all_edges["TF_index"].isin(set(tfs[te_tf_i].tolist()))].reset_index(drop=True)

        alpha_het = compute_heterogeneity_alpha(otr)
        y_otr = otr["Label"].to_numpy(np.float32)

        # Stage 1: Strictly leak-free inner TF-disjoint OOF scoring for Branch 1
        n_in = min(5, len(outer_tr_tfs)) if alpha_het < 0.5 else 3
        skf_in = StratifiedKFold(n_splits=n_in, shuffle=True, random_state=4000 + fold_idx)
        in_splits = list(skf_in.split(outer_tr_tfs.reshape(-1, 1), outer_tr_cov))

        oof_z1 = np.zeros(len(otr), dtype=np.float32)
        te_z1_folds = []
        oof_trt = np.zeros(len(otr), dtype=np.float32)

        for k in range(n_in):
            val_tf_set = set(outer_tr_tfs[in_splits[k][1]].tolist())
            st_tf_set = set(outer_tr_tfs[in_splits[(k + 1) % n_in][1]].tolist())
            tr_tf_set = set(outer_tr_tfs.tolist()) - val_tf_set - st_tf_set
            if not tr_tf_set:
                tr_tf_set = set(outer_tr_tfs.tolist()) - val_tf_set
                st_tf_set = val_tf_set

            tr_k = otr[otr["TF_index"].isin(tr_tf_set)].reset_index(drop=True)
            st_k = otr[otr["TF_index"].isin(st_tf_set)].reset_index(drop=True)
            va_mask = otr["TF_index"].isin(val_tf_set).to_numpy()
            va_k = otr[va_mask].reset_index(drop=True)

            if alpha_het < 0.999:
                X_tr, X_st, X_va, X_te = build_inner_fold_features(
                    phys, tr_k, st_k, va_k, ote, n_nodes, use_target_rate=use_target_rate
                )
                vc, vt = train_inductive_backbone(
                    model_cls,
                    X_tr,
                    tr_k["Label"].to_numpy(np.float32),
                    X_st,
                    st_k["Label"].to_numpy(np.float32),
                    X_va,
                    X_te,
                    seed=(600 if backbone_seed is None else backbone_seed * 100) + fold_idx * 20 + k,
                )
                oof_z1[va_mask] = vc
                te_z1_folds.append(vt)

            if alpha_het > 0.0:
                pool_k = otr[~va_mask]
                _, tf2r_p, Yp_p, Yo_p, tobs_p, tpos_p, gr_p, _ = compute_transfer_tables(pool_k, n_nodes)
                p_tr_k = np.clip(
                    get_loto_tgt_rate(pool_k, tf2r_p, Yp_p, Yo_p, tobs_p, tpos_p, gr_p, is_train=True),
                    1e-3,
                    1.0 - 1e-3,
                )
                raw_tr_mean_k = float(np.mean(np.log(p_tr_k / (1.0 - p_tr_k))))
                p_va = np.clip(
                    get_loto_tgt_rate(va_k, tf2r_p, Yp_p, Yo_p, tobs_p, tpos_p, gr_p, is_train=False),
                    1e-3,
                    1.0 - 1e-3,
                )
                raw_va = np.log(p_va / (1.0 - p_va))
                oof_trt[va_mask] = 0.65 * (raw_va - raw_tr_mean_k) + 0.14 * z_act_all[va_k["TF_index"].to_numpy(np.int64)]

        if alpha_het < 0.999:
            te_z1_mean = np.mean(te_z1_folds, axis=0)
            z1_oof_cal, z1_te_cal = fit_1d_cal(
                oof_z1.reshape(-1, 1), otr["Label"].to_numpy(int), te_z1_mean.reshape(-1, 1)
            )
        else:
            z1_oof_cal = np.zeros(len(otr), dtype=np.float32)
            z1_te_cal = np.zeros(len(ote), dtype=np.float32)

        tr_arr_all, tf2r_all, Yp_all, Yo_all, tobs_all, tpos_all, gr_all, _ = compute_transfer_tables(otr, n_nodes)
        if alpha_het > 0.0:
            p_tr_full = np.clip(
                get_loto_tgt_rate(otr, tf2r_all, Yp_all, Yo_all, tobs_all, tpos_all, gr_all, is_train=True),
                1e-3,
                1.0 - 1e-3,
            )
            raw_tr_mean_full = float(np.mean(np.log(p_tr_full / (1.0 - p_tr_full))))
            p_te = np.clip(
                get_loto_tgt_rate(ote, tf2r_all, Yp_all, Yo_all, tobs_all, tpos_all, gr_all, is_train=False),
                1e-3,
                1.0 - 1e-3,
            )
            raw_te = np.log(p_te / (1.0 - p_te))
            te_trt = 0.65 * (raw_te - raw_tr_mean_full) + 0.14 * z_act_all[ote["TF_index"].to_numpy(np.int64)]
            z1_oof_cal = (1.0 - alpha_het) * z1_oof_cal + alpha_het * oof_trt
            z1_te_cal = (1.0 - alpha_het) * z1_te_cal + alpha_het * te_trt

        z1_c = z1_oof_cal.astype(np.float32)
        z1_t = z1_te_cal.astype(np.float32)

        # Stage 2: Scale-Locked 1D-KAN Unbalanced Prior Fusion (covered TFs only)
        uc = otr["TF_index"].to_numpy(np.int64)
        vc = otr["Target_index"].to_numpy(np.int64)
        ut = ote["TF_index"].to_numpy(np.int64)
        vt = ote["Target_index"].to_numpy(np.int64)
        rc, rt = R[uc, vc], R[ut, vt]
        cov_c = (out_deg[uc] > 0).astype(np.float32)
        cov_t = (out_deg[ut] > 0).astype(np.float32)
        a_t = A_prior[ut, vt].astype(np.float32)
        tf_c = otr["TF_index"].to_numpy(int)

        tc_t = score_weighted_transfer(
            ote, tr_arr_all, tf2r_all, Yp_all, Yo_all, tobs_all, tpos_all, gr_all,
            S_prior, temp=8.0, denom_floor=0.05, is_train=False,
        ) * cov_t
        tu_t = score_weighted_transfer(
            ote, tr_arr_all, tf2r_all, Yp_all, Yo_all, tobs_all, tpos_all, gr_all,
            S_uniform, temp=8.0, denom_floor=0.05, is_train=False,
        ) * cov_t

        z1_t_final = ((1.0 - alpha_het) * z1_t + alpha_het * (0.65 * z1_t)).astype(np.float64)
        out = ote[["TF_index", "Target_index", "Label"]].copy()
        out["fold"] = fold_idx
        out["tf_has_prior"] = (out_deg[ut] > 0).astype(int)
        out["z_ExprOnly"] = z1_t_final

        n_gkf = 5 if alpha_het < 0.5 else 4
        cov_idx = np.where(cov_c > 0.5)[0]
        n_cov_tfs = len(np.unique(tf_c[cov_idx]))
        gkf_cov = GroupKFold(n_splits=max(2, min(n_gkf, n_cov_tfs)))

        preds_full = []
        preds_nocob, preds_mean, preds_bal, preds_lin5, preds_mlp34, preds_rew = [], [], [], [], [], []
        for s in seeds:
            fold_full, fold_nocob, fold_mean, fold_bal, fold_lin5, fold_mlp34, fold_rew = [], [], [], [], [], [], []
            if include_rewired_null:
                A_rew_s, S_rew_s = A_rews[int(s)], S_rews[int(s)]
                a_t_rew = A_rew_s[ut, vt].astype(np.float32)
                tc_t_rew = score_weighted_transfer(
                    ote, tr_arr_all, tf2r_all, Yp_all, Yo_all, tobs_all, tpos_all, gr_all,
                    S_rew_s, temp=8.0, denom_floor=0.05, is_train=False,
                ) * cov_t

            if include_ablations:
                gkf_all = GroupKFold(n_splits=max(2, min(n_gkf, len(np.unique(uc)))))
                for k, (tri, vai) in enumerate(gkf_all.split(z1_c, y_otr, groups=uc)):
                    tr_sub, va_sub = otr.iloc[tri], otr.iloc[vai]
                    arr_k, tf2r_k, Yp_k, Yo_k, tobs_k, tpos_k, gr_k, _ = compute_transfer_tables(tr_sub, n_nodes)
                    tc_tr_b = score_weighted_transfer(
                        tr_sub, arr_k, tf2r_k, Yp_k, Yo_k, tobs_k, tpos_k, gr_k,
                        S_prior, temp=8.0, denom_floor=0.05, is_train=True,
                    ) * cov_c[tri]
                    tc_va_b = score_weighted_transfer(
                        va_sub, arr_k, tf2r_k, Yp_k, Yo_k, tobs_k, tpos_k, gr_k,
                        S_prior, temp=8.0, denom_floor=0.05, is_train=False,
                    ) * cov_c[vai]
                    a_tr_b = A_prior[uc[tri], vc[tri]].astype(np.float32)
                    a_va_b = A_prior[uc[vai], vc[vai]].astype(np.float32)
                    w6_b = fit_unbal_lin6p_exact(z1_c[tri], a_tr_b, rc[tri], tc_tr_b, y_otr[tri], reg=1e-2)
                    tr_tb = (torch.tensor(z1_c[tri]), torch.ones(len(tri)), torch.tensor(a_tr_b), torch.tensor(rc[tri]), torch.tensor(tc_tr_b), torch.tensor(uc[tri]))
                    va_tb = (torch.tensor(z1_c[vai]), torch.ones(len(vai)), torch.tensor(a_va_b), torch.tensor(rc[vai]), torch.tensor(tc_va_b), torch.tensor(uc[vai]))
                    te_tb = (torch.tensor(z1_t), torch.ones(len(z1_t)), torch.tensor(a_t), torch.tensor(rt), torch.tensor(tc_t), torch.tensor(ut))
                    mb = ScaleLockKAUBF28p(use_cobind=True)
                    mb.init_from_linear6p(w6_b)
                    fold_bal.append(
                        train_scalelock(mb, tr_tb, va_tb, te_tb, torch.tensor(y_otr[tri]), torch.tensor(y_otr[vai]), 1.5e-2, int(s * 100 + fold_idx * 10 + k), alpha_het)
                    )

            for k, (tri_l, vai_l) in enumerate(gkf_cov.split(cov_idx, y_otr[cov_idx], groups=tf_c[cov_idx])):
                tri, vai = cov_idx[tri_l], cov_idx[vai_l]
                tr_sub, va_sub = otr.iloc[tri], otr.iloc[vai]
                tr_pool = otr[~otr["TF_index"].isin(set(tf_c[vai].tolist()))]
                arr_k, tf2r_k, Yp_k, Yo_k, tobs_k, tpos_k, gr_k, _ = compute_transfer_tables(tr_pool, n_nodes)

                a_tr_k = A_prior[uc[tri], vc[tri]].astype(np.float32)
                a_va_k = A_prior[uc[vai], vc[vai]].astype(np.float32)
                tc_tr = score_weighted_transfer(
                    tr_sub, arr_k, tf2r_k, Yp_k, Yo_k, tobs_k, tpos_k, gr_k,
                    S_prior, temp=8.0, denom_floor=0.05, is_train=True,
                )
                tc_va = score_weighted_transfer(
                    va_sub, arr_k, tf2r_k, Yp_k, Yo_k, tobs_k, tpos_k, gr_k,
                    S_prior, temp=8.0, denom_floor=0.05, is_train=False,
                )
                w6 = fit_unbal_lin6p_exact(z1_c[tri], a_tr_k, rc[tri], tc_tr, y_otr[tri], reg=1e-2)

                tr_t = (
                    torch.tensor(z1_c[tri]),
                    torch.ones(len(tri)),
                    torch.tensor(a_tr_k),
                    torch.tensor(rc[tri]),
                    torch.tensor(tc_tr),
                    torch.tensor(uc[tri]),
                )
                va_t = (
                    torch.tensor(z1_c[vai]),
                    torch.ones(len(vai)),
                    torch.tensor(a_va_k),
                    torch.tensor(rc[vai]),
                    torch.tensor(tc_va),
                    torch.tensor(uc[vai]),
                )
                te_t = (
                    torch.tensor(z1_t),
                    torch.tensor(cov_t),
                    torch.tensor(a_t),
                    torch.tensor(rt),
                    torch.tensor(tc_t),
                    torch.tensor(ut),
                )
                y_tr_t = torch.tensor(y_otr[tri])
                y_va_t = torch.tensor(y_otr[vai])
                seed_k = int(s * 100 + fold_idx * 10 + k)

                m_full = ScaleLockKAUBF28p(use_cobind=True)
                m_full.init_from_linear6p(w6)
                fold_full.append(train_scalelock(m_full, tr_t, va_t, te_t, y_tr_t, y_va_t, 1.5e-2, seed_k, alpha_het))

                if include_ablations:
                    m_nc = ScaleLockKAUBF28p(use_cobind=False)
                    m_nc.init_from_linear6p(w6)
                    fold_nocob.append(train_scalelock(m_nc, tr_t, va_t, te_t, y_tr_t, y_va_t, 1.5e-2, seed_k, alpha_het))

                    tu_tr = score_weighted_transfer(
                        tr_sub, arr_k, tf2r_k, Yp_k, Yo_k, tobs_k, tpos_k, gr_k,
                        S_uniform, temp=8.0, denom_floor=0.05, is_train=True,
                    )
                    tu_va = score_weighted_transfer(
                        va_sub, arr_k, tf2r_k, Yp_k, Yo_k, tobs_k, tpos_k, gr_k,
                        S_uniform, temp=8.0, denom_floor=0.05, is_train=False,
                    )
                    w6_u = fit_unbal_lin6p_exact(z1_c[tri], a_tr_k, rc[tri], tu_tr, y_otr[tri], reg=1e-2)
                    tr_tu = (tr_t[0], tr_t[1], tr_t[2], tr_t[3], torch.tensor(tu_tr), tr_t[5])
                    va_tu = (va_t[0], va_t[1], va_t[2], va_t[3], torch.tensor(tu_va), va_t[5])
                    te_tu = (te_t[0], te_t[1], te_t[2], te_t[3], torch.tensor(tu_t), te_t[5])
                    m_mu = ScaleLockKAUBF28p(use_cobind=True)
                    m_mu.init_from_linear6p(w6_u)
                    fold_mean.append(train_scalelock(m_mu, tr_tu, va_tu, te_tu, y_tr_t, y_va_t, 1.5e-2, seed_k, alpha_het))

                    m_lin = ScaleLockLinear5p()
                    m_lin.init_from_linear6p(w6)
                    fold_lin5.append(train_scalelock(m_lin, tr_t, va_t, te_t, y_tr_t, y_va_t, 1.5e-2, seed_k, alpha_het))

                    m_mlp = ScaleLockMatchedMLP34p()
                    m_mlp.init_from_linear6p(w6)
                    fold_mlp34.append(train_scalelock(m_mlp, tr_t, va_t, te_t, y_tr_t, y_va_t, 0.0, seed_k, alpha_het))

                if include_rewired_null:
                    a_tr_r = A_rew_s[uc[tri], vc[tri]].astype(np.float32)
                    a_va_r = A_rew_s[uc[vai], vc[vai]].astype(np.float32)
                    tc_tr_r = score_weighted_transfer(
                        tr_sub, arr_k, tf2r_k, Yp_k, Yo_k, tobs_k, tpos_k, gr_k,
                        S_rew_s, temp=8.0, denom_floor=0.05, is_train=True,
                    )
                    tc_va_r = score_weighted_transfer(
                        va_sub, arr_k, tf2r_k, Yp_k, Yo_k, tobs_k, tpos_k, gr_k,
                        S_rew_s, temp=8.0, denom_floor=0.05, is_train=False,
                    )
                    w6_r = fit_unbal_lin6p_exact(z1_c[tri], a_tr_r, rc[tri], tc_tr_r, y_otr[tri], reg=1e-2)
                    tr_tr = (tr_t[0], tr_t[1], torch.tensor(a_tr_r), tr_t[3], torch.tensor(tc_tr_r), tr_t[5])
                    va_tr = (va_t[0], va_t[1], torch.tensor(a_va_r), va_t[3], torch.tensor(tc_va_r), va_t[5])
                    te_tr = (te_t[0], te_t[1], torch.tensor(a_t_rew), te_t[3], torch.tensor(tc_t_rew), te_t[5])
                    m_rew = ScaleLockKAUBF28p(use_cobind=True)
                    m_rew.init_from_linear6p(w6_r)
                    fold_rew.append(train_scalelock(m_rew, tr_tr, va_tr, te_tr, y_tr_t, y_va_t, 1.5e-2, seed_k, alpha_het))

            preds_full.append(np.mean(fold_full, axis=0))
            if include_ablations:
                preds_nocob.append(np.mean(fold_nocob, axis=0))
                preds_mean.append(np.mean(fold_mean, axis=0))
                preds_bal.append(np.mean(fold_bal, axis=0))
                preds_lin5.append(np.mean(fold_lin5, axis=0))
                preds_mlp34.append(np.mean(fold_mlp34, axis=0))
            if include_rewired_null:
                preds_rew.append(np.mean(fold_rew, axis=0))

        out["z_KA_UBGRN"] = np.mean(preds_full, axis=0)
        if include_ablations:
            out["z_NoCoBind"] = np.mean(preds_nocob, axis=0)
            out["z_MeanTransfer"] = np.mean(preds_mean, axis=0)
            out["z_Balanced"] = np.mean(preds_bal, axis=0)
            out["z_Linear5p"] = np.mean(preds_lin5, axis=0)
            out["z_MatchedMLP34p"] = np.mean(preds_mlp34, axis=0)
        if include_rewired_null:
            out["z_Null_5xRew"] = np.mean(preds_rew, axis=0)
        fold_records.append(out)

    pred_df = pd.concat(fold_records, ignore_index=True)

    # Proposition 1 exact zero-perturbation fallback audit for uncovered TFs (m(u) == 0)
    uncov = pred_df[pred_df["tf_has_prior"] == 0]
    max_drift = float(np.max(np.abs(uncov["z_KA_UBGRN"] - uncov["z_ExprOnly"]))) if len(uncov) > 0 else 0.0
    assert max_drift < 1e-12, f"Exact fallback violated! max_abs_drift={max_drift}"

    summary = {}
    arm_cols = [("ExprOnly", "z_ExprOnly"), ("KA-UBGRN", "z_KA_UBGRN")]
    if include_ablations:
        arm_cols += [
            ("No-CoBind", "z_NoCoBind"),
            ("Mean-Transfer", "z_MeanTransfer"),
            ("Balanced", "z_Balanced"),
            ("Linear-5p", "z_Linear5p"),
            ("Matched-MLP-34p", "z_MatchedMLP34p"),
        ]
    if include_rewired_null:
        arm_cols.append(("Null-5xRew", "z_Null_5xRew"))
    for label, col in arm_cols:
        summary[label] = fast_metric_values(pred_df["Label"], pred_df["TF_index"], pred_df[col])
    summary["_audit"] = {
        "uncovered_max_abs_drift": max_drift,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_edges": int(len(pred_df)),
        "n_tfs": int(pred_df["TF_index"].nunique()),
    }
    if verbose:
        m0 = summary["KA-UBGRN"]
        m1 = summary["ExprOnly"]
        print(
            f"[KA-UBGRN | {backbone_name}] Macro-TF-AP={m0['macro_tf_ap']:.4f} "
            f"(ExprOnly={m1['macro_tf_ap']:.4f}) | Global AUROC={m0['auroc']:.4f} "
            f"| NLL={m0['nll']:.4f} | Uncovered drift={max_drift:.1e} ({summary['_audit']['elapsed_sec']}s)"
        )
    return pred_df, summary
