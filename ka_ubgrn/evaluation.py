"""Evaluation metrics and TF-clustered statistical significance tests for KA-UBGRN."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score


def fast_metric_values(y, tf, z) -> dict[str, float]:
    """Compute all five GRN evaluation metrics in O(N log N):
    Global AUROC, Global AP, Macro-TF-AP, n_pos*n_neg-weighted Same-TF Pair AUC, and Binary NLL.
    """
    y = np.asarray(y, dtype=int)
    tf = np.asarray(tf)
    z = np.asarray(z, dtype=float)
    aps = []
    num_same, den_same = 0.0, 0.0
    for t in np.unique(tf):
        sel = tf == t
        yt = y[sel]
        if yt.min() != yt.max():
            zt = z[sel]
            aps.append(average_precision_score(yt, zt))
            np_t = float((yt == 1).sum())
            nn_t = float((yt == 0).sum())
            num_same += np_t * nn_t * float(roc_auc_score(yt, zt))
            den_same += np_t * nn_t
    return dict(
        auroc=float(roc_auc_score(y, z)),
        ap=float(average_precision_score(y, z)),
        macro_tf_ap=float(np.mean(aps)) if aps else float("nan"),
        same_tf_pair_auc=(num_same / den_same) if den_same > 0 else float("nan"),
        nll=float(np.mean(np.logaddexp(0.0, z) - y * z)),
    )


def _safe_bce(y: np.ndarray, z: np.ndarray) -> float:
    zc = np.clip(z, -20.0, 20.0)
    return float(np.mean(np.logaddexp(0.0, zc) - y * zc))


def full_sig_test(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    B_boot: int = 1000,
    B_perm: int = 2000,
    B_tf_perm: int = 5000,
    seed: int = 2026,
) -> dict[str, float]:
    """Paired TF-clustered permutation tests, TF-cluster bootstrap 95% CIs, and Wilcoxon tests.

    Positive deltas indicate `col_b` improves over `col_a` (for NLL: NLL_a - NLL_b).
    """
    y_all = df["Label"].to_numpy(int)
    tf_all = df["TF_index"].to_numpy(int)
    za_all = df[col_a].to_numpy(np.float64)
    zb_all = df[col_b].to_numpy(np.float64)

    obs_auroc = float(roc_auc_score(y_all, zb_all) - roc_auc_score(y_all, za_all))
    obs_ap = float(average_precision_score(y_all, zb_all) - average_precision_score(y_all, za_all))
    obs_nll = float(_safe_bce(y_all, za_all) - _safe_bce(y_all, zb_all))

    tfs = np.unique(tf_all)
    tf_idx = [np.where(tf_all == t)[0] for t in tfs]
    m_a, m_b, s_a, s_b, n_a, n_b, w_pair, valid_tf_mask = [], [], [], [], [], [], [], []
    for idx in tf_idx:
        yt = y_all[idx]
        at, bt = za_all[idx], zb_all[idx]
        n_a.append(_safe_bce(yt, at))
        n_b.append(_safe_bce(yt, bt))
        n1 = int((yt == 1).sum())
        n0 = len(yt) - n1
        if n1 > 0 and n0 > 0:
            m_a.append(float(average_precision_score(yt, at)))
            m_b.append(float(average_precision_score(yt, bt)))
            s_a.append(float(roc_auc_score(yt, at)))
            s_b.append(float(roc_auc_score(yt, bt)))
            w_pair.append(float(n1 * n0))
            valid_tf_mask.append(True)
        else:
            m_a.append(np.nan)
            m_b.append(np.nan)
            s_a.append(np.nan)
            s_b.append(np.nan)
            w_pair.append(0.0)
            valid_tf_mask.append(False)

    m_a, m_b = np.array(m_a), np.array(m_b)
    s_a, s_b = np.array(s_a), np.array(s_b)
    n_a, n_b = np.array(n_a), np.array(n_b)
    vm = np.array(valid_tf_mask)
    w_valid = np.array(w_pair, dtype=np.float64)[vm]

    d_map_tf = m_b[vm] - m_a[vm]
    d_same_tf = s_b[vm] - s_a[vm]
    d_nll_tf = n_a - n_b

    obs_map = float(np.mean(d_map_tf)) if len(d_map_tf) > 0 else 0.0
    w_sum = float(w_valid.sum())
    obs_same = float(np.sum(w_valid * d_same_tf) / w_sum) if w_sum > 0.0 else 0.0

    def _safe_wilcoxon(diff_vec: np.ndarray) -> float:
        nz = diff_vec[np.abs(diff_vec) > 1e-12]
        if len(nz) < 2:
            return 1.0
        try:
            return float(wilcoxon(nz, alternative="two-sided").pvalue)
        except Exception:
            return 1.0

    p_wil_map = _safe_wilcoxon(d_map_tf)
    p_wil_same = _safe_wilcoxon(d_same_tf)
    p_wil_nll = _safe_wilcoxon(d_nll_tf)

    rng = np.random.default_rng(seed)

    if len(d_map_tf) == 0 or abs(obs_map) < 1e-12:
        p_perm_map = 1.0
    else:
        signs = rng.choice([-1.0, 1.0], size=(B_tf_perm, len(d_map_tf)))
        perm_means = (signs * d_map_tf[None, :]).mean(axis=1)
        p_perm_map = float((1 + np.sum(np.abs(perm_means) >= abs(obs_map) - 1e-12)) / (B_tf_perm + 1))

    if w_sum <= 0.0 or abs(obs_same) < 1e-12:
        p_perm_same = 1.0
    else:
        signs_s = rng.choice([-1.0, 1.0], size=(B_tf_perm, len(d_same_tf)))
        perm_same = (signs_s * (w_valid * d_same_tf)[None, :]).sum(axis=1) / w_sum
        p_perm_same = float((1 + np.sum(np.abs(perm_same) >= abs(obs_same) - 1e-12)) / (B_tf_perm + 1))

    n_tfs = len(tfs)
    bce_a_e = np.logaddexp(0.0, np.clip(za_all, -20.0, 20.0)) - y_all * np.clip(za_all, -20.0, 20.0)
    bce_b_e = np.logaddexp(0.0, np.clip(zb_all, -20.0, 20.0)) - y_all * np.clip(zb_all, -20.0, 20.0)
    bce_diff_sum_tf = np.array([float((bce_a_e[idx] - bce_b_e[idx]).sum()) for idx in tf_idx])

    if np.allclose(za_all, zb_all, atol=1e-12):
        p_perm_auroc = p_perm_ap = p_perm_nll = 1.0
    else:
        c_auroc = c_ap = 0
        tf_slot = np.empty(len(tf_all), dtype=np.int64)
        for slot, idx in enumerate(tf_idx):
            tf_slot[idx] = slot
        signs_nll = rng.choice([-1.0, 1.0], size=(B_tf_perm, n_tfs))
        perm_nll = (signs_nll * bce_diff_sum_tf[None, :]).sum(axis=1) / float(len(y_all))
        p_perm_nll = float((1 + np.sum(np.abs(perm_nll) >= abs(obs_nll) - 1e-12)) / (B_tf_perm + 1))

        for _ in range(B_perm):
            sw = rng.random(n_tfs) < 0.5
            sw_e = sw[tf_slot]
            pa = np.where(sw_e, zb_all, za_all)
            pb = np.where(sw_e, za_all, zb_all)
            da = float(roc_auc_score(y_all, pb) - roc_auc_score(y_all, pa))
            dp = float(average_precision_score(y_all, pb) - average_precision_score(y_all, pa))
            if abs(da) >= abs(obs_auroc) - 1e-12:
                c_auroc += 1
            if abs(dp) >= abs(obs_ap) - 1e-12:
                c_ap += 1
        p_perm_auroc = float((1 + c_auroc) / (B_perm + 1))
        p_perm_ap = float((1 + c_ap) / (B_perm + 1))

    b_auroc = np.empty(B_boot, dtype=np.float64)
    b_ap = np.empty(B_boot, dtype=np.float64)
    b_map = np.empty(B_boot, dtype=np.float64)
    b_same = np.empty(B_boot, dtype=np.float64)
    b_nll = np.empty(B_boot, dtype=np.float64)
    n_edges_tf = np.array([len(idx) for idx in tf_idx], dtype=np.float64)
    tf_y_list = [y_all[idx] for idx in tf_idx]
    tf_a_list = [za_all[idx] for idx in tf_idx]
    tf_b_list = [zb_all[idx] for idx in tf_idx]
    d_map_full = np.where(vm, m_b - m_a, 0.0)
    d_same_full = np.where(vm, s_b - s_a, 0.0)
    w_full = np.array(w_pair, dtype=np.float64)
    vm_f = vm.astype(np.float64)

    for b in range(B_boot):
        draw = rng.integers(0, n_tfs, size=n_tfs)
        b_nll[b] = bce_diff_sum_tf[draw].sum() / max(n_edges_tf[draw].sum(), 1.0)
        vm_d = vm_f[draw]
        b_map[b] = (d_map_full[draw] * vm_d).sum() / vm_d.sum() if vm_d.sum() > 0 else 0.0
        w_d = w_full[draw]
        b_same[b] = (w_d * d_same_full[draw]).sum() / w_d.sum() if w_d.sum() > 0 else 0.0
        yb = np.concatenate([tf_y_list[i] for i in draw])
        if yb.min() < yb.max():
            ab = np.concatenate([tf_a_list[i] for i in draw])
            bb = np.concatenate([tf_b_list[i] for i in draw])
            b_auroc[b] = float(roc_auc_score(yb, bb) - roc_auc_score(yb, ab))
            b_ap[b] = float(average_precision_score(yb, bb) - average_precision_score(yb, ab))
        else:
            b_auroc[b] = 0.0
            b_ap[b] = 0.0

    return dict(
        dAUROC=obs_auroc,
        auroc_ci_lo=float(np.quantile(b_auroc, 0.025)),
        auroc_ci_hi=float(np.quantile(b_auroc, 0.975)),
        p_perm_auroc=p_perm_auroc,
        dAP=obs_ap,
        ap_ci_lo=float(np.quantile(b_ap, 0.025)),
        ap_ci_hi=float(np.quantile(b_ap, 0.975)),
        p_perm_ap=p_perm_ap,
        dMAP=obs_map,
        map_ci_lo=float(np.quantile(b_map, 0.025)),
        map_ci_hi=float(np.quantile(b_map, 0.975)),
        p_perm_map=p_perm_map,
        p_wil_map=p_wil_map,
        dSameTF=obs_same,
        same_ci_lo=float(np.quantile(b_same, 0.025)),
        same_ci_hi=float(np.quantile(b_same, 0.975)),
        p_perm_same=p_perm_same,
        p_wil_same=p_wil_same,
        dNLL=obs_nll,
        nll_ci_lo=float(np.quantile(b_nll, 0.025)),
        nll_ci_hi=float(np.quantile(b_nll, 0.975)),
        p_perm_nll=p_perm_nll,
        p_wil_nll=p_wil_nll,
    )


def add_bh_fdr(df: pd.DataFrame, p_cols: list[str]) -> pd.DataFrame:
    """Add Benjamini-Hochberg FDR-adjusted q-values for each p-value column."""
    out = df.copy()
    for col in p_cols:
        if col not in out.columns:
            continue
        p = out[col].to_numpy(dtype=np.float64)
        q = np.full_like(p, np.nan)
        valid = np.isfinite(p)
        m = int(valid.sum())
        if m > 0:
            pv = p[valid]
            order = np.argsort(pv)
            ranked = pv[order]
            adj = ranked * m / np.arange(1, m + 1, dtype=np.float64)
            adj = np.minimum.accumulate(adj[::-1])[::-1]
            adj = np.clip(adj, 0.0, 1.0)
            qv = np.empty_like(pv)
            qv[order] = adj
            q[valid] = qv
        out[col.replace("p_", "q_fdr_", 1)] = q
    return out


def wilson_ci95(p: float, n: int = 500, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact Wilson 95% confidence interval for a binomial proportion."""
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def compute_nll_tf_cluster_ci(
    tf_index: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    n_boot: int = 1000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Within-dataset TF-cluster bootstrap 95% confidence interval for Binary NLL."""
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    bce = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
    uniq_tfs, inv = np.unique(np.asarray(tf_index), return_inverse=True)
    n_tf = len(uniq_tfs)
    tf_sums = np.bincount(inv, weights=bce, minlength=n_tf)
    tf_cnts = np.bincount(inv, minlength=n_tf).astype(np.float64)
    point = float(bce.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_tf, size=(n_boot, n_tf))
    boot_vals = tf_sums[idx].sum(axis=1) / tf_cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return point, float(lo), float(hi)
