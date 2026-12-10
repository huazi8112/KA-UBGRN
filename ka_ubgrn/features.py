"""Unsupervised directional pairwise single-cell expression descriptors (24D).

Computes strictly label-free, TF-identity-free pairwise expression features
used by the inductive expression backbone (IndExprKAN) in KA-UBGRN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_inductive_physics_matrices(x_raw: np.ndarray) -> dict[str, np.ndarray]:
    """Compute unsupervised directional pairwise expression descriptor matrices.

    Parameters
    ----------
    x_raw : np.ndarray, shape (N_genes, N_cells)
        Log-normalized single-cell gene expression matrix.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary of (N_genes, N_genes) float32 pairwise matrices plus
        (N_genes, 4) standardized gene-level summary statistics (`g_stats`).
    """
    x_raw = np.asarray(x_raw, dtype=np.float32)
    n_genes, n_cells = x_raw.shape
    xm = x_raw.mean(axis=1, keepdims=True)
    xs = x_raw.std(axis=1, keepdims=True)
    xs_safe = np.where(xs < 1e-6, 1.0, xs)
    x_z = ((x_raw - xm) / xs_safe).astype(np.float32)

    # 1. Pearson correlation R
    R = np.clip((x_z @ x_z.T) / float(n_cells), -1.0, 1.0).astype(np.float32)
    np.fill_diagonal(R, 0.0)

    # 2. Spearman rank correlation Rho
    ranks = np.argsort(np.argsort(x_raw, axis=1), axis=1).astype(np.float32)
    rm = ranks.mean(axis=1, keepdims=True)
    rs = ranks.std(axis=1, keepdims=True)
    r_z = (ranks - rm) / np.where(rs < 1e-6, 1.0, rs)
    Rho = np.clip((r_z @ r_z.T) / float(n_cells), -1.0, 1.0).astype(np.float32)
    np.fill_diagonal(Rho, 0.0)

    # 3. Directional upper-vs-lower quartile response: E[x_v_z | x_u > Q75] - E[x_v_z | x_u <= Q25]
    q75 = np.quantile(x_raw, 0.75, axis=1, keepdims=True)
    q25 = np.quantile(x_raw, 0.25, axis=1, keepdims=True)
    hi_mask = (x_raw > q75).astype(np.float32)
    lo_mask = (x_raw <= q25).astype(np.float32)
    hi_cnt = np.maximum(hi_mask.sum(axis=1, keepdims=True), 1.0)
    lo_cnt = np.maximum(lo_mask.sum(axis=1, keepdims=True), 1.0)
    cond_hi_lo = (((hi_mask / hi_cnt) @ x_z.T) - ((lo_mask / lo_cnt) @ x_z.T)).astype(np.float32)

    # 4. Dropout-aware directional response and detection shift
    nz = (x_raw > 0).astype(np.float32)
    zr = 1.0 - nz
    nz_cnt = np.maximum(nz.sum(axis=1, keepdims=True), 1.0)
    zr_cnt = np.maximum(zr.sum(axis=1, keepdims=True), 1.0)
    cond_nz = (((nz / nz_cnt) @ x_z.T) - ((zr / zr_cnt) @ x_z.T)).astype(np.float32)
    det_shift = (((nz / nz_cnt) @ nz.T) - ((zr / zr_cnt) @ nz.T)).astype(np.float32)

    # 5. Unsupervised top-k co-expression neighborhood alignment
    absR = np.abs(R)
    top_k = min(15, max(1, n_genes - 1))
    A_k = np.zeros_like(R)
    idx_k = np.argpartition(absR, -top_k, axis=1)[:, -top_k:]
    rows = np.arange(n_genes)[:, None]
    A_k[rows, idx_k] = absR[rows, idx_k]
    A_k_norm = A_k / np.maximum(A_k.sum(axis=1, keepdims=True), 1e-6)
    nbr_align = (A_k_norm @ R).astype(np.float32)
    nbr_abs = (A_k_norm @ absR).astype(np.float32)

    # 6. TF-relative and target-relative Z-scores of Pearson correlation
    r_tf_m = R.mean(axis=1, keepdims=True)
    r_tf_s = np.maximum(R.std(axis=1, keepdims=True), 1e-5)
    R_tf_z = ((R - r_tf_m) / r_tf_s).astype(np.float32)

    r_tg_m = R.mean(axis=0, keepdims=True)
    r_tg_s = np.maximum(R.std(axis=0, keepdims=True), 1e-5)
    R_tg_z = ((R - r_tg_m) / r_tg_s).astype(np.float32)

    # 7. Standardized gene-level expression summaries (4D per gene)
    g_stats = np.stack(
        [xm.ravel(), xs.ravel(), nz.mean(axis=1), absR.mean(axis=1)],
        axis=1,
    ).astype(np.float32)
    g_stats = (g_stats - g_stats.mean(axis=0, keepdims=True)) / np.maximum(
        g_stats.std(axis=0, keepdims=True), 1e-6
    )

    return dict(
        R=R,
        Rho=Rho,
        cond_hi_lo=cond_hi_lo,
        cond_nz=cond_nz,
        det_shift=det_shift,
        nbr_align=nbr_align,
        nbr_abs=nbr_abs,
        R_tf_z=R_tf_z,
        R_tg_z=R_tg_z,
        g_stats=g_stats,
    )


def extract_pair_physics(phys: dict[str, np.ndarray], df: pd.DataFrame) -> np.ndarray:
    """Assemble the 24-dimensional directional descriptor vector for candidate (TF, Target) pairs."""
    u = df["TF_index"].to_numpy(np.int64)
    v = df["Target_index"].to_numpy(np.int64)
    r = phys["R"][u, v]
    rho = phys["Rho"][u, v]
    c_uv = phys["cond_hi_lo"][u, v]
    c_vu = phys["cond_hi_lo"][v, u]
    nz_uv = phys["cond_nz"][u, v]
    nz_vu = phys["cond_nz"][v, u]
    det_uv = phys["det_shift"][u, v]
    det_vu = phys["det_shift"][v, u]
    na_uv = phys["nbr_align"][u, v]
    na_abs = phys["nbr_abs"][u, v]
    r_tfz = phys["R_tf_z"][u, v]
    r_tgz = phys["R_tg_z"][u, v]
    gu = phys["g_stats"][u]
    gv = phys["g_stats"][v]
    return np.column_stack(
        [
            r,
            np.abs(r),
            rho,
            np.abs(rho),
            c_uv,
            c_vu,
            c_uv - c_vu,
            nz_uv,
            nz_vu,
            nz_uv - nz_vu,
            det_uv,
            det_vu,
            na_uv,
            na_abs,
            r_tfz,
            r_tgz,
            gu,
            gv,
        ]
    ).astype(np.float32)
