"""Promoter-prior co-binding transfer and degree-preserving null graph utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def compute_prior_cosine_sim(A_mat: np.ndarray) -> np.ndarray:
    """Cosine similarity between TF promoter-binding regulons A_{u,:} (N, N).

    Uncovered TFs with zero out-degree have zero similarity with all TFs.
    """
    A_mat = np.asarray(A_mat, dtype=np.float32)
    norms = np.linalg.norm(A_mat, axis=1, keepdims=True)
    A_norm = A_mat / np.maximum(norms, 1e-8)
    sim = (A_norm @ A_norm.T).astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    return sim


def compute_transfer_tables(tr_df: pd.DataFrame, n_nodes: int):
    """Build training-TF label tables strictly from training-fold edges."""
    tr_tfs = np.sort(tr_df["TF_index"].unique())
    tf2row = {int(t): i for i, t in enumerate(tr_tfs)}
    m = len(tr_tfs)
    Y_pos = np.zeros((m, n_nodes), dtype=np.float32)
    Y_obs = np.zeros((m, n_nodes), dtype=np.float32)
    u = tr_df["TF_index"].map(tf2row).to_numpy(np.int64)
    v = tr_df["Target_index"].to_numpy(np.int64)
    y = tr_df["Label"].to_numpy(np.float32)
    Y_pos[u, v] = y
    Y_obs[u, v] = 1.0
    global_rate = float(y.mean()) if len(y) > 0 else 0.5
    tgt_obs = Y_obs.sum(axis=0)
    tgt_pos = Y_pos.sum(axis=0)
    tgt_rate = ((tgt_pos + 3.0 * global_rate) / (tgt_obs + 3.0)).astype(np.float32)
    return tr_tfs, tf2row, Y_pos, Y_obs, tgt_obs, tgt_pos, global_rate, tgt_rate


def get_loto_tgt_rate(
    df: pd.DataFrame,
    tf2row: dict[int, int],
    Y_pos: np.ndarray,
    Y_obs: np.ndarray,
    tgt_obs: np.ndarray,
    tgt_pos: np.ndarray,
    global_rate: float,
    is_train: bool,
) -> np.ndarray:
    """Bayesian-smoothed target base rate with strict Leave-One-TF-Out exclusion on training folds."""
    v = df["Target_index"].to_numpy(np.int64)
    if not is_train:
        return ((tgt_pos[v] + 3.0 * global_rate) / (tgt_obs[v] + 3.0)).astype(np.float32)

    u = df["TF_index"].to_numpy(np.int64)
    rows = np.array([tf2row.get(int(t), -1) for t in u], dtype=np.int64)
    in_tr = rows >= 0
    sub_obs = np.zeros(len(df), dtype=np.float32)
    sub_pos = np.zeros(len(df), dtype=np.float32)
    gr_vec = np.full(len(df), global_rate, dtype=np.float32)
    if in_tr.any():
        r_in = rows[in_tr]
        v_in = v[in_tr]
        sub_obs[in_tr] = Y_obs[r_in, v_in]
        sub_pos[in_tr] = Y_pos[r_in, v_in]
        tf_obs = Y_obs.sum(axis=1)
        tf_pos = Y_pos.sum(axis=1)
        rem_obs = float(tf_obs.sum()) - tf_obs[r_in]
        rem_pos = float(tf_pos.sum()) - tf_pos[r_in]
        gr_vec[in_tr] = np.where(rem_obs > 0.0, rem_pos / np.maximum(rem_obs, 1.0), 0.5).astype(np.float32)
    return (((tgt_pos[v] - sub_pos) + 3.0 * gr_vec) / ((tgt_obs[v] - sub_obs) + 3.0)).astype(np.float32)


def score_weighted_transfer(
    df: pd.DataFrame,
    tr_tfs: np.ndarray,
    tf2row: dict[int, int],
    Y_pos: np.ndarray,
    Y_obs: np.ndarray,
    tgt_obs: np.ndarray,
    tgt_pos: np.ndarray,
    global_rate: float,
    S_mat: np.ndarray,
    temp: float = 8.0,
    denom_floor: float = 0.05,
    is_train: bool = False,
) -> np.ndarray:
    """Row-normalized softmax cross-TF co-binding residual transfer T_cobind(u, v).

    Excludes self-similarity (j != u) and enforces identical weight budget (1.0)
    and denominator floor across co-binding and uniform-transfer controls.
    """
    u = df["TF_index"].to_numpy(np.int64)
    v = df["Target_index"].to_numpy(np.int64)
    uniq_u, inv = np.unique(u, return_inverse=True)

    S_sub = S_mat[np.ix_(uniq_u, tr_tfs)].astype(np.float32)
    mask = S_sub > 1e-6

    for ui, tf_id in enumerate(uniq_u):
        r = tf2row.get(int(tf_id), -1)
        if r >= 0:
            mask[ui, r] = False

    W = np.zeros_like(S_sub, dtype=np.float32)
    for ui in range(len(uniq_u)):
        m_u = mask[ui]
        if not m_u.any():
            continue
        logits = temp * S_sub[ui, m_u]
        logits = logits - float(np.max(logits))
        ex = np.exp(logits).astype(np.float32)
        s_ex = float(ex.sum())
        if s_ex > 0.0:
            W[ui, m_u] = ex / s_ex

    den_mat = W @ Y_obs
    pos_mat = W @ Y_pos
    trt_row = get_loto_tgt_rate(df, tf2row, Y_pos, Y_obs, tgt_obs, tgt_pos, global_rate, is_train=is_train)
    num = pos_mat[inv, v] - trt_row * den_mat[inv, v]
    den = np.maximum(den_mat[inv, v], denom_floor)
    return (num / den).astype(np.float32)


def directed_degree_preserving_rewire(
    edge_index: torch.Tensor,
    n_nodes: int,
    seed: int,
    mult: int = 30,
) -> tuple[torch.Tensor, dict]:
    """Exact in-/out-degree-preserving directed double-edge swap null prior generator."""
    orig_list = [(int(u), int(v)) for u, v in edge_index.T.tolist()]
    orig_set = set(orig_list)
    n_edges = len(orig_list)
    edges = list(orig_list)
    edge_set = set(orig_list)

    rng = np.random.default_rng(seed)
    n_attempts = n_edges * mult
    accepted = 0
    for _ in range(n_attempts):
        i = int(rng.integers(0, n_edges))
        j = int(rng.integers(0, n_edges - 1))
        if j >= i:
            j += 1
        u, v = edges[i]
        x, y = edges[j]
        if u == x or v == y or u == y or x == v:
            continue
        if (u, y) in edge_set or (x, v) in edge_set:
            continue
        edge_set.remove((u, v))
        edge_set.remove((x, y))
        edge_set.add((u, y))
        edge_set.add((x, v))
        edges[i] = (u, y)
        edges[j] = (x, v)
        accepted += 1

    new_ei = torch.tensor(edges, dtype=torch.long).T.contiguous()
    assert new_ei.size(1) == n_edges
    assert not bool((new_ei[0] == new_ei[1]).any())
    assert len(edge_set) == n_edges
    assert torch.equal(
        torch.bincount(edge_index[0], minlength=n_nodes),
        torch.bincount(new_ei[0], minlength=n_nodes),
    )
    assert torch.equal(
        torch.bincount(edge_index[1], minlength=n_nodes),
        torch.bincount(new_ei[1], minlength=n_nodes),
    )

    overlap = len(edge_set & orig_set)
    stats = dict(
        seed=seed,
        n_edges=n_edges,
        n_attempts=n_attempts,
        accepted_swaps=accepted,
        accept_rate=round(accepted / max(1, n_attempts), 4),
        retained_original_edges=overlap,
        retention_rate=round(overlap / max(1, n_edges), 4),
    )
    return new_ei, stats
