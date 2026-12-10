"""Controlled robustness perturbations for KA-UBGRN stress tests."""

from __future__ import annotations

import numpy as np


def inject_expression_dropout(x_raw: np.ndarray, drop_prob: float, seed: int = 2026) -> np.ndarray:
    """Randomly mask non-zero expression entries to zero with probability `drop_prob`."""
    x_out = np.array(x_raw, dtype=np.float32, copy=True)
    if drop_prob <= 0.0:
        return x_out
    rng = np.random.default_rng(seed)
    nz_mask = x_out > 0.0
    drop_mask = nz_mask & (rng.random(x_out.shape) < float(drop_prob))
    x_out[drop_mask] = 0.0
    return x_out


def corrupt_prior_matrix(A_base: np.ndarray, noise_level: float, seed: int = 2026) -> np.ndarray:
    """Replace a fraction `noise_level` of true prior edges per covered TF with random non-edges."""
    A_out = np.array(A_base, dtype=np.float32, copy=True)
    if noise_level <= 0.0:
        return A_out
    rng = np.random.default_rng(seed)
    n_nodes = A_out.shape[0]
    for u in range(n_nodes):
        pos = np.where(A_out[u] > 0.5)[0]
        if len(pos) == 0:
            continue
        k = int(round(len(pos) * float(noise_level)))
        if k <= 0:
            continue
        neg = np.where((A_out[u] <= 0.5) & (np.arange(n_nodes) != u))[0]
        k = min(k, len(pos), len(neg))
        drop_idx = rng.choice(pos, size=k, replace=False)
        add_idx = rng.choice(neg, size=k, replace=False)
        A_out[u, drop_idx] = 0.0
        A_out[u, add_idx] = 1.0
    return A_out
