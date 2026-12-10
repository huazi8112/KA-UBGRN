"""Inductive expression backbones for KA-UBGRN (IndExprKAN and controlled ablations).

Implements:
  - InductivePhysKAN (IndExprKAN): additive 1D-KAN spline layer + low-rank interaction residual.
  - InductivePhysMLP (MLP-Backbone): parameter-matched two-layer GELU MLP baseline.
  - True2LayerKAN (2L-KAN): pure two-layer RBF-KAN architecture with zero MLP layers.
  - Adaptive heterogeneity blending for highly heterogeneous cohorts.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class InductivePhysKAN(nn.Module):
    """Inductive Additive 1D-KAN expression backbone (IndExprKAN)."""

    def __init__(self, in_dim: int = 24, num_knots: int = 5, x_min: float = -3.0, x_max: float = 3.0):
        super().__init__()
        knots = torch.linspace(x_min, x_max, num_knots)
        self.register_buffer("knots", knots)
        self.sigma = float((x_max - x_min) / max(1, num_knots - 1)) * 1.15
        self.x_min = x_min
        self.x_max = x_max
        self.lin = nn.Linear(in_dim, 1)
        self.spline_w = nn.Parameter(torch.zeros(in_dim, num_knots))
        self.inter = nn.Sequential(
            nn.Linear(in_dim, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.inter[-1].weight)
        nn.init.zeros_(self.inter[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = torch.clamp(x, self.x_min, self.x_max)
        basis = torch.exp(-0.5 * ((xc.unsqueeze(-1) - self.knots) / self.sigma) ** 2)
        add_spline = (basis * self.spline_w.unsqueeze(0)).sum(dim=(-1, -2))
        return self.lin(x).squeeze(-1) + add_spline + self.inter(x).squeeze(-1)

    def reg_loss(self) -> torch.Tensor:
        d2 = self.spline_w[:, 2:] - 2.0 * self.spline_w[:, 1:-1] + self.spline_w[:, :-2]
        return (d2 ** 2).mean() + 0.1 * (self.spline_w ** 2).mean()


class InductivePhysMLP(nn.Module):
    """Parameter-matched two-layer GELU MLP backbone control (25 -> 20 -> 10 -> 1 = 827 params)."""

    def __init__(self, in_dim: int = 25, hidden: int = 20, dropout: float = 0.25):
        super().__init__()
        self.lin = nn.Linear(in_dim, 1)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.lin(x) + self.net(x)).squeeze(-1)


class True2LayerKAN(nn.Module):
    """Pure two-layer RBF-KAN control (in_dim -> hidden -> 1, zero MLP layers)."""

    def __init__(
        self,
        in_dim: int = 24,
        hidden: int = 5,
        num_knots: int = 5,
        x_min: float = -3.0,
        x_max: float = 3.0,
    ):
        super().__init__()
        knots = torch.linspace(x_min, x_max, num_knots)
        self.register_buffer("knots", knots)
        self.sigma = float((x_max - x_min) / max(1, num_knots - 1)) * 1.15
        self.x_min = x_min
        self.x_max = x_max

        self.lin_skip = nn.Linear(in_dim, 1)
        self.lin1 = nn.Linear(in_dim, hidden, bias=False)
        self.spline1 = nn.Parameter(torch.randn(hidden, in_dim, num_knots) * 0.05)
        self.ln1 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(0.15)
        self.lin2 = nn.Parameter(torch.zeros(hidden))
        self.spline2 = nn.Parameter(torch.zeros(hidden, num_knots))

    def _rbf(self, t: torch.Tensor) -> torch.Tensor:
        tc = torch.clamp(t, self.x_min, self.x_max)
        return torch.exp(-0.5 * ((tc.unsqueeze(-1) - self.knots) / self.sigma) ** 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1 = self._rbf(x)
        h = self.lin1(x) + torch.einsum("bdk,mdk->bm", b1, self.spline1)
        h = self.drop(self.ln1(h))
        b2 = self._rbf(h)
        out2 = (h * self.lin2.unsqueeze(0)).sum(dim=-1) + (b2 * self.spline2.unsqueeze(0)).sum(dim=(-1, -2))
        return self.lin_skip(x).squeeze(-1) + out2

    def reg_loss(self) -> torch.Tensor:
        d2_1 = self.spline1[:, :, 2:] - 2.0 * self.spline1[:, :, 1:-1] + self.spline1[:, :, :-2]
        d2_2 = self.spline2[:, 2:] - 2.0 * self.spline2[:, 1:-1] + self.spline2[:, :-2]
        return (d2_1 ** 2).mean() + (d2_2 ** 2).mean() + 0.1 * (
            (self.spline1 ** 2).mean() + (self.spline2 ** 2).mean()
        )


def fit_1d_cal(cal_arr: np.ndarray, y_cal: np.ndarray, te_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """L2-regularized logistic calibration of 1D/low-D expression descriptors."""
    sc = StandardScaler().fit(cal_arr)
    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs").fit(
        sc.transform(cal_arr), np.asarray(y_cal, dtype=int)
    )
    return (
        clf.decision_function(sc.transform(cal_arr)).astype(np.float32),
        clf.decision_function(sc.transform(te_arr)).astype(np.float32),
    )


def compute_heterogeneity_alpha(train_df) -> float:
    """Compute training-fold TF positive-rate heterogeneity coefficient alpha_het in [0, 1]."""
    s_tf = float(train_df.groupby("TF_index")["Label"].mean().std())
    if not np.isfinite(s_tf):
        return 0.0
    return float(np.clip((s_tf - 0.22) / 0.05, 0.0, 1.0))


def apply_heterogeneity_blend(
    z_neural: np.ndarray,
    z_linear: np.ndarray,
    alpha_het: float,
) -> np.ndarray:
    """Adaptive heterogeneity blend between IndExprKAN and L2-logistic linear descriptor score."""
    return ((1.0 - alpha_het) * z_neural + alpha_het * z_linear).astype(np.float32)


def train_inductive_backbone(
    model_cls,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_st: np.ndarray,
    y_st: np.ndarray,
    X_ca: np.ndarray,
    X_te: np.ndarray,
    seed: int = 2026,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
    reg_weight: float = 5e-3,
    max_epochs: int = 150,
    patience: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Train an inductive expression backbone with TF-disjoint early stopping."""
    sc = StandardScaler().fit(X_tr)
    X_tr_s = torch.tensor(np.clip(sc.transform(X_tr), -6.0, 6.0), dtype=torch.float32)
    X_st_s = torch.tensor(np.clip(sc.transform(X_st), -6.0, 6.0), dtype=torch.float32)
    X_ca_s = torch.tensor(np.clip(sc.transform(X_ca), -6.0, 6.0), dtype=torch.float32)
    X_te_s = torch.tensor(np.clip(sc.transform(X_te), -6.0, 6.0), dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    ys = torch.tensor(y_st, dtype=torch.float32)

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model_cls(X_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0
    for ep in range(1, max_epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        z = model(X_tr_s)
        loss = F.binary_cross_entropy_with_logits(z, yt)
        if hasattr(model, "reg_loss"):
            loss = loss + reg_weight * model.reg_loss()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            vb = float(F.binary_cross_entropy_with_logits(model(X_st_s), ys).item())
        if vb < best_val - 1e-5:
            best_val = vb
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if ep >= 15 and stale >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        zc = model(X_ca_s).cpu().numpy().astype(np.float32)
        zt = model(X_te_s).cpu().numpy().astype(np.float32)
    return zc, zt
