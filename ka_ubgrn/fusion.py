"""Scale-Locked Orthogonal-Residual 1D-KAN Unbalanced Fusion Heads (KA-UBF).

Implements:
  - OrthogonalResidualSpline1D: 1D-KAN spline with exact zero-intercept and zero-slope
    orthogonality at x = 0.
  - ScaleLockKAUBF28p: locked 28-parameter KA-UBGRN fusion head with within-TF centering
    and exact zero-perturbation fallback when m(u) = 0 (Proposition 1).
  - ScaleLockLinear5p & ScaleLockMatchedMLP34p: matched linear and MLP fusion controls.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def center_within_tf(delta: torch.Tensor, tf_idx: torch.Tensor) -> torch.Tensor:
    """Label-free within-TF candidate-set centering Center_u(delta_u)."""
    uniq, inv = torch.unique(tf_idx, return_inverse=True)
    sums = torch.zeros(len(uniq), dtype=delta.dtype, device=delta.device)
    cnts = torch.zeros(len(uniq), dtype=delta.dtype, device=delta.device)
    sums.scatter_add_(0, inv, delta)
    cnts.scatter_add_(0, inv, torch.ones_like(delta))
    return delta - (sums / cnts.clamp_min(1.0))[inv]


class OrthogonalResidualSpline1D(nn.Module):
    """1D-KAN spline with exact zero-intercept and zero-slope collinearity at x = 0:

        B_tilde_k(x) = B_k(x) - B_k(0) - B'_k(0) * x
        phi(x) = c0 + c1 * x + sum_k alpha_k * B_tilde_k(x)
    """

    def __init__(self, num_knots: int = 6, x_min: float = -0.5, x_max: float = 0.65, has_bias: bool = True):
        super().__init__()
        knots = torch.linspace(x_min, x_max, num_knots)
        self.register_buffer("knots", knots)
        self.sigma = float((x_max - x_min) / max(1, num_knots - 1)) * 1.15
        b0 = torch.exp(-0.5 * ((0.0 - knots) / self.sigma) ** 2)
        db0 = (knots / (self.sigma ** 2)) * b0
        self.register_buffer("b0", b0)
        self.register_buffer("db0", db0)
        self.x_min = x_min
        self.x_max = x_max
        self.has_bias = has_bias
        if has_bias:
            self.c0 = nn.Parameter(torch.tensor(0.0))
        self.c1 = nn.Parameter(torch.tensor(0.0))
        self.alpha = nn.Parameter(torch.zeros(num_knots))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = torch.clamp(x, self.x_min, self.x_max)
        b = torch.exp(-0.5 * ((xc.unsqueeze(-1) - self.knots) / self.sigma) ** 2)
        b_tilde = b - self.b0 - self.db0 * xc.unsqueeze(-1)
        out = self.c1 * x + (b_tilde * self.alpha).sum(dim=-1)
        if self.has_bias:
            out = out + self.c0
        return out

    def smoothness_penalty(self) -> torch.Tensor:
        d2 = self.alpha[2:] - 2.0 * self.alpha[1:-1] + self.alpha[:-2]
        return (d2 ** 2).mean() + 0.15 * (self.alpha ** 2).mean()


class FrozenKAUBF29p(nn.Module):
    """Base 29-parameter 1D-KAN unbalanced fusion head (22 params when use_cobind=False)."""

    def __init__(self, use_cobind: bool = True):
        super().__init__()
        self.use_cobind = use_cobind
        self.gamma_cov = nn.Parameter(torch.tensor(0.0))
        self.psi_z = OrthogonalResidualSpline1D(num_knots=4, x_min=0.0, x_max=4.0, has_bias=False)
        self.phi_act = OrthogonalResidualSpline1D(num_knots=6, x_min=-0.45, x_max=0.65, has_bias=True)
        self.phi_abs = OrthogonalResidualSpline1D(num_knots=6, x_min=-0.45, x_max=0.65, has_bias=True)
        if use_cobind:
            self.phi_cob = OrthogonalResidualSpline1D(num_knots=6, x_min=-0.50, x_max=0.50, has_bias=False)

    def init_from_linear6p(self, w6: np.ndarray) -> None:
        with torch.no_grad():
            self.gamma_cov.fill_(float(w6[0]))
            self.phi_act.c0.fill_(float(w6[1]))
            self.phi_act.c1.fill_(float(w6[2]))
            self.phi_abs.c0.fill_(float(w6[3]))
            self.phi_abs.c1.fill_(float(w6[4]))
            if self.use_cobind:
                self.phi_cob.c1.fill_(float(w6[5]))

    def forward(self, z1, cov, a_uv, r_uv, t_feat):
        sz = torch.sqrt(z1 * z1 + 1e-4) - 1e-2
        g = 2.0 * torch.sigmoid(self.psi_z(sz))
        resp = a_uv * self.phi_act(r_uv) + (1.0 - a_uv) * self.phi_abs(r_uv)
        if self.use_cobind:
            resp = resp + self.phi_cob(t_feat)
        return z1 + cov * (self.gamma_cov * z1 + g * resp)

    def reg_loss(self) -> torch.Tensor:
        reg = (
            self.phi_act.smoothness_penalty()
            + self.phi_abs.smoothness_penalty()
            + self.psi_z.smoothness_penalty()
            + 0.05 * (self.psi_z.c1 ** 2)
            + 0.02 * (self.gamma_cov ** 2)
        )
        if self.use_cobind:
            reg = reg + self.phi_cob.smoothness_penalty()
        return reg


class ScaleLockKAUBF28p(FrozenKAUBF29p):
    """Official 28-parameter Scale-Locked KA-UBGRN fusion head (21 params when use_cobind=False).

    Properties:
      - Locks gamma_cov = 0 to preserve cross-TF probability calibration.
      - Applies label-free within-TF candidate-set centering Center_u(.).
      - Guarantees exact zero-perturbation fallback z_hat == z1 whenever m(u) = 0.
    """

    def __init__(self, use_cobind: bool = True):
        super().__init__(use_cobind=use_cobind)
        self.gamma_cov.requires_grad_(False)
        with torch.no_grad():
            self.gamma_cov.zero_()

    def init_from_linear6p(self, w6: np.ndarray) -> None:
        super().init_from_linear6p(w6)
        with torch.no_grad():
            self.gamma_cov.zero_()

    def forward(self, z1, cov, a_uv, r_uv, t_feat, tf_idx):
        sz = torch.sqrt(z1 * z1 + 1e-4) - 1e-2
        g = 2.0 * torch.sigmoid(self.psi_z(sz))
        resp = a_uv * self.phi_act(r_uv) + (1.0 - a_uv) * self.phi_abs(r_uv)
        if self.use_cobind:
            resp = resp + self.phi_cob(t_feat)
        delta = center_within_tf(g * resp, tf_idx)
        return z1 + cov * delta


class ScaleLockLinear5p(nn.Module):
    """Scale-locked 5-parameter linear fusion head control."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(5))

    def init_from_linear6p(self, w6: np.ndarray) -> None:
        with torch.no_grad():
            self.w.copy_(torch.tensor(w6[1:6], dtype=torch.float32))

    def forward(self, z1, cov, a_uv, r_uv, t_feat, tf_idx):
        resp = (
            a_uv * (self.w[0] + self.w[1] * r_uv)
            + (1.0 - a_uv) * (self.w[2] + self.w[3] * r_uv)
            + self.w[4] * t_feat
        )
        return z1 + cov * center_within_tf(resp, tf_idx)

    def reg_loss(self) -> torch.Tensor:
        return 0.01 * (self.w ** 2).sum()


class ScaleLockMatchedMLP34p(nn.Module):
    """Parameter-matched 34-parameter residual MLP fusion head control."""

    def __init__(self, hidden: int = 4):
        super().__init__()
        self.w5 = nn.Parameter(torch.zeros(5))
        self.net = nn.Sequential(nn.Linear(5, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def init_from_linear6p(self, w6: np.ndarray) -> None:
        with torch.no_grad():
            self.w5.copy_(torch.tensor(w6[1:6], dtype=torch.float32))

    def forward(self, z1, cov, a_uv, r_uv, t_feat, tf_idx):
        lin = (
            a_uv * (self.w5[0] + self.w5[1] * r_uv)
            + (1.0 - a_uv) * (self.w5[2] + self.w5[3] * r_uv)
            + self.w5[4] * t_feat
        )
        sz = torch.sqrt(z1 * z1 + 1e-4) - 1e-2
        x = torch.stack([z1, sz, a_uv, r_uv, t_feat], dim=-1)
        return z1 + cov * center_within_tf(lin + self.net(x).squeeze(-1), tf_idx)

    def reg_loss(self) -> torch.Tensor:
        return torch.tensor(0.0, device=self.w5.device)


def fit_unbal_lin6p_exact(
    z_tr: np.ndarray,
    a_tr: np.ndarray,
    r_tr: np.ndarray,
    tc_tr: np.ndarray,
    y_tr: np.ndarray,
    reg: float = 1e-2,
) -> np.ndarray:
    """Fit exact 6-parameter linear warm-start on covered training edges via L-BFGS."""
    X = np.column_stack([z_tr, a_tr, a_tr * r_tr, 1.0 - a_tr, (1.0 - a_tr) * r_tr, tc_tr]).astype(np.float32)
    Xt = torch.tensor(X, dtype=torch.float32)
    zt = torch.tensor(z_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    w = nn.Parameter(torch.zeros(6))
    opt = torch.optim.LBFGS([w], lr=0.5, max_iter=60)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(zt + Xt @ w, yt) + reg * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().cpu().numpy()


def train_scalelock(
    model: nn.Module,
    tr_t: tuple[torch.Tensor, ...],
    va_t: tuple[torch.Tensor, ...],
    te_t: tuple[torch.Tensor, ...],
    y_tr: torch.Tensor,
    y_va: torch.Tensor,
    reg_w: float,
    seed: int,
    alpha_het: float = 0.0,
) -> np.ndarray:
    """Train a Scale-Locked fusion head with inner TF-grouped early stopping."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.015, weight_decay=2e-3)
    model.eval()
    with torch.no_grad():
        best_v = float(F.binary_cross_entropy_with_logits(model(*va_t), y_va).item())
    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0
    for ep in range(1, 140):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(*tr_t), y_tr) + reg_w * model.reg_loss()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            vb = float(F.binary_cross_entropy_with_logits(model(*va_t), y_va).item())
        if vb < best_v - 1e-6:
            best_v = vb
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if ep >= 15 and stale >= 20:
            break

    model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        pred = model(*te_t).cpu().numpy().astype(np.float32)
    if alpha_het > 0.0:
        pred = (1.0 - alpha_het) * pred + alpha_het * (0.65 * pred)
    return pred.astype(np.float64)
