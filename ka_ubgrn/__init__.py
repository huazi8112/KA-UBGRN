"""KA-UBGRN: Kolmogorov-Arnold Unbalanced Gene Regulatory Network Inference."""

from .features import compute_inductive_physics_matrices, extract_pair_physics
from .backbone import (
    InductivePhysKAN,
    InductivePhysMLP,
    True2LayerKAN,
    fit_1d_cal,
    compute_heterogeneity_alpha,
    apply_heterogeneity_blend,
    train_inductive_backbone,
)
from .prior_transfer import (
    compute_prior_cosine_sim,
    compute_transfer_tables,
    get_loto_tgt_rate,
    score_weighted_transfer,
    directed_degree_preserving_rewire,
)
from .fusion import (
    OrthogonalResidualSpline1D,
    FrozenKAUBF29p,
    ScaleLockKAUBF28p,
    ScaleLockLinear5p,
    ScaleLockMatchedMLP34p,
    fit_unbal_lin6p_exact,
    train_scalelock,
)
from .evaluation import (
    fast_metric_values,
    full_sig_test,
    add_bh_fdr,
    wilson_ci95,
    compute_nll_tf_cluster_ci,
)
from .perturbations import inject_expression_dropout, corrupt_prior_matrix

__version__ = "1.0.1"

__all__ = [
    "compute_inductive_physics_matrices",
    "extract_pair_physics",
    "InductivePhysKAN",
    "InductivePhysMLP",
    "True2LayerKAN",
    "fit_1d_cal",
    "compute_heterogeneity_alpha",
    "apply_heterogeneity_blend",
    "train_inductive_backbone",
    "compute_prior_cosine_sim",
    "compute_transfer_tables",
    "get_loto_tgt_rate",
    "score_weighted_transfer",
    "directed_degree_preserving_rewire",
    "OrthogonalResidualSpline1D",
    "FrozenKAUBF29p",
    "ScaleLockKAUBF28p",
    "ScaleLockLinear5p",
    "ScaleLockMatchedMLP34p",
    "fit_unbal_lin6p_exact",
    "train_scalelock",
    "fast_metric_values",
    "full_sig_test",
    "add_bh_fdr",
    "wilson_ci95",
    "compute_nll_tf_cluster_ci",
    "inject_expression_dropout",
    "corrupt_prior_matrix",
]
