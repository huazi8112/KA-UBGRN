# -*- coding: utf-8 -*-
"""Build 180 mm (7.09 in) 1:1 BIB Print-Ready Fig. 5 for KA-UBGRN v2 (EN).

Clean 3x2 (6-Panel) Primary Cancer Zero-Shot Transfer & Candidate Evidence Layout (unified NPG palette):
  - Panel a (Row 1, Left):  2x2 Tissue-Transfer Feature Rule (hHep->HCC 25D vs. hHep->PDAC 24D, AUROC & Same-TF AUC)
  - Panel b (Row 1, Right): Three Independent Primary Cancer Cohorts Zero-Shot TRRUST Comparison
                            (HCC Set 1, PDAC, GSE149614: KA-UBGRN vs. Expression Only on Same-TF AUC)
  - Panel c (Row 2, Left):  Per-TF Top-20 TRRUST Fold Enrichment (HCC & PDAC, All & Unseen TFs)
  - Panel d (Row 2, Right): Patient-Level Stability Audit (HCC LOPO patient drops + GSE149614 ExclNormClust)
  - Panel e (Row 3, Left):  Paired HCC Patient Cohort Expression Effects (GSE14520 & GSE76427, 95% CI forest plot)
  - Panel f (Row 3, Right): Independent siHNF4A Knockdown Transcriptional Response (GSE199068: HNF4A, JUN, MRPL55)

Minimalist Nature/BIB styling: no parenthetical clutter in titles/axes/legends (details reserved for figure caption).

Output:
  <repo>/figures_reproduced/Fig5_Cancer_Transfer_v2.{pdf,png}
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
CANCER_DIR = str(ROOT / "results" / "cancer")
V2_TAB = CANCER_DIR
DOWN_TAB = CANCER_DIR
EXT_CANCER = os.path.join(CANCER_DIR, "REAL_DISEASE_TRRUST_MASTER_SUMMARY.csv")
HCC_CASE = CANCER_DIR
OUT_ZH = str(ROOT / "figures_reproduced")
OUT_EN = str(ROOT / "figures_reproduced")

# Unified NPG palette matching Figs. 2, 3, 4
NPG_CORAL = "#E64B35"   # KA-UBGRN / 25D / siHNF4A-1
NPG_NAVY  = "#3C5488"   # 24D / Expression Only / GSE14520 / siHNF4A-2
NPG_TEAL  = "#00A087"   # GSE76427
NPG_CYAN  = "#4DBBD5"
NPG_SLATE = "#8491B4"   # GENIE3 / Expression Only
NPG_GRAY  = "#C5CCD6"   # GRNBoost2
NPG_GOLD  = "#E1AF00"   # CEFCON


def set_style(lang="en"):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.72,
        "xtick.labelsize": 5.9,
        "ytick.labelsize": 5.9,
        "axes.labelsize": 6.7,
        "axes.titlesize": 7.6,
        "legend.fontsize": 5.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plabel(ax, ch, x=-0.18, y=1.09):
    ax.text(x, y, ch, transform=ax.transAxes, fontsize=10.0, fontweight="bold", va="bottom", ha="left", color="#111111")


def build_fig5(lang="zh"):
    set_style(lang)
    zh = (lang == "zh")

    df_2x2 = pd.read_csv(os.path.join(V2_TAB, "V2_TableS7b_Real_Cancer_2x2_TRRUST.csv"))
    df_ext = pd.read_csv(EXT_CANCER)
    df_149 = pd.read_csv(os.path.join(DOWN_TAB, "V2_GSE149614_ZERO_SHOT_SENSITIVITY.csv"))
    df_lopo = pd.read_csv(os.path.join(DOWN_TAB, "V2_HCC_LOPO_SENSITIVITY.csv"))
    df_pat = pd.read_csv(os.path.join(HCC_CASE, "hnf4a_patient_target_effects.csv"))
    # Processed GEO GSE199068 columns are restored locally; see prepare_hnf4a_data.py.
    local_hnf = ROOT / "data" / ".external_hnf4a"
    if not (local_hnf / "hnf4a_assay_control.csv").is_file() or not (local_hnf / "hnf4a_locked_edge_evidence.csv").is_file():
        raise FileNotFoundError("Fig. 5f requires local GEO recovery: python scripts/prepare_hnf4a_data.py --fetch")
    df_ctl = pd.read_csv(local_hnf / "hnf4a_assay_control.csv")
    df_ev = pd.read_csv(local_hnf / "hnf4a_locked_edge_evidence.csv")

    fig = plt.figure(figsize=(7.09, 8.75), dpi=300)
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.0, 1.0],
                  hspace=0.47, wspace=0.28,
                  left=0.095, right=0.965, top=0.945, bottom=0.060)

    # =========================================================================
    # Panel a (Row 1, Left): 2x2 Tissue-Transfer Rule (25D vs 24D)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    clean_ax(ax_a)
    plabel(ax_a, "a", x=-0.19, y=1.13)

    def _get2x2(ds, mode, mpat, col):
        r = df_2x2[(df_2x2["Dataset"] == ds) & (df_2x2["Mode"] == mode) &
                   (df_2x2["TF_Subset"] == "all_evaluable_TFs") &
                   (df_2x2["Method"].str.contains(mpat, regex=False))]
        return float(r[col].iloc[0])

    cats_a = [
        "HCC\nAUROC", "HCC\nSame-TF",
        "PDAC\nAUROC", "PDAC\nSame-TF",
    ]
    v_25d = [
        _get2x2("Human_Liver_HCC", "25D", "KA-UBGRN", "AUROC"),
        _get2x2("Human_Liver_HCC", "25D", "KA-UBGRN", "Same_TF_Pair_AUC"),
        _get2x2("Pancreas_PDAC",   "25D", "KA-UBGRN", "AUROC"),
        _get2x2("Pancreas_PDAC",   "25D", "KA-UBGRN", "Same_TF_Pair_AUC"),
    ]
    v_24d = [
        _get2x2("Human_Liver_HCC", "24D", "KA-UBGRN", "AUROC"),
        _get2x2("Human_Liver_HCC", "24D", "KA-UBGRN", "Same_TF_Pair_AUC"),
        _get2x2("Pancreas_PDAC",   "24D", "KA-UBGRN", "AUROC"),
        _get2x2("Pancreas_PDAC",   "24D", "KA-UBGRN", "Same_TF_Pair_AUC"),
    ]
    xa = np.arange(len(cats_a))
    wa = 0.34
    b1 = ax_a.bar(xa - wa / 2, v_25d, width=wa * 0.92, color=NPG_CORAL, edgecolor="white", lw=0.4,
                  label="25D Same-Tissue", zorder=3)
    b2 = ax_a.bar(xa + wa / 2, v_24d, width=wa * 0.92, color=NPG_NAVY, edgecolor="white", lw=0.4,
                  label="24D Cross-Tissue", zorder=3)
    ax_a.axvline(1.5, color="#CCCCCC", ls="--", lw=0.8, zorder=1)
    ax_a.axhline(0.50, color="#999999", ls=":", lw=0.75, zorder=1)

    for i in range(4):
        top_b = b1[i] if v_25d[i] >= v_24d[i] else b2[i]
        top_v = max(v_25d[i], v_24d[i])
        col_t = NPG_CORAL if v_25d[i] >= v_24d[i] else NPG_NAVY
        ax_a.text(top_b.get_x() + top_b.get_width() / 2.0, top_v + 0.006, f"{top_v:.3f}",
                  ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=col_t)

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(cats_a, fontsize=5.8, fontweight="bold")
    ax_a.set_ylim(0.45, 0.685)
    ax_a.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65])
    ax_a.set_ylabel("Score", fontsize=6.7, fontweight="bold")
    ax_a.set_title("2×2 Tissue-Transfer Rule",
                   fontsize=7.6, fontweight="bold", pad=22)
    ax_a.grid(axis="y", ls=":", alpha=0.42, zorder=0)
    ax_a.legend(frameon=False, fontsize=5.3, ncol=2, loc="upper center", bbox_to_anchor=(0.50, 1.14))

    # =========================================================================
    # Panel b (Row 1, Right): Primary Cancer Zero-Shot External Baseline Comparison
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    clean_ax(ax_b)
    plabel(ax_b, "b", x=-0.18, y=1.14)

    def _get_sub(ds, mode, subset, mpat, col):
        r = df_2x2[(df_2x2["Dataset"] == ds) & (df_2x2["Mode"] == mode) &
                   (df_2x2["TF_Subset"] == subset) & (df_2x2["Method"].str.contains(mpat, regex=False))]
        return float(r[col].iloc[0])

    def _get_ext(ds, subset, mpat, col):
        r = df_ext[(df_ext["Dataset"] == ds) & (df_ext["TF_Subset"] == subset) &
                   (df_ext["Method"].str.contains(mpat, regex=False))]
        return float(r[col].iloc[0])

    def _get_149(variant, subg, mpat, col):
        r = df_149[(df_149["Variant"] == variant) & (df_149["Subgroup"] == subg) &
                   (df_149["Method"].str.contains(mpat, regex=False))]
        return float(r[col].iloc[0])

    spec_b = [
        ("Human_Liver_HCC", "25D", "all_evaluable_TFs",      "HCC\nAll"),
        ("Human_Liver_HCC", "25D", "prior_covered_TFs",      "HCC\nCovered"),
        ("Pancreas_PDAC",   "24D", "all_evaluable_TFs",      "PDAC\nAll"),
        ("Pancreas_PDAC",   "24D", "unseen_TFs_not_in_hHep", "PDAC\nUnseen"),
    ]
    ext_meths = [
        ("GRNBoost2", "GRNBoost2",                       NPG_GRAY,  "ext"),
        ("GENIE3",    "GENIE3",                          NPG_SLATE, "ext"),
        ("CEFCON",    "CEFCON",                          NPG_GOLD,  "ext"),
        ("Branch1",   "Expr. Only", NPG_NAVY,  "v2"),
        ("KA-UBGRN",  "KA-UBGRN",                        NPG_CORAL, "v2"),
    ]
    xb = np.arange(len(spec_b))
    wb = 0.155
    for mi, (mpat, mlbl, mcol, src) in enumerate(ext_meths):
        vals = [
            _get_sub(d, mode, sub, mpat, "Same_TF_Pair_AUC") if src == "v2"
            else _get_ext(d, sub, mpat, "Same_TF_Pair_AUC")
            for d, mode, sub, _ in spec_b
        ]
        pos = xb + (mi - 2.0) * wb
        bars_m = ax_b.bar(pos, vals, width=wb * 0.90, color=mcol, edgecolor="white", lw=0.35, label=mlbl, zorder=3)
        if mpat == "KA-UBGRN":
            for b, v in zip(bars_m, vals):
                ax_b.text(b.get_x() + b.get_width() / 2.0, v + 0.006, f"{v:.3f}",
                          ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=NPG_CORAL)

    ax_b.axhline(0.50, color="#999999", ls=":", lw=0.75, zorder=1)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, _, _, lbl in spec_b], fontsize=5.8, fontweight="bold")
    ax_b.set_ylim(0.44, 0.690)
    ax_b.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65])
    ax_b.set_ylabel("Same-TF Pair AUC", fontsize=6.7, fontweight="bold")
    ax_b.set_title("Zero-Shot External Baseline Comparison",
                   fontsize=7.6, fontweight="bold", pad=26)
    ax_b.grid(axis="y", ls=":", alpha=0.42, zorder=0)
    leg_b = ax_b.legend(frameon=False, fontsize=4.9, ncol=3, loc="upper center",
                        bbox_to_anchor=(0.50, 1.18), handlelength=0.95, handletextpad=0.25, columnspacing=0.6)
    for t in leg_b.get_texts():
        if t.get_text() == "KA-UBGRN":
            t.set_color(NPG_CORAL)
            t.set_fontweight("bold")

    # =========================================================================
    # Panel c (Row 2, Left): Per-TF Top-20 TRRUST Fold Enrichment vs. External Baselines
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    clean_ax(ax_c)
    plabel(ax_c, "c", x=-0.19, y=1.14)

    spec_c = [
        ("Human_Liver_HCC", "25D", "all_evaluable_TFs",      "HCC\nAll"),
        ("Human_Liver_HCC", "25D", "unseen_TFs_not_in_hHep", "HCC\nUnseen"),
        ("Pancreas_PDAC",   "24D", "all_evaluable_TFs",      "PDAC\nAll"),
        ("Pancreas_PDAC",   "24D", "unseen_TFs_not_in_hHep", "PDAC\nUnseen"),
    ]
    xc = np.arange(len(spec_c))
    wc = 0.155
    for mi, (mpat, mlbl, mcol, src) in enumerate(ext_meths):
        vals = [
            _get_sub(d, mode, sub, mpat, "Top20_Fold_Enrichment") if src == "v2"
            else _get_ext(d, sub, mpat, "Top20_Fold_Enrichment")
            for d, mode, sub, _ in spec_c
        ]
        pos = xc + (mi - 2.0) * wc
        bars_c = ax_c.bar(pos, vals, width=wc * 0.90, color=mcol, edgecolor="white", lw=0.35, label=mlbl, zorder=3)
        if mpat == "KA-UBGRN":
            hits = [int(_get_sub(d, mode, sub, "KA-UBGRN", "Top20_PerTF_Hits")) for d, mode, sub, _ in spec_c]
            for b, fv, h in zip(bars_c, vals, hits):
                ax_c.text(b.get_x() + b.get_width() / 2.0, fv + 0.08, f"{fv:.2f}×",
                          ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=NPG_CORAL)

    ax_c.axhline(1.0, color="#888888", ls="--", lw=0.85, zorder=1)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, _, _, lbl in spec_c], fontsize=5.8, fontweight="bold")
    ax_c.set_ylim(0.0, 3.85)
    ax_c.set_yticks([0, 1, 2, 3])
    ax_c.set_ylabel("Top-20 Fold Enrichment", fontsize=6.7, fontweight="bold")
    ax_c.set_title("Per-TF Top-20 TRRUST Enrichment",
                   fontsize=7.6, fontweight="bold", pad=26)
    ax_c.grid(axis="y", ls=":", alpha=0.42, zorder=0)
    leg_c = ax_c.legend(frameon=False, fontsize=4.9, ncol=3, loc="upper center",
                        bbox_to_anchor=(0.50, 1.18), handlelength=0.95, handletextpad=0.25, columnspacing=0.6)
    for t in leg_c.get_texts():
        if t.get_text() == "KA-UBGRN":
            t.set_color(NPG_CORAL)
            t.set_fontweight("bold")

    # =========================================================================
    # Panel d (Row 2, Right): Patient-Level Stability (HCC LOPO + GSE149614 ExclNorm)
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    clean_ax(ax_d)
    plabel(ax_d, "d", x=-0.18, y=1.13)

    lopo_runs = ["FULL_SET1", "DROP_LCP38", "DROP_LCP37", "DROP_LCP23", "DROP_LCP30"]
    lopo_lbls = ["Full", "-LCP38", "-LCP37", "-LCP23", "-LCP30", "ExclNorm"]
    d_ka, d_i1 = [], []
    for rt in lopo_runs:
        sub = df_lopo[(df_lopo["Run_Tag"] == rt) & (df_lopo["Subgroup"] == "all_TF")]
        d_ka.append(float(sub[sub["Method"].str.contains("KA-UBGRN")]["Same_TF_AUC"].iloc[0]))
        d_i1.append(float(sub[sub["Method"].str.contains("Expression Only")]["Same_TF_AUC"].iloc[0]))
    d_ka.append(_get_149("ExclNormClust", "all_evaluable_TFs", "KA-UBGRN", "Same_TF_AUC"))
    d_i1.append(_get_149("ExclNormClust", "all_evaluable_TFs", "Expression Only", "Same_TF_AUC"))

    xd = np.arange(len(lopo_lbls))
    for i in range(len(xd)):
        ax_d.plot([xd[i], xd[i]], [d_i1[i], d_ka[i]], color="#B0BEC5", lw=1.4, zorder=2)
    ax_d.scatter(xd, d_i1, s=36, marker="s", color=NPG_SLATE, edgecolor="white", lw=0.5,
                 label="Expression Only", zorder=4)
    ax_d.scatter(xd, d_ka, s=44, marker="o", color=NPG_CORAL, edgecolor="white", lw=0.5,
                 label="KA-UBGRN", zorder=5)
    for i, (vk, v1) in enumerate(zip(d_ka, d_i1)):
        ax_d.text(xd[i], vk + 0.008, f"+{(vk - v1) * 100:.1f}", ha="center", va="bottom",
                  fontsize=5.0, fontweight="bold", color=NPG_CORAL)
    ax_d.axvline(4.5, color="#CCCCCC", ls="--", lw=0.8, zorder=1)
    ax_d.axhline(0.50, color="#999999", ls=":", lw=0.75, zorder=1)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(lopo_lbls, fontsize=5.6, rotation=18, ha="right")
    ax_d.set_ylim(0.48, 0.665)
    ax_d.set_yticks([0.50, 0.55, 0.60, 0.65])
    ax_d.set_ylabel("Same-TF Pair AUC", fontsize=6.7, fontweight="bold")
    ax_d.set_title("Patient-Level Stability Audit",
                   fontsize=7.6, fontweight="bold", pad=22)
    ax_d.grid(axis="y", ls=":", alpha=0.42, zorder=0)
    leg_d = ax_d.legend(frameon=False, fontsize=5.3, ncol=2, loc="upper center", bbox_to_anchor=(0.50, 1.14))
    leg_d.get_texts()[1].set_color(NPG_CORAL)
    leg_d.get_texts()[1].set_fontweight("bold")

    # =========================================================================
    # Panel e (Row 3, Left): Paired HCC Cohorts (GSE14520 & GSE76427) Forest Plot
    # =========================================================================
    ax_e = fig.add_subplot(gs[2, 0])
    clean_ax(ax_e)
    plabel(ax_e, "e", x=-0.19, y=1.13)

    genes_e = ["JUN", "CPS1", "FGG", "GATM", "SRSF3"]
    ye = np.arange(len(genes_e))
    ax_e.axvline(0.0, color="#888888", ls="--", lw=0.85, zorder=1)
    ax_e.axhspan(-0.42, 0.42, color="#FDF2F0", alpha=0.75, zorder=0)

    for ci, (coh, lbl, col, dy, mk) in enumerate([
        ("GSE14520-GPL3921", "GSE14520", NPG_NAVY, -0.15, "o"),
        ("GSE76427",         "GSE76427", NPG_TEAL,  0.15, "s"),
    ]):
        deltas, lo_e, hi_e = [], [], []
        for g in genes_e:
            r = df_pat[(df_pat["Cohort"] == coh) & (df_pat["Target"] == g)].iloc[0]
            d_v = float(r["Delta"])
            deltas.append(d_v)
            lo_e.append(max(0.0, d_v - float(r["CI_Low"])))
            hi_e.append(max(0.0, float(r["CI_High"]) - d_v))
        ax_e.errorbar(
            deltas, ye + dy, xerr=[lo_e, hi_e], fmt=mk, color=col, markersize=4.4,
            elinewidth=1.1, capsize=2.0, markeredgecolor="white", markeredgewidth=0.4,
            label=lbl, zorder=4,
        )

    ax_e.set_yticks(ye)
    ax_e.set_yticklabels(genes_e, fontsize=6.1)
    ax_e.get_yticklabels()[0].set_fontweight("bold")
    ax_e.get_yticklabels()[0].set_color(NPG_CORAL)
    ax_e.invert_yaxis()
    ax_e.set_xlim(-1.50, 1.35)
    ax_e.set_xlabel("Paired Tumor − Normal Effect", fontsize=6.7, fontweight="bold")
    ax_e.set_title("Paired HCC Cohort Replication",
                   fontsize=7.6, fontweight="bold", pad=22)
    ax_e.grid(axis="x", ls=":", alpha=0.42, zorder=0)
    ax_e.legend(frameon=False, fontsize=5.3, ncol=2, loc="upper center", bbox_to_anchor=(0.50, 1.14))

    # =========================================================================
    # Panel f (Row 3, Right): GSE199068 siHNF4A Knockdown Transcriptional Response
    # =========================================================================
    ax_f = fig.add_subplot(gs[2, 1])
    clean_ax(ax_f)
    plabel(ax_f, "f", x=-0.18, y=1.13)

    r_hnf = df_ctl.iloc[0]
    r_jun = df_ev[df_ev["Target"] == "JUN"].iloc[0]
    r_mrp = df_ev[df_ev["Target"] == "MRPL55"].iloc[0]

    genes_f = ["HNF4A", "JUN", "MRPL55"]
    si1 = [float(r_hnf["log2FoldChange_siHNF_1"]), float(r_jun["log2FoldChange_siHNF_1"]), float(r_mrp["log2FoldChange_siHNF_1"])]
    si2 = [float(r_hnf["log2FoldChange_siHNF_2"]), float(r_jun["log2FoldChange_siHNF_2"]), float(r_mrp["log2FoldChange_siHNF_2"])]
    p1  = [float(r_hnf["padj_siHNF_1"]), float(r_jun["padj_siHNF_1"]), float(r_mrp["padj_siHNF_1"])]
    p2  = [float(r_hnf["padj_siHNF_2"]), float(r_jun["padj_siHNF_2"]), float(r_mrp["padj_siHNF_2"])]

    xf = np.arange(len(genes_f))
    wf = 0.34
    bf1 = ax_f.bar(xf - wf / 2, si1, width=wf * 0.90, color=NPG_CORAL, edgecolor="white", lw=0.4, label="siHNF4A-1", zorder=3)
    bf2 = ax_f.bar(xf + wf / 2, si2, width=wf * 0.90, color=NPG_NAVY,  edgecolor="white", lw=0.4, label="siHNF4A-2", zorder=3)
    ax_f.axhline(0.0, color="#333333", lw=0.8, zorder=2)

    def _fmt_p(pv):
        if pv < 1e-10:
            return "p<1e-10"
        if pv < 1e-4:
            return f"p={pv:.1e}"
        return f"p={pv:.4f}"

    for bars_g, vals_g, pvs_g, col_g in [(bf1, si1, p1, NPG_CORAL), (bf2, si2, p2, NPG_NAVY)]:
        for b, v, pv in zip(bars_g, vals_g, pvs_g):
            y_t = v + 0.08 if v >= 0 else v - 0.10
            va = "bottom" if v >= 0 else "top"
            ax_f.text(b.get_x() + b.get_width() / 2.0, y_t, f"{v:+.2f}",
                      ha="center", va=va, fontsize=5.1, fontweight="bold", color=col_g)

    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(genes_f, fontsize=6.2, fontweight="bold")
    ax_f.get_xticklabels()[1].set_color(NPG_CORAL)
    ax_f.set_ylim(-3.10, 1.25)
    ax_f.set_yticks([-3, -2, -1, 0, 1])
    ax_f.set_ylabel("log2 Fold Change", fontsize=6.7, fontweight="bold")
    ax_f.set_title("GSE199068 Knockdown Response",
                   fontsize=7.6, fontweight="bold", pad=22)
    ax_f.grid(axis="y", ls=":", alpha=0.42, zorder=0)
    ax_f.legend(frameon=False, fontsize=5.3, ncol=2, loc="upper center", bbox_to_anchor=(0.50, 1.14))

    out_dir = OUT_ZH if zh else OUT_EN
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"Fig5_Cancer_Transfer_v2.{ext}"), dpi=300)
    plt.close(fig)
    print(f"[Saved] Fig5 v2 3x2 ({lang}) -> {out_dir}")


if __name__ == "__main__":
    os.makedirs(OUT_EN, exist_ok=True)
    build_fig5("en")
