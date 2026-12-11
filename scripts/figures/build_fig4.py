# -*- coding: utf-8 -*-
"""Build 180 mm (7.09 in) 1:1 BIB Print-Ready Fig. 4 for KA-UBGRN v2 (EN).

Dense 3-Ring Concentric GRN Networks + Comparative Top-500 Precision (with 95% CI) + hESC Dynamics:
  - Panels a, b, c (Top row): Dense 3-ring concentric Top-500 ChIP-verified GRN networks for
                              mHSC-E (461/500), mHSC-GM (480/500), mHSC-L (370/500) in NPG palette
                              (Inner core = Top master TFs; Middle ring = secondary TFs / hub targets;
                               Outer ring = 65-80 ChIP-verified target genes with radial labels)
  - Panel d (Bottom-left):    mHSC-E / GM / L Top-500 Predicted Network ChIP Precision across all 7 methods
                              with exact Wilson 95% CI error bars (KA-UBGRN v2 #1 on 3/3: 92.2%, 96.0%, 74.0%)
  - Panel e (Bottom-right):   hESC Differentiation Stage Target-Set Expression Activity (00h -> 96h,
                              explicitly labeled as Mean Expression Z-Score of Top-20 Predicted Targets)

Output:
  <repo>/figures_reproduced/Fig4_Developmental_GRN_v2.{pdf,png}
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.interpolate import PchipInterpolator

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
BIO_DIR = str(ROOT / "results" / "development")
OUT_ZH = str(ROOT / "figures_reproduced")
OUT_EN = str(ROOT / "figures_reproduced")

# Unified NPG palette matching Figs. 2 & 3
PAL = {
    "GRNBoost2": "#C5CCD6",
    "GENIE3":    "#8491B4",
    "CEFCON":    "#E1AF00",
    "GENELink":  "#00A087",
    "scMGATGRN": "#4DBBD5",
    "CSGRN":     "#3C5488",
    "KA-UBGRN":  "#E64B35",
}
BAR_ORDER = ["GRNBoost2", "GENIE3", "CEFCON", "GENELink", "scMGATGRN", "CSGRN", "KA-UBGRN"]

NPG_CORAL = "#E64B35"
NPG_POU   = "#D96B27"
NPG_GOLD  = "#E1AF00"
NPG_NAVY  = "#3C5488"
NPG_TEAL  = "#00A087"
NPG_CYAN  = "#4DBBD5"


def set_style(lang="en"):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.72,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "axes.labelsize": 6.7,
        "axes.titlesize": 7.5,
        "legend.fontsize": 5.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plabel(ax, ch, x=-0.16, y=1.08):
    ax.text(x, y, ch, transform=ax.transAxes, fontsize=10.0, fontweight="bold", va="bottom", ha="left", color="#111111")


def wilson_ci95(p, n=500, z=1.959963984540054):
    """Exact Wilson 95% confidence interval for binomial proportion p with sample size n."""
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def draw_dense_concentric_grn(ax, lineage, zh=False):
    """Draw a rich, dense 3-ring BIB-style concentric Top-500 ChIP-verified GRN network in NPG palette."""
    ax.axis("off")

    df_all = pd.read_csv(os.path.join(BIO_DIR, "FIG4_mHSC_Top500_Edges.csv"))
    top500 = df_all[df_all["Lineage"] == lineage].copy()

    n_ver = int(top500["Label"].sum())
    prec_pct = 100.0 * n_ver / 500.0
    ver = top500[top500["Label"] == 1].copy()

    # Out-degree among verified Top-500 edges
    tf_deg = ver.groupby("TF").size().sort_values(ascending=False)
    # Optional, locally recovered CellOracle coverage; this file is Git-ignored.
    coverage_path = ROOT / "data" / ".external_celloracle" / "Fig4_TF_coverage.csv"
    tf_uncov = set()
    if coverage_path.is_file() and os.environ.get("KA_UBGRN_SKIP_LOCAL_COVERAGE") != "1":
        cov = pd.read_csv(coverage_path)
        block = cov.loc[cov.Lineage.eq(lineage), ["TF", "tf_has_prior"]]
        if len(block) != len(top500) or not block.TF.reset_index(drop=True).equals(top500.TF.reset_index(drop=True)):
            raise ValueError(f"Local Fig. 4 coverage does not align with {lineage}")
        tf_uncov = set(block.loc[block.tf_has_prior.eq(0), "TF"])

    # Ring 1 (Inner core): Top 6 master hub TFs
    inner_tfs = tf_deg.head(6).index.tolist()
    inner_set = set(inner_tfs)

    # Ring 2 (Middle ring): Remaining TFs in Top-500 + top multi-TF co-regulated target hubs (total ~16 nodes)
    rem_tfs = [t for t in tf_deg.index.tolist() if t not in inner_set]
    tgt_in_deg = ver[~ver["Target"].isin(set(tf_deg.index))].groupby("Target").size().sort_values(ascending=False)
    n_need_mid = max(0, 16 - len(rem_tfs))
    mid_targets = tgt_in_deg.head(n_need_mid).index.tolist()
    mid_nodes = rem_tfs + mid_targets
    mid_set = set(mid_nodes)

    # Ring 3 (Outer ring): Up to 72 ChIP-verified target genes sorted by primary parent hub sector
    outer_cands = [g for g in tgt_in_deg.index.tolist() if g not in mid_set and g not in inner_set]
    # Sort outer candidates by primary parent TF angle for clean radial flow
    parent_map = ver.groupby("Target")["TF"].first().to_dict()
    tf_rank = {t: i for i, t in enumerate(inner_tfs + rem_tfs)}
    outer_cands.sort(key=lambda g: (tf_rank.get(parent_map.get(g, ""), 999), -tgt_in_deg.get(g, 0)))
    outer_nodes = outer_cands[:72]
    outer_set = set(outer_nodes)

    kept_nodes = inner_set | mid_set | outer_set
    edges = [(r["TF"], r["Target"]) for _, r in ver.iterrows()
             if r["TF"] in kept_nodes and r["Target"] in kept_nodes and r["TF"] != r["Target"]]

    # Coordinates for the 3 concentric rings
    pos = {}
    # Ring 1: #1 hub slightly inner, 5 others around r=0.31
    r_in = 0.30
    in_angs = np.linspace(90, 90 - 360, len(inner_tfs), endpoint=False)
    for idx, (tf, ang) in enumerate(zip(inner_tfs, in_angs)):
        rad = np.deg2rad(ang)
        r_u = 0.16 if idx == 0 else r_in
        pos[tf] = (r_u * np.cos(rad), r_u * np.sin(rad))

    # Ring 2: Middle ring (r=0.58)
    r_mid = 0.58
    if len(mid_nodes) > 0:
        mid_angs = np.linspace(90, 90 - 360, len(mid_nodes), endpoint=False)
        for nd, ang in zip(mid_nodes, mid_angs):
            rad = np.deg2rad(ang)
            pos[nd] = (r_mid * np.cos(rad), r_mid * np.sin(rad))

    # Ring 3: Outer ring (r=0.87)
    r_out = 0.87
    out_angs = np.linspace(90, 90 - 360, len(outer_nodes), endpoint=False)
    for nd, ang in zip(outer_nodes, out_angs):
        rad = np.deg2rad(ang)
        pos[nd] = (r_out * np.cos(rad), r_out * np.sin(rad))

    # Draw dense semi-transparent edges (gives authentic BIB dense regulatory web!)
    for u, v in edges:
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        is_core = (u in inner_set and v in inner_set)
        ax.plot([x0, x1], [y0, y1],
                color="#B82E22" if is_core else "#5C6F82",
                lw=0.65 if is_core else 0.32,
                alpha=0.55 if is_core else 0.25,
                zorder=1)

    # Outer ring nodes + crisp compact radial gene labels
    for nd, ang in zip(outer_nodes, out_angs):
        x, y = pos[nd]
        ax.scatter(x, y, s=11, color="#D6EAF8", edgecolor="#3C5488", lw=0.45, zorder=3)
        rad = np.deg2rad(ang)
        lx, ly = (r_out + 0.055) * np.cos(rad), (r_out + 0.055) * np.sin(rad)
        rot = ang % 360
        if 90 < rot < 270:
            rot_txt = rot + 180
            ha = "right"
        else:
            rot_txt = rot
            ha = "left"
        ax.text(lx, ly, nd, fontsize=3.15, color="#1F2D3D", ha=ha, va="center",
                rotation=rot_txt, rotation_mode="anchor", zorder=5)

    # Middle ring nodes (secondary TFs in soft NPG amber, hub targets in soft cyan)
    for nd in mid_nodes:
        x, y = pos[nd]
        is_tf = nd in set(rem_tfs)
        col = "#F3A953" if is_tf else "#85C1E9"
        ec = "#111111" if (nd in tf_uncov) else "white"
        ax.scatter(x, y, s=48 if is_tf else 32, color=col, edgecolor=ec, lw=0.75 if is_tf else 0.55, zorder=4)
        if is_tf:
            ax.text(x, y, nd, fontsize=3.3, fontweight="bold", color="#1A1A1A", ha="center", va="center", zorder=6)

    # Inner core hub TF nodes (NPG Coral-Crimson degree gradient)
    hub_cmap = LinearSegmentedColormap.from_list("npg_core", ["#EE8561", "#E64B35", "#B82E22"])
    degs = np.array([float(tf_deg[t]) for t in inner_tfs])
    d_min, d_max = float(degs.min()), max(float(degs.max()), float(degs.min()) + 1.0)
    for tf, d in zip(inner_tfs, degs):
        norm_d = (d - d_min) / (d_max - d_min)
        col = hub_cmap(0.15 + 0.85 * norm_d)
        sz = 195 + 195 * norm_d
        x, y = pos[tf]
        is_uncov = tf in tf_uncov
        ax.scatter(x, y, s=sz, color=col,
                   edgecolor="#111111" if is_uncov else "white",
                   lw=1.3 if is_uncov else 0.85, zorder=5)
        ax.text(x, y, tf, fontsize=4.2, fontweight="bold", color="white", ha="center", va="center", zorder=7)

    ax.set_xlim(-1.26, 1.26)
    ax.set_ylim(-1.24, 1.24)
    ax.set_aspect("equal")
    ax.set_title(lineage, fontsize=7.6, fontweight="bold", pad=4)


def build_fig4(lang="zh"):
    set_style(lang)
    zh = (lang == "zh")

    df_top500 = pd.read_csv(os.path.join(BIO_DIR, "V2_mHSC_Top500_External_Precision.csv"))
    df_hesc = pd.read_csv(os.path.join(BIO_DIR, "V2_hESC_Stage_TargetSet_ZScore.csv"))

    fig = plt.figure(figsize=(7.09, 6.85), dpi=300)
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.14, 1.00],
                     hspace=0.44, left=0.085, right=0.955, top=0.945, bottom=0.080)

    # =========================================================================
    # Top Row: Panels a, b, c — 3 Dense 3-Ring Concentric Lineage GRN Networks
    # =========================================================================
    gs_top = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.04)
    for ci, (pch, lin) in enumerate([("a", "mHSC-E"), ("b", "mHSC-GM"), ("c", "mHSC-L")]):
        ax_n = fig.add_subplot(gs_top[0, ci])
        plabel(ax_n, pch, x=-0.02, y=1.02)
        draw_dense_concentric_grn(ax_n, lin, zh=zh)

    # Shared legend centered cleanly between top row and bottom row
    leg_net_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#C93728", markeredgecolor="white",
               markersize=6.2, label="Master Hub TF"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#F3A953", markeredgecolor="white",
               markersize=5.0, label="Secondary TF"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#D6EAF8", markeredgecolor="#3C5488",
               markersize=4.3, label="Verified Target Gene"),
    ]
    if ((ROOT / "data" / ".external_celloracle" / "Fig4_TF_coverage.csv").is_file()
            and os.environ.get("KA_UBGRN_SKIP_LOCAL_COVERAGE") != "1"):
        leg_net_handles.insert(2, Line2D([0], [0], marker="o", color="none",
                                          markerfacecolor="#C93728", markeredgecolor="#111111",
                                          markeredgewidth=1.1, markersize=5.6,
                                          label="Prior-Uncovered TF"))
    fig.legend(handles=leg_net_handles, frameon=False, fontsize=5.1, ncol=4,
               loc="center", bbox_to_anchor=(0.525, 0.545), handletextpad=0.25, columnspacing=0.80)

    # =========================================================================
    # Bottom Row: Panel d (Top-500 External Precision + 95% CI) & Panel e (hESC)
    # =========================================================================
    gs_bot = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[0.98, 1.22], wspace=0.24)

    # ---- Panel d: mHSC Top-500 ChIP Precision vs. 6 External Baselines (with 95% Wilson CI) ----
    ax_d = fig.add_subplot(gs_bot[0, 0])
    clean_ax(ax_d)
    plabel(ax_d, "d", x=-0.18, y=1.13)

    lins = ["mHSC-E", "mHSC-GM", "mHSC-L"]
    xl = np.arange(len(lins))
    n_m = len(BAR_ORDER)
    wb = 0.112
    for mi, m in enumerate(BAR_ORDER):
        vals, err_lo, err_hi = [], [], []
        for lin in lins:
            p = float(df_top500[(df_top500["Lineage"] == lin) & (df_top500["Method"] == m)]["Top500_ChIP_Precision"].iloc[0])
            lo, hi = wilson_ci95(p, n=500)
            vals.append(p * 100.0)
            err_lo.append((p - lo) * 100.0)
            err_hi.append((hi - p) * 100.0)
        pos_b = xl + (mi - (n_m - 1) / 2.0) * wb
        is_ka = (m == "KA-UBGRN")
        bars = ax_d.bar(
            pos_b, vals, width=wb * 0.90, color=PAL[m], edgecolor="white", lw=0.35,
            yerr=[err_lo, err_hi], capsize=1.1,
            error_kw={"elinewidth": 0.52, "ecolor": "#333333"},
            label=m, alpha=0.95, zorder=3,
        )
        if is_ka:
            for b, v, eh in zip(bars, vals, err_hi):
                ax_d.text(b.get_x() + b.get_width() / 2.0, v + eh + 1.8, f"{v:.1f}%",
                          ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=NPG_CORAL, zorder=5)

    ax_d.set_xticks(xl)
    ax_d.set_xticklabels(lins, fontsize=6.1, fontweight="bold")
    ax_d.set_ylim(0, 114)
    ax_d.set_yticks([0, 25, 50, 75, 100])
    ax_d.set_ylabel("Precision (%)", fontsize=6.8, fontweight="bold")
    ax_d.set_title("mHSC Top-500 Precision",
                   fontsize=7.6, fontweight="bold", pad=28)
    ax_d.grid(axis="y", ls=":", alpha=0.42, zorder=0)
    leg_d = ax_d.legend(frameon=False, fontsize=4.85, ncol=4, loc="upper center",
                        bbox_to_anchor=(0.50, 1.18), handlelength=0.9, handletextpad=0.2, columnspacing=0.45)
    for t in leg_d.get_texts():
        if t.get_text() == "KA-UBGRN":
            t.set_color(NPG_CORAL)
            t.set_fontweight("bold")

    # ---- Panel e: hESC Differentiation Stage 6-Track Diverging Area Sparklines ----
    gs_e = GridSpecFromSubplotSpec(
        7, 1, subplot_spec=gs_bot[0, 1],
        height_ratios=[1.0, 1.0, 1.0, 0.34, 1.0, 1.0, 1.0],
        hspace=0.05,
    )
    stages = ["00h", "12h", "24h", "36h", "72h", "96h"]
    xs = np.arange(len(stages), dtype=float)
    x_smooth = np.linspace(0.0, 5.0, 240)
    track_rows = [
        (0, "NANOG",  True),
        (1, "POU5F1", True),
        (2, "MYC",    True),
        (4, "GATA6",  False),
        (5, "HNF1B",  False),
        (6, "HAND2",  False),
    ]

    for gi, tf, is_pluri in track_rows:
        ax_t = fig.add_subplot(gs_e[gi, 0])
        vals = df_hesc[df_hesc["TF_symbol"] == tf].set_index("Stage").loc[stages]["Mean_TargetSet_Expr_ZScore"].to_numpy(float)
        # Shape-preserving PCHIP interpolation: silky wave with zero artificial overshoot
        y_sm = PchipInterpolator(xs, vals)(x_smooth)

        for xv in xs:
            ax_t.axvline(xv, color="#E5E8E8", lw=0.48, ls=":", zorder=0)
        ax_t.axhline(0.0, color="#7F8C8D", lw=0.65, ls="-", zorder=2)

        ax_t.fill_between(x_smooth, 0.0, y_sm, where=(y_sm >= 0.0), interpolate=True,
                          color=NPG_CORAL, alpha=0.76, zorder=3)
        ax_t.fill_between(x_smooth, 0.0, y_sm, where=(y_sm <= 0.0), interpolate=True,
                          color=NPG_NAVY, alpha=0.76, zorder=3)
        ax_t.plot(x_smooth, y_sm, color="#222222", lw=0.90, zorder=4)
        ax_t.scatter(
            xs, vals, s=14,
            color=["#B82E22" if v >= 0 else "#244370" for v in vals],
            edgecolor="white", lw=0.45, zorder=5,
        )

        ax_t.set_xlim(-0.18, 5.18)
        ax_t.set_ylim(-0.78, 0.72)
        ax_t.set_yticks([])
        for sp in ("top", "right", "left"):
            ax_t.spines[sp].set_visible(False)

        if gi != 6:
            ax_t.spines["bottom"].set_visible(False)
            ax_t.set_xticks([])
        else:
            ax_t.spines["bottom"].set_color("#333333")
            ax_t.spines["bottom"].set_linewidth(0.72)
            ax_t.set_xticks(xs)
            ax_t.set_xticklabels(stages, fontsize=6.0, fontweight="bold")
            ax_t.set_xlabel("Differentiation Stage", fontsize=6.8, fontweight="bold")

        ax_t.text(
            -0.28, 0.0, tf, ha="right", va="center",
            fontsize=6.0, fontweight="bold",
            color="#A93226" if is_pluri else "#24527A",
            clip_on=False,
        )

        if gi == 0:
            plabel(ax_t, "e", x=-0.22, y=1.80)
            ax_t.set_title(
                "hESC Target-Set Stage Dynamics",
                fontsize=7.6, fontweight="bold", pad=26,
            )
            leg_e_handles = [
                Patch(facecolor=NPG_CORAL, alpha=0.80, edgecolor="none",
                      label="Active (Z > 0)"),
                Patch(facecolor=NPG_NAVY, alpha=0.80, edgecolor="none",
                      label="Repressed (Z < 0)"),
            ]
            ax_t.legend(
                handles=leg_e_handles, frameon=False, fontsize=5.3, ncol=2,
                loc="upper center", bbox_to_anchor=(0.50, 1.78),
                handlelength=1.0, handletextpad=0.30, columnspacing=1.2,
            )

        if gi == 1:
            ax_t.text(5.36, 0.0, "Pluripotent",
                      ha="center", va="center", rotation=-90,
                      fontsize=5.6, fontweight="bold", color="#A93226", clip_on=False)
        if gi == 5:
            ax_t.text(5.36, 0.0, "Differentiation",
                      ha="center", va="center", rotation=-90,
                      fontsize=5.6, fontweight="bold", color="#24527A", clip_on=False)

    ax_gap = fig.add_subplot(gs_e[3, 0])
    ax_gap.axis("off")
    ax_gap.axhline(0.5, color="#D5D8DC", ls="--", lw=0.75)

    out_dir = OUT_ZH if zh else OUT_EN
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"Fig4_Developmental_GRN_v2.{ext}"), dpi=300)
    plt.close(fig)
    print(f"[Saved] Fig4 v2 Dense3Ring+Sparklines ({lang}) -> {out_dir}")


if __name__ == "__main__":
    os.makedirs(OUT_EN, exist_ok=True)
    build_fig4("en")
