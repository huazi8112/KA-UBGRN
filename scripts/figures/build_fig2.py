# -*- coding: utf-8 -*-
"""Build 180 mm (7.09 in) 1:1 BIB Print-Ready Fig. 2 for KA-UBGRN v2 (EN).

Modern Nature Methods / scIB-Inspired 3x2 Layout (ZERO heavy square heatmaps, ZERO whisker curtains, ZERO zig-zag lines):
  Left Column  = Unseen-TF Cold-Start (7 BEELINE datasets)
  Right Column = Conventional Edge Completion / Transductive (7 BEELINE datasets)
    - Row 1 (a, b): scIB-Style Proportional Bubble Dot-Matrix of Macro-TF-AP (7 methods x 7 datasets)
    - Row 2 (c, d): Horizontal Boxplot + 7-Dataset Swarm Strip of Global AUROC (clean distribution + median)
    - Row 3 (e, f): 4-Method Grouped Bar Chart of Supervised Calibration NLL (with TF-cluster 95% CI)

Output:
  <repo>/figures_reproduced/Fig2_Benchmark_Scalability_v2.{pdf,png}
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = str(ROOT / "results" / "benchmarks")
V2_TAB = BENCH_DIR
SRC_V2 = BENCH_DIR
OUT_ZH = str(ROOT / "figures_reproduced")
OUT_EN = str(ROOT / "figures_reproduced")

PAL = {
    "GRNBoost2": "#B4BDC9",
    "GENIE3":    "#8491B4",
    "CEFCON":    "#E1AF00",
    "GENELink":  "#00A087",
    "scMGATGRN": "#4DBBD5",
    "CSGRN":     "#3C5488",
    "KA-UBGRN":  "#E64B35",
}

DS_ORDER = ["mESC", "mDC", "mHSC-E", "mHSC-GM", "mHSC-L", "hESC", "hHep"]
ROW_ORDER = ["KA-UBGRN", "CSGRN", "scMGATGRN", "GENELink", "CEFCON", "GENIE3", "GRNBoost2"]
SUP_ORDER = ["GENELink", "scMGATGRN", "CSGRN", "KA-UBGRN"]


def set_style(lang="en"):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.72,
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.8,
        "axes.labelsize": 6.7,
        "axes.titlesize": 7.5,
        "legend.fontsize": 5.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plabel(ax, ch, x=-0.16, y=1.06):
    ax.text(x, y, ch, transform=ax.transAxes, fontsize=10.0, fontweight="bold", va="bottom", ha="left", color="#111111")


def norm_method(m):
    s = str(m)
    if "KA-UBGRN" in s or s.startswith("I0"):
        return "KA-UBGRN"
    for k in ROW_ORDER:
        if k.lower() in s.lower():
            return k
    return s


def compute_v2_nll_cluster_ci(n_boot=1000, seed=2026):
    """Load precomputed TF-cluster bootstrap 95% CI for KA-UBGRN NLL."""
    df = pd.read_csv(os.path.join(BENCH_DIR, "FIG2_KA_UBGRN_NLL_TF_CI.csv"))
    return {str(r["dataset"]): (float(r["point"]), float(r["ci_lo"]), float(r["ci_hi"])) for _, r in df.iterrows()}


def draw_bubble_matrix(ax, df_src, metric_col, title, show_ylabels=True):
    """Row 1: Modern Nature Methods scIB-style Proportional Bubble Dot-Matrix."""
    clean_ax(ax)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#CCCCCC")

    mat = np.zeros((len(ROW_ORDER), len(DS_ORDER)), dtype=float)
    for ri, m in enumerate(ROW_ORDER):
        for ci, ds in enumerate(DS_ORDER):
            mat[ri, ci] = float(df_src[(df_src["dataset"] == ds) & (df_src["M"] == m)][metric_col].iloc[0])

    # Subtle rose highlight band behind KA-UBGRN top row
    ax.axhspan(-0.46, 0.46, color="#FDF2F0", zorder=0)

    vmin, vmax = 0.52, 0.80
    cmap_cool = LinearSegmentedColormap.from_list("scib_blue", ["#D6E6F2", "#7FB3D5", "#3C5488", "#1B365D"])

    xs, ys, sizes, cols, ecs, lws = [], [], [], [], [], []
    for ri, m in enumerate(ROW_ORDER):
        for ci, ds in enumerate(DS_ORDER):
            v = mat[ri, ci]
            norm_v = np.clip((v - vmin) / (vmax - vmin), 0.0, 1.0)
            sz = 55 + 225 * (norm_v ** 1.15)
            is_ka = (ri == 0)
            col = PAL["KA-UBGRN"] if is_ka else cmap_cool(0.10 + 0.88 * norm_v)
            xs.append(ci); ys.append(ri); sizes.append(sz); cols.append(col)
            ecs.append("#222222" if is_ka else "white")
            lws.append(0.75 if is_ka else 0.45)

    ax.grid(True, ls=":", color="#E2E6EA", lw=0.65, zorder=1)
    ax.scatter(xs, ys, s=sizes, c=cols, edgecolors=ecs, linewidths=lws, alpha=0.95, zorder=3)

    # Crisp 2-decimal score inside bubbles (3-decimal for KA-UBGRN top row)
    for ri in range(len(ROW_ORDER)):
        for ci in range(len(DS_ORDER)):
            v = mat[ri, ci]
            is_ka = (ri == 0)
            txt = f"{v:.2f}" if not is_ka else f"{v:.2f}"
            txt_col = "white" if (is_ka or v >= 0.67) else "#1A252F"
            ax.text(ci, ri, txt, ha="center", va="center",
                    fontsize=4.7 if is_ka else 4.35,
                    fontweight="bold" if is_ka else "normal",
                    color=txt_col, zorder=5)

    ax.set_xticks(np.arange(len(DS_ORDER)))
    ax.set_xticklabels(DS_ORDER, fontsize=5.6, rotation=24, ha="right")
    ax.set_yticks(np.arange(len(ROW_ORDER)))
    if show_ylabels:
        ax.set_yticklabels(ROW_ORDER, fontsize=5.9)
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.get_yticklabels()[0].set_color(PAL["KA-UBGRN"])
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.55, len(DS_ORDER) - 0.45)
    ax.set_ylim(len(ROW_ORDER) - 0.45, -0.55)
    ax.set_title(title, fontsize=7.5, fontweight="bold", pad=6)


def draw_horiz_box_swarm(ax, df_src, metric_col, title, xlabel, xlim, xticks, show_ylabels=True):
    """Row 2: Clean Horizontal Boxplot + 7-Dataset Swarm Strip (zero zig-zag clutter!)."""
    clean_ax(ax)
    rng = np.random.RandomState(2026)

    ax.axhspan(-0.44, 0.44, color="#FDF2F0", zorder=0)
    data_rows = []
    for m in ROW_ORDER:
        vals = [float(df_src[(df_src["dataset"] == ds) & (df_src["M"] == m)][metric_col].iloc[0]) for ds in DS_ORDER]
        data_rows.append(vals)

    bp = ax.boxplot(
        data_rows, positions=np.arange(len(ROW_ORDER)), vert=False, widths=0.52,
        patch_artist=True, showfliers=False, zorder=2,
        whiskerprops=dict(color="#666666", lw=0.75),
        capprops=dict(color="#666666", lw=0.75),
        medianprops=dict(color="#111111", lw=1.25),
    )
    for ri, (box, m) in enumerate(zip(bp["boxes"], ROW_ORDER)):
        box.set_facecolor(PAL[m])
        box.set_alpha(0.32 if ri > 0 else 0.42)
        box.set_edgecolor(PAL[m])
        box.set_linewidth(0.95)

    for ri, (vals, m) in enumerate(zip(data_rows, ROW_ORDER)):
        is_ka = (ri == 0)
        jit = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(
            vals, np.full(len(vals), ri) + jit,
            s=22 if is_ka else 13, color=PAL[m],
            edgecolor="#222222" if is_ka else "white",
            lw=0.5 if is_ka else 0.35, alpha=0.95, zorder=4,
        )

    ax.set_yticks(np.arange(len(ROW_ORDER)))
    if show_ylabels:
        ax.set_yticklabels(ROW_ORDER, fontsize=5.9)
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.get_yticklabels()[0].set_color(PAL["KA-UBGRN"])
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(ROW_ORDER) - 0.45, -0.55)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_xlabel(xlabel, fontsize=6.5, fontweight="bold")
    ax.set_title(title, fontsize=7.5, fontweight="bold", pad=6)
    ax.grid(axis="x", ls=":", alpha=0.45, zorder=0)


def draw_nll_bar_panel(ax, df_ci, title, ylabel, v2_override=None):
    """Row 3: Clean 4-Method Supervised Calibration NLL Grouped Bars with 95% CI."""
    clean_ax(ax)
    xd = np.arange(len(DS_ORDER))
    w = 0.185
    for si, m in enumerate(SUP_ORDER):
        vals, elo, ehi = [], [], []
        for ds in DS_ORDER:
            if m == "KA-UBGRN" and v2_override is not None:
                v, lo, hi = v2_override[ds]
            else:
                r = df_ci[(df_ci["dataset"] == ds) & (df_ci["M"] == m)].iloc[0]
                v, lo, hi = float(r["nll"]), float(r["nll_lo"]), float(r["nll_hi"])
            vals.append(v)
            elo.append(max(0.0, v - lo))
            ehi.append(max(0.0, hi - v))
        pos = xd + (si - 1.5) * w
        ax.bar(
            pos, vals, width=w * 0.90, color=PAL[m], edgecolor="white", lw=0.35,
            yerr=[elo, ehi], capsize=1.25,
            error_kw={"elinewidth": 0.56, "ecolor": "#333333"},
            label=m, alpha=0.95, zorder=3,
        )

    ax.set_xticks(xd)
    ax.set_xticklabels(DS_ORDER, fontsize=5.6, rotation=24, ha="right")
    ax.set_xlim(-0.50, len(DS_ORDER) - 0.50)
    ax.set_ylim(0.0, 0.96)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel(ylabel, fontsize=6.6, fontweight="bold")
    ax.set_title(title, fontsize=7.5, fontweight="bold", pad=22)
    ax.grid(axis="y", ls=":", alpha=0.42, zorder=0)
    leg = ax.legend(frameon=False, fontsize=5.0, ncol=4, loc="upper center",
                    bbox_to_anchor=(0.48, 1.13), handlelength=0.9, handletextpad=0.22, columnspacing=0.45)
    leg.get_texts()[-1].set_color(PAL["KA-UBGRN"])
    leg.get_texts()[-1].set_fontweight("bold")


def build_fig2(lang="zh", v2_nll_ci=None):
    set_style(lang)
    zh = (lang == "zh")

    df_cs = pd.read_csv(os.path.join(V2_TAB, "V2_Table2_ColdStart_External_Summary.csv"))
    df_tr = pd.read_csv(os.path.join(SRC_V2, "EXT_BENCH_MASTER_transductive.csv"))
    df_ci_cs = pd.read_csv(os.path.join(BENCH_DIR, "FIG2_TF_CLUSTER_CI_coldstart.csv"))
    df_ci_tr = pd.read_csv(os.path.join(BENCH_DIR, "FIG2_TF_CLUSTER_CI_transductive.csv"))

    for d in (df_cs, df_tr, df_ci_cs, df_ci_tr):
        d["M"] = d["method"].map(norm_method)

    fig = plt.figure(figsize=(7.09, 8.60), dpi=300)
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.05, 0.98, 1.00],
                  hspace=0.42, wspace=0.16,
                  left=0.120, right=0.975, top=0.945, bottom=0.068)

    # ---- Row 1: scIB-style Bubble Dot-Matrix (Macro-TF-AP) ----
    ax_a = fig.add_subplot(gs[0, 0])
    plabel(ax_a, "a", x=-0.24, y=1.05)
    draw_bubble_matrix(ax_a, df_cs, "macro_tf_ap",
                       "Unseen-TF Macro-TF-AP", show_ylabels=True)

    ax_b = fig.add_subplot(gs[0, 1])
    plabel(ax_b, "b", x=-0.06, y=1.05)
    draw_bubble_matrix(ax_b, df_tr, "macro_tf_ap",
                       "Completion Macro-TF-AP", show_ylabels=False)

    # ---- Row 2: Horizontal Boxplot + 7-Dataset Swarm Strip (Global AUROC) ----
    ax_c = fig.add_subplot(gs[1, 0])
    plabel(ax_c, "c", x=-0.24, y=1.05)
    draw_horiz_box_swarm(
        ax_c, df_cs, "auroc",
        "Unseen-TF Global AUROC",
        "", (0.40, 0.95), [0.4, 0.5, 0.6, 0.7, 0.8, 0.9], show_ylabels=True,
    )

    ax_d = fig.add_subplot(gs[1, 1])
    plabel(ax_d, "d", x=-0.06, y=1.05)
    draw_horiz_box_swarm(
        ax_d, df_tr, "auroc",
        "Completion Global AUROC",
        "", (0.40, 0.95), [0.4, 0.5, 0.6, 0.7, 0.8, 0.9], show_ylabels=False,
    )

    # ---- Row 3: 4-Method Grouped Bars with 95% CI (Supervised Calibration NLL) ----
    ax_e = fig.add_subplot(gs[2, 0])
    plabel(ax_e, "e", x=-0.24, y=1.12)
    draw_nll_bar_panel(
        ax_e, df_ci_cs,
        "Unseen-TF Calibration",
        "Binary NLL", v2_override=v2_nll_ci,
    )

    ax_f = fig.add_subplot(gs[2, 1])
    plabel(ax_f, "f", x=-0.06, y=1.12)
    draw_nll_bar_panel(
        ax_f, df_ci_tr,
        "Completion Calibration",
        "", v2_override=None,
    )

    out_dir = OUT_ZH if zh else OUT_EN
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"Fig2_Benchmark_Scalability_v2.{ext}"), dpi=300)
    plt.close(fig)
    print(f"[Saved] Fig2 v2 3x2 scIB+Box+Bar ({lang}) -> {out_dir}")


if __name__ == "__main__":
    ci = compute_v2_nll_cluster_ci()
    os.makedirs(OUT_EN, exist_ok=True)
    build_fig2("en", ci)
