# -*- coding: utf-8 -*-
"""Build 180 mm (7.09 in) 1:1 BIB Print-Ready Fig. 3 for KA-UBGRN v2 (EN).

Clean 3x2 (6-Panel) Mechanism, External-Baseline Robustness & Scalability Layout:
  - Panel a (Row 1, Left):  1D-KAN Univariate Response Functions (mESC & hHep, Prior-Hit vs. Prior-Miss)
  - Panel b (Row 1, Right): 1D-KAN vs. MLP Cross-Seed Stability (5-seed MAP std x10^-3, 0.00 on 7/7)
  - Panel c (Row 2, Left):  HillSDE Expression Dropout Robustness vs. External Baselines (11% -> 73% zeros)
  - Panel d (Row 2, Right): mESC Expression Dropout Robustness vs. External Baselines (7% -> 72% zeros)
  - Panel e (Row 3, Left):  mHSC-E (TFs+1000) Accuracy vs. Runtime vs. 6 External Baselines (8.5x faster)
  - Panel f (Row 3, Right): hHep (TFs+1000) Accuracy vs. Runtime vs. 6 External Baselines (6.5x faster)

Output:
  <repo>/figures_reproduced/Fig3_Mechanism_Robustness_v2.{pdf,png}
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
ROB_TAB = str(ROOT / "results" / "robustness_and_scalability")
KAN_DIAG = str(ROOT / "results" / "ablations_and_kan")
SRC_V2 = ROB_TAB
OUT_ZH = str(ROOT / "figures_reproduced")
OUT_EN = str(ROOT / "figures_reproduced")

PAL = {
    "GRNBoost2": "#A8B2C1",
    "GENIE3":    "#8491B4",
    "CEFCON":    "#E1AF00",
    "GENELink":  "#00A087",
    "scMGATGRN": "#4DBBD5",
    "CSGRN":     "#3C5488",
    "KA-UBGRN":  "#E64B35",
}


def set_style(lang="en"):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.72,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "axes.labelsize": 6.8,
        "axes.titlesize": 7.6,
        "legend.fontsize": 5.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plabel(ax, ch, x=-0.18, y=1.08):
    ax.text(x, y, ch, transform=ax.transAxes, fontsize=10.0, fontweight="bold", va="bottom", ha="left", color="#111111")


def norm_method(m):
    s = str(m)
    if "KA-UBGRN" in s:
        return "KA-UBGRN"
    for k in PAL:
        if k.lower() in s.lower():
            return k
    return s


def draw_dropout_panel(ax, df_drop_v2, df_drop_ext, ds_name, title, ylim, zh=False):
    clean_ax(ax)
    d_v2 = df_drop_v2[(df_drop_v2["subgroup"] == "all_TF") & (df_drop_v2["dataset"] == ds_name)]
    d_ext = df_drop_ext[(df_drop_ext["subgroup"] == "all_TF") & (df_drop_ext["dataset"] == ds_name)]

    s_ka = d_v2[d_v2["method"].str.contains("KA-UBGRN")].sort_values("total_zero_fraction")
    s_i1 = d_v2[d_v2["method"].str.contains("Branch1")].sort_values("total_zero_fraction")
    s_cs = d_ext[d_ext["method"].str.contains("CSGRN")].sort_values("total_zero_fraction")
    s_gb = d_ext[d_ext["method"].str.contains("GRNBoost2")].sort_values("total_zero_fraction")
    s_cf = d_ext[d_ext["method"].str.contains("CEFCON")].sort_values("total_zero_fraction")

    ax.plot(s_ka["total_zero_fraction"] * 100.0, s_ka["macro_tf_ap"], color=PAL["KA-UBGRN"], ls="-", lw=1.95,
            marker="o", ms=4.8, mec="white", mew=0.5, label="KA-UBGRN", zorder=5)
    ax.plot(s_i1["total_zero_fraction"] * 100.0, s_i1["macro_tf_ap"], color=PAL["KA-UBGRN"], ls="--", lw=1.15,
            marker="o", mfc="white", ms=3.9, label="Expr. Only", zorder=4)
    ax.plot(s_cs["total_zero_fraction"] * 100.0, s_cs["macro_tf_ap"], color=PAL["CSGRN"], ls="-", lw=1.40,
            marker="s", ms=4.1, label="CSGRN", zorder=3)
    ax.plot(s_gb["total_zero_fraction"] * 100.0, s_gb["macro_tf_ap"], color=PAL["GENIE3"], ls="-", lw=1.30,
            marker="^", ms=4.1, label="GRNBoost2", zorder=3)
    ax.plot(s_cf["total_zero_fraction"] * 100.0, s_cf["macro_tf_ap"], color=PAL["CEFCON"], ls="-", lw=1.30,
            marker="D", ms=3.9, label="CEFCON", zorder=3)

    ax.set_ylim(*ylim)
    ax.set_xlabel("Total Zero Fraction (%)", fontsize=6.8, fontweight="bold")
    ax.set_ylabel("Macro-TF-AP", fontsize=6.8, fontweight="bold")
    ax.set_title(title, fontsize=7.6, fontweight="bold", pad=26)
    ax.grid(True, ls=":", alpha=0.40)
    leg = ax.legend(frameon=False, fontsize=5.1, ncol=3, loc="upper center",
                    bbox_to_anchor=(0.50, 1.18), handletextpad=0.22, columnspacing=0.55)
    for t in leg.get_texts():
        if t.get_text() == "KA-UBGRN":
            t.set_color(PAL["KA-UBGRN"])
            t.set_fontweight("bold")


def draw_scalability_scatter(ax, df_sub, ds_title, speedup_txt, label_offsets, badge_xy, zh=False):
    clean_ax(ax)
    ax.axvspan(10, 100, color="#FDF2F0", alpha=0.55, zorder=0)

    meths = ["GRNBoost2", "GENIE3", "CEFCON", "GENELink", "scMGATGRN", "CSGRN", "KA-UBGRN"]
    markers = {
        "GRNBoost2": "^",
        "GENIE3":    "v",
        "CEFCON":    "D",
        "GENELink":  "P",
        "scMGATGRN": "s",
        "CSGRN":     "o",
        "KA-UBGRN":  "*",
    }

    pts = {}
    for m in meths:
        row = df_sub[df_sub["M"] == m].iloc[0]
        x, y = float(row["total_wall_sec"]), float(row["auroc"])
        pts[m] = (x, y)
        is_ka = (m == "KA-UBGRN")
        ax.scatter(
            x, y,
            s=115 if is_ka else 38,
            marker=markers[m],
            color=PAL[m],
            edgecolor="#222222" if is_ka else "white",
            linewidth=0.65 if is_ka else 0.45,
            zorder=6 if is_ka else 4,
        )
        dx, dy, ha, va = label_offsets[m]
        txt = f"{m} ({y:.3f})" if is_ka else m
        ax.annotate(
            txt, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=5.6 if is_ka else 5.2,
            fontweight="bold" if is_ka else "normal",
            color=PAL["KA-UBGRN"] if is_ka else "#2C3E50",
            ha=ha, va=va, zorder=7,
        )

    x_cs, y_cs = pts["CSGRN"]
    x_ka, y_ka = pts["KA-UBGRN"]
    ax.annotate(
        "", xy=(x_ka * 1.18, y_ka - 0.005), xytext=(x_cs * 0.86, y_cs + 0.003),
        arrowprops=dict(arrowstyle="->", color=PAL["KA-UBGRN"], lw=1.0, ls="--", connectionstyle="arc3,rad=0.14"),
        zorder=5,
    )
    ax.text(badge_xy[0], badge_xy[1], speedup_txt, ha="center", va="center", fontsize=5.5,
            fontweight="bold", color=PAL["KA-UBGRN"],
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=PAL["KA-UBGRN"], lw=0.55, alpha=0.92),
            zorder=7)

    ax.set_xscale("log")
    ax.set_xlim(10, 2200)
    ax.set_xticks([15, 50, 100, 300, 1000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("5-Fold Wall Time (s)", fontsize=6.8, fontweight="bold")
    ax.set_ylabel("Global AUROC", fontsize=6.8, fontweight="bold")
    ax.set_title(ds_title, fontsize=7.6, fontweight="bold", pad=8)
    ax.grid(True, which="major", ls=":", alpha=0.40, zorder=0)


def build_fig3(lang="zh"):
    set_style(lang)
    zh = (lang == "zh")

    df_sp = pd.read_csv(os.path.join(KAN_DIAG, "V2_1DKAN_Spline_Curves_7DS.csv"))
    df_e2e5 = pd.read_csv(os.path.join(KAN_DIAG, "V2_Fig3a_4DS_5Seed_Backbones.csv"))
    df_hill_drop = pd.read_csv(os.path.join(ROB_TAB, "V2_HillSDE_Dropout_External.csv"))
    df_drop_v2 = pd.read_csv(os.path.join(ROB_TAB, "V2_Dropout_Robustness_Curve.csv"))
    df_drop_ext = pd.read_csv(os.path.join(SRC_V2, "SUPP_DROPOUT_ROBUSTNESS_CURVE.csv"))
    df_scal = pd.read_csv(os.path.join(ROB_TAB, "V2_Scalability_TFs1000_Bench.csv"))
    df_scal["M"] = df_scal["method"].map(norm_method)

    fig = plt.figure(figsize=(7.09, 8.70), dpi=300)
    outer = GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.05, 1.02],
                     hspace=0.46, wspace=0.28,
                     left=0.095, right=0.965, top=0.945, bottom=0.058)

    # =========================================================================
    # Panel a (Row 1, Left): Expression Backbone Architecture Comparison (5-Seed Mean +/- SD)
    # =========================================================================
    ax_a = fig.add_subplot(outer[0, 0])
    clean_ax(ax_a)
    plabel(ax_a, "a", x=-0.19, y=1.08)

    act_ds = ["mESC", "mDC", "hESC", "hHep"]
    seed_cols = ["map_s6", "map_s7", "map_s8", "map_s9", "map_s10"]

    def _arm_stats(arm_key):
        sub = df_e2e5[df_e2e5["arm"] == arm_key].set_index("dataset").loc[act_ds]
        means = list(sub["seed_map_mean"].to_numpy())
        stds  = list(sub["seed_map_std"].to_numpy())
        per_seed_4ds = sub[seed_cols].mean(axis=0).to_numpy()
        means.append(float(np.mean(per_seed_4ds)))
        stds.append(float(np.std(per_seed_4ds, ddof=1)))
        return means, stds

    v_full, e_full = _arm_stats("E2E_KA_UBGRN_Full")
    v_mlp,  e_mlp  = _arm_stats("E2E_wo_KANBackbone_Matched2LMLP")
    v_2kan, e_2kan = _arm_stats("E2E_wo_KANBackbone_Pure2LKAN")

    x_lbls = act_ds + (["4-DS\nMean"])
    xa = np.arange(len(x_lbls), dtype=float)
    xa[-1] += 0.20  # gentle visual gap before mean
    bw = 0.25
    err_kw = dict(ecolor="#222222", elinewidth=0.78, capsize=2.0, capthick=0.78, zorder=6)

    ax_a.axvline(3.60, color="#CCCCCC", ls="--", lw=0.75, zorder=1)
    ax_a.bar(xa - bw, v_full, yerr=e_full, error_kw=err_kw, width=bw, color=PAL["KA-UBGRN"], edgecolor="white", lw=0.45,
             label="KA-UBGRN", zorder=4)
    ax_a.bar(xa,      v_mlp,  yerr=e_mlp,  error_kw=err_kw, width=bw, color=PAL["CSGRN"],    edgecolor="white", lw=0.45,
             label="MLP-Backbone", zorder=3)
    ax_a.bar(xa + bw, v_2kan, yerr=e_2kan, error_kw=err_kw, width=bw, color=PAL["GENIE3"],   edgecolor="white", lw=0.45,
             label="2L-KAN", zorder=3)

    for i in range(len(xa)):
        ax_a.text(xa[i] - bw, v_full[i] + e_full[i] + 0.0022, f"{v_full[i]:.3f}",
                  ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=PAL["KA-UBGRN"])

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(x_lbls, fontsize=5.8)
    ax_a.set_ylim(0.715, 0.815)
    ax_a.set_yticks([0.72, 0.74, 0.76, 0.78, 0.80])
    ax_a.set_ylabel("Macro-TF-AP", fontsize=6.8, fontweight="bold")
    ax_a.set_title("Expression Backbone Comparison",
                   fontsize=7.6, fontweight="bold", pad=8)
    ax_a.grid(axis="y", ls=":", alpha=0.42, zorder=0)
    leg_a = ax_a.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD",
                        fontsize=5.2, ncol=3, loc="upper left", handlelength=1.1, columnspacing=0.55)
    for t in leg_a.get_texts():
        if t.get_text() == "KA-UBGRN":
            t.set_color(PAL["KA-UBGRN"])
            t.set_fontweight("bold")

    # =========================================================================
    # Panel b (Row 1, Right): 1D-KAN Univariate Response Functions (Fusion Head)
    # =========================================================================
    ax_b = fig.add_subplot(outer[0, 1])
    clean_ax(ax_b)
    plabel(ax_b, "b", x=-0.18, y=1.08)

    ax_b.axhline(0.0, color="#999999", ls=":", lw=0.8, zorder=1)
    curve_specs = [
        ("mESC", "phi_act", PAL["KA-UBGRN"], "-",  "mESC Prior-Hit"),
        ("mESC", "phi_abs", PAL["CSGRN"],    "-",  "mESC Prior-Miss"),
        ("hHep", "phi_act", PAL["CEFCON"],   "--", "hHep Prior-Hit"),
        ("hHep", "phi_abs", PAL["GENELink"], "--", "hHep Prior-Miss"),
    ]
    for ds_k, c_k, col, ls, lbl in curve_specs:
        sub = df_sp[(df_sp["dataset"] == ds_k) & (df_sp["curve"] == c_k)].sort_values("x")
        if sub.empty:
            continue
        x = sub["x"].to_numpy()
        ax_b.plot(x, sub["mean"].to_numpy(), color=col, ls=ls, lw=1.85, label=lbl, zorder=4)
        ax_b.fill_between(x, sub["q025"].to_numpy(), sub["q975"].to_numpy(), color=col, alpha=0.045, zorder=2)

    ax_b.set_ylim(-0.78, 0.80)
    ax_b.set_xlabel("Expression Correlation R", fontsize=6.8, fontweight="bold")
    ax_b.set_ylabel("1D-KAN Logit Response", fontsize=6.8, fontweight="bold")
    ax_b.set_title("1D-KAN Fusion Spline Responses",
                   fontsize=7.6, fontweight="bold", pad=8)
    ax_b.grid(True, ls=":", alpha=0.40)
    ax_b.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD",
                fontsize=5.2, ncol=2, loc="upper left", handlelength=1.4, columnspacing=0.65)

    # =========================================================================
    # Panel c (Row 2, Left): HillSDE Expression Dropout Robustness vs. External Baselines
    # =========================================================================
    ax_c = fig.add_subplot(outer[1, 0])
    clean_ax(ax_c)
    plabel(ax_c, "c", x=-0.19, y=1.14)

    for m_key, col, ls, lw, mk, ms, mfc, z, lbl in [
        ("KA-UBGRN",        PAL["KA-UBGRN"], "-",  1.95, "o", 4.8, PAL["KA-UBGRN"], 5, "KA-UBGRN"),
        ("Expression Only", PAL["KA-UBGRN"], "--", 1.15, "o", 3.9, "white",         4, "Expr. Only"),
        ("CSGRN",           PAL["CSGRN"],    "-",  1.40, "s", 4.1, PAL["CSGRN"],    3, "CSGRN"),
        ("GRNBoost2",       PAL["GENIE3"],   "-",  1.30, "^", 4.1, PAL["GENIE3"],   3, "GRNBoost2"),
        ("CEFCON",          PAL["CEFCON"],   "-",  1.30, "D", 3.9, PAL["CEFCON"],   3, "CEFCON"),
    ]:
        sub = df_hill_drop[df_hill_drop["method"] == m_key].sort_values("total_zero_fraction")
        ax_c.plot(
            sub["total_zero_fraction"] * 100.0, sub["macro_tf_ap"],
            color=col, ls=ls, lw=lw, marker=mk, ms=ms, mfc=mfc,
            mec="white" if m_key == "KA-UBGRN" else col,
            mew=0.5 if m_key == "KA-UBGRN" else 0.7,
            label=lbl, zorder=z,
        )

    ax_c.set_ylim(0.50, 0.84)
    ax_c.set_yticks([0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80])
    ax_c.set_xlabel("Total Zero Fraction (%)", fontsize=6.8, fontweight="bold")
    ax_c.set_ylabel("Macro-TF-AP", fontsize=6.8, fontweight="bold")
    ax_c.set_title("HillSDE Dropout Robustness",
                   fontsize=7.6, fontweight="bold", pad=26)
    ax_c.grid(True, ls=":", alpha=0.40)
    leg_c = ax_c.legend(frameon=False, fontsize=5.1, ncol=3, loc="upper center",
                        bbox_to_anchor=(0.50, 1.18), handletextpad=0.22, columnspacing=0.55)
    for t in leg_c.get_texts():
        if t.get_text() == "KA-UBGRN":
            t.set_color(PAL["KA-UBGRN"])
            t.set_fontweight("bold")

    # =========================================================================
    # Panel d (Row 2, Right): mESC Expression Dropout Robustness vs. External Baselines
    # =========================================================================
    ax_d = fig.add_subplot(outer[1, 1])
    plabel(ax_d, "d", x=-0.18, y=1.14)
    draw_dropout_panel(
        ax_d, df_drop_v2, df_drop_ext, "mESC",
        "mESC Dropout Robustness",
        ylim=(0.56, 0.80), zh=zh,
    )

    # =========================================================================
    # Panel e (Row 3, Left): mHSC-E (TFs+1000) Accuracy vs. Runtime Scalability
    # =========================================================================
    ax_e = fig.add_subplot(outer[2, 0])
    plabel(ax_e, "e", x=-0.19, y=1.08)
    df_e = df_scal[df_scal["dataset"].str.startswith("mHSC-E")]
    offsets_e = {
        "KA-UBGRN":  (0,   9,  "center", "bottom"),
        "CSGRN":     (6,   3,  "left",   "bottom"),
        "scMGATGRN": (6,  -1,  "left",   "center"),
        "GENELink":  (5,  -8,  "left",   "top"),
        "GRNBoost2": (0,   7,  "center", "bottom"),
        "CEFCON":    (-5, -8,  "right",  "top"),
        "GENIE3":    (-6,  6,  "right",  "bottom"),
    }
    draw_scalability_scatter(
        ax_e, df_e, "mHSC-E (TFs+1000)",
        "8.5× faster",
        offsets_e, badge_xy=(185, 0.695), zh=zh,
    )
    ax_e.set_ylim(0.51, 0.790)

    # =========================================================================
    # Panel f (Row 3, Right): hHep (TFs+1000) Accuracy vs. Runtime Scalability
    # =========================================================================
    ax_f = fig.add_subplot(outer[2, 1])
    plabel(ax_f, "f", x=-0.18, y=1.08)
    df_f = df_scal[df_scal["dataset"].str.startswith("hHep")]
    offsets_f = {
        "KA-UBGRN":  (0,   9,  "center", "bottom"),
        "CSGRN":     (6,   3,  "left",   "bottom"),
        "scMGATGRN": (6,  -1,  "left",   "center"),
        "GENELink":  (0,  -9,  "center", "top"),
        "GRNBoost2": (4,   7,  "left",   "bottom"),
        "GENIE3":    (-5,  7,  "right",  "bottom"),
        "CEFCON":    (0,  -9,  "center", "top"),
    }
    draw_scalability_scatter(
        ax_f, df_f, "hHep (TFs+1000)",
        "6.5× faster",
        offsets_f, badge_xy=(380, 0.852), zh=zh,
    )
    ax_f.set_ylim(0.47, 0.885)

    out_dir = OUT_ZH if zh else OUT_EN
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"Fig3_Mechanism_Robustness_v2.{ext}"), dpi=300)
    plt.close(fig)
    print(f"[Saved] Fig3 v2 3x2 ExtRobust ({lang}) -> {out_dir}")


if __name__ == "__main__":
    os.makedirs(OUT_EN, exist_ok=True)
    build_fig3("en")
