"""Number-of-trees curve of the locked HistGB in nested cross-validation (paper figure, offline phase).

Source: offline/opssat_study/results/offline_campaigns/histgb_trees_curve/trees_curve.csv, written by
offline/OPS_SAT_HistGB_TreesCurve/trees_curve_cv.py (training partition only; staged predictions of the locked
configuration refitted in each outer and inner fold; reproduces the study's 300-tree predictions exactly).

Writes figures/output/offline/trees_curve.pdf and figures/source_data/trees_curve_cv.csv.

  python/.venv/bin/python figures/scripts/make_trees_curve_figure.py
"""
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "offline/opssat_study/results/offline_campaigns/histgb_trees_curve/trees_curve.csv"
OUT = ROOT / "figures/output/offline/trees_curve.pdf"
F1_C, PR_C, CMP_C = "#1F4E79", "#B23A3A", "black"


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 7.6, "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black", "axes.linewidth": 0.8,
        "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"})


def main():
    style()
    d = pd.read_csv(SRC)
    d.to_csv(ROOT / "figures/source_data/trees_curve_cv.csv", index=False)
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    m = d.trees
    ax.fill_between(m, d.f1_nested_mean - d.f1_nested_sd, d.f1_nested_mean + d.f1_nested_sd, color=F1_C,
                    alpha=0.13, lw=0)
    ax.plot(m, d.f1_nested_mean, color=F1_C, lw=1.4, label=r"F1 (nested $\theta$)")
    ax.plot(m, d.pr_auc_mean, color=PR_C, lw=1.4, ls="-.", label="PR-AUC")
    ax.set_xlim(0, 305)
    ax.set_ylim(0.85, 1.0)
    ax.set_xlabel("Number of trees $M$")
    ax.set_ylabel("Cross-validated score")
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_axisbelow(True)
    for M in (100, 300):
        r = d[d.trees == M].iloc[0]
        ax.plot([M], [r.f1_nested_mean], "o", color=F1_C, ms=4)
        ax.plot([M], [r.pr_auc_mean], "o", color=PR_C, ms=4)
    r100, r300 = d[d.trees == 100].iloc[0], d[d.trees == 300].iloc[0]
    ax.annotate(f"{r100.f1_nested_mean:.3f}", (100, r100.f1_nested_mean), xytext=(100, 0.947), fontsize=7.5,
                ha="center", va="bottom", arrowprops=dict(arrowstyle="-", lw=0.5))
    ax.annotate(f"{r300.f1_nested_mean:.3f}", (300, r300.f1_nested_mean), xytext=(281, 0.957), fontsize=7.5,
                ha="center", va="bottom", arrowprops=dict(arrowstyle="-", lw=0.5))
    ax.annotate(f"{r100.pr_auc_mean:.3f}", (100, r100.pr_auc_mean), xytext=(92, 0.988), fontsize=7.5,
                ha="center")
    ax.annotate(f"{r300.pr_auc_mean:.3f}", (300, r300.pr_auc_mean), xytext=(282, 0.988), fontsize=7.5,
                ha="center")
    ax2 = ax.twinx()
    ax2.plot(m, d.comparisons_per_segment, color=CMP_C, lw=1.0, ls=":", label="comparisons per segment")
    ax2.set_ylim(0, 1500)
    ax2.set_ylabel("Comparisons per segment")
    ax2.tick_params(labelsize=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, framealpha=0.95, edgecolor="none",
              handlelength=2.0, borderpad=0.3, labelspacing=0.25)
    fig.subplots_adjust(left=0.15, right=0.85, top=0.97, bottom=0.17)
    fig.savefig(OUT, format="pdf")
    plt.close(fig)
    print("SAVED", OUT)


if __name__ == "__main__":
    main()
