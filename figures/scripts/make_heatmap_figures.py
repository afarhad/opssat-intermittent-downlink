"""Two heat maps for the offline results (paper figures; stored results only, nothing is trained or re-scored).

  (1) Test F1 per channel and model, from figures/source_data/per_channel_test.csv (the data of the per-channel bar
      figure): re-implemented FCNN and OpsSatNet (five-seed means, theta = 0.5) and the proposed HistGB
      (theta = 0.45). CADC0884 has no test anomaly and is omitted.
  (2) Cross-validated F1 of the 144 HistGB configurations over max. leaves x min. samples per leaf, from
      offline/opssat_study/results/offline_campaigns/histgb_study/cv/summary.csv (rule nested_theta):
      (a) at the selected tree budget (0.07, 300 trees), balanced class weights and 101 inputs;
      (b) mean over the 16 combinations of tree budget, class weight and input set.

Writes figures/output/offline/per_channel_heatmap.pdf, figures/output/offline/hyperparameter_heatmap.pdf and
figures/source_data/hyperparameter_grid_cv.csv.

  python/.venv/bin/python figures/scripts/make_heatmap_figures.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "figures/source_data"
OUT = ROOT / "figures/output/offline"
CV = ROOT / "offline/opssat_study/results/offline_campaigns/histgb_study/cv/summary.csv"
ORDER = ["CADC0872", "CADC0873", "CADC0874", "CADC0886", "CADC0888", "CADC0890", "CADC0892", "CADC0894"]
MODELS = [("FCNN, 18 statistics", "FCNN\n(18 stat.)"), ("OpsSatNet, raw signal", "OpsSatNet\n(raw)"),
          ("HistGB (proposed)", "HistGB\n(proposed)")]
CMAP = plt.get_cmap("Blues")
PATTERN = re.compile(r"HGB_F(\d+)_lr([\d.]+)_it(\d+)_L(\d+)_m(\d+)_(\w+)$")


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black",
        "ytick.color": "black", "axes.edgecolor": "black", "pdf.fonttype": 42, "figure.facecolor": "white",
        "savefig.facecolor": "white"})


def annotate(ax, m, vmin, vmax, fmt="{:.3f}", bold=None, size=8):
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            dark = (v - vmin) / (vmax - vmin) > 0.55
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=size,
                    color="white" if dark else "black",
                    fontweight="bold" if (bold is not None and bold[i, j]) else "normal")


def per_channel():
    d = pd.read_csv(SRC / "per_channel_test.csv")
    n_anom = d.drop_duplicates("channel").set_index("channel").n_anomalies
    m = np.array([[d[(d.model == k) & (d.channel == c)].f1.iloc[0] for k, _ in MODELS] for c in ORDER])
    best = np.isclose(m, m.max(axis=1, keepdims=True), atol=5e-4)
    vmin, vmax = 0.6, 1.0
    fig, ax = plt.subplots(figsize=(3.5, 2.75))
    im = ax.imshow(m, cmap=CMAP, vmin=vmin, vmax=vmax, aspect="auto")
    annotate(ax, m, vmin, vmax, bold=best)
    ax.set_xticks(range(3), [lab for _, lab in MODELS])
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_yticks(range(len(ORDER)), [f"{c} ({n_anom[c]})" for c in ORDER])
    ax.tick_params(axis="y", length=0)
    ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ORDER), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    ax.axhline(2.5, color="black", lw=0.9)
    for s in ax.spines.values():
        s.set_visible(False)
    tr = blended_transform_factory(fig.transFigure, ax.transAxes)
    for lab, y in (("magnetometers", 1 - 1.5 / 8), ("photodiodes", 1 - 5.5 / 8)):
        fig.text(0.035, y, lab, transform=tr, rotation=90, ha="center", va="center", fontsize=7.5,
                 style="italic")
    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03, ticks=[0.6, 0.7, 0.8, 0.9, 1.0])
    cb.set_label("Test F1", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    cb.outline.set_linewidth(0.6)
    fig.subplots_adjust(left=0.33, right=0.86, top=0.86, bottom=0.03)
    fig.savefig(OUT / "per_channel_heatmap.pdf", format="pdf")
    plt.close(fig)
    print("SAVED per_channel_heatmap.pdf")


def hyperparameters():
    d = pd.read_csv(CV)
    rows = []
    for _, r in d[d.rule == "nested_theta"].iterrows():
        g = PATTERN.match(r.model)
        if g:
            f, lr, it, leaves, msl, cw = g.groups()
            rows.append(dict(inputs=int(f), learning_rate=float(lr), trees=int(it), max_leaves=int(leaves),
                             min_samples_leaf=int(msl), class_weight=cw, cv_f1_mean=r.f1_mean,
                             cv_pr_auc_mean=r.pr_auc_mean))
    t = pd.DataFrame(rows)
    assert len(t) == 144, len(t)
    t.to_csv(SRC / "hyperparameter_grid_cv.csv", index=False)
    leaves, msl = [7, 15, 31], [5, 14, 30]
    sel = t[(t.inputs == 101) & (t.learning_rate == 0.07) & (t.trees == 300) & (t.class_weight == "bal")]
    a = sel.pivot_table(index="max_leaves", columns="min_samples_leaf", values="cv_f1_mean").loc[leaves, msl]
    b = t.pivot_table(index="max_leaves", columns="min_samples_leaf", values="cv_f1_mean",
                      aggfunc="mean").loc[leaves, msl]
    assert t.groupby(["max_leaves", "min_samples_leaf"]).size().eq(16).all()
    vmin, vmax = 0.90, 0.94
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9))
    for ax, m, lab in ((axes[0], a.to_numpy(), "(a) $\\eta=0.07$, 300 trees,\nbalanced, 101 inputs"),
                       (axes[1], b.to_numpy(), "(b) mean over tree budget,\nclass weight, input set")):
        im = ax.imshow(m, cmap=CMAP, vmin=vmin, vmax=vmax)
        annotate(ax, m, vmin, vmax, size=7.5)
        ax.set_xticks(range(3), msl)
        ax.set_yticks(range(3), leaves)
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
        ax.grid(which="minor", color="white", lw=1.2)
        ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("min. samples per leaf", fontsize=8, labelpad=2)
        ax.text(0.5, -0.36, lab, transform=ax.transAxes, ha="center", va="top", fontsize=8)
    axes[0].set_ylabel("max. leaves per tree", fontsize=8)
    axes[0].add_patch(Rectangle((-0.44, 0.56), 0.88, 0.88, fill=False, ec="#B23A3A", lw=2.0, zorder=5))
    fig.subplots_adjust(left=0.12, right=0.80, top=0.98, bottom=0.30, wspace=0.28)
    fig.canvas.draw()
    p = axes[1].get_position()
    cax = fig.add_axes([p.x1 + 0.03, p.y0, 0.028, p.height])
    cb = fig.colorbar(im, cax=cax, ticks=[0.90, 0.91, 0.92, 0.93, 0.94])
    cb.set_label("CV F1", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_linewidth(0.6)
    fig.savefig(OUT / "hyperparameter_heatmap.pdf", format="pdf")
    plt.close(fig)
    print("SAVED hyperparameter_heatmap.pdf | locked cell", round(a.loc[15, 5], 4), "| range",
          round(t.cv_f1_mean.min(), 4), round(t.cv_f1_mean.max(), 4))


def main():
    style()
    per_channel()
    hyperparameters()


if __name__ == "__main__":
    main()
