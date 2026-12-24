"""Figure for Experiment 2: per-fold F1 and PR-AUC with mean and SD (reads analysis/results/exp2_length_ablation)."""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "pdf.fonttype": 42, "axes.linewidth": 0.8})
p = pd.read_csv(R / "results/exp2_length_ablation/per_fold.csv")
C = [("a_length_duration_logreg", "(a) length, duration\nlogistic regression"),
     ("a_length_duration_histgb", "(a) length, duration\nHistGB"), ("b_all_101", "(b) all 101"),
     ("c_without_length_duration", "(c) without length\nand duration"),
     ("d_without_length_dependent", "(d) also without length-\ndependent descriptors")]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
for a, col, lab in ((ax[0], "f1", "F1"), (ax[1], "pr_auc", "PR-AUC")):
    for i, (c, _) in enumerate(C):
        v = p[p.config == c][col]
        a.plot(v, [i + 0.16] * len(v), "o", ms=4.5, mfc="none", mec="#6C8EBF", mew=1.1, zorder=3,
               label="fold" if i == 0 else None)
        a.errorbar(v.mean(), i - 0.1, xerr=v.std(), fmt="D", ms=5, color="#1F4E79", capsize=2.5, lw=1.2, zorder=4,
                   label=r"mean $\pm$ SD" if i == 0 else None)
        t = f"{v.mean():.3f} ± {v.std():.3f}"
        a.text(v.mean(), i - 0.24, t, fontsize=7.4, va="bottom", ha="center" if v.mean() < .8 else "right")
    a.set_xlim(0.25, 1.02)
    a.set_xlabel(lab)
    a.grid(axis="x", alpha=0.15, lw=0.5)
n = p.groupby("config").inputs.first()
ax[0].set_yticks(range(len(C)), [f"{l} [{n[c]}]" for c, l in C])
ax[0].set_ylim(len(C) - 0.5, -0.65)
ax[1].axvline(321 / 1594, color="gray", lw=0.8, ls=":")
ax[1].set_xlim(0.18, 1.02)
ax[1].text(0.21, 3.6, "chance level\n(0.20)", fontsize=7.4, color="#444444", va="center")
ax[0].legend(frameon=False, loc="lower left", fontsize=7.6)
fig.subplots_adjust(left=0.23, right=0.985, bottom=0.17, top=0.98, wspace=0.07)
fig.savefig(R / "figures/exp2_length_ablation.pdf")
fig.savefig(R / "figures/exp2_length_ablation.png", dpi=170)
