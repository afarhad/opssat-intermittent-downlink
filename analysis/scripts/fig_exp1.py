"""Figure for Experiment 1 (reads analysis/results/exp1_risk_coverage/risk_coverage_curve.csv; seed means).

(a) conditional reporting error against coverage while the freshness limit grows; (b) false-nominal exposure against
coverage, with the value expected if labels were withheld at random times (straight dotted lines).

  python/.venv/bin/python analysis/scripts/fig_exp1.py
"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 7.6, "pdf.fonttype": 42, "axes.linewidth": 0.8})
S = {"S0": ("S0 clear", "#1F4E79", "-", "o"), "S1": ("S1 PER 0.2", "#6C8EBF", "--", "s"),
     "S2": ("S2 PER 0.5", "#B23A3A", "-.", "^"), "S3": ("S3 outage", "#7E9C6B", (0, (5, 1)), "D")}  # paper colors
d = pd.read_csv(R / "results/exp1_risk_coverage/risk_coverage_curve.csv")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.95))
for s, (lab, c, ls, mk) in S.items():
    f = d[(d.scenario == s) & (d.policy == "freshness")].sort_values("tau_min")
    o = d[(d.scenario == s) & (d.policy == "always_shown")].iloc[0]
    m = f[f.tau_min == 30].iloc[0]
    for a, col, k in ((ax[0], "conditional_error", 100), (ax[1], "false_nominal_h", 1)):
        a.plot(100 * f.coverage, k * f[col], color=c, ls=ls, lw=1.5, label=lab, zorder=3)
        a.plot(100 * m.coverage, k * m[col], mk, ms=7, color=c, mec="black", mew=0.8, zorder=5)
        a.plot(100 * o.coverage, k * o[col], mk, ms=6, mfc="white", mec=c, mew=1.4, zorder=5)
    ax[1].plot([0, 100 * o.coverage], [0, o.false_nominal_h], color=c, ls=":", lw=0.9, zorder=2)
ax[0].set_ylabel("Conditional reporting error (%)")
ax[1].set_ylabel("False-nominal exposure (ch-h)")
ax[0].set_ylim(0, 40)
ax[1].set_ylim(0, 10)
for a, t in zip(ax, "ab"):
    a.set_xlim(0, 85)
    a.set_xlabel(f"Coverage: active time with a definitive label (%)\n({t})")
    a.grid(alpha=0.15, lw=0.5)
    a.set_axisbelow(True)
h, l = ax[0].get_legend_handles_labels()
K = dict(color="none", ls="", marker="o", mec="black")
h += [plt.Line2D([], [], mfc="#555555", ms=7, mew=0.8, **K), plt.Line2D([], [], mfc="white", ms=6, mew=1.4, **K),
      plt.Line2D([], [], color="#555555", ls=":", lw=0.9)]
l += [r"$\tau$ = 30 min", "latest label always shown", "random withholding (expected)"]
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, columnspacing=1.4, handletextpad=0.5)
fig.subplots_adjust(left=0.07, right=0.985, bottom=0.2, top=0.82, wspace=0.2)
fig.savefig(R / "figures/exp1_risk_coverage.pdf")
fig.savefig(R / "figures/exp1_risk_coverage.png", dpi=170)
