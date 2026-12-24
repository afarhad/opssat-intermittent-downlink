"""Figures 15, 18 and 19 of the paper, from the CSV files in analysis/results only.

  fig_observability.pdf      proportion of complete units by class; F1 and recall against the packet error probability
  fig_risk_coverage.pdf      risk and coverage while the freshness limit varies (replaces fig_tau_tradeoff.pdf)
  fig_reporting_exposure.pdf false-nominal exposure at 30 min (same values as before; new axis label)

  python/.venv/bin/python analysis/scripts/make_result_figures.py
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parents[1]
RES, OUT = R / "results", R / "output/figures/online_results"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 7.6, "pdf.fonttype": 42, "axes.linewidth": 0.8})
BLUE, LIGHT, RED, GREEN = "#1F4E79", "#6C8EBF", "#B23A3A", "#7E9C6B"


def grid(a, axis="both"):
    a.grid(axis=axis, alpha=0.15, lw=0.5)
    a.set_axisbelow(True)


def observability():
    t = pd.read_csv(RES / "exp34_per_elevation/delivery_table.csv").set_index(["measure", "scenario"])
    truth = pd.read_csv(R.parent / "online/results/matrix_v1/replay_truth_used.csv")
    k = (truth.n_samples + 31) // 32
    S, per = ["S0", "PER005", "PER010", "S1", "S2"], [0, .05, .1, .2, .5]

    def get(m, f=1.):
        return np.array([t.loc[(m, s), "mean"] * f for s in S]), np.array([t.loc[(m, s), "ci95_half"] * f for s in S])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    x = np.linspace(0, .55, 200)
    kw = dict(capsize=2.5, lw=1.0, ms=5, zorder=4)
    for lab, name, c, mk in ((0, "nominal", LIGHT, "s"), (1, "anomalous", RED, "D")):
        kk = k[truth.label == lab].to_numpy()
        ax[0].plot(x, [100 * ((1 - p) ** kk).mean() for p in x], color=c, lw=1.1, ls="--" if lab == 0 else "-", zorder=2)
        m, h = get(f"Complete, {name} (%)")
        ax[0].errorbar(per, m, yerr=h, fmt=mk, color=c, label=f"{name} units ({len(kk)})", **kw)
    ax[0].plot([], [], color="#555555", lw=1.1, label=r"expected, $(1-\mathrm{PER})^k$")
    ax[0].set_ylabel("Units received completely (%)")
    ax[0].set_ylim(0, 104)
    for m, lab, c, mk, ls in (("F1, complete units", "F1 on complete units", BLUE, "o", "-"),
                              ("Recall, complete only", "recall over all anomalies (complete units)", RED, "D", "--")):
        a, h = get(m)
        ax[1].errorbar(per, a, yerr=h, fmt=mk, color=c, ls=ls, label=lab, **kw)
    ax[1].set_ylabel("F1 / recall")
    ax[1].set_ylim(0, 1.04)
    for a, l in zip(ax, "ab"):
        a.set_xlim(-0.02, 0.54)
        a.set_xticks([0, .05, .1, .2, .3, .4, .5], ["0", ".05", ".1", ".2", ".3", ".4", ".5"])
        a.set_xlabel(f"Packet error probability\n({l})")
        grid(a)
    ax[0].legend(frameon=False, loc="upper right")
    ax[1].legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.68))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.22, top=0.97, wspace=0.2)
    fig.savefig(OUT / "fig_observability.pdf")
    plt.close(fig)


def risk_coverage():
    sc = {"S0": ("S0 clear", BLUE, "-", "o"), "S1": ("S1 PER 0.2", LIGHT, "--", "s"), "S2": ("S2 PER 0.5", RED, "-.", "^"),
          "S3": ("S3 outage", GREEN, (0, (5, 1)), "D")}
    d = pd.read_csv(RES / "exp1_risk_coverage/risk_coverage_curve.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.95))
    for s, (lab, c, ls, mk) in sc.items():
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
        a.set_xlabel(f"Coverage: active time with a definitive status label (%)\n({t})")
        grid(a)
    h, l = ax[0].get_legend_handles_labels()
    K = dict(color="none", ls="", marker="o", mec="black")
    h += [plt.Line2D([], [], mfc="#555555", ms=7, mew=0.8, **K), plt.Line2D([], [], mfc="white", ms=6, mew=1.4, **K),
          plt.Line2D([], [], color="#555555", ls=":", lw=0.9)]
    l += [r"$\tau$ = 30 min", "anomaly-only (last label always shown)", "random withholding (expected)"]
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, columnspacing=1.4, handletextpad=0.5)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.2, top=0.82, wspace=0.2)
    fig.savefig(OUT / "fig_risk_coverage.pdf")
    plt.close(fig)


def exposure():
    p = pd.read_csv(RES / "exp1_risk_coverage/policy_comparison_tau30.csv").set_index(["scenario", "policy"])
    S = {"S0": "S0\nclear", "S1": "S1\nPER 0.2", "S2": "S2\nPER 0.5", "S3": "S3\noutage"}
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    w, x = 0.36, np.arange(4)
    ek = dict(ecolor="black", elinewidth=0.8, capsize=2.5, capthick=0.8)
    v = {}
    for dx, pol, c, lab in ((-w / 2, "always_shown", "#C9A227", "anomaly-only"), (w / 2, "contact", BLUE, "age-aware (freshness-only, contact-aware)")):
        m = np.array([p.loc[(s, pol), "false_nominal_h"] for s in S])
        h = np.array([p.loc[(s, pol), "false_nominal_h_ci"] for s in S])
        v[pol] = m
        ax.bar(x + dx, m, w, yerr=np.where(h > 1e-6, h, np.nan), color=c, edgecolor="black", lw=0.5, label=lab, error_kw=ek)
        for i in range(4):
            ax.text(i + dx, m[i] + h[i] + 0.25, f"{m[i]:.2f}", ha="center", va="bottom", fontsize=7)
    for i in range(4):
        ax.text(i, 11.0, f"$-${100 * (1 - v['contact'][i] / v['always_shown'][i]):.0f}%", ha="center", va="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x, list(S.values()))
    ax.set_ylim(0, 12)
    ax.set_ylabel("False-nominal exposure (ch-h)")
    grid(ax, "y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=1.2, columnspacing=1.0)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.88, bottom=0.17)
    fig.savefig(OUT / "fig_reporting_exposure.pdf")
    plt.close(fig)


if __name__ == "__main__":
    observability()
    risk_coverage()
    exposure()
    print("figures written to", OUT.relative_to(R.parent))
