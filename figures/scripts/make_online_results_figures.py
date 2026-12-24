"""Single-panel paper figures for the online (ns-3/SNS3 ground-station) results.

Reads the finished matrix only (online/results/matrix_v1); nothing is simulated.
  fig_units_detection.pdf   unit outcome per scenario with F1 markers (one panel)
  fig_latency_cdf.pdf       acquisition-to-decision latency distribution (one panel)
  fig_reporting_timeline.pdf  one channel's display under the three policies in S3 (one panel)

  python/.venv/bin/python figures/scripts/make_online_results_figures.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "online/results/matrix_v1"
OUT = Path(__file__).resolve().parents[1] / "output/online_results"
sys.path.insert(0, str(ROOT / "online/ns3_histgb/src"))

SCEN = {"S0": "S0\nclear", "S1": "S1\nPER 0.2", "S2": "S2\nPER 0.5", "S3": "S3\noutage"}
SCEN_LINE = {"S0": "S0 clear", "S1": "S1 PER 0.2", "S2": "S2 PER 0.5", "S3": "S3 outage"}
STATE_COLOR = {"nominal": "#2F6F9F", "anomalous": "#B23A3A", "stale_label": "#C9A227", "unknown": "#D0D0D0",
               "contact_deferred": "#7E9C6B", "unexpected_silence": "#5B4E86"}
STATE_LABEL = {"nominal": "nominal (fresh)", "anomalous": "anomalous (fresh)", "stale_label": "stale label",
               "unknown": "unknown", "contact_deferred": "contact-deferred", "unexpected_silence": "unexpected silence"}


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 7.6, "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black", "pdf.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white", "axes.linewidth": 0.8})


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    m = x.mean()
    if len(x) < 2 or x.std(ddof=1) == 0:
        return m, 0.0
    return m, stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def grid(ax, axis="y"):
    ax.grid(axis=axis, alpha=0.15, lw=0.5)
    ax.set_axisbelow(True)


def fig_units(df, out):
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    sc = list(SCEN)
    x = np.arange(len(sc))
    bottom = np.zeros(len(sc))
    for col, lab, c in (("units_complete", "complete", "#2F6F9F"), ("units_partial", "partial (withheld)", "#A9C2D9"),
                        ("units_insufficient", "< 4 samples", "#E0C27A"), ("units_missing", "missing", "#E4E4E4")):
        v = np.array([df[df.scenario == s][col].mean() for s in sc]) / 529
        ax.bar(x, v, 0.56, bottom=bottom, color=c, edgecolor="black", lw=0.5, label=lab)
        bottom += v
    for col, lab, mk, c, dx in (("f1_complete", "F1, complete units", "D", "black", -0.12),
                                ("f1_classified", "F1, partial units also classified", "s", "#B23A3A", 0.12)):
        m = [ci(df[df.scenario == s][col]) for s in sc]
        ax.errorbar(x + dx, [v[0] for v in m], yerr=[v[1] for v in m], fmt=mk, ms=4.2, color=c, mfc="white"
                    if mk == "s" else c, mew=1.0, capsize=2, lw=0.8, label=lab, zorder=4)
    ax.axhline(0.969, color="black", lw=0.7, ls=":", zorder=1, label="offline test F1 (0.969)")
    ax.set_xticks(x, [SCEN[s] for s in sc])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Fraction of the 529 units  /  F1")
    grid(ax)
    h, l = ax.get_legend_handles_labels()
    order = [1, 2, 3, 4, 5, 6, 0]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              frameon=False, handlelength=1.3, columnspacing=0.9, handletextpad=0.4, fontsize=7.2)
    fig.subplots_adjust(left=0.14, right=0.985, bottom=0.15, top=0.74)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def fig_latency(units, out):
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for s, c, ls in zip(SCEN, ("#1F4E79", "#6C8EBF", "#B23A3A", "#7E9C6B"), ("-", "--", "-.", "-")):
        v = np.sort(units[units.scenario == s].lat_total_s.to_numpy() / 3600)
        ax.step(np.r_[0, v], np.r_[0, np.arange(1, len(v) + 1) / len(v)], where="post", color=c, lw=1.2, ls=ls,
                label=SCEN_LINE[s])
    ax.set_xlim(0, 8.5)
    ax.set_xticks(range(0, 9))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Time from end of acquisition to ground decision (h)")
    ax.set_ylabel("Fraction of units decided")
    grid(ax, "both")
    ax.legend(loc="lower right", frameon=False)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.19, top=0.97)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def fig_timeline(out):
    from analyze_run import derive_display, load_plan, truth_segments
    run = MATRIX / "S3/seed_01"
    plan = load_plan(MATRIX / "contact_plan/expected_contact.csv")
    params = pd.read_csv(run / "run_parameters.csv")
    prm = dict(zip(params.iloc[:, 0], params.iloc[:, 1])) if params.shape[1] == 2 else params.iloc[0].to_dict()
    horizon = int(float(prm.get("horizon_ms", 42000000))) * 1_000_000
    tau = int(float(prm.get("tau_s", prm.get("tauSeconds", 1800))) * 1e9)
    grace = int(float(prm.get("grace_s", prm.get("graceSeconds", 120))) * 1e9)
    dec = pd.read_csv(run / "ground_unit_decisions.csv")
    truth = pd.read_csv(MATRIX / "replay_truth_used.csv")
    ch = 1
    disp = derive_display(dec, ch, plan, tau, grace, horizon, False)
    rows = {"Label of newest\nacquired unit": [(a, b, "unknown" if lab is None else ("anomalous" if lab else "nominal"))
                                               for a, b, lab in truth_segments(truth, ch, horizon)],
            "Anomaly-only": [(r[0], r[1], "stale_label" if r[5] else r[2]) for r in disp],
            "Freshness-only": [(r[0], r[1], r[3]) for r in disp],
            "Contact-aware": [(r[0], r[1], r[4]) for r in disp]}
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    for a, b, e in plan:
        if e:
            ax.axvspan(a / 3.6e12, b / 3.6e12, color="#DCE6EF", lw=0, zorder=0)
    for k, (name, segs) in enumerate(rows.items()):
        y = len(rows) - 1 - k
        for t0, t1, st in segs:
            ax.broken_barh([(t0 / 3.6e12, (t1 - t0) / 3.6e12)], (y - 0.34, 0.68), color=STATE_COLOR.get(st, "white"),
                           lw=0, zorder=2)
    ax.set_yticks(range(len(rows))[::-1], list(rows), fontsize=8)
    end_h = 10.6  # end of this channel's replay plus pass 4; later passes carry no new data
    ax.set_xlim(0, end_h)
    ax.set_xticks(range(0, 11))
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Simulation time (h); shaded bands: expected contact")
    for x, txt in ((0.0, "pass 1"), (5539 / 3600, "pass 2"), (11538 / 3600, "pass 3 (transmitter off)"), (35340 / 3600, "pass 4")):
        if x < end_h:
            ax.text(x + 0.03, len(rows) - 0.42, txt, fontsize=7, va="bottom", ha="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=STATE_COLOR[k]) for k in STATE_COLOR]
    ax.legend(handles, [STATE_LABEL[k] for k in STATE_COLOR], ncol=6, frameon=False, loc="lower center",
              bbox_to_anchor=(0.5, 1.07), handlelength=1.1, columnspacing=1.0, fontsize=7.4)
    for s in ax.spines.values():
        s.set_linewidth(0.8)
    fig.subplots_adjust(left=0.135, right=0.99, bottom=0.21, top=0.81)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def main():
    style()
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MATRIX / "analysis/per_seed_metrics.csv")
    units = pd.read_csv(MATRIX / "analysis/per_unit_decisions.csv")
    fig_units(df, OUT / "fig_units_detection.pdf")
    fig_latency(units, OUT / "fig_latency_cdf.pdf")
    fig_timeline(OUT / "fig_reporting_timeline.pdf")
    print("SAVED", *sorted(p.name for p in OUT.glob("fig_*.pdf")))


if __name__ == "__main__":
    main()
