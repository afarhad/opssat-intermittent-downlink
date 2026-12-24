"""Elevation profile of the simulated downlink (paper figure, online phase).

Measured simulation data only: online/results/matrix_v1/contact_plan/elevation_1s.csv is the elevation of the
selected SNS3 orbiter above the gateway, sampled every second by opssat-pass-plan from SNS3's SGP4 mobility model
(scenario constellation-leo-2-satellites, ISS two-line elements); expected_contact.csv is the resulting contact plan
(elevation >= 1 deg). Nothing is re-simulated.

  python/.venv/bin/python figures/scripts/make_geometry_figure.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "online/results/matrix_v1/contact_plan"
OUT = ROOT / "figures/output/online_results/fig_elevation_profile.pdf"
REPLAY_S = (120, 34289)          # first and last onboard acquisition of the replay (s)
OUTAGE_S = (11500, 11900)        # S3 transmitter outage (s)
YMIN, YMAX = -32.0, 100.0


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 7.4, "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black", "axes.linewidth": 0.8,
        "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"})


def orbit_peaks(t, el, half_window=1500):
    """Highest elevation of each orbit (local maxima that dominate a +-25 min window)."""
    idx = [i for i in range(1, len(el) - 1) if el[i] >= el[i - 1] and el[i] > el[i + 1]]
    return [i for i in idx if el[i] == el[max(0, i - half_window):i + half_window + 1].max()]


def main():
    style()
    e = pd.read_csv(PLAN / "elevation_1s.csv")
    plan = pd.read_csv(PLAN / "expected_contact.csv")
    t = e.t_s.to_numpy() / 3600.0
    el = e.elevation_deg.to_numpy()
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    passes = plan[plan.expected == 1].reset_index(drop=True)
    for k, r in passes.iterrows():
        ax.axvspan(r.start_ms / 3.6e6, r.end_ms / 3.6e6, color="#BFD3E6", lw=0, zorder=0,
                   label="expected contact" if k == 0 else None)
    ax.axvspan(OUTAGE_S[0] / 3600, OUTAGE_S[1] / 3600, ymin=0.0, ymax=(9 - YMIN) / (YMAX - YMIN), facecolor="none",
               edgecolor="#B23A3A", hatch="////", lw=0, zorder=1, label="S3 transmitter outage")
    ax.plot(t, el, color="#1F4E79", lw=0.9, zorder=3, label="elevation (SGP4)")
    ax.axhline(1.0, color="black", lw=0.7, ls="--", zorder=2, label=r"contact threshold (1$^{\circ}$)")
    ax.axhline(0.0, color="black", lw=0.5, zorder=2)
    contact_peaks = 0
    below = []
    for i in orbit_peaks(e.t_s.to_numpy(), el):
        above = el[i] >= 1.0
        contact_peaks += above
        if above and el[i] > 20:   # high passes: label beside the peak, clear of the replay arrow
            right = t[i] > 0.8 * t[-1]
            ax.text(t[i] + (-0.18 if right else 0.18), el[i] - 6, f"P{contact_peaks}: {el[i]:.1f}$^{{\\circ}}$",
                    ha="right" if right else "left", va="center", fontsize=7)
        elif above:                 # grazing passes: label above, clear of the outage band
            ax.text(t[i] + (0.32 if contact_peaks == 1 else 0), el[i] + 9, f"P{contact_peaks}\n{el[i]:.1f}$^{{\\circ}}$",
                    ha="center", va="bottom", fontsize=7, linespacing=0.95)
        else:                       # orbits that stay below the horizon (summarised in the gap label)
            below.append(el[i])
    # replay window and the gap between passes 3 and 4
    yb = YMAX - 13
    ax.annotate("", xy=(REPLAY_S[1] / 3600, yb), xytext=(REPLAY_S[0] / 3600, yb),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color="black", shrinkA=0, shrinkB=0))
    ax.text((REPLAY_S[0] + REPLAY_S[1]) / 7200, yb + 1.0, "telemetry acquisition (replay)", ha="center",
            va="bottom", fontsize=7)
    g0, g1 = passes.end_ms[2] / 3.6e6, passes.start_ms[3] / 3.6e6
    ax.annotate("", xy=(g1, 42), xytext=(g0, 42),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color="black", shrinkA=0, shrinkB=0))
    ax.text((g0 + g1) / 2, 44, f"{g1 - g0:.1f} h without contact", ha="center", va="bottom", fontsize=7)
    ax.text((g0 + g1) / 2, 6, f"orbits 4–6 peak at ${max(below):.0f}^{{\\circ}}$ to ${min(below):.0f}^{{\\circ}}$",
            ha="center", va="bottom", fontsize=7)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(YMIN, YMAX)
    ax.set_yticks([-30, 0, 30, 60, 90])
    ax.set_xlabel("Simulation time (h)")
    ax.set_ylabel(r"Elevation above gateway ($^{\circ}$)")
    ax.grid(alpha=0.15, lw=0.5)
    ax.set_axisbelow(True)
    h, l = ax.get_legend_handles_labels()
    order = [l.index(x) for x in ("elevation (SGP4)", r"contact threshold (1$^{\circ}$)", "expected contact",
                                  "S3 transmitter outage")]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=2, frameon=False, handlelength=1.6, columnspacing=1.0)
    fig.subplots_adjust(left=0.15, right=0.985, bottom=0.17, top=0.82)
    fig.savefig(OUT, format="pdf")
    print("SAVED", OUT)
    print("passes:", [(round(r.start_ms / 1000), round(r.end_ms / 1000)) for _, r in passes.iterrows()])


if __name__ == "__main__":
    main()
