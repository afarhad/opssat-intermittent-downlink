"""Ground track of the simulated orbiter (paper figure, online phase).

Measured simulation data only: online/results/geometry_v1/ written by
  simulation/ns-3.48$ ../../online/ns3_histgb/bin/opssat-pass-plan \
      --outputDir=<space_research>/online/results/geometry_v1 --horizonMs=42000000 --writeTrack=1 --trackStepS=10
(the same SNS3 SGP4 orbiter, gateway and contact plan as the 26-run matrix; its elevation_1s.csv and
expected_contact.csv are byte-identical to online/results/matrix_v1/contact_plan/).
The 1-degree visibility circle is computed from the mean orbiter altitude with spherical-Earth geometry.
Coastlines: Natural Earth 1:110m (public domain), figures/map_data/ne_110m_coastline.geojson.

  python/.venv/bin/python figures/scripts/make_ground_track_figure.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GEO = ROOT / "online/results/geometry_v1"
OUT = ROOT / "figures/output/online_results/fig_ground_track.pdf"
# Natural Earth 1:110m coastline (public domain), downloaded once from
# https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_coastline.geojson
COAST = ROOT / "figures/map_data/ne_110m_coastline.geojson"
R_EARTH_KM = 6371.0
MIN_ELEV_DEG = 1.0
TRACK = "#5F6B7A"
CONTACT = "#1F4E79"
GW = "#B23A3A"


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 7.6, "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black", "axes.linewidth": 0.8,
        "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"})


def split_on_wrap(lon, lat):
    """Split a track into pieces where it crosses the +-180 deg meridian."""
    cut = np.where(np.abs(np.diff(lon)) > 180)[0] + 1
    return zip(np.split(lon, cut), np.split(lat, cut))


def visibility_circle(lat0, lon0, alt_km, elev_deg, n=361):
    """Ground points from which the orbiter is seen at the given elevation (small circle on a sphere)."""
    e = np.radians(elev_deg)
    lam = np.arccos(R_EARTH_KM * np.cos(e) / (R_EARTH_KM + alt_km)) - e   # Earth central angle
    p0, l0 = np.radians(lat0), np.radians(lon0)
    b = np.linspace(0, 2 * np.pi, n)
    p = np.arcsin(np.sin(p0) * np.cos(lam) + np.cos(p0) * np.sin(lam) * np.cos(b))
    lo = l0 + np.arctan2(np.sin(b) * np.sin(lam) * np.cos(p0), np.cos(lam) - np.sin(p0) * np.sin(p))
    return np.degrees(p), (np.degrees(lo) + 180) % 360 - 180, np.degrees(lam)


def main():
    style()
    g = pd.read_csv(GEO / "ground_track.csv")
    gw = pd.read_csv(GEO / "gateway_position.csv").iloc[0]
    plan = pd.read_csv(GEO / "expected_contact.csv")
    passes = plan[plan.expected == 1].reset_index(drop=True)
    t, lat, lon = g.t_s.to_numpy(), g.latitude_deg.to_numpy(), g.longitude_deg.to_numpy()
    alt_km = g.altitude_m.mean() / 1000.0

    fig, ax = plt.subplots(figsize=(3.5, 2.65))
    if COAST.is_file():
        for feat in json.loads(COAST.read_text())["features"]:
            xy = np.asarray(feat["geometry"]["coordinates"], float)
            ax.plot(xy[:, 0], xy[:, 1], color="#A8A8A8", lw=0.45, zorder=1)
    for lo, la in split_on_wrap(lon, lat):
        ax.plot(lo, la, color=TRACK, lw=0.7, zorder=2)
    clat, clon, lam = visibility_circle(gw.latitude_deg, gw.longitude_deg, alt_km, MIN_ELEV_DEG)
    ax.plot(clon, clat, color=GW, lw=0.8, ls="--", zorder=3)
    for k, r in passes.iterrows():
        m = (t >= r.start_ms / 1000) & (t <= r.end_ms / 1000)
        ax.plot(lon[m], lat[m], color=CONTACT, lw=2.2, solid_capstyle="round", zorder=5)
    ax.plot(gw.longitude_deg, gw.latitude_deg, marker="^", ms=6, color=GW, zorder=7, ls="none",
            markeredgecolor="white", markeredgewidth=0.5)
    box = dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85)
    ax.text(gw.longitude_deg - 2.5, gw.latitude_deg - 2.5, "gateway", fontsize=7, ha="right", va="top",
            zorder=8, bbox=box)
    # pass labels next to one end of each contact arc
    for k, (x, y, ha, va) in enumerate(((124.0, 14.5, "left", "center"), (87.5, 1.0, "right", "top"),
                                        (80.5, 23.5, "right", "center"), (104.9, 39.0, "center", "bottom"),
                                        (85.5, 33.0, "right", "bottom"))):
        ax.text(x, y, f"P{k + 1}", fontsize=7.5, ha=ha, va=va, zorder=8, bbox=box)
    ax.plot(lon[0], lat[0], marker="o", ms=3.5, color="black", zorder=8, ls="none")
    ax.text(lon[0] + 2.5, lat[0] - 3.0, "start", fontsize=7, ha="left", va="top", zorder=8, bbox=box)
    # orbit index at the northernmost point of each orbit (orbit 1 starts at t = 0)
    apex = [i for i in range(1, len(lat) - 1) if lat[i] >= lat[i - 1] and lat[i] > lat[i + 1] and lat[i] > 45]
    for i in apex:
        n = 1 + sum(1 for j in range(1, i + 1) if lat[j - 1] < 0 <= lat[j])
        if 3 <= lon[i] <= 177:
            ax.text(lon[i], lat[i] + 2.0, str(n), fontsize=7, ha="center", va="bottom")
    ax.text(2, 57.5, "orbit:", fontsize=7, ha="left", va="center")
    ax.set_xlim(0, 180)
    ax.set_ylim(-42, 62)
    ax.set_aspect("equal")
    xt = np.arange(0, 181, 30)
    ax.set_xticks(xt, [f"{v}$^{{\\circ}}$E" if v else "0$^{\\circ}$" for v in xt])
    yt = np.arange(-30, 61, 15)
    ax.set_yticks(yt, [f"{abs(v)}$^{{\\circ}}${'S' if v < 0 else ('N' if v > 0 else '')}" for v in yt])
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude", labelpad=2)
    handles = [plt.Line2D([], [], color=TRACK, lw=0.7), plt.Line2D([], [], color=CONTACT, lw=2.2),
               plt.Line2D([], [], color=GW, marker="^", ls="none", ms=6),
               plt.Line2D([], [], color=GW, lw=0.8, ls="--")]
    labels = ["ground track (SGP4)", "expected contact (P1-P5)", "gateway",
              f"{MIN_ELEV_DEG:.0f}$^{{\\circ}}$ visibility ({alt_km:.0f} km altitude)"]
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              handlelength=1.8, columnspacing=1.0, fontsize=7.2)
    fig.subplots_adjust(left=0.17, right=0.955, bottom=0.13, top=0.85)
    fig.savefig(OUT, format="pdf")
    print("SAVED", OUT, f"| visibility central angle {lam:.1f} deg | mean altitude {alt_km:.1f} km")


if __name__ == "__main__":
    main()
