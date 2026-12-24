#!/usr/bin/env python3
"""Simulation environment of the online phase (paper figure, online experimental setup; deck slide).

(a) Schematic geometry of the SNS3 scenario used in every run (not to scale): orbiter 0 with the ISS two-line
    elements, gateway 0, the 1-degree contact cone, store-and-forward outside contact, frames and losses.
(b) The ns-3 nodes and what runs on them: own scratch code versus unmodified SNS3/ns-3 models.

Every label comes from the simulation code or its stored outputs:
  * simulation/ns-3.48/scratch/opssat-histgb-ground-station.cc (nodes, feeder MAC injection with SNS3 tags,
    constant error model at the gateway receiver, UDP port, 72-beam set, one UT per beam);
  * simulation/ns-3.48/contrib/satellite/data/scenarios/constellation-leo-2-satellites/positions (two orbiters with
    the ISS TLE, two gateways, one inter-satellite link);
  * online/results/matrix_v1/*/seed_*/run_parameters.csv (orbiter 0, gateway 0, feeder beam 1);
  * online/results/geometry_v1/ground_track.csv (SGP4 track at 10 s): mean altitude and the slant range during
    expected contact, computed here with a spherical Earth (R = 6371 km).

  python/.venv/bin/python analysis/scripts/make_sim_environment_figure.py
Writes analysis/output/figures/online/sim_environment.pdf and analysis/output/sim_environment.png (300 dpi).
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge, Ellipse  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TRACK = ROOT / "online/results/geometry_v1/ground_track.csv"
OUT_PDF = ROOT / "analysis/output/figures/online/sim_environment.pdf"
OUT_PNG = ROOT / "analysis/output/sim_environment.png"
R_EARTH_KM = 6371.0
GW_LATLON = (17.69, 101.62)
C_KM_S = 299792.458

NAVY = "#1F4E79"
GWRED = "#B23A3A"
OCEAN = "#DCEAF6"
OCEAN_EDGE = "#7FA7CC"
CONE = "#F3D9A6"
ORBIT = "#1F4E79"
FRAME = "#2E8B8B"
LOSS = "#C0392B"
OWN_F, OWN_E = "#FBE3D6", "#D66C4A"
SNS_F, SNS_E = "#DCE8F5", "#376BC4"
FAINT = "#9DB4CC"

W_MM, H_MM = 183.0, 80.0
FS = 6.8   # base font size (pt) at 1:1 in the paper


def slant_stats():
    """Mean altitude and slant-range span during expected contact from the stored SGP4 track."""
    g = pd.read_csv(TRACK)
    alt = g.altitude_m.mean() / 1000.0
    c = g[g.elevation_deg >= 1.0]
    lat, lon = np.radians(c.latitude_deg), np.radians(c.longitude_deg)
    r = R_EARTH_KM + c.altitude_m / 1000.0
    sat = np.c_[r * np.cos(lat) * np.cos(lon), r * np.cos(lat) * np.sin(lon), r * np.sin(lat)]
    gl, go = np.radians(GW_LATLON)
    gw = R_EARTH_KM * np.array([math.cos(gl) * math.cos(go), math.cos(gl) * math.sin(go), math.sin(gl)])
    d = np.linalg.norm(sat - gw, axis=1)
    return alt, d.min(), d.max()


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": FS, "text.color": "black",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def satellite(ax, x, y, s=1.0, ang=0.0, face=NAVY, panel="#4F7FB0", alpha=1.0, ls="-", z=6):
    """Small satellite icon: body and two solar panels, rotated by ang (deg)."""
    t = math.radians(ang)
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])

    def poly(pts, fc, ec, lw=0.5):
        P = (np.array(pts) * s) @ R.T + [x, y]
        ax.add_patch(Polygon(P, closed=True, fc=fc, ec=ec, lw=lw, alpha=alpha, ls=ls, zorder=z))

    poly([(-1.3, -1.1), (1.3, -1.1), (1.3, 1.1), (-1.3, 1.1)], face, "black")
    for sgn in (-1, 1):
        x0, x1 = sgn * 1.3, sgn * 5.2
        poly([(x0, -0.15), (sgn * 1.9, -0.15), (sgn * 1.9, 0.15), (x0, 0.15)], "black", "black", 0.3)
        poly([(sgn * 1.9, -1.0), (x1, -1.0), (x1, 1.0), (sgn * 1.9, 1.0)], panel, "black")
        for k in (1, 2):
            xx = sgn * (1.9 + k * (3.3 / 3))
            P = (np.array([(xx, -1.0), (xx, 1.0)]) * s) @ R.T + [x, y]
            ax.plot(P[:, 0], P[:, 1], color="white", lw=0.35, alpha=alpha, zorder=z + 0.1)
    # antenna towards the Earth (local -y)
    P = (np.array([(0, -1.1), (0, -2.0)]) * s) @ R.T + [x, y]
    ax.plot(P[:, 0], P[:, 1], color="black", lw=0.6, alpha=alpha, zorder=z)


def dish(ax, x, y, ang=0.0, s=1.0, col=GWRED, alpha=1.0, z=6):
    """Ground antenna: tripod and dish, axis tilted by ang (deg from local vertical)."""
    t = math.radians(ang)
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    tri = (np.array([(-1.4, 0), (1.4, 0), (0, 2.2)]) * s) @ R.T + [x, y]
    ax.add_patch(Polygon(tri, closed=True, fc="white", ec=col, lw=0.7, alpha=alpha, zorder=z))
    th = np.linspace(math.radians(200), math.radians(340), 30)
    arc = np.c_[2.4 * np.cos(th), 2.6 + 1.6 + 1.6 * np.sin(th)] * s
    dish_pts = arc @ R.T + [x, y]
    ax.add_patch(Polygon(dish_pts, closed=True, fc=col, ec=col, lw=0.6, alpha=alpha, zorder=z + 0.1))
    feed = (np.array([(0, 2.6), (0, 4.6)]) * s) @ R.T + [x, y]
    ax.plot(feed[:, 0], feed[:, 1], color=col, lw=0.6, alpha=alpha, zorder=z + 0.1)


def box(ax, x, y, w, h, txt, fc, ec, fs=FS, bold=False, ha="center", lw=0.7, ls="-", z=5, pad=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={pad}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))
    tx = x + w / 2 if ha == "center" else x + 1.2
    ax.text(tx, y + h / 2, txt, ha=ha, va="center", fontsize=fs, weight="bold" if bold else "normal",
            zorder=z + 1, linespacing=1.15)


def arrow(ax, p0, p1, col="black", lw=0.7, ls="-", rad=0.0, head=3.2, z=4):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_length={head / 10:.2f},head_width={head / 20:.2f}",
                                 mutation_scale=10, color=col, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z))


def panel_a(ax, alt, dmin, dmax):
    cx, cy, Re, ro = 55.0, -30.0, 60.0, 79.0     # Earth and orbit radii in mm (altitude exaggerated)
    clip = Rectangle((0, 7.5), 110.5, 72.5, transform=ax.transData)
    pol = lambda phi, r: (cx + r * math.sin(math.radians(phi)), cy + r * math.cos(math.radians(phi)))  # noqa: E731

    earth = Circle((cx, cy), Re, fc=OCEAN, ec=OCEAN_EDGE, lw=0.8, zorder=1)
    ax.add_patch(earth)
    earth.set_clip_path(clip)
    atm = Circle((cx, cy), Re + 1.2, fc="none", ec="#BFD6EC", lw=1.6, zorder=0.9)
    ax.add_patch(atm)
    atm.set_clip_path(clip)

    # contact cone at 1 degree elevation, geometry on the drawn radii
    phi_gw = -14.0
    lam = math.degrees(math.acos(Re / ro * math.cos(math.radians(1.0)))) - 1.0
    gx, gy = pol(phi_gw, Re)
    ph = np.linspace(phi_gw - lam, phi_gw + lam, 120)
    wedge = np.vstack([[gx, gy], np.array([pol(p, ro) for p in ph])])
    cone = Polygon(wedge, closed=True, fc=CONE, ec="none", alpha=0.42, zorder=1.5)
    ax.add_patch(cone)
    cone.set_clip_path(clip)
    for p in (phi_gw - lam, phi_gw + lam):
        ex, ey = pol(p, ro)
        ln, = ax.plot([gx, ex], [gy, ey], color="#C9962E", lw=0.6, ls=(0, (3, 1.5)), zorder=1.6)
        ln.set_clip_path(clip)

    # orbit: dashed overall, solid where contact is expected
    ph_all = np.linspace(-80, 80, 400)
    o = np.array([pol(p, ro) for p in ph_all])
    ln, = ax.plot(o[:, 0], o[:, 1], color=ORBIT, lw=0.7, ls=(0, (4, 2)), zorder=2)
    ln.set_clip_path(clip)
    oc = np.array([pol(p, ro) for p in ph])
    ln, = ax.plot(oc[:, 0], oc[:, 1], color=ORBIT, lw=2.0, zorder=2.1, solid_capstyle="butt")
    ln.set_clip_path(clip)

    # direction of motion
    a0, a1 = pol(11, ro + 3.4), pol(19, ro + 3.4)
    arrow(ax, a0, a1, col=ORBIT, lw=0.6, rad=-0.05, head=2.6)

    # user beams of orbiter 0 (drawn faint; one idle UT each)
    phi_s = 5.0
    for k, p in enumerate((0.0, 5.0, 10.0, 15.0)):
        bx, by = pol(p, Re - 0.2)
        e = Ellipse((bx, by), 6.4, 2.0, angle=-p, fc="none", ec=FAINT, lw=0.6, ls=(0, (2, 1)), zorder=1.7)
        ax.add_patch(e)
    sx, sy = pol(phi_s, ro)
    for p in (0.0, 15.0):
        bx, by = pol(p, Re + 0.6)
        ax.plot([sx, bx], [sy, by], color=FAINT, lw=0.5, ls=(0, (2, 1.5)), zorder=1.7)

    # gateway 1 (scenario element, idle)
    g1x, g1y = pol(-6.0, Re)
    dish(ax, g1x, g1y, ang=6.0, s=0.8, col=FAINT, z=5)
    ax.text(g1x + 1.0, g1y - 1.6, "gateway 1 (idle)", ha="center", va="top", fontsize=FS - 0.4, zorder=7)

    # gateway 0
    dish(ax, gx, gy, ang=-phi_gw, s=1.05, col=GWRED, z=6)

    # orbiter 0 in contact, with feeder link and frames
    satellite(ax, sx, sy, s=1.1, ang=-phi_s, z=6)
    p0, p1 = np.array([sx - 0.4, sy - 2.2]), np.array([gx + 0.9, gy + 4.6])
    ax.plot(*np.c_[p0, p1], color=FRAME, lw=0.9, zorder=3)
    v = p1 - p0
    ang = math.degrees(math.atan2(v[1], v[0]))
    for k, f in enumerate((0.18, 0.36, 0.54, 0.72)):
        q = p0 + f * v
        rect = Rectangle((q[0] - 1.1, q[1] - 0.75), 2.2, 1.5, angle=0, fc="white", ec=FRAME, lw=0.7, zorder=4)
        ax.add_patch(rect)
        if k == 2:
            ax.plot([q[0] - 1.6, q[0] + 1.6], [q[1] - 1.2, q[1] + 1.2], color=LOSS, lw=0.9, zorder=4.5)
            ax.plot([q[0] - 1.6, q[0] + 1.6], [q[1] + 1.2, q[1] - 1.2], color=LOSS, lw=0.9, zorder=4.5)

    # orbiter 0 later, outside the cone: store-and-forward
    phi_g = 36.0
    hx, hy = pol(phi_g, ro)
    satellite(ax, hx, hy, s=1.1, ang=-phi_g, face="white", panel="#C9D8E8", ls=(0, (2, 1)), z=6)
    stx, sty = hx - 4.4, hy - 5.6
    for k in range(4):
        ax.add_patch(Rectangle((stx + k * 1.9, sty), 1.6, 1.2, fc="white", ec=FRAME, lw=0.6, zorder=6))

    # ---- annotations ----
    def lead(xy0, xy1):
        ax.plot([xy0[0], xy1[0]], [xy0[1], xy1[1]], color="black", lw=0.45, zorder=7)

    ax.text(1.5, 78.6, f"Orbiter 0: ISS two-line elements, SGP4 (SNS3), mean altitude {alt:.0f} km",
            ha="left", va="top", fontsize=FS, weight="bold", zorder=8)
    ax.text(1.5, 74.6, "Onboard replay of 529 test segments, 9 channels; CCSDS-inspired frames ($\\leq$538 B);\n"
                       "FIFO store, 50,000 frames; one frame every 20 ms during expected contact",
            ha="left", va="top", fontsize=FS, zorder=8, linespacing=1.2)
    lead((sx - 1.5, sy + 1.8), (sx - 6.0, 66.6))

    ax.text(110.5, 41.6, "Outside contact:\nframes wait\nonboard", ha="right", va="bottom",
            fontsize=FS, zorder=8, linespacing=1.15)

    # feeder link annotation, left of the link
    tx, ty = 1.5, 64.6
    ax.text(tx, ty, "Feeder link, beam 1: UDP/IPv4\n"
                    f"slant range {dmin:,.0f}–{dmax:,.0f} km\n"
                    f"({dmin / C_KM_S * 1e3:.1f}–{dmax / C_KM_S * 1e3:.1f} ms one way)\n"
                    "PER 0–0.5 at gateway",
            ha="left", va="top", fontsize=FS, zorder=8, linespacing=1.2)
    q = p0 + 0.27 * v
    lead((34.0, 53.4), (q[0] - 1.0, q[1] + 0.6))

    ax.text(110.5, 52.0, "Elevation $\\geq$1$\\degree$ (S6: 5$\\degree$):\nexpected contact", ha="right", va="bottom", fontsize=FS,
            zorder=8, linespacing=1.15)
    ex, ey = pol(phi_gw + lam - 2.5, ro)
    lead((97.0, 51.6), (ex + 0.4, ey + 0.8))

    ax.text(67.5, 22.2, "72 user beams,\none idle terminal each", ha="center", va="center", fontsize=FS - 0.4,
            zorder=8, linespacing=1.15)

    ax.text(gx - 1.0, gy - 5.6, "Gateway 0\n17.7° N, 101.6° E", ha="center", va="top", fontsize=FS, weight="bold",
            zorder=8, linespacing=1.15)
    ax.text(57.0, 11.4, "5 passes in 42,000 s, longest gap 6.5 h (S6: 2 passes, 9.7 h)\n"
                        "S3: transmitter off during pass 3",
            ha="center", va="center", fontsize=FS, zorder=8, linespacing=1.2)
    ax.text(110.0, 8.6, "not to scale", ha="right", va="bottom", fontsize=FS - 0.6, style="italic", zorder=8)
    ax.text(55.0, 2.6, "(a)", ha="center", va="center", fontsize=FS + 0.8, zorder=8)


def panel_b(ax):
    x0, w = 116.0, 66.0
    xi, wi = x0 + 2.0, w - 4.0

    def node(y, h, title):
        ax.add_patch(FancyBboxPatch((x0, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc="white",
                                    ec="black", lw=0.7, zorder=3))
        ax.text(x0 + 1.6, y + h - 1.4, title, ha="left", va="top", fontsize=FS, weight="bold", zorder=4)

    # orbiter node 0
    node(58.0, 21.5, "Orbiter node 0 (SNS3 orbiter, no IP stack)")
    box(ax, xi, 66.2, wi, 8.2, "Onboard telemetry source: replay, frames,\nFIFO store, contact gating, SNS3 tags",
        OWN_F, OWN_E)
    box(ax, xi, 60.0, wi, 4.6, "Orbiter feeder MAC and PHY", SNS_F, SNS_E)

    arrow(ax, (x0 + 18.0, 58.0), (x0 + 18.0, 48.6), lw=0.8)
    ax.text(x0 + 21.0, 53.3, "Feeder channel (SNS3): SGP4 positions,\npropagation delay", ha="left", va="center",
            fontsize=FS, zorder=4, linespacing=1.15)

    # gateway node 0
    node(37.0, 11.6, "Gateway node 0")
    box(ax, xi, 38.6, wi, 4.6, "Gateway PHY and MAC; constant error model (PER)", SNS_F, SNS_E)

    arrow(ax, (x0 + 18.0, 37.0), (x0 + 18.0, 32.0), lw=0.8)
    ax.text(x0 + 21.0, 34.5, "IPv4 backbone (SNS3)", ha="left", va="center", fontsize=FS, zorder=4)

    # gateway user node
    node(11.5, 20.5, "Gateway user node")
    box(ax, xi, 22.6, wi, 4.4, "IPv4 and UDP socket, port 9013 (ns-3)", SNS_F, SNS_E)
    box(ax, xi, 13.2, wi, 8.0, "Ground-station application: CRC, reassembly,\n"
                               "101 descriptors, HistGB, reporting policies", OWN_F, OWN_E)

    # legend
    ly = 7.6
    ax.add_patch(Rectangle((x0 + 0.5, ly - 1.1), 3.4, 2.2, fc=OWN_F, ec=OWN_E, lw=0.7, zorder=4))
    ax.text(x0 + 4.8, ly, "own scratch code", ha="left", va="center", fontsize=FS, zorder=4)
    ax.add_patch(Rectangle((x0 + 30.0, ly - 1.1), 3.4, 2.2, fc=SNS_F, ec=SNS_E, lw=0.7, zorder=4))
    ax.text(x0 + 34.3, ly, "SNS3/ns-3, unmodified", ha="left", va="center", fontsize=FS, zorder=4)
    ax.text(x0 + w / 2, 2.6, "(b)", ha="center", va="center", fontsize=FS + 0.8, zorder=8)


def main():
    style()
    alt, dmin, dmax = slant_stats()
    print(f"mean altitude {alt:.1f} km; slant range in contact {dmin:.0f}-{dmax:.0f} km")
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_MM)
    ax.set_ylim(0, H_MM)
    ax.set_aspect("equal")
    ax.axis("off")
    panel_a(ax, alt, dmin, dmax)
    panel_b(ax)
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, format="pdf")
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, format="png", dpi=300)
    plt.close(fig)
    print("SAVED", OUT_PDF, OUT_PNG)


if __name__ == "__main__":
    main()
