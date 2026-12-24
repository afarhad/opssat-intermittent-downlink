"""Figure 4: online phase of the HistGB detector over ns-3/SNS3 (schematic, no result values).

Self-contained (does not import the Figure 3 script); same visual language as Figure 3:
branching curves, node circles, the 101-feature column and the tree fan feeding Sigma -> sigma -> theta.
Text uses Nimbus Roman (the Times clone of the paper body) with Times-style STIX mathematics.

  python/.venv/bin/python figures/scripts/make_online_figure.py
writes figures/output/online/online_histgb.pdf
"""
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from matplotlib.path import Path as MPath

OUT = Path(__file__).resolve().parents[1] / "output/online/online_histgb.pdf"
EDGE, BLUE, TEAL, AMBER = "#252525", "#286580", "#397650", "#B97928"
LINE_GREY = "#8A8A8A"  # lines only; all text is black
STATE = {"nominal": "#2F6F9F", "anomalous": "#B23A3A", "stale": "#C9A227", "unknown": "#BDBDBD",
         "deferred": "#7E9C6B", "silence": "#5B4E86"}
HEAD = "-|>,head_length=0.55,head_width=0.26"
HDR, LBL, SM = 10.5, 9.0, 8.2  # font sizes (pt)


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": LBL, "text.color": "black",
        "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"})


def path_arrow(ax, pts, color=EDGE, lw=1.1, head=True, ls="-"):
    """Polyline/curve drawn as ONE patch so the head is aligned with and attached to the line.
    Dashed lines get a solid head on their last short segment."""
    pts = np.asarray(pts, float)
    if ls == "-":
        ax.add_patch(FancyArrowPatch(path=MPath(pts), arrowstyle=HEAD if head else "-", mutation_scale=10,
                                     lw=lw, color=color, joinstyle="miter", capstyle="butt", zorder=3))
        return
    ax.add_patch(FancyArrowPatch(path=MPath(pts[:-1] if head else pts), arrowstyle="-", lw=lw, color=color,
                                 linestyle=ls, capstyle="butt", zorder=3))
    if head:
        ax.add_patch(FancyArrowPatch(path=MPath(pts[-2:]), arrowstyle=HEAD, mutation_scale=10, lw=lw,
                                     color=color, joinstyle="miter", zorder=3))



def straight_tail(pts, length):
    """Replace the last `length` (data units) of a polyline by its chord, so an arrow head sits on a
    straight segment, exactly like a straight arrow."""
    pts = np.asarray(pts, float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(pts[::-1], axis=0).T))]
    k = int(np.searchsorted(d, length))
    if k >= len(pts) - 1:
        return pts[[0, -1]]
    return np.vstack([pts[: len(pts) - k], pts[-1]])

def arrow(ax, p, q, **kw):
    path_arrow(ax, [p, q], **kw)


def curve(ax, p, q, n=60, stub=1.4, **kw):
    """S-shaped branch with horizontal tangents at both ends. With a head, the curve ends `stub`
    units before q and a straight horizontal segment carries the head (smooth join, aligned head)."""
    head = kw.get("head", True)
    sx = np.sign(q[0] - p[0]) or 1.0
    q0 = (q[0] - sx * stub, q[1]) if head else q
    t = np.linspace(0, 1, n)
    s = 3 * t ** 2 - 2 * t ** 3
    pts = np.column_stack([p[0] + (q0[0] - p[0]) * t, p[1] + (q0[1] - p[1]) * s])
    if head:
        pts = np.vstack([pts, q])
    path_arrow(ax, pts, **kw)


def node(ax, xy, r, label, fc="white", ec=EDGE, fs=LBL + 1, lw=1.1):
    ax.add_patch(Circle(xy, r, fc=fc, ec=ec, lw=lw, zorder=4))
    ax.text(xy[0], xy[1], label, ha="center", va="center", fontsize=fs, zorder=5)


def mini_tree(ax, x0, y0, sc, color, variant=0):
    dx, dy = 2.2 * sc, 2.3 * sc
    root, l1, r1 = (x0, y0), (x0 - dx, y0 - dy), (x0 + dx, y0 - dy)
    kids = lambda c: [(c[0] - dx / 2, c[1] - dy), (c[0] + dx / 2, c[1] - dy)]
    inner = [{l1: kids(l1), r1: None}, {l1: None, r1: kids(r1)}, {l1: kids(l1), r1: kids(r1)}][variant]
    for c in (l1, r1):
        ax.plot([root[0], c[0]], [root[1], c[1]], color=color, lw=0.8, zorder=2)
    ax.plot(*root, "o", ms=4.2, mfc="white", mec=color, mew=1.0, zorder=3)
    for c, ks in inner.items():
        if ks is None:
            ax.plot(*c, "s", ms=4.0, color=color, zorder=3)
            continue
        ax.plot(*c, "o", ms=4.0, mfc="white", mec=color, mew=1.0, zorder=3)
        for k in ks:
            ax.plot([c[0], k[0]], [c[1], k[1]], color=color, lw=0.8, zorder=2)
            ax.plot(*k, "s", ms=4.0, color=color, zorder=3)


def satellite(ax, x, y, s=0.75):
    ax.add_patch(Rectangle((x - s, y - 0.7 * s), 2 * s, 1.4 * s, fc="white", ec=EDGE, lw=.9))
    for d in (-1, 1):
        x0 = x + d * 1.05 * s - (2.3 * s if d < 0 else 0)
        ax.add_patch(Rectangle((x0, y - 0.5 * s), 2.3 * s, 1.0 * s, fc="#DCE6EE", ec=EDGE, lw=.7))
        for k in (1, 2):
            ax.plot([x0 + k * 0.77 * s] * 2, [y - 0.5 * s, y + 0.5 * s], color=EDGE, lw=.35)


def dish(ax, x, y):
    t = np.linspace(np.pi * 1.08, np.pi * 1.92, 30)
    ax.plot(x + 1.25 * np.cos(t), y + 1.15 + 0.85 * np.sin(t), color=EDGE, lw=1.1)
    ax.plot([x, x], [y - 0.9, y + 0.3], color=EDGE, lw=1.1)
    ax.plot([x - 0.8, x + 0.8], [y - 0.9, y - 0.9], color=EDGE, lw=1.1)


def frames(ax, x, y, tags):
    for k, t in enumerate(tags):
        ax.add_patch(Rectangle((x + 1.65 * k, y - 0.8), 1.45, 1.6, fc="white", ec=BLUE, lw=.8))
        ax.text(x + 1.65 * k + 0.725, y, t, fontsize=SM - 0.4, ha="center", va="center")
    return x + 1.65 * len(tags) - 0.2


def chip(ax, x, y, kind, w=2.4, h=1.3):
    if kind == "label":
        ax.add_patch(Rectangle((x, y), w / 2, h, fc=STATE["nominal"], lw=0))
        ax.add_patch(Rectangle((x + w / 2, y), w / 2, h, fc=STATE["anomalous"], lw=0))
    else:
        ax.add_patch(Rectangle((x, y), w, h, fc=STATE[kind], lw=0))
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=EDGE, lw=.4))


def main():
    style()
    fig, ax = plt.subplots(figsize=(10, 4.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 47)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0.2, 0.2), 99.6, 46.6, fill=False, ec=EDGE, lw=0.8))
    for x, t in ((12.5, "Spacecraft (onboard)"), (34.0, "ns-3.48 + SNS3"), (63.5, "Ground station"),
                 (91.5, "Reporting")):
        ax.text(x, 45.0, t, ha="center", va="center", fontsize=HDR, fontweight="bold")

    # ---------------- spacecraft
    satellite(ax, 4.0, 40.6)
    ax.text(7.4, 40.6, "OPS-SAT replay: 529 test\nsegments on 9 channels", fontsize=SM, va="center")
    store = (22.4, 26.5)
    for y, lab, tags in ((34.0, "ch 1", ["F", "C", "L"]), (26.5, "ch 2", ["U"]), (15.5, "ch 9", ["F", "L"])):
        xs = np.linspace(3.0, 8.3, 40)
        ys = y + 0.75 * np.sin(np.linspace(0, 7, 40) + y)
        if lab == "ch 1":
            ys[27:30] += [1.0, 1.9, 0.8]
        ax.plot(xs, ys, color=EDGE, lw=.9)
        ax.text(1.5, y, lab, fontsize=SM, ha="center", va="center", rotation=90)
        arrow(ax, (8.6, y), (10.0, y), lw=.9)
        end = frames(ax, 10.1, y, tags)
        curve(ax, (end + 0.15, y), (store[0] - 1.65, store[1] + 0.25 * (y - store[1])), color=BLUE)
    ax.text(5.6, 21.0, r"$\vdots$", fontsize=13, ha="center", va="center")
    ax.text(12.6, 21.0, r"$\vdots$", fontsize=13, ha="center", va="center")
    ax.text(12.0, 10.4, "one segment = one telemetry unit\nF / C / L: first / continuation / last frame\n"
            "U: single frame; header: APID, flags,\ncount, unit no., samples $(t_i, v_i)$, CRC",
            fontsize=SM, ha="center", va="center", linespacing=1.15)
    ax.add_patch(Rectangle((store[0] - 1.6, 22.7), 3.2, 7.6, fc="white", ec=EDGE, lw=1))
    for k in range(5):
        ax.add_patch(Rectangle((store[0] - 1.2, 23.3 + 1.4 * k), 2.4, 1.1, fc="#DCE6EE" if k < 4 else "white",
                               ec=LINE_GREY, lw=.5))
    ax.text(store[0] + 2.1, 22.4, "store and\nforward\n(FIFO)", fontsize=SM, ha="left", va="top", linespacing=1.1)

    # ---------------- downlink
    t = np.linspace(0, 1, 60)
    lx, ly = 24.2 + (42.8 - 24.2) * t, 26.5 + 5.8 * np.sin(np.pi * t)
    path_arrow(ax, straight_tail(np.column_stack([lx, ly]), 1.4), color=AMBER, lw=1.3, ls=(0, (4, 2)))
    for k, tt in enumerate((0.22, 0.42, 0.62, 0.8)):
        i = int(tt * 59)
        ax.add_patch(Rectangle((lx[i] - 0.65, ly[i] - 0.5), 1.3, 1.0, fc="white", ec=BLUE, lw=.8, zorder=4))
        if k == 2:
            for sgn in (1, -1):
                ax.plot([lx[i] - 0.95, lx[i] + 0.95], [ly[i] - sgn * 0.95, ly[i] + sgn * 0.95],
                        color=STATE["anomalous"], lw=1.3, zorder=5)
    ax.text(33.5, 37.0, "UDP over feeder MAC, PHY,\nchannel and gateway", fontsize=SM, ha="center", va="center")
    ax.text(36.6, 22.4, "sent only while $c(t)=1$\nloss: PHY error (S1, S2)\noutage: transmitter (S3)",
            fontsize=SM, ha="center", va="center", linespacing=1.15)

    # ---------------- ground station
    dish(ax, 44.6, 26.5)
    ax.text(44.6, 24.1, "UDP\nsocket", fontsize=SM, ha="center", va="top", linespacing=1.05)
    R = (49.4, 26.5)
    arrow(ax, (45.9, 26.5), (R[0] - 1.3, 26.5))
    node(ax, R, 1.3, "R", fs=LBL)
    ax.text(R[0], 30.4, "reassembly\n(headers only)", fontsize=SM, ha="center", va="center", linespacing=1.05)
    arrow(ax, (R[0] + 1.3, 26.5), (54.8, 26.5))
    ax.text(52.75, 25.2, "complete", fontsize=SM - 0.6, ha="center", va="top")
    curve(ax, (R[0], 25.2), (51.0, 9.0), color=LINE_GREY, ls=(0, (3, 2)))
    ax.text(51.4, 9.0, "partial: scored and logged,\nnot displayed; < 4 samples:\nno decision", fontsize=SM,
            va="center", linespacing=1.12)
    for k in range(12):
        ax.add_patch(plt.Rectangle((55.0, 20.5 + k), 1.4, 0.9, fc=plt.cm.Greys(0.25 + 0.05 * (k % 7)),
                                   ec="#6F6F6F", lw=0.4))
    ax.text(55.7, 34.9, "101", ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(55.7, 33.4, "features", ha="center", va="center", fontsize=SM)
    ax.text(56.6, 19.6, "received\nsamples only", ha="right", va="top", fontsize=SM, linespacing=1.05)
    ax.text(65.0, 41.4, "Pre-trained HistGB, M = 300 trees", ha="center", va="center", fontsize=LBL + 0.5,
            fontweight="bold", color=TEAL)
    fork, S = (56.8, 26.5), (72.0, 26.5)
    for y, lab, v in ((35.0, r"$f_1$", 0), (28.3, r"$f_2$", 1), (16.8, r"$f_M$", 2)):
        curve(ax, fork, (60.0, y), color=TEAL)
        mini_tree(ax, 63.0, y + 1.5, 0.8, TEAL, v)
        ax.text(66.3, y - 0.6, lab, fontsize=LBL, va="center")
        curve(ax, (67.9, y - 0.6), (S[0] - 1.65, S[1] + 0.22 * (y - S[1])), color=TEAL, head=False)
    ax.text(63.0, 23.0, r"$\vdots$", ha="center", va="center", fontsize=13, color=TEAL)
    node(ax, S, 1.65, r"$\Sigma$", fc="#E8F1EC", ec=TEAL, fs=LBL + 2)
    arrow(ax, (S[0] + 1.65, 26.5), (74.9, 26.5), color=TEAL)
    node(ax, (76.15, 26.5), 1.25, r"$\sigma$")
    arrow(ax, (77.4, 26.5), (79.1, 26.5))
    ax.text(78.25, 27.6, "$p$", fontsize=LBL, ha="center")
    node(ax, (80.4, 26.5), 1.3, r"$\theta$")
    ax.text(80.4, 23.4, r"$\theta = 0.45$", fontsize=SM, ha="center")
    ax.text(80.4, 31.6, "$\\hat{y} \\in \\{0,1\\}$\nper unit", fontsize=SM, ha="center", va="center",
            linespacing=1.1)

    # ---------------- reporting
    A = (84.9, 26.5)
    arrow(ax, (81.7, 26.5), (A[0] - 1.3, 26.5))
    node(ax, A, 1.3, "$a$")
    ax.text(85.6, 20.3, "evidence age $a(t) = t - t^{*}_{\\rm acq}$\nfresh if $a \\leq \\tau$, $\\tau$ = 30 min",
            fontsize=SM, ha="right", va="center", linespacing=1.15)
    rows = ((36.0, "Anomaly-only", ["label", "stale"]), (28.6, "Freshness-only", ["label", "unknown"]),
            (19.8, "Contact-aware", ["label", "deferred", "silence"]))
    for y, name, chips in rows:
        curve(ax, (A[0] + 1.3, 26.5), (88.2, y))
        ax.text(88.5, y + 1.1, name, fontsize=LBL, fontweight="bold", va="center")
        for k, c in enumerate(chips):
            chip(ax, 88.6 + 2.75 * k, y - 1.7, c)
    ax.text(92.65, 16.9, "$c{=}0$", fontsize=SM - 0.6, ha="center", va="center")
    ax.text(95.4, 16.9, "$c{=}1$", fontsize=SM - 0.6, ha="center", va="center")
    items = [("label", "nominal / anomalous"), ("stale", "stale label"), ("unknown", "unknown"),
             ("deferred", "contact-deferred"), ("silence", "unexpected silence")]
    for k, (c, lab) in enumerate(items):
        x, y = 66.6 + 12.4 * (k % 2), 12.0 - 2.1 * (k // 2)
        chip(ax, x, y - 0.6, c, w=1.8, h=1.2)
        ax.text(x + 2.3, y, lab, fontsize=SM, va="center")

    # ---------------- predeclared contact plan -> spacecraft (when to send) and contact-aware reporting
    xs = [3.0, 6.0, 10.5, 13.5, 19.5, 23.0, 36.0]
    for k, (a, b) in enumerate(zip(xs[:-1], xs[1:])):
        ax.add_patch(Rectangle((a, 2.3), b - a, 2.0, fc="#DDE8F0" if k % 2 == 0 else "white", ec=LINE_GREY, lw=.6))
        ax.text((a + b) / 2, 3.3, str(1 - k % 2), fontsize=SM, ha="center", va="center")
    ax.text(19.5, 5.6, "predeclared contact $c(t)$ from SGP4 passes (120 s grace for reporting)", fontsize=SM,
            ha="center", va="center")
    arrow(ax, (store[0], 6.6), (store[0], 22.6), color=LINE_GREY, lw=1.0)
    path_arrow(ax, [(36.0, 3.3), (94.0, 3.3), (94.0, 15.9)], color=LINE_GREY, lw=1.0)
    ax.text(94.6, 9.0, "$c(t)$", fontsize=SM, va="center")
    ax.text(64.0, 1.35, "The ground station reads only its UDP socket and the contact plan; "
            "labels stay with the independent evaluator.", fontsize=SM - 0.4, ha="center", va="center")
    fig.subplots_adjust(left=0.004, right=0.996, top=0.996, bottom=0.004)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, format="pdf")
    plt.close(fig)
    print("SAVED", OUT)


if __name__ == "__main__":
    main()
