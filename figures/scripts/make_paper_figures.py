"""Figures and source data for the revised offline paper (tuned HistGB detector).

Reads only finished, verified result folders (never trains or re-evaluates):
  histgb_study/cv                    phase-1 nested CV (locked configuration, pooled OOF predictions)
  histgb_study/test_histgb           one-shot official-test evaluation of the locked HistGB
  feature_transfer_v4_mlp_histgb_ensemble/summary.csv   HistGB feature-set CV results (V4 protocol)
  feature_transfer_fc_ops_v4_official_test               HistGB 18/110 official-test results

Writes figures/output/offline/*.pdf and figures/source_data/*.csv.

  python figures/scripts/make_paper_figures.py --root /path/to/space_research
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MPath
from figure_style import journal_style, four_sides, save_pdf

GREY, DARK, ACCENT = "#9A9A9A", "#2B2B2B", "#1F4E79"


def paper_font():
    """Same family as the paper body (Nimbus Roman = Times clone of elsarticle 'times'); Times-style maths."""
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
                         "mathtext.fontset": "stix"})


def sub_caption(fig, ax, text, pad=0.035):
    """Place a sub-figure label such as '(a) ...' centred below the axis and its tick labels."""
    fig.canvas.draw()
    bb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    pos = ax.get_position()
    fig.text((pos.x0 + pos.x1) / 2, bb.y0 - pad, text, ha="center", va="top", fontsize=8.6)


def theta_curve(cv, locked):
    rows, probs, labels = [], [], []
    for k in range(5):
        z = np.load(cv / "runs" / locked / f"fold{k}" / "det" / "pred.npz")
        probs.append(z["outer_probs"])
        labels.append(z["outer_labels"])
    p, y = np.concatenate(probs), np.concatenate(labels).astype(bool)
    for th in np.round(np.arange(0.05, 0.951, 0.01), 2):
        pr = p >= th
        tp, fp, fn = int((pr & y).sum()), int((pr & ~y).sum()), int((~pr & y).sum())
        rows.append({"theta": th, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                     "f1": 2 * tp / max(2 * tp + fp + fn, 1), "fp": fp, "fn": fn})
    return pd.DataFrame(rows), len(y), int(y.sum())


def fig_theta_confusion(curve, n, npos, theta, cm, out):
    journal_style()
    paper_font()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.55, 1]})
    a.plot(curve.theta, curve.f1, color=DARK, lw=1.6, label="F1")
    a.plot(curve.theta, curve.precision, color=DARK, lw=1.1, ls="--", label="Precision")
    a.plot(curve.theta, curve.recall, color=DARK, lw=1.1, ls=":", label="Recall")
    a.axvline(theta, color=ACCENT, lw=1.0)
    a.axvline(0.5, color=GREY, lw=0.8, ls="-.")
    a.text(theta - 0.012, 0.995, rf"$\theta$={theta:.2f}", rotation=90, ha="right", va="top", fontsize=7.6,
           color=ACCENT)
    a.text(0.512, 0.995, "0.50", rotation=90, ha="left", va="top", fontsize=7.6, color="black")
    a.set_xlim(0.05, 0.95)
    a.set_ylim(0.82, 1.0)
    a.set_xlabel(r"Decision threshold $\theta$")
    a.set_ylabel("Score (pooled CV OOF)")
    a.legend(loc="lower center", ncol=3, frameon=False, fontsize=7.4, handlelength=1.8)
    four_sides(a)
    pct = 100 * cm / cm.sum(axis=1, keepdims=True)
    b.imshow(pct, cmap=plt.cm.Greys, vmin=0, vmax=140, interpolation="nearest")
    for (i, j), v in np.ndenumerate(pct):
        b.text(j, i, f"{int(cm[i, j])}\n({v:.1f}%)", ha="center", va="center", fontsize=8.6,
               color="white" if v > 60 else "black")
    b.set_xticks([0, 1], labels=["Nominal", "Anomalous"], fontsize=7.6)
    b.set_yticks([0, 1], labels=["Nominal", "Anomalous"], fontsize=7.6, rotation=90, va="center")
    b.set_xlabel("Predicted")
    b.set_ylabel("Actual")
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.25, top=0.97, wspace=0.32)
    sub_caption(fig, a, f"(a) Threshold sensitivity, {n:,} training segments (pooled CV)")
    sub_caption(fig, b, "(b) Official test, 529 segments")
    save_pdf(fig, out)


def fig_theta(curve, n, theta, out):
    """Threshold sensitivity on pooled out-of-fold predictions (single column)."""
    journal_style()
    paper_font()
    fig, a = plt.subplots(figsize=(3.5, 2.45))
    a.plot(curve.theta, curve.f1, color="#1F4E79", lw=1.7, label="F1")
    a.plot(curve.theta, curve.precision, color="#B23A3A", lw=1.2, ls="--", label="Precision")
    a.plot(curve.theta, curve.recall, color="#2E8B57", lw=1.3, ls=":", label="Recall")
    a.axvline(theta, color="black", lw=1.0)
    a.axvline(0.5, color="black", lw=0.8, ls="-.")
    box = dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.9)
    for th, ha, dx, tag in ((theta, "right", -0.012, "selected"), (0.5, "left", 0.012, "default")):
        f1 = float(np.interp(th, curve.theta, curve.f1))
        a.plot(th, f1, "o", ms=3.4, color="#1F4E79", zorder=5)
        a.text(th + dx, 0.848, rf"$\theta$ = {th:.2f} ({tag})" + f"\nF1 = {f1:.3f}", ha=ha, va="center",
               fontsize=7.2, color="black", bbox=box, zorder=6, multialignment=ha)
    a.set_xlim(0.05, 0.95)
    a.set_ylim(0.82, 1.0)
    a.set_xticks(np.round(np.arange(0.05, 0.951, 0.1), 2))
    a.set_yticks(np.round(np.arange(0.82, 1.001, 0.02), 2))
    a.set_xlabel(r"Decision threshold $\theta$", fontsize=9)
    a.set_ylabel(f"Score ({n:,} training segments)", fontsize=9)
    a.tick_params(labelsize=8)
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=7.6, handlelength=1.8)
    four_sides(a)
    fig.subplots_adjust(left=0.15, right=0.955, bottom=0.18, top=0.9)
    save_pdf(fig, out)


def fig_confusion(cm, out):
    """Confusion matrix on the official test split (single column, counts and row percentages)."""
    journal_style()
    paper_font()
    fig, b = plt.subplots(figsize=(3.0, 2.45))
    pct = 100 * cm / cm.sum(axis=1, keepdims=True)
    b.imshow(pct, cmap=plt.cm.Blues, vmin=0, vmax=100, interpolation="nearest")
    for (i, j), v in np.ndenumerate(pct):
        b.text(j, i, f"{int(cm[i, j])}\n({v:.1f}%)", ha="center", va="center", fontsize=9,
               color="white" if v > 55 else "black", fontweight="bold" if i == j else "normal")
    b.set_xticks([0, 1], labels=["Nominal", "Anomalous"], fontsize=8.4)
    b.set_yticks([0, 1], labels=["Nominal", "Anomalous"], fontsize=8.4, rotation=90, va="center")
    b.set_xlabel("Predicted", fontsize=9)
    b.set_ylabel("Actual", fontsize=9)
    fig.subplots_adjust(left=0.16, right=0.96, bottom=0.18, top=0.97)
    save_pdf(fig, out)


def fig_feature_sets(fs, out):
    journal_style()
    paper_font()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    x = np.arange(len(fs))
    for ax, (metric, sd, test, lab) in zip(axes, (("cv_f1", "cv_f1_sd", "test_f1", "F1"),
                                                  ("cv_prauc", None, "test_prauc", "PR-AUC"))):
        ax.bar(x, fs[metric], width=0.56, color="#D9D9D9", edgecolor=DARK, lw=0.8, label="CV (5 folds)",
               yerr=fs[sd] if sd else None, capsize=2.5, error_kw={"lw": 0.8})
        m = fs[test].notna()
        ax.scatter(x[m], fs.loc[m, test], marker="D", s=26, color=ACCENT, zorder=3, label="Official test")
        for xi, v in zip(x, fs[metric]):
            ax.text(xi, 0.8615 if lab == "F1" else 0.9415, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0)
        ax.set_xticks(x, labels=[f"{r.features}\n{r.desc}" for r in fs.itertuples()], fontsize=7.0)
        ax.set_ylim((0.86, 0.975) if lab == "F1" else (0.94, 0.995))
        ax.set_yticks(np.arange(0.86, 0.9751, 0.02) if lab == "F1" else np.arange(0.94, 0.9951, 0.01))
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))
        ax.set_ylabel(lab, labelpad=6)
        four_sides(ax)
    axes[0].legend(loc="upper left", frameon=False, fontsize=7.2)
    fig.subplots_adjust(left=0.095, right=0.99, bottom=0.33, top=0.97, wspace=0.30)
    sub_caption(fig, axes[0], r"(a) F1 (CV at nested $\theta$; test at $\theta = 0.5$)")
    sub_caption(fig, axes[1], "(b) PR-AUC (threshold-free)")
    save_pdf(fig, out)


EDGE, BLUE, TEAL = "#252525", "#286580", "#397650"


HEAD = "-|>,head_length=0.55,head_width=0.26"


def path_arrow(ax, pts, color=EDGE, lw=1.0, head=True, ls="-"):
    """Polyline/curve drawn as one patch so the arrow head is aligned with and attached to the line."""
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

def arrow(ax, p, q, color=EDGE, lw=1.1, ms=None):
    path_arrow(ax, [p, q], color=color, lw=lw)


def curve(ax, p, q, color=EDGE, lw=1.0, ls="-", head=True, stub=1.4):
    """Smooth S-shaped branch from p to q (horizontal tangents at both ends). With a head, the curve
    ends `stub` units before q and a straight horizontal segment carries the head."""
    sx = np.sign(q[0] - p[0]) or 1.0
    q0 = (q[0] - sx * stub, q[1]) if head else q
    t = np.linspace(0, 1, 60)
    s = 3 * t ** 2 - 2 * t ** 3
    pts = np.column_stack([p[0] + (q0[0] - p[0]) * t, p[1] + (q0[1] - p[1]) * s])
    if head:
        pts = np.vstack([pts, q])
    path_arrow(ax, pts, color=color, lw=lw, head=head, ls=ls)


def node(ax, xy, r, label, fc="white", ec=EDGE, fs=9.5, lw=1.1):
    ax.add_patch(Circle(xy, r, fc=fc, ec=ec, lw=lw, zorder=4))
    ax.text(xy[0], xy[1], label, ha="center", va="center", fontsize=fs, zorder=5)


def mini_tree(ax, x0, y0, sc, color, variant=0):
    """Small binary tree, root at (x0, y0); square leaves; variant changes its shape."""
    dx, dy = 2.2 * sc, 2.3 * sc
    root = (x0, y0)
    l1, r1 = (x0 - dx, y0 - dy), (x0 + dx, y0 - dy)
    if variant == 0:
        inner = {l1: [(l1[0] - dx / 2, l1[1] - dy), (l1[0] + dx / 2, l1[1] - dy)], r1: None}
    elif variant == 1:
        inner = {l1: None, r1: [(r1[0] - dx / 2, r1[1] - dy), (r1[0] + dx / 2, r1[1] - dy)]}
    else:
        inner = {l1: [(l1[0] - dx / 2, l1[1] - dy), (l1[0] + dx / 2, l1[1] - dy)],
                 r1: [(r1[0] - dx / 2, r1[1] - dy), (r1[0] + dx / 2, r1[1] - dy)]}
    for c in (l1, r1):
        ax.plot([root[0], c[0]], [root[1], c[1]], color=color, lw=0.8, zorder=2)
    ax.plot(*root, "o", ms=4.2, mfc="white", mec=color, mew=1.0, zorder=3)
    for c, kids in inner.items():
        if kids is None:
            ax.plot(*c, "s", ms=4.0, color=color, zorder=3)
            continue
        ax.plot(*c, "o", ms=4.0, mfc="white", mec=color, mew=1.0, zorder=3)
        for k in kids:
            ax.plot([c[0], k[0]], [c[1], k[1]], color=color, lw=0.8, zorder=2)
            ax.plot(*k, "s", ms=4.0, color=color, zorder=3)


def fig_architecture(lock, out):
    """Multi-branch schematic of the proposed detector (style of the original ensemble figure)."""
    c = lock["locked_config"]
    theta = lock["theta_pooled_oof"]
    journal_style()
    # same family as the paper body (Nimbus Roman = Times clone used by elsarticle 'times'); Times-style maths
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
                         "mathtext.fontset": "stix"})
    fig, ax = plt.subplots(figsize=(10, 3.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 37.5)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0.2, 0.2), 99.6, 37.1, fill=False, ec=EDGE, lw=0.8))

    # ---- input: telemetry segment
    xs = np.linspace(2.0, 9.5, 60)
    ys = 19.0 + 1.1 * np.sin(np.linspace(0, 9, 60)) * np.exp(-np.linspace(0, 1.2, 60))
    ys[38:41] += [1.4, 2.6, 1.2]
    ax.plot(xs, ys, color=EDGE, lw=1.0)
    ax.text(5.8, 23.6, "Telemetry\nsegment", ha="center", va="center", fontsize=9.2)
    ax.plot([2.4, 9.2], [16.1, 16.1], color=EDGE, lw=0.6)
    ax.text(5.8, 14.6, r"$S_j=\{(t_i,v_i)\}_{i=1}^{n_j}$", ha="center", va="center", fontsize=8.6)
    ax.text(5.8, 12.6, r"variable $n_j$", ha="center", va="center", fontsize=8.2)
    node(ax, (5.8, 6.2), 1.25, "c", fs=8.5)
    ax.text(5.8, 3.6, r"channel $c_j$", ha="center", va="center", fontsize=8.2)

    # ---- descriptor branches
    split = (11.0, 19.0)
    # (i) 18 benchmark statistics
    curve(ax, split, (17.5, 31.0), color="#6F6F6F")
    for k, h in enumerate([1.6, 2.6, 1.2, 3.2, 2.0, 2.8]):
        ax.add_patch(plt.Rectangle((18.2 + 0.85 * k, 29.6), 0.6, h, color="#7F8C99", lw=0))
    ax.text(21.0, 35.2, "18 benchmark\nstatistics", ha="center", va="center", fontsize=8.8)
    # (ii) 83 engineered descriptors, five families
    curve(ax, split, (17.5, 19.0), color="#6F6F6F")
    fams = [("48", "value / slope / gap stats"), ("13", "range, jumps, ACF"), ("16", "local history"),
            ("4", "spectral bands"), ("2", "spike flags")]
    ax.add_patch(FancyBboxPatch((17.5, 12.2), 13.6, 13.6, boxstyle="round,pad=0.02,rounding_size=0.5",
                                ec="#6F6F6F", fc="white", lw=0.8, ls="--"))
    for k, (n, lab) in enumerate(fams):
        yy = 24.0 - 2.55 * k
        ax.text(19.6, yy, n, ha="right", va="center", fontsize=8.4, fontweight="semibold")
        ax.text(20.2, yy, lab, ha="left", va="center", fontsize=8.0)
    ax.text(24.3, 27.6, "83 engineered descriptors", ha="center", va="center", fontsize=8.8)
    ax.text(24.3, 10.9, "channel-calibrated $z$ (nominal\ntraining median/IQR)", ha="center", va="center",
            fontsize=7.8, linespacing=1.1)
    # (iii) channel indicators: available, not selected
    arrow(ax, (7.05, 6.2), (17.5, 6.2), color="#9A9A9A", lw=0.9)
    for k in range(9):
        ax.add_patch(plt.Rectangle((18.0 + 1.05 * k, 5.4), 0.9, 1.6, fc="#5F6B76" if k == 3 else "white",
                                   ec="#7F7F7F", lw=0.6))
    ax.text(22.7, 3.6, "9 channel indicators\n(comparisons only)", ha="center", va="center", fontsize=8.0,
            color="black", linespacing=1.1)

    # ---- concatenation and feature vector
    cat = (36.0, 19.0)
    ax.plot([23.6, 32.6], [31.0, 31.0], color=EDGE, lw=1.0)
    curve(ax, (32.6, 31.0), (cat[0] - 0.9, cat[1] + 0.8), head=True)
    arrow(ax, (31.1, 19.0), (cat[0] - 1.2, cat[1]))
    ax.plot([27.6, 32.6], [6.2, 6.2], color="#9A9A9A", lw=1.0, ls=(0, (3, 2)))
    curve(ax, (32.6, 6.2), (cat[0] - 0.9, cat[1] - 0.8), color="#9A9A9A", ls=(0, (3, 2)), head=False)
    ax.text(32.0, 4.9, "not selected", fontsize=7.8, color="black", ha="center", va="center")
    node(ax, cat, 1.2, r"$\Vert$", fs=9)
    arrow(ax, (cat[0] + 1.2, 19.0), (39.4, 19.0))
    for k in range(12):
        ax.add_patch(plt.Rectangle((39.6, 13.0 + k), 1.4, 0.9, fc=plt.cm.Greys(0.25 + 0.05 * (k % 7)),
                                   ec="#6F6F6F", lw=0.4))
    ax.text(40.3, 27.4, "101", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(40.3, 25.7, "features", ha="center", va="center", fontsize=8.4)
    ax.text(40.3, 10.0, "non-finite $\\to$ 0\nclip $\\pm10^7$\nno scaler", ha="center", va="center",
            fontsize=7.8, linespacing=1.1)

    # ---- tree branches
    ax.text(57.0, 35.3, f"HistGB: M = {c['max_iter']} boosted trees", ha="center", va="center", fontsize=9.8,
            fontweight="bold", color=TEAL)
    fork = (42.4, 19.0)
    rows = [(30.0, "$f_1(\\mathbf{x})$", 0), (21.6, "$f_2(\\mathbf{x})$", 1), (8.0, "$f_M(\\mathbf{x})$", 2)]
    for y, lab, v in rows:
        curve(ax, fork, (50.0, y), color=TEAL)
        mini_tree(ax, 53.6, y + 1.6, 0.95, TEAL, v)
        ax.text(60.2, y - 0.8, lab, ha="left", va="center", fontsize=9.2)
        curve(ax, (64.0, y - 0.8), (71.6, 19.0 + 0.25 * (y - 19)), color=TEAL, head=False)
    ax.text(53.6, 15.5, "$\\vdots$", ha="center", va="center", fontsize=13, color=TEAL)
    ax.text(61.8, 15.5, "$\\vdots$", ha="center", va="center", fontsize=13, color=TEAL)
    ax.text(57.0, 2.4, rf"$\leq${c['max_leaf_nodes']} leaves, $\geq${c['min_samples_leaf']} samples/leaf, "
            rf"$\ell_2$ = 5, balanced class weights", ha="center", va="center", fontsize=8.0)

    # ---- aggregation, sigmoid, threshold, decision
    S = (73.4, 19.0)
    node(ax, S, 1.8, r"$\Sigma$", fc="#E8F1EC", ec=TEAL, fs=11)
    ax.text(77.0, 26.4, rf"$F_M(\mathbf{{x}})=b_0+{c['learning_rate']}\sum_{{m=1}}^{{M}}f_m(\mathbf{{x}})$",
            ha="center", va="center", fontsize=8.8)
    arrow(ax, (S[0] + 1.8, 19.0), (79.3, 19.0), color=TEAL)
    node(ax, (80.6, 19.0), 1.3, r"$\sigma$", fs=10)
    ax.text(80.6, 15.9, "sigmoid", ha="center", va="center", fontsize=8.2)
    arrow(ax, (81.9, 19.0), (86.0, 19.0))
    ax.text(84.0, 20.6, "$p_j$", ha="center", va="center", fontsize=9)
    node(ax, (87.4, 19.0), 1.4, r"$\theta$", fs=10)
    ax.text(87.4, 15.5, rf"$\theta={theta:.2f}$", ha="center", va="center", fontsize=8.8)
    curve(ax, (88.8, 19.4), (94.6, 26.0), head=True)
    curve(ax, (88.8, 18.6), (94.6, 12.0), head=True)
    ax.add_patch(Circle((95.6, 26.0), 0.95, fc="white", ec=EDGE, lw=1.0))
    ax.add_patch(Circle((95.6, 12.0), 0.95, fc="#5B4E86", ec=EDGE, lw=1.0))
    ax.text(95.6, 29.2, "Nominal", ha="center", va="center", fontsize=9.0)
    ax.text(95.6, 9.0, "Anomalous", ha="center", va="center", fontsize=9.0)
    ax.text(93.6, 21.4, r"$p_j<\theta$", ha="center", va="center", fontsize=8.0)
    ax.text(93.6, 16.6, r"$p_j\geq\theta$", ha="center", va="center", fontsize=8.0)
    fig.subplots_adjust(left=0.004, right=0.996, top=0.995, bottom=0.005)
    save_pdf(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--only", default="theta,confusion,feature_sets,architecture",
                    help="comma-separated subset of figures to write")
    a = ap.parse_args()
    only = set(a.only.split(","))
    R = a.root / "offline/opssat_study/results/offline_campaigns"
    paper = Path(__file__).resolve().parents[1]
    figs, src = paper / "output" / "offline", paper / "source_data"
    figs.mkdir(parents=True, exist_ok=True)
    src.mkdir(parents=True, exist_ok=True)
    cv = R / "histgb_study" / "cv"
    lock = json.loads((cv / "LOCKED_FINAL.json").read_text())
    locked = lock["locked_config"]["name"]
    curve, n, npos = theta_curve(cv, locked)
    curve.to_csv(src / "theta_sensitivity_cv_oof.csv", index=False)
    tp = pd.read_csv(R / "histgb_study" / "test_histgb" / "test_results" / "test_metrics_per_seed.csv")
    r = tp[(tp.model == "LOCKED") & (tp.rule == "cv_or_dev_theta")].iloc[0]
    cm = np.array([[r.tn, r.fp], [r.fn, r.tp]], float)
    assert cm.sum() == 529 and cm[1].sum() == 113
    pd.DataFrame(cm.astype(int), index=["actual_nominal", "actual_anomalous"],
                 columns=["pred_nominal", "pred_anomalous"]).to_csv(src / "confusion_tuned_histgb_test.csv")
    if "theta" in only:
        fig_theta(curve, n, lock["theta_pooled_oof"], figs / "theta_sensitivity.pdf")
    if "confusion" in only:
        fig_confusion(cm, figs / "confusion_test.pdf")
    s = pd.read_csv(R / "feature_transfer_v4_mlp_histgb_ensemble" / "summary.csv").set_index(["model", "rule"])
    ot = pd.read_csv(R / "feature_transfer_fc_ops_v4_official_test" / "test_results" / "test_summary.csv")
    otn = {m: ot[(ot.model == m) & (ot.threshold_rule == "fixed_0.5")] for m in ("HistGB_18", "HistGB_110")}
    rows = []
    for fsn, desc, test in (("F18", "benchmark", "HistGB_18"), ("F27", "+channel", None),
                            ("F101", "+engineered", None), ("F110", "all", "HistGB_110")):
        k = (f"HGB_{fsn}_H450", "nested_theta")
        t = otn[test] if test else None
        tf = float(t.f1_mean.iloc[0]) if test and "f1_mean" in t else (float(t.f1.iloc[0]) if test else np.nan)
        tpr = float(t.pr_auc_mean.iloc[0]) if test and "pr_auc_mean" in t else (float(t.pr_auc.iloc[0]) if test else np.nan)
        rows.append({"features": fsn.replace("F", ""), "desc": desc, "cv_f1": s.loc[k, "f1_mean"],
                     "cv_f1_sd": s.loc[k, "f1_sd_folds"], "cv_prauc": s.loc[k, "pr_auc_mean"], "test_f1": tf,
                     "test_prauc": tpr})
    fs = pd.DataFrame(rows)
    fs.to_csv(src / "feature_sets_histgb.csv", index=False)
    if "feature_sets" in only:
        fig_feature_sets(fs, figs / "feature_sets.pdf")
    if "architecture" in only:
        fig_architecture(lock, figs / "architecture_histgb.pdf")
    print(fs.round(4).to_string(index=False))
    print("theta at lock:", curve[curve.theta == lock["theta_pooled_oof"]].round(4).to_dict("records"))


if __name__ == "__main__":
    main()
