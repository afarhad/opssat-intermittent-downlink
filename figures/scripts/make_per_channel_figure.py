"""Per-channel F1 on the official test split (paper figure, offline phase).

Reads stored predictions and per-channel summaries only; nothing is trained or re-evaluated.
  * Proposed HistGB: histgb_study/test_histgb/test_results/test_predictions.csv (model LOCKED, theta = 0.45)
  * Re-implemented FCNN (18 statistics) and OpsSatNet (raw signal), five-seed means at theta = 0.5:
    feature_transfer_fc_ops_v4_official_test/test_results/test_per_channel.csv

Writes figures/output/offline/per_channel_test.pdf and figures/source_data/per_channel_test.csv.

  python/.venv/bin/python figures/scripts/make_per_channel_figure.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "offline/opssat_study/results/offline_campaigns"
THETA = 0.45
ORDER = ["CADC0872", "CADC0873", "CADC0874", "CADC0886", "CADC0888", "CADC0890", "CADC0892", "CADC0894"]


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7.6,
        "ytick.labelsize": 8, "legend.fontsize": 7.6, "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black", "pdf.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white"})


def proposed():
    p = pd.read_csv(RES / "histgb_study/test_histgb/test_results/test_predictions.csv")
    p = p[p.model == "LOCKED"].copy()
    p["channel"] = p.segment_id.str.split("::").str[0]
    p["pred"] = (p.prob >= THETA).astype(int)
    rows = []
    for ch, g in p.groupby("channel"):
        tp = int(((g.pred == 1) & (g.label == 1)).sum())
        fp = int(((g.pred == 1) & (g.label == 0)).sum())
        fn = int(((g.pred == 0) & (g.label == 1)).sum())
        rows.append({"model": "HistGB (proposed)", "channel": ch, "n_segments": len(g),
                     "n_anomalies": int(g.label.sum()), "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan,
                     "fp": fp, "fn": fn})
    return pd.DataFrame(rows)


def baselines():
    pc = pd.read_csv(RES / "feature_transfer_fc_ops_v4_official_test/test_results/test_per_channel.csv")
    names = {"FCNN_18": "FCNN, 18 statistics", "OPS_raw": "OpsSatNet, raw signal"}
    pc = pc[pc.model.isin(names)].copy()
    pc["model"] = pc.model.map(names)
    return pc.rename(columns={"f1_mean": "f1", "fp_mean": "fp", "fn_mean": "fn"})[
        ["model", "channel", "n_segments", "n_anomalies", "f1", "fp", "fn"]]


def main():
    style()
    d = pd.concat([baselines(), proposed()], ignore_index=True)
    out_csv = ROOT / "figures/source_data/per_channel_test.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out_csv, index=False)
    models = [("FCNN, 18 statistics", "#D9D9D9", "FCNN (18 stat.)"), ("OpsSatNet, raw signal", "#8FA9C2", "OpsSatNet"),
              ("HistGB (proposed)", "#1F4E79", "HistGB (proposed)")]
    n_anom = d[d.model == "HistGB (proposed)"].set_index("channel").n_anomalies
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    x = np.arange(len(ORDER))
    w = 0.27
    for k, (m, c, h) in enumerate(models):
        v = d[d.model == m].set_index("channel").reindex(ORDER).f1
        ax.bar(x + (k - 1) * w, v, w, color=c, edgecolor="black", lw=0.5, label=h)
    ax.set_xticks(x, [f"{c[-2:]}\n({n_anom[c]})" for c in ORDER])
    ax.set_xlim(-0.55, len(ORDER) - 0.45)
    ax.set_ylim(0.6, 1.04)
    ax.set_yticks(np.arange(0.6, 1.001, 0.1))
    ax.set_ylabel("Test F1")
    ax.set_xlabel("Channel CADC08xx (number of test anomalies)", labelpad=2)
    for s in ax.spines.values():
        s.set_linewidth(0.8)
    ax.grid(axis="y", alpha=0.15, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, handlelength=1.2,
              columnspacing=0.8, handletextpad=0.4)
    fig.subplots_adjust(left=0.135, right=0.99, bottom=0.25, top=0.88)
    out = ROOT / "figures/output/offline/per_channel_test.pdf"
    fig.savefig(out, format="pdf")
    print("SAVED", out)
    print(d.pivot(index="channel", columns="model", values="f1").round(3))


if __name__ == "__main__":
    main()
