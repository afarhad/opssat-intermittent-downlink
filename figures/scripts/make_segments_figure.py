"""Figure 2: representative nominal and anomalous training segments of the nine OPS-SAT channels.

Measured data only (datasets/OPSSAT-AD-v2/original/{segments,dataset}.csv). For each channel and class the
training segment whose length is closest to the median length of that channel/class is drawn (ties: smallest
segment id); this predeclared rule is the one used for the earlier version of the figure. CADC0884 has no
anomalous segment.

  python/.venv/bin/python figures/scripts/make_segments_figure.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/OPSSAT-AD-v2/original"
OUT = ROOT / "figures/output/segments/seg.pdf"
CHANNELS = [("CADC0872", "magnetometer 0"), ("CADC0873", "magnetometer 1"), ("CADC0874", "magnetometer 2"),
            ("CADC0884", "photodiode 1"), ("CADC0886", "photodiode 2"), ("CADC0888", "photodiode 3"),
            ("CADC0890", "photodiode 4"), ("CADC0892", "photodiode 5"), ("CADC0894", "photodiode 6")]
NOMINAL, ANOMALOUS = "#25679C", "#C33932"


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 7, "axes.labelsize": 7.5, "xtick.labelsize": 6.3,
        "ytick.labelsize": 6.3, "legend.fontsize": 7, "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black", "axes.linewidth": 0.6,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
        "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"})


def load():
    raw = pd.read_csv(DATA / "segments.csv")
    meta = pd.read_csv(DATA / "dataset.csv")
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, format="mixed")
    raw = raw.sort_values(["channel", "segment", "timestamp"], kind="stable")
    lens = raw.groupby(["channel", "segment"], sort=False).size().rename("length").reset_index()
    return raw, meta.merge(lens, on=["channel", "segment"], how="left", validate="one_to_one")


def select(meta, channel, label):
    c = meta[(meta.channel == channel) & (meta.train == 1) & (meta.anomaly == label)].copy()
    if c.empty:
        return None
    c["distance"] = (c.length - c.length.median()).abs()
    c["key"] = c.segment.astype(str)
    return c.sort_values(["distance", "key"], kind="stable").iloc[0].segment


def main():
    style()
    raw, meta = load()
    fig, axes = plt.subplots(3, 3, figsize=(3.5, 3.9))
    rows = []
    for k, (ch, name) in enumerate(CHANNELS):
        ax = axes.flat[k]
        for lab, color, text in ((0, NOMINAL, "Nominal"), (1, ANOMALOUS, "Anomalous")):
            seg = select(meta, ch, lab)
            if seg is None:
                continue
            y = raw[(raw.channel == ch) & (raw.segment == seg)].value.to_numpy(float)
            y = y * 1e5 if k < 3 else y  # magnetometer values are of order 1e-5; the scale is stated in the caption
            ax.plot(np.arange(len(y)), y, color=color, lw=0.8, label=text)
            rows.append({"channel": ch, "class": text, "segment": seg, "n_samples": len(y)})
        ax.margins(x=0.02, y=0.08)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        ax.xaxis.set_major_locator(plt.MaxNLocator(3, integer=True))
        ax.grid(alpha=0.15, lw=0.4)
        ax.text(0.5, -0.36, f"({chr(97 + k)}) {ch}", transform=ax.transAxes, ha="center", va="top", fontsize=7)
    fig.supxlabel("Sample index within segment", fontsize=7.5, y=0.045)
    fig.supylabel("Recorded value", fontsize=7.5, x=0.01)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.005), handlelength=1.8)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.985, bottom=0.17, wspace=0.42, hspace=0.78)
    fig.savefig(OUT, format="pdf")
    pd.DataFrame(rows).to_csv(ROOT / "figures/source_data/figure2_selected_segments.csv", index=False)
    print("SAVED", OUT)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
