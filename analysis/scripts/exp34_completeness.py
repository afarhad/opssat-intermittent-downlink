"""Experiments 3 and 4: does the share of complete segments agree with (1 - PER)^n?

If every telemetry frame is lost independently with probability PER and there is no retransmission, a segment of n
frames is complete with probability (1 - PER)^n. Two expectations are compared with the logs:
  nominal    PER = configured gateway packet error rate
  measured   PER = measured frame loss of the same scenario
A Poisson-binomial SD (independent segments and seeds) gives z. Independence is also tested directly on the frame
sequence: P(loss | previous frame lost) against P(loss | previous frame received), in transmission order.
Denominator: all 529 segments, as in Table 9.

  python/.venv/bin/python analysis/scripts/exp34_completeness.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
M, X = ROOT / "online/results/matrix_v1", ROOT / "online/results/matrix_extra"
OUT = ROOT / "analysis/results/exp34_per_elevation"
SC = [("S0", M, 0.), ("PER005", X, .05), ("PER010", X, .10), ("S1", M, .2), ("S2", M, .5), ("S3", M, 0.),
      ("EL05_PER020", X, .2), ("EL10_PER020", X, .2)]
BINS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 99)]

truth = pd.read_csv(M / "replay_truth_used.csv")
units, frames = [], []
for s, base, per in SC:
    for run in sorted((base / s).glob("seed_??")):
        if not (run / "run_summary.csv").is_file():
            continue
        k = int(run.name[-2:])
        sc = pd.read_csv(run / "spacecraft_frames.csv")
        f = sc[sc.event == "stored"][["unit", "frame_index"]].merge(
            sc[sc.event == "sent_to_feeder_mac"][["unit", "frame_index", "time_ns"]], how="left")
        rx = pd.read_csv(run / "ground_frames_rx.csv").query("status == 'valid' and intake == 'accepted'")
        f = f.merge(rx[["unit", "frame_index"]].assign(ok=1), how="left").fillna({"ok": 0})
        f["scenario"], f["seed"] = s, k
        frames.append(f)
        d = pd.read_csv(run / "ground_unit_decisions.csv")
        u = truth[["unit", "label"]].merge(f.groupby("unit").size().rename("n").reset_index())
        u["complete"] = u.unit.isin(d[(d.outcome == "classified") & (d.status == "complete")].unit)
        u["all_rx"] = u.unit.map(f.groupby("unit").ok.min()).astype(bool)
        assert len(u) == 529 and not (u.complete & ~u.all_rx).any()
        u["scenario"], u["seed"], u["per"] = s, k, per
        units.append(u)
u, f = pd.concat(units), pd.concat(frames)
rows = []


def compare(g, name, per_bin, seeds):
    r = dict(scenario=name, frames_per_segment=per_bin, seeds=seeds, segments_per_seed=len(g) // seeds,
             observed_complete=g.complete.sum() / seeds, observed_share=g.complete.mean(), all_frames_received_share=g.all_rx.mean())
    loss = 1 - f[f.scenario == name].ok.mean()
    for lab, p in (("nominal", g.per.iloc[0]), ("measured", loss)):
        q = (1 - p) ** g.n
        sd = np.sqrt((q * (1 - q)).sum())
        r.update({f"per_{lab}": p, f"expected_complete_{lab}": q.sum() / seeds, f"expected_share_{lab}": q.mean(),
                  f"z_{lab}": (g.complete.sum() - q.sum()) / sd if sd > 0 and g.per.iloc[0] > 0 else np.nan})
    return r


for s, g in u.groupby("scenario", sort=False):
    k = g.seed.nunique()
    rows.append(compare(g, s, "all", k))
    rows += [compare(g[g.n.between(a, b)], s, f"{a}-{b}" if a < b else f"{a}", k) for a, b in BINS]
rows = pd.DataFrame(rows)
rows.to_csv(OUT / "completeness_check.csv", index=False)
print(rows[["scenario", "frames_per_segment", "seeds", "observed_complete", "expected_complete_nominal", "z_nominal", "per_measured",
            "expected_complete_measured", "z_measured"]].round(3).to_string(index=False))
ind = []
for (s, k), g in f[f.time_ns.notna()].sort_values(["time_ns", "unit", "frame_index"], kind="stable").groupby(["scenario", "seed"], sort=False):
    lost = 1 - g.ok.to_numpy()
    same = np.diff(g.time_ns.to_numpy()) <= 25e6  # consecutive frames of one transmission burst (20 ms interval)
    ind.append(dict(scenario=s, seed=k, a=(lost[1:] * lost[:-1] * same).sum(), b=(lost[:-1] * same).sum(),
                    c=(lost[1:] * (1 - lost[:-1]) * same).sum(), d=((1 - lost[:-1]) * same).sum()))
ind = pd.DataFrame(ind).groupby("scenario", sort=False)[list("abcd")].sum()
ind["p_loss_after_loss"], ind["p_loss_after_reception"] = ind.a / ind.b, ind.c / ind.d
ind = ind.rename(columns=dict(a="loss_after_loss", b="previous_lost", c="loss_after_reception", d="previous_received"))
ind.to_csv(OUT / "loss_independence.csv")
print(ind.round(4).to_string())
print("segments with all frames received but not complete:", int((u.all_rx & ~u.complete).sum()))
nd = f[(f.scenario == "S0") & (f.ok == 0)]
print("S0 frames not received:", nd[["seed", "unit", "frame_index", "time_ns"]].to_string(index=False))
