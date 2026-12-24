"""Supporting numbers quoted in the revised text (stored logs only).

  python/.venv/bin/python analysis/scripts/manuscript_numbers.py   -> analysis/results/manuscript_numbers/
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "analysis/results"
O = R / "manuscript_numbers"
O.mkdir(exist_ok=True)
t = pd.read_csv(ROOT / "online/results/matrix_v1/replay_truth_used.csv")
t["frames"] = (t.n_samples + 31) // 32
sc = pd.read_csv(ROOT / "online/results/matrix_v1/S0/seed_01/spacecraft_frames.csv").query("event == 'stored'")
assert (t.set_index("unit").frames == sc.groupby("unit").size()).all()  # frames formed onboard
t["duration_s"] = (t.last_acquisition_ns - t.first_acquisition_ns) / 1e9
a = t.groupby("label")[["n_samples", "duration_s", "frames"]].agg(["mean", "median", "count"])
a.columns = ["_".join(c) for c in a.columns]
a.to_csv(O / "segment_size_by_class.csv")
print(a.T.round(2).to_string())
p = {"S0": 0, "PER005": .05, "PER010": .1, "S1": .2, "S2": .5, "EL05_PER020": .2}
e = pd.DataFrame([dict(scenario=s, per=q, expected_complete_anomalous_pct=100 * ((1 - q) ** t.frames[t.label == 1]).mean(),
                       expected_complete_nominal_pct=100 * ((1 - q) ** t.frames[t.label == 0]).mean(),
                       expected_complete_pct=100 * ((1 - q) ** t.frames).mean()) for s, q in p.items()])
e.to_csv(O / "expected_complete_by_class.csv", index=False)
print(e.round(2).to_string(index=False))
d = pd.read_csv(R / "exp34_per_elevation/per_seed.csv")
ps = d.groupby("scenario").complete_share_anomalous.agg(["mean", "size"])
print(ps.round(4).T.to_string())
last = t.last_acquisition_ns.max() / 1e9
print("last acquisition", last)
fl = []
for s in ("S0", "S1", "S2", "S3"):
    for q in sorted((ROOT / "online/results/matrix_v1" / s).glob("seed_??")):
        g = pd.read_csv(q / "ground_unit_decisions.csv").query("outcome == 'classified'")
        w = pd.cut(g.decision_ns / 1e9, [0, 5539, 11538, 35340, 41019, 42000], labels=["P1", "P2", "P3", "P4", "P5"])
        fl.append(dict(scenario=s, seed=q.name[-2:], classified=len(g), **w.value_counts(sort=False).to_dict()))
fl = pd.DataFrame(fl)
fl.to_csv(O / "decisions_per_pass.csv", index=False)
print(fl.groupby("scenario").mean(numeric_only=True).round(1).to_string())
