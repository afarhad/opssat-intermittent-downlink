"""Experiment 4: number and duration of contact windows for each minimum elevation (stored contact plans only).

Useful windows start before the last acquisition of the replay (later ones can deliver stored frames, but no channel is
still active, so no reporting metric can change).

  python/.venv/bin/python analysis/scripts/exp4_contact_windows.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
M, X = ROOT / "online/results/matrix_v1", ROOT / "online/results/matrix_extra"
truth = pd.read_csv(M / "replay_truth_used.csv")
end_acq = truth.last_acquisition_ns.max() / 1e9
el = pd.read_csv(M / "contact_plan/elevation_1s.csv")
rows = []
for deg, f in ((1, M / "contact_plan/expected_contact.csv"), (5, X / "contact_plan_el05/expected_contact.csv"),
               (10, X / "contact_plan_el10/expected_contact.csv")):
    if not f.is_file():
        print(deg, "contact plan NOT AVAILABLE")
        continue
    p = pd.read_csv(f).query("expected == 1")
    for i, r in enumerate(p.itertuples(), 1):
        a, b = r.start_ms / 1e3, r.end_ms / 1e3
        w = el[(el.t_s >= a) & (el.t_s < b)].elevation_deg
        rows.append(dict(min_elevation_deg=deg, window=i, start_s=a, end_s=b, duration_s=b - a, peak_elevation_deg=w.max(),
                         lowest_elevation_deg=w.min(), before_end_of_acquisition=a < end_acq,
                         segments_ending_before_window=int((truth.last_acquisition_ns / 1e9 < b).sum())))
d = pd.DataFrame(rows)
d.to_csv(ROOT / "analysis/results/exp34_per_elevation/contact_windows.csv", index=False)
print("last acquisition:", end_acq, "s\n", d.round(2).to_string(index=False))
print(d.groupby("min_elevation_deg").duration_s.agg(["count", "sum", "min", "max"]).to_string())
