"""Evidence on the SNS3 queue overflows, from the stored simulation logs only (no simulation).

For every finished run: number, first and last time of the "SatQueue is full" warnings (log_warning), and the telemetry
frames sent (spacecraft_frames.csv) and received (ground_frames_rx.csv) before and after the first warning, with the
delay from the feeder MAC to the ground application. The warning names the queue class but not the queue instance.

  python/.venv/bin/python analysis/scripts/queue_overflow.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis/results/queue_overflow"
OUT.mkdir(parents=True, exist_ok=True)
KEY = ["apid", "seq_count", "unit", "frame_index"]
RUNS = [(s, p) for base, ss in ((ROOT / "online/results/matrix_v1", ("S0", "S1", "S2", "S3")),
                                (ROOT / "online/results/matrix_extra", ("PER005", "PER010", "EL05_PER020")))
        for s in ss for p in sorted((base / s).glob("seed_??")) if (p / "run_summary.csv").is_file()]
rows, kinds = [], set()
for s, p in RUNS:
    txt = (p / "log_warning").read_text().splitlines()
    kinds |= {re.sub(r"[\d.]+(e\+\d+)?", "N", x) for x in txt if x.strip()}
    w = np.array([float(re.search(r"at: \+?([\d.e+]+)s", x).group(1)) for x in txt if x.startswith("SatQueue is full")])
    f = pd.read_csv(p / "spacecraft_frames.csv")
    f = f[f.event == "sent_to_feeder_mac"][KEY + ["time_ns"]]
    g = pd.read_csv(p / "ground_frames_rx.csv")
    g = g[g.status == "valid"][KEY + ["time_ns"]]
    m = f.merge(g, on=KEY, how="left", suffixes=("", "_rx"), validate="one_to_one")
    t, ok = m.time_ns / 1e9, m.time_ns_rx.notna()
    d = (m.time_ns_rx - m.time_ns) / 1e6
    post = t >= w.min()
    r = dict(scenario=s, seed=int(p.name[-2:]), warnings=len(w), first_warning_s=w.min(), last_warning_s=w.max(),
             frames_sent=len(m), max_store_drop=int(pd.read_csv(p / "run_summary.csv").frames_store_overflow.iloc[0]))
    for k, q in (("before", ~post), ("after", post)):
        r |= {f"sent_{k}": int(q.sum()), f"received_{k}": int((q & ok).sum()), f"delay_median_ms_{k}": d[q].median(),
              f"delay_max_ms_{k}": d[q].max()}
    a, b = t[post].min(), t[post].max()
    r["warnings_while_sending_after"] = int(((w >= a) & (w <= b)).sum())
    rows.append(r)
d = pd.DataFrame(rows)
d.to_csv(OUT / "per_run.csv", index=False)
g = d.groupby("scenario", sort=False)
s = g.agg(runs=("seed", "size"), warnings_min=("warnings", "min"), warnings_max=("warnings", "max"),
          first_warning_min_s=("first_warning_s", "min"), first_warning_max_s=("first_warning_s", "max"),
          sent_before=("sent_before", "sum"), received_before=("received_before", "sum"),
          sent_after=("sent_after", "sum"), received_after=("received_after", "sum"),
          warnings_while_sending_after=("warnings_while_sending_after", "min"),
          delay_median_ms_before=("delay_median_ms_before", "median"), delay_median_ms_after=("delay_median_ms_after", "median"),
          delay_max_ms_after=("delay_max_ms_after", "max"))
s["delivered_before_pct"] = 100 * s.received_before / s.sent_before
s["delivered_after_pct"] = 100 * s.received_after / s.sent_after
p = s.received_before.add(s.received_after) / s.sent_before.add(s.sent_after)
s["z_after_minus_before"] = (s.delivered_after_pct - s.delivered_before_pct) / 100 / np.sqrt(p * (1 - p) * (1 / s.sent_before + 1 / s.sent_after))
s.to_csv(OUT / "summary.csv")
print("warning texts:", kinds)
print(s.T.round(3).to_string())
