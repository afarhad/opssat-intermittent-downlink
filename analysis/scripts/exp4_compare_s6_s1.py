"""Experiment 4: S6 (minimum elevation 5 deg) minus S1 (1 deg), both at PER 0.2, with Welch 95% intervals over the seeds.

  python/.venv/bin/python analysis/scripts/exp4_compare_s6_s1.py   -> results/exp34_per_elevation/s6_minus_s1.csv
"""
from pathlib import Path

import pandas as pd
from scipy import stats

D = Path(__file__).resolve().parents[1] / "results/exp34_per_elevation"
d = pd.read_csv(D / "per_seed.csv")
COLS = {"frame_delivery_ratio": 100, "complete_share": 100, "complete_share_anomalous": 100, "complete_share_nominal": 100,
        "recall_system_complete_only": 1, "recall_system": 1, "f1_complete": 1, "latency_median_complete_s": 1 / 3600,
        "latency_p95_complete_s": 1 / 3600, "latency_median_s": 1 / 3600, "latency_p95_s": 1 / 3600, "coverage_always_shown": 100,
        "coverage_age_aware": 100, "conditional_error_always_shown": 100, "conditional_error_age_aware": 100,
        "miss_exposure_h_anomaly_only": 1, "miss_exposure_h_contact_aware": 1, "occ_contact_aware_unexpected_silence": 100}
rows = []
for c, k in COLS.items():
    a, b = (d[d.scenario == s][c] * k for s in ("EL05_PER020", "S1"))
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    m, h = a.mean() - b.mean(), stats.t.ppf(.975, df) * (va + vb) ** .5
    rows.append(dict(measure=c, n_s6=len(a), n_s1=len(b), s6=a.mean(), s1=b.mean(), difference=m, lo=m - h, hi=m + h, excludes_zero=(m - h) * (m + h) > 0))
r = pd.DataFrame(rows)
r.to_csv(D / "s6_minus_s1.csv", index=False)
print(r.round(3).to_string(index=False))
