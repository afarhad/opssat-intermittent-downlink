"""Experiments 3 and 4: Table 9 measures for the additional simulations, next to the published scenarios.

Uses the ORIGINAL evaluator (analyze_run.analyze, aggregate_matrix.flat) on temporary copies of the raw logs. Before any
result is computed, every run must differ from published S1 with the same seed only in the intended setting.

  python/.venv/bin/python analysis/scripts/exp34_analyze.py            finished runs of online/results/matrix_extra
  python/.venv/bin/python analysis/scripts/exp34_analyze.py --test     the short test runs
"""
import argparse
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "online/ns3_histgb/src"), str(ROOT / "analysis/scripts")]
from aggregate_matrix import ci, flat  # noqa: E402
from analyze_run import HB, analyze, load_model  # noqa: E402
from check_delivery_table import RAW, P  # noqa: E402

M = ROOT / "online/results/matrix_v1"
OUT = ROOT / "analysis/results/exp34_per_elevation"
EXTRA = {"PER005": (0.05, 1), "PER010": (0.10, 1), "EL05_PER020": (0.2, 5), "EL10_PER020": (0.2, 10)}
ORDER = ["S0", "PER005", "PER010", "S1", "S2", "EL05_PER020", "EL10_PER020", "S3"]


def plan_of(base, scen, test):
    el = EXTRA[scen][1] if scen in EXTRA else 1
    return M / "contact_plan/expected_contact.csv" if el == 1 and not test else base / f"contact_plan_el{el:02d}/expected_contact.csv"


def check_settings(run, scen, seed, test):
    a, b = (pd.read_csv(p / "run_parameters.csv", dtype=str, keep_default_na=False).iloc[0] for p in (run, M / "S1" / f"seed_{seed:02d}"))
    diff = {k: (b[k], a[k]) for k in a.index if a[k] != b[k]}
    allowed = {"gateway_phy_error_rate"} | ({"horizon_ms", "source_rows"} if test else set())
    assert set(diff) <= allowed, (scen, seed, diff)
    assert float(a.gateway_phy_error_rate) == EXTRA[scen][0]
    if not test:  # identical onboard frames; only transmission times may differ
        f = [pd.read_csv(p / "spacecraft_frames.csv").query("event == 'stored'").drop(columns="store_occupancy")
             .reset_index(drop=True) for p in (run, M / "S1" / f"seed_{seed:02d}")]
        assert f[0].equals(f[1]), (scen, seed, "onboard frames differ")
    return diff


def one(job):
    run, scen, seed, plan, truth = job
    golden = pd.read_csv(HB / "golden/reference_scores.csv", usecols=["segment_id", "decision", "probability"])
    with tempfile.TemporaryDirectory() as t:
        t = Path(t) / run.name
        t.mkdir()
        for f in RAW:
            shutil.copy(run / f, t / f)
        res = analyze(t, truth, plan, model=load_model(), golden=golden)
        u = pd.read_csv(t / "eval_units.csv")
    r = flat(res, scen, seed)
    c = u[u.category == "complete"].lat_total_s
    r.update(latency_median_complete_s=c.median(), latency_p95_complete_s=c.quantile(.95))
    tr = pd.read_csv(truth).merge(u[["unit", "category"]], on="unit", how="left")
    for lab, nm in ((1, "anomalous"), (0, "nominal")):
        r[f"complete_share_{nm}"] = (tr[tr.label == lab].category == "complete").mean()
    r["complete_share"] = r["units_complete"] / len(tr)
    r["coverage_always_shown"] = r["occ_anomaly_only_nominal"] + r["occ_anomaly_only_anomalous"] + r["occ_anomaly_only_stale_label"]
    r["coverage_age_aware"] = r["occ_contact_aware_nominal"] + r["occ_contact_aware_anomalous"]
    for p, q in (("always_shown", "anomaly_only"), ("age_aware", "contact_aware")):
        w = r[f"miss_exposure_h_{q}"] + r[f"false_exposure_h_{q}"]
        L = w + r[f"correct_h_{q}"]
        r[f"conditional_error_{p}"] = w / L if L > 0 else np.nan
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    base = ROOT / "online/results" / ("matrix_extra_test" if a.test else "matrix_extra")
    OUT.mkdir(parents=True, exist_ok=True)
    truth = base / "test_truth.csv" if a.test else M / "replay_truth_used.csv"
    jobs = []
    for s in ORDER:
        d = base / s if s in EXTRA else M / s
        if s not in EXTRA and a.test:
            continue
        for run in sorted(d.glob("seed_??")) if d.is_dir() else []:
            if (run / "run_summary.csv").is_file():
                k = int(run.name[-2:])
                if s in EXTRA:
                    print(s, k, "differs from S1 only in:", check_settings(run, s, k, a.test) or "contact plan")
                jobs.append((run, s, k, plan_of(base, s, a.test), truth))
    with ProcessPoolExecutor(4) as ex:
        df = pd.DataFrame(list(ex.map(one, jobs)))
    print("integrity (all must be 1 / 0 / 0):", df.parity_complete_vs_offline.min(),
          df.parity_python_rescore_disagreements.max(), df.report_disagreement_s.max())
    extra = {"Complete segments (%)": ("complete_share", 100), "Complete, anomalous (%)": ("complete_share_anomalous", 100),
             "Complete, nominal (%)": ("complete_share_nominal", 100),
             "Latency median, complete only (h)": ("latency_median_complete_s", 1 / 3600),
             "Latency p95, complete only (h)": ("latency_p95_complete_s", 1 / 3600),
             "Coverage, always shown (%)": ("coverage_always_shown", 100), "Coverage, age-aware (%)": ("coverage_age_aware", 100),
             "Conditional error, always shown (%)": ("conditional_error_always_shown", 100),
             "Conditional error, age-aware (%)": ("conditional_error_age_aware", 100)}
    rec = []
    for nm, (col, k) in {**{n: (v[0], v[1]) for n, v in P.items()}, **extra}.items():
        for s in df.scenario.unique():
            x = pd.to_numeric(df[df.scenario == s][col])
            m, lo, _ = ci(x)
            rec.append(dict(measure=nm, scenario=s, seeds=len(x), mean=m * k, ci95_half=(m - lo) * k))
    rec = pd.DataFrame(rec)
    sfx = "_test" if a.test else ""
    df.to_csv(OUT / f"per_seed{sfx}.csv", index=False)
    rec.to_csv(OUT / f"delivery_table{sfx}.csv", index=False)
    rec["v"] = [f"{m:.3f}" + (f" ±{h:.3f}" if h > 1e-9 else "") for m, h in zip(rec["mean"], rec.ci95_half)]
    print(rec.pivot(index="measure", columns="scenario", values="v")
          .reindex(index=rec.measure.unique(), columns=df.scenario.unique()).to_string())
    print(df.groupby("scenario", sort=False).size().to_string())


if __name__ == "__main__":
    main()
