"""Experiment 1: risk-coverage analysis of the reporting policies (existing matrix_v1 logs only).

Definitions: analysis/results/exp1_risk_coverage/DEFINITIONS.md. The display is rebuilt with the ORIGINAL
derive_display() / truth_segments() of analyze_run.py; this script only integrates time over the display states.
At tau = 30 min the results are checked against the stored per_seed_metrics.csv.

  python/.venv/bin/python analysis/scripts/exp1_risk_coverage.py                  matrix_v1 (S0-S3)
  python/.venv/bin/python analysis/scripts/exp1_risk_coverage.py --extra          also online/results/matrix_extra
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "online/ns3_histgb/src"))
import analyze_run as ar  # noqa: E402

M = ROOT / "online/results/matrix_v1"
X = ROOT / "online/results/matrix_extra"
OUT = ROOT / "analysis/results/exp1_risk_coverage"
TAUS = [1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 75, 90, 120, 180, 240, 360, 480]  # minutes
MAIN, GRACE, H = 30, 120, 3.6e12
POL = {"always_shown": "Latest label always shown", "freshness": "Freshness-aware",
       "contact": "Freshness- and contact-aware", "always_unknown": "Always-unknown"}


def one_run(job):
    scen, seed, run, plan_csv = job
    truth = pd.read_csv(M / "replay_truth_used.csv")
    dec = pd.read_csv(run / "ground_unit_decisions.csv")
    plan = ar.load_plan(plan_csv)
    horizon = int(pd.read_csv(run / "run_parameters.csv").horizon_ms.iloc[0]) * 1_000_000
    rows = []
    for tau in TAUS:
        acc = {p: dict.fromkeys(("T", "T0", "T_A", "L", "N", "W", "W_deferred", "W_silence", "false_nominal",
                                 "false_anomalous", "true_anomalous", "true_nominal"), 0.0) for p in POL}
        for ch in range(9):
            lo, hi = ar.active_window(truth, ch)
            disp = ar.clip(ar.derive_display(dec, ch, plan, tau * 60 * ar.NS, GRACE * ar.NS, horizon), lo, hi)
            ref = ar.clip(ar.truth_segments(truth, ch, horizon), lo, hi)
            i = j = 0
            while i < len(disp) and j < len(ref):
                a, b = max(disp[i][0], ref[j][0]), min(disp[i][1], ref[j][1])
                if b > a:
                    dt, lab = (b - a) / H, ref[j][2]
                    _, _, ao, fo, ca, stale = disp[i]
                    received = ao != "unknown"
                    for p, shown in (("always_shown", ao), ("freshness", fo), ("contact", ca), ("always_unknown", "unknown")):
                        q = acc[p]
                        q["T"] += dt
                        q["T0"] += dt * (lab is None)
                        q["T_A"] += dt * (lab == 1)
                        if shown in ("nominal", "anomalous"):
                            assert lab is not None and received
                            q["L"] += dt
                            q[("true_" if (shown == "anomalous") == bool(lab) else "false_") + shown] += dt
                        elif received:
                            assert stale or p == "always_unknown"
                            q["W"] += dt
                            q["W_deferred"] += dt * (shown == "contact_deferred")
                            q["W_silence"] += dt * (shown == "unexpected_silence")
                        else:
                            q["N"] += dt
                if disp[i][1] <= ref[j][1]:
                    i += 1
                else:
                    j += 1
        for p, q in acc.items():
            assert abs(q["L"] + q["N"] + q["W"] - q["T"]) < 1e-9
            wrong = q["false_nominal"] + q["false_anomalous"]
            rows.append(dict(scenario=scen, seed=seed, tau_min=tau, policy=p, **{f"{k}_h": v for k, v in q.items()},
                             coverage=q["L"] / q["T"], abstention=(q["N"] + q["W"]) / q["T"],
                             no_label_yet=q["N"] / q["T"], withheld=q["W"] / q["T"],
                             conditional_error=wrong / q["L"] if q["L"] > 0 else np.nan, wrong_h=wrong,
                             false_nominal_share=q["false_nominal"] / q["T"],
                             false_anomalous_share=q["false_anomalous"] / q["T"],
                             anomalous_time_shown=q["true_anomalous"] / q["T_A"]))
    return rows


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return x.mean(), h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", action="store_true")
    a = ap.parse_args()
    jobs = [(s, int(r.name[-2:]), r, M / "contact_plan/expected_contact.csv") for s in ("S0", "S1", "S2", "S3")
            for r in sorted((M / s).glob("seed_??"))]
    if a.extra:
        for s in ("PER005", "PER010", "EL05_PER020", "EL10_PER020"):
            plan = X / f"contact_plan_el{s[2:4]}/expected_contact.csv" if s[:2] == "EL" else jobs[0][3]
            jobs += [(s, int(r.name[-2:]), r, plan) for r in sorted((X / s).glob("seed_??"))
                     if (r / "run_summary.csv").is_file()]
    with ProcessPoolExecutor(4) as ex:
        d = pd.DataFrame([r for rows in ex.map(one_run, jobs) for r in rows])
    # reference: withholding at random times down to the freshness-aware coverage (expected value, see DEFINITIONS.md)
    ao = d[d.policy == "always_shown"].set_index(["scenario", "seed", "tau_min"])
    k = pd.MultiIndex.from_frame(d[["scenario", "seed", "tau_min"]])
    d["false_nominal_random_h"] = ao.false_nominal_h.loc[k].to_numpy() * d.coverage / ao.coverage.loc[k].to_numpy()
    d["false_nominal_reduction"] = 1 - d.false_nominal_h / ao.false_nominal_h.loc[k].to_numpy()
    d["false_nominal_reduction_random"] = 1 - d.coverage / ao.coverage.loc[k].to_numpy()
    d["anomalous_time_shown_random"] = ao.anomalous_time_shown.loc[k].to_numpy() * d.coverage / ao.coverage.loc[k].to_numpy()
    sfx = "_with_extra" if a.extra else ""
    d.to_csv(OUT / f"per_seed{sfx}.csv", index=False)
    # check against the published evaluation at 30 min
    ref = pd.read_csv(M / "analysis/per_seed_metrics.csv").set_index(["scenario", "seed"])
    worst = 0
    for p, q in (("always_shown", "anomaly_only"), ("freshness", "freshness_only"), ("contact", "contact_aware")):
        z = d[(d.policy == p) & (d.tau_min == MAIN) & d.scenario.isin(["S0", "S1", "S2", "S3"])].set_index(["scenario", "seed"])
        r = ref.loc[z.index]
        for c, s in ((z.false_nominal_h, r[f"miss_exposure_h_{q}"]), (z.false_anomalous_h, r[f"false_exposure_h_{q}"]),
                     (z.true_nominal_h + z.true_anomalous_h, r[f"correct_h_{q}"]),
                     (z.N_h + z.W_h - z.T0_h, r[f"uncertain_h_{q}"])):
            worst = max(worst, float((c - s).abs().max()))
    print(f"largest difference from the published evaluation at 30 min: {worst:.2e} ch-h")
    assert worst < 1e-6
    cols = [c for c in d.columns if c not in ("scenario", "seed", "tau_min", "policy")]
    agg = []
    for key, g in d.groupby(["scenario", "tau_min", "policy"], sort=False):
        row = dict(zip(("scenario", "tau_min", "policy"), key), n_seeds=len(g))
        for c in cols:
            row[c], row[c + "_ci"] = ci(g[c])
        agg.append(row)
    agg = pd.DataFrame(agg)
    agg.to_csv(OUT / f"risk_coverage_curve{sfx}.csv", index=False)
    t = agg[agg.tau_min == MAIN]
    t.to_csv(OUT / f"policy_comparison_tau30{sfx}.csv", index=False)
    show = ["scenario", "policy", "coverage", "coverage_ci", "no_label_yet", "withheld", "conditional_error",
            "conditional_error_ci", "false_nominal_h", "false_anomalous_h", "anomalous_time_shown", "false_nominal_reduction",
            "false_nominal_reduction_random", "anomalous_time_shown_random"]
    print(t[show].round(3).to_string(index=False))
    f = agg[agg.policy == "freshness"].pivot(index="tau_min", columns="scenario")
    print(f["coverage"].round(3).to_string(), "\n", f["conditional_error"].round(3).to_string())
    print("T, T0, T_A:", d.T_h.min(), d.T_h.max(), d.T0_h.min(), d.T0_h.max(), d.T_A_h.min(), d.T_A_h.max())


if __name__ == "__main__":
    main()
