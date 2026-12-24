"""Experiment 6: grace period of 60, 120 and 180 s (existing logs only, no new simulation).

The grace period only decides how a withheld label is described during a pass: "contact deferred" before the grace time
has elapsed, "unexpected silence" after it. The display is rebuilt with the ORIGINAL derive_display() of analyze_run.py
at tau = 30 min. Each unexpected-silence period is also split by its cause in the logs:
  undelivered   a segment newer than the displayed one had ended onboard but was not complete on the ground
  no_new_data   the displayed segment was still the newest one that had ended onboard
and, for S3, by whether it falls inside the transmitter outage. Denominator: 40.66 active channel-hours.

  python/.venv/bin/python analysis/scripts/exp6_grace.py
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "online/ns3_histgb/src"), str(ROOT / "analysis/scripts")]
import analyze_run as ar  # noqa: E402
from exp1_risk_coverage import ci  # noqa: E402

M, X = ROOT / "online/results/matrix_v1", ROOT / "online/results/matrix_extra"
OUT = ROOT / "analysis/results/exp6_grace"
TAU, NS, H = 1800, ar.NS, 3.6e12


def one(job):
    s, k, run, plan_csv = job
    truth, plan = pd.read_csv(M / "replay_truth_used.csv"), ar.load_plan(plan_csv)
    dec = pd.read_csv(run / "ground_unit_decisions.csv")
    par = pd.read_csv(run / "run_parameters.csv", dtype=str, keep_default_na=False).iloc[0]
    horizon = int(par.horizon_ms) * 1_000_000
    out = [tuple(int(v) * 1_000_000 for v in o.split(":" if ":" in o else "-")) for o in par.tx_outages_ms.replace(";", ",").split(",") if o]
    passes = [(a, b) for a, b, e in plan if e]
    ok = dec[(dec.outcome == "classified") & (dec.status == "complete")]
    rows, base = [], None
    for g in (60, 120, 180):
        acc = dict.fromkeys(("T", "label", "no_label", "deferred", "silence", "silence_undelivered", "silence_no_new_data",
                             "silence_in_outage"), 0.0)
        flagged, first = {}, []
        for ch in range(9):
            lo, hi = ar.active_window(truth, ch)
            ends = np.sort(truth[truth.channel == ch].last_acquisition_ns.to_numpy())
            dc = ok[ok.apid == ch].sort_values("decision_ns")
            for a, b, _, _, ca, stale in ar.clip(ar.derive_display(dec, ch, plan, TAU * NS, g * NS, horizon), lo, hi):
                dt = (b - a) / H
                acc["T"] += dt
                acc["label"] += dt * (ca in ("nominal", "anomalous"))
                acc["no_label"] += dt * (ca == "unknown")
                acc["deferred"] += dt * (ca == "contact_deferred")
                if ca != "unexpected_silence":
                    continue
                acc["silence"] += dt
                shown = dc[dc.decision_ns <= a].last_acq_ns.max()  # evidence time of the displayed label
                cuts = [a, *ends[(ends > a) & (ends < b)], b]
                for x, y in zip(cuts, cuts[1:]):
                    newest = ends[ends <= x].max()
                    acc["silence_undelivered" if newest > shown else "silence_no_new_data"] += (y - x) / H
                acc["silence_in_outage"] += sum(max(0, min(b, q) - max(a, p)) for p, q in out) / H
                i = next(i for i, (p, q) in enumerate(passes, 1) if p <= a < q)
                flagged.setdefault(i, set()).add(ch)
        assert abs(acc["label"] + acc["no_label"] + acc["deferred"] + acc["silence"] - acc["T"]) < 1e-9
        base = base or acc
        assert abs(acc["label"] - base["label"]) < 1e-12 and abs(acc["no_label"] - base["no_label"]) < 1e-12
        r = dict(scenario=s, seed=k, grace_s=g, **{f"{q}_h": v for q, v in acc.items()},
                 **{f"{q}_pct": 100 * acc[q] / acc["T"] for q in ("label", "no_label", "deferred", "silence")})
        r.update({f"channels_flagged_pass{i}": len(flagged.get(i, ())) for i in range(1, 6)})
        rows.append(r)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in ("S0", "PER005", "PER010", "S1", "S2", "EL05_PER020", "EL10_PER020", "S3"):
        base = M if s[0] == "S" else X
        plan = X / f"contact_plan_el{s[2:4]}/expected_contact.csv" if s[:2] == "EL" else M / "contact_plan/expected_contact.csv"
        jobs += [(s, int(r.name[-2:]), r, plan) for r in sorted((base / s).glob("seed_??")) if (r / "run_summary.csv").is_file()]
    with ProcessPoolExecutor(4) as ex:
        d = pd.DataFrame([r for x in ex.map(one, jobs) for r in x])
    d.to_csv(OUT / "per_seed.csv", index=False)
    ref = pd.read_csv(M / "analysis/per_seed_metrics.csv").set_index(["scenario", "seed"]).occ_contact_aware_unexpected_silence
    z = d[(d.grace_s == 120) & d.scenario.isin(["S0", "S1", "S2", "S3"])].set_index(["scenario", "seed"])
    diff = float((z.silence_pct / 100 - ref.loc[z.index]).abs().max())
    print(f"largest difference from the published unexpected-silence share at 120 s: {diff:.2e}")
    assert diff < 1e-9
    rec = []
    for (s, g), q in d.groupby(["scenario", "grace_s"], sort=False):
        r = dict(scenario=s, grace_s=g, seeds=len(q))
        for c in d.columns[3:]:
            r[c], r[c + "_ci"] = ci(q[c])
        rec.append(r)
    rec = pd.DataFrame(rec)
    rec.to_csv(OUT / "summary.csv", index=False)
    cols = ["scenario", "grace_s", "seeds", "label_pct", "deferred_pct", "silence_pct", "silence_pct_ci", "silence_h", "silence_undelivered_h",
            "silence_no_new_data_h", "silence_in_outage_h", *[f"channels_flagged_pass{i}" for i in range(1, 6)]]
    print(rec[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
