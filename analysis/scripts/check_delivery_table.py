"""Recompute the S0-S3 columns of Table 12 from the raw matrix_v1 logs with the evaluator of online/ns3_histgb and compare
them with the paper.

The original analyze() writes eval_units.csv into the run folder, so every run is copied to a temporary folder first;
nothing under online/results/ is modified. The published values below were typed from the paper.

  python/.venv/bin/python analysis/scripts/check_delivery_table.py                    all 26 published runs
  python/.venv/bin/python analysis/scripts/check_delivery_table.py --repro            compare the repeated runs in analysis/
"""
import argparse
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "online/ns3_histgb/src"))
from aggregate_matrix import ci, flat  # noqa: E402
from analyze_run import HB, analyze, load_model  # noqa: E402

M = ROOT / "online/results/matrix_v1"
OUT = ROOT / "analysis/results/repeated_runs"
RAW = ["run_parameters.csv", "run_summary.csv", "spacecraft_frames.csv", "ground_frames_rx.csv",
       "ground_unit_decisions.csv", "ground_reporting_transitions.csv", "ground_unit_features.csv"]
# measure -> (column, scale, decimals, [S0, S1, S2, S3] as (mean, half-width or None))
P = {
    "Frames delivered (%)": ("frame_delivery_ratio", 100, [(99.96, None, 2), (80.3, .3, 1), (50.5, .4, 1), (99.96, None, 2)]),
    "Units complete": ("units_complete", 1, [(528, None, 0), (250.8, None, 1), (99.9, None, 1), (528, None, 0)]),
    "Units partial": ("units_partial", 1, [(0, None, 0), (247.5, None, 1), (324.4, None, 1), (0, None, 0)]),
    "Units <4 samples": ("units_insufficient", 1, [(0, None, 0), (1.2, None, 1), (2.4, None, 1), (0, None, 0)]),
    "Units missing": ("units_missing", 1, [(1, None, 0), (29.5, None, 1), (102.3, None, 1), (1, None, 0)]),
    "F1, complete units": ("f1_complete", 1, [(.969, None, 3), (.975, .010, 3), (.970, .024, 3), (.969, None, 3)]),
    "Precision, partial units": ("precision_partial", 1, [None, (.439, .011, 3), (.353, .010, 3), None]),
    "F1, partial also classified": ("f1_classified", 1, [(.969, None, 3), (.686, .008, 3), (.536, .011, 3), (.969, None, 3)]),
    "Recall, complete only": ("recall_system_complete_only", 1, [(.965, None, 3), (.304, .021, 3), (.085, .017, 3), (.965, None, 3)]),
    "Recall, partial also": ("recall_system", 1, [(.965, None, 3), (.933, .005, 3), (.832, .016, 3), (.965, None, 3)]),
    "Latency median (h)": ("latency_median_s", 1 / 3600, [(1.35, None, 2), (1.35, None, 2), (1.39, None, 2), (3.90, None, 2)]),
    "Latency p95 (h)": ("latency_p95_s", 1 / 3600, [(6.09, None, 2), (6.18, None, 2), (6.22, None, 2), (7.78, None, 2)]),
    "Stale label, AO (%)": ("occ_anomaly_only_stale_label", 100, [(56.8, None, 1), (64.5, 1.7, 1), (62.8, 4.2, 1), (64.9, None, 1)]),
    "Unexpected silence, CA (%)": ("occ_contact_aware_unexpected_silence", 100, [(0, None, 2), (.65, .10, 2), (1.39, .33, 2), (.67, None, 2)]),
    "Anomaly as nominal, AO (ch-h)": ("miss_exposure_h_anomaly_only", 1, [(8.61, None, 2), (8.77, .92, 2), (8.36, .94, 2), (6.34, None, 2)]),
    "Anomaly as nominal, CA (ch-h)": ("miss_exposure_h_contact_aware", 1, [(1.14, None, 2), (.58, .15, 2), (.38, .13, 2), (.36, None, 2)]),
    "Nominal as anomalous, AO (ch-h)": ("false_exposure_h_anomaly_only", 1, [(2.06, None, 2), (1.01, .48, 2), (1.46, 1.13, 2), (5.31, None, 2)]),
    "Nominal as anomalous, CA (ch-h)": ("false_exposure_h_contact_aware", 1, [(.26, None, 2), (.18, .10, 2), (.12, .13, 2), (.26, None, 2)]),
}


def evaluate(job):
    run, scen, seed = job
    model = load_model()
    golden = pd.read_csv(HB / "golden/reference_scores.csv", usecols=["segment_id", "decision", "probability"])
    with tempfile.TemporaryDirectory() as t:
        t = Path(t) / run.name
        t.mkdir()
        for f in RAW:
            shutil.copy(run / f, t / f)
        res = analyze(t, M / "replay_truth_used.csv", M / "contact_plan/expected_contact.csv", model=model, golden=golden)
    return flat(res, scen, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repro", action="store_true")
    a = ap.parse_args()
    base = OUT if a.repro else M
    jobs = []
    for s in ("S0", "S1", "S2", "S3"):
        for run in sorted((base / s).glob("seed_??")) if (base / s).is_dir() else []:
            if (run / "run_summary.csv").is_file():
                jobs.append((run, s, int(run.name[-2:])))
    with ProcessPoolExecutor(max_workers=min(4, max(1, len(jobs)))) as ex:
        rows = list(ex.map(evaluate, jobs))
    df = pd.DataFrame(rows)
    stored = pd.read_csv(M / "analysis/per_seed_metrics.csv").set_index(["scenario", "seed"])
    timing = {"wall_seconds", "feature_us_median", "inference_us_median"}
    worst = {}
    for r in df.itertuples(index=False):
        ref = stored.loc[(r.scenario, r.seed)]
        for c in stored.columns:
            if c not in timing:
                x, y = getattr(r, c), ref[c]
                worst[c] = max(worst.get(c, 0), 0 if pd.isna(x) and pd.isna(y) else abs(float(x) - float(y)))
    print(f"{len(df)} runs; largest |recomputed - stored| over {len(worst)} metrics: "
          f"{max(worst.values()):.3g} ({max(worst, key=worst.get)})")
    if a.repro:
        df.to_csv(OUT / "repeated_runs_metrics.csv", index=False)
        for r in df.itertuples(index=False):
            old, new = M / r.scenario / f"seed_{r.seed:02d}", OUT / r.scenario / f"seed_{r.seed:02d}"
            for f in RAW:
                if f in ("run_summary.csv", "ground_unit_decisions.csv"):
                    d = ["wall_seconds", "feature_us", "inference_us"]
                    x, y = (pd.read_csv(p / f).drop(columns=d, errors="ignore") for p in (old, new))
                    same = x.equals(y)
                    note = " (timing columns ignored)"
                else:
                    same, note = (old / f).read_bytes() == (new / f).read_bytes(), ""
                print(f"  {r.scenario}/seed_{r.seed:02d} {f}: {'IDENTICAL' if same else 'DIFFERENT'}{note}")
        return
    rec, bad = [], 0
    for name, (col, k, pub) in P.items():
        for s, p in zip(("S0", "S1", "S2", "S3"), pub):
            m, lo, _ = ci(pd.to_numeric(df[df.scenario == s][col]))
            m, h = m * k, (m - lo) * k
            if p is None:
                ok, pm, ph = bool(np.isnan(m)), "--", ""
            else:
                pm, ph, dec = p[0], p[1], p[2]
                tol = .5 * 10 ** -dec + 1e-9
                ok = abs(m - pm) <= tol and (ph is None or abs(h - ph) <= tol)
            bad += not ok
            rec.append(dict(measure=name, scenario=s, published=pm, published_hw=ph, recomputed=m, recomputed_hw=h, match=ok))
    pd.DataFrame(rec).to_csv(OUT / "recomputed_vs_published.csv", index=False)
    print(pd.DataFrame(rec).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"cells: {len(rec)}, mismatches: {bad}")


if __name__ == "__main__":
    main()
