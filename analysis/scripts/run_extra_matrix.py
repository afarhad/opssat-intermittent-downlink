"""Additional ns-3 scenarios for the revision (Experiments 3 and 4). Only the stated parameter changes.

  per      PER005, PER010: packet error probability 0.05 / 0.10, published 1-degree contact plan      (compare S1, S2)
  el05     EL05_PER020:    minimum elevation 5 degrees, PER 0.2                                        (compare S1)
  el10     EL10_PER020:    minimum elevation 10 degrees, PER 0.2; optional                             (compare S1)
Ten seeds (1-10) each, as S1 and S2. Binary, replay, model bundle and fixed settings are those of matrix_v1;
run_one() is imported from the original run_matrix.py, which is not modified. Finished runs are skipped.
Output: online/results/matrix_extra/<scenario>/seed_xx (test: online/results/matrix_extra_test/).

  python/.venv/bin/python analysis/scripts/run_extra_matrix.py --batch per el05 --test       (6,200 s, seed 1)
  nice -n 5 python/.venv/bin/python analysis/scripts/run_extra_matrix.py --batch per el05 --jobs 8
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "online/ns3_histgb/src"))
import run_matrix as rm  # noqa: E402

PUBLISHED_PLAN = ROOT / "online/results/matrix_v1/contact_plan/expected_contact.csv"  # 1 degree
SCEN = {"PER005": ("per", 0.05, 1), "PER010": ("per", 0.10, 1), "EL05_PER020": ("el05", 0.2, 5),
        "EL10_PER020": ("el10", 0.2, 10)}  # name: (batch, PER, minimum elevation)
SEEDS = range(1, 11)


def plan_for(out, elev, horizon):
    if elev == 1 and horizon == rm.HORIZON_MS:
        return PUBLISHED_PLAN
    d = out / f"contact_plan_el{elev:02d}"
    if not d.exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(rm.PLANNER), f"--outputDir={d}", f"--horizonMs={horizon}", f"--minElevationDeg={elev}"],
                       cwd=rm.NS3, check=True, stdout=subprocess.DEVNULL)
    return d / "expected_contact.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", nargs="+", choices=("per", "el05", "el10"), required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--test", action="store_true", help="short horizon (first two passes), seed 1")
    a = ap.parse_args()
    out = ROOT / "online/results" / ("matrix_extra_test" if a.test else "matrix_extra")
    out.mkdir(parents=True, exist_ok=True)
    horizon, src, seeds = rm.HORIZON_MS, rm.HB / "configs/replay_source.csv", SEEDS
    if a.test:  # as run_matrix.py --smoke: keep the units that end 300 s before the short horizon
        horizon, seeds = 6_200_000, [1]
        tr = pd.read_csv(rm.HB / "configs/replay_truth.csv")
        keep = tr[tr.last_acquisition_ns < (horizon - 300_000) * 1_000_000]
        s = pd.read_csv(src, dtype={"value": str})
        src = out / "test_source.csv"
        s[s.unit.isin(keep.unit)].to_csv(src, index=False)
        keep.to_csv(out / "test_truth.csv", index=False)
    jobs = [(out / n / f"seed_{k:02d}", {"gatewayPhyErrorRate": per, "txOutagesMs": ""}, k, plan_for(out, el, horizon))
            for n, (b, per, el) in SCEN.items() if b in a.batch for k in seeds]
    print(f"{len(jobs)} runs, {a.jobs} in parallel", flush=True)
    failed = 0
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for f in as_completed([ex.submit(rm.run_one, d, sc, k, src, p, horizon, rm.FIXED) for d, sc, k, p in jobs]):
            try:
                print(f.result(), flush=True)
            except Exception as e:  # keep the other runs going; a rerun retries the failed ones
                failed += 1
                print("FAILED", e, flush=True)
    print(f"finished, {failed} failed")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
