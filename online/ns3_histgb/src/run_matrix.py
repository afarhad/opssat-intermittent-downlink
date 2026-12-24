"""Run the HistGB ground-station scenario matrix.

Scenarios (same replay, same contact plan, same model; only the link/spacecraft condition changes):
  S0  clear feeder downlink
  S1  gateway return-link PHY constant packet error 0.20
  S2  gateway return-link PHY constant packet error 0.50
  S3  clear link, spacecraft transmitter outage during the third pass (exercises unexpected silence)

  python/.venv/bin/python online/ns3_histgb/src/run_matrix.py --out <dir> [--jobs 8] [--seeds 1 2 ...]
  python/.venv/bin/python online/ns3_histgb/src/run_matrix.py --out <dir> --smoke   (~2 h horizon, 1 seed)

Completed runs (run_summary.csv present) are skipped, so an interrupted matrix can be resumed.
Existing incomplete run folders are moved aside, never deleted.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HB = ROOT / "online/ns3_histgb"
NS3 = ROOT / "simulation/ns-3.48"
BIN = HB / "bin/opssat-histgb-ground-station"
PLANNER = HB / "bin/opssat-pass-plan"
HORIZON_MS = 42_000_000
SCENARIOS = {
    "S0": {"gatewayPhyErrorRate": 0.0, "txOutagesMs": ""},
    "S1": {"gatewayPhyErrorRate": 0.2, "txOutagesMs": ""},
    "S2": {"gatewayPhyErrorRate": 0.5, "txOutagesMs": ""},
    "S3": {"gatewayPhyErrorRate": 0.0, "txOutagesMs": "11500000-11900000"},
}
FIXED = {"samplesPerFrame": 32, "txIntervalMs": 20, "storeCapacity": 50000, "tauSeconds": 1800,
         "graceSeconds": 120, "beamSet": "all", "partialUnits": "withhold"}


def run_one(dest: Path, scen: dict, seed: int, source: Path, plan: Path, horizon_ms: int, fixed: dict):
    if (dest / "run_summary.csv").is_file():
        return f"skip {dest.name} (done)"
    if dest.exists():
        dest.rename(dest.with_name(dest.name + f".incomplete_{int(time.time())}"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    args = [str(BIN), f"--outputDir={dest}", f"--source={source}", f"--bundle={HB / 'bundle'}",
            f"--contactPlan={plan}", f"--horizonMs={horizon_ms}", f"--runSeed={seed}"]
    args += [f"--{k}={v}" for k, v in {**fixed, **scen}.items() if v != ""]
    t0 = time.time()
    with open(dest.parent / f"{dest.name}.log", "w") as log:
        rc = subprocess.run(args, cwd=NS3, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not (dest / "run_summary.csv").is_file():
        raise RuntimeError(f"{dest.parent.name} seed {seed} failed (rc {rc}); see {dest.parent / (dest.name + '.log')}")
    return f"done {dest.parent.name}/{dest.name} in {time.time() - t0:.0f} s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--seeds", type=int, nargs="+",
                    help="seeds for every scenario (default: 1-10 for S1/S2, 1-3 for the deterministic S0/S3)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="2-pass horizon (6,200 s), seed 1, all scenarios")
    a = ap.parse_args()
    out = a.out.resolve()
    horizon = 6_200_000 if a.smoke else HORIZON_MS
    default_seeds = {"S0": [1, 2, 3], "S1": list(range(1, 11)), "S2": list(range(1, 11)), "S3": [1, 2, 3]}
    seeds = {s: [1] if a.smoke else (a.seeds or default_seeds[s]) for s in a.scenarios}
    out.mkdir(parents=True, exist_ok=True)
    source, truth = HB / "configs/replay_source.csv", HB / "configs/replay_truth.csv"
    scen = {k: dict(v) for k, v in SCENARIOS.items()}
    if a.smoke:  # keep units that end 300 s before the short horizon; move the S3 outage into pass 2
        import pandas as pd
        tr = pd.read_csv(truth)
        keep = tr[tr.last_acquisition_ns < (horizon - 300_000) * 1_000_000]
        src = pd.read_csv(source, dtype={"value": str})
        src[src.unit.isin(keep.unit)].to_csv(out / "smoke_source.csv", index=False)
        source = out / "smoke_source.csv"
        keep.to_csv(out / "replay_truth_used.csv", index=False)
        scen["S3"]["txOutagesMs"] = "5500000-5900000"
    else:
        shutil.copyfile(truth, out / "replay_truth_used.csv")
    plan_dir = out / "contact_plan"
    if not plan_dir.exists():
        subprocess.run([str(PLANNER), f"--outputDir={plan_dir}", f"--horizonMs={horizon}", "--minElevationDeg=1"],
                       cwd=NS3, check=True)
    plan = plan_dir / "expected_contact.csv"
    manifest = {"horizon_ms": horizon, "scenarios": {s: scen[s] for s in a.scenarios}, "fixed": FIXED,
                "seeds": seeds, "source": str(source), "bundle": str(HB / "bundle"), "smoke": a.smoke,
                "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "matrix_manifest.json").write_text(json.dumps(manifest, indent=2))
    jobs = [(out / s / f"seed_{k:02d}", s, k) for s in a.scenarios for k in seeds[s]]
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(run_one, d, scen[s], k, source, plan, horizon, FIXED) for d, s, k in jobs]
        for f in futs:
            print(f.result(), flush=True)
    print("all runs finished; aggregate with:\n  python/.venv/bin/python online/ns3_histgb/src/aggregate_matrix.py "
          f"--matrix {out}")


if __name__ == "__main__":
    sys.exit(main())
