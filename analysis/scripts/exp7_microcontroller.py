"""Experiment 7: the frozen detector on a NUCLEO-WL55JC1 microcontroller board (feasibility test).

Reads the newest complete run of each kind in mcu/logs (written by mcu/tools/run_detector.py) and writes
analysis/results/exp7_microcontroller/summary.csv. Fails if a run is incomplete or if board and emulator disagree.
  python/.venv/bin/python analysis/scripts/exp7_microcontroller.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis/results/exp7_microcontroller"


def newest(kind):
    for p in sorted((ROOT / "mcu/logs").glob(f"*_{kind}"), reverse=True):
        if (p / "summary.json").exists():
            d, s = pd.read_csv(p / "segments.csv"), json.loads((p / "summary.json").read_text())
            assert len(d) == s["segments"] == {"test": 529, "train": 1594, "all": 2123}[kind.split("_")[-1]], p
            return d, s
    raise SystemExit(f"no complete run for {kind}")


g = pd.read_csv(ROOT / "online/ns3_histgb/golden/segment_samples.csv").groupby("segment_id").acquisition_ns
span = ((g.max() - g.min()) / 1e9).rename("acquisition_s")
rows = []
for p in ("double", "float"):
    parts = [newest(f"board_{p}_{s}") for s in ("train", "test")]
    d, s = pd.concat([x[0] for x in parts], ignore_index=True), parts[0][1]
    assert d.segment.is_unique and len(d) == 2123
    assert len({x[1]["firmware_sha256"] for x in parts}) == 1, "the two board runs used different firmware"
    e = newest(f"emulator_{p}_all")[0].set_index("segment").loc[d.segment]
    same = (e.raw.values == d.raw.values).all() and (e.descriptor_crc.values == d.descriptor_crc.values).all()
    assert same, f"board and emulator differ ({p})"
    t = d.segment.map(span).values
    te = d[d.split == "test"]
    tp = int((te.decision & te.label).sum())
    rows.append(dict(precision=p, segments=len(d), different_decisions=int((d.decision != d.reference_decision).sum()),
                     different_decisions_test=int((te.decision != te.reference_decision).sum()), test_f1=2 * tp / (te.decision.sum() + te.label.sum()),
                     max_score_difference_to_ground_program=(d.raw - d.ground_raw).abs().max(), flash_bytes=s["flash_bytes"], model_bytes=s["model_bytes"],
                     ram_bytes=s["static_ram_bytes"] + max(x[1]["stack_bytes"] for x in parts),
                     time_ms_median=d.time_ms.median(), time_ms_p95=np.percentile(d.time_ms, 95), time_ms_max=d.time_ms.max(),
                     samples_of_slowest=int(d.samples[d.time_ms.idxmax()]), max_share_of_acquisition_pct=100 * (d.time_ms.values / 1000 / t).max(),
                     descriptor_share_pct=100 * d.descriptor_cycles.sum() / (d.descriptor_cycles + d.score_cycles).sum(), score_ms_median=d.score_cycles.median() / 48e3))
OUT.mkdir(parents=True, exist_ok=True)
r = pd.DataFrame(rows)
r.to_csv(OUT / "summary.csv", index=False)
print(r.T.to_string())
