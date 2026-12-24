"""Prepare the onboard replay of the 529 official-test telemetry segments (label-blind source).

The spacecraft replays each channel's official-test segments in their original order. Every
segment becomes one onboard *telemetry unit*: its samples keep their original spacing
(so the ground can compute exactly the features the model was trained on), consecutive units
of a channel are separated by --gap-s, and the nine channels are acquired in parallel.

Writes (refuses to overwrite):
  configs/replay_source.csv     spacecraft,channel,cadence_s,unit,acquisition_ns,value
                                (what the onboard application sees: no label, no benchmark id)
  configs/replay_truth.csv      unit -> benchmark segment id, label, timing (evaluator only;
                                never passed to the simulator)
  configs/replay_manifest.json  parameters and hashes
  golden/segment_samples.csv    raw samples of all 2,123 segments (C++ feature-parity test only)

  python/.venv/bin/python online/ns3_histgb/src/prepare_segment_replay.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from export_histgb_bundle import CHANNELS, ROOT, load_rows

OUT = ROOT / "online/ns3_histgb"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def to_ns(t):
    ns = np.rint(np.asarray(t, float) * 1e9).astype(np.int64)
    if not np.allclose(ns / 1e9, t, rtol=0, atol=1e-6):
        raise ValueError("timestamp conversion lost precision")
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-s", type=float, default=120.0, help="first acquisition of every channel")
    ap.add_argument("--gap-s", type=float, default=10.0, help="idle time between consecutive units")
    ap.add_argument("--spacecraft", type=int, default=1)
    a = ap.parse_args()
    cfg, golden = OUT / "configs", OUT / "golden"
    cfg.mkdir(parents=True, exist_ok=True)
    golden.mkdir(parents=True, exist_ok=True)
    targets = [cfg / "replay_source.csv", cfg / "replay_truth.csv", cfg / "replay_manifest.json",
               golden / "segment_samples.csv"]
    if any(p.exists() for p in targets):
        raise SystemExit("replay files already exist; refusing to overwrite")
    _fp, _names, train, test = load_rows()
    ds = pd.read_csv(ROOT / "datasets/OPSSAT-AD-v2/original/dataset.csv")
    sampling = {f"{r.channel}::{r.segment}": int(r.sampling) for r in ds.itertuples()}

    with (golden / "segment_samples.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["segment_id", "channel", "cadence_s", "acquisition_ns", "value"])
        for r in train + test:
            ch, cad = CHANNELS.index(r["channel"]), sampling[r["id"]]
            for t, v in zip(to_ns(r["t"]), r["v"]):
                w.writerow([r["id"], ch, cad, int(t), repr(float(v))])

    start_ns, gap_ns = int(a.start_s * 1e9), int(a.gap_s * 1e9)
    units = []
    for ch in CHANNELS:
        segs = sorted([r for r in test if r["channel"] == ch], key=lambda r: (r["t"][0], r["id"]))
        cursor = start_ns
        for r in segs:
            t = to_ns(r["t"])
            rel = t - t[0]
            if (np.diff(rel) <= 0).any():
                raise ValueError(f"non-increasing timestamps in {r['id']}")
            acq = cursor + rel
            units.append({"segment_id": r["id"], "label": int(r["y"]), "channel": CHANNELS.index(ch),
                          "cadence_s": sampling[r["id"]], "acq": acq, "v": np.asarray(r["v"], float)})
            cursor = int(acq[-1]) + gap_ns
    units.sort(key=lambda u: (int(u["acq"][0]), u["channel"]))
    for k, u in enumerate(units, start=1):
        u["unit"] = k
    rows = [(a.spacecraft, u["channel"], u["cadence_s"], u["unit"], int(t), float(v))
            for u in units for t, v in zip(u["acq"], u["v"])]
    rows.sort(key=lambda x: (x[4], x[1]))
    with (cfg / "replay_source.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["spacecraft", "channel", "cadence_s", "unit", "acquisition_ns", "value"])
        for r in rows:
            w.writerow([*r[:5], repr(r[5])])
    with (cfg / "replay_truth.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unit", "segment_id", "label", "channel", "cadence_s", "n_samples", "first_acquisition_ns",
                    "last_acquisition_ns"])
        for u in units:
            w.writerow([u["unit"], u["segment_id"], u["label"], u["channel"], u["cadence_s"], len(u["v"]),
                        int(u["acq"][0]), int(u["acq"][-1])])
    last = max(int(u["acq"][-1]) for u in units)
    man = {"n_units": len(units), "n_samples": len(rows), "n_anomalous_units": sum(u["label"] for u in units),
           "start_s": a.start_s, "gap_s": a.gap_s, "spacecraft": a.spacecraft,
           "last_acquisition_s": last / 1e9,
           "per_channel_last_acquisition_s": {CHANNELS[c]: max(int(u["acq"][-1]) for u in units
                                                               if u["channel"] == c) / 1e9 for c in range(9)},
           "source_sha256": sha(cfg / "replay_source.csv"), "truth_sha256": sha(cfg / "replay_truth.csv"),
           "segment_samples_sha256": sha(golden / "segment_samples.csv"),
           "note": "replay_source.csv carries no labels or benchmark ids; replay_truth.csv is evaluator-only"}
    (cfg / "replay_manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps({k: man[k] for k in ("n_units", "n_samples", "n_anomalous_units", "last_acquisition_s")},
                     indent=1))


if __name__ == "__main__":
    main()
