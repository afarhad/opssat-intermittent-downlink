"""Small deterministic synthetic OPS-SAT-like project for unit/end-to-end tests.

Official-test rows deliberately carry UNPARSEABLE labels, values and
timestamps: if any training code path parsed them, loading would fail.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
import common  # noqa: E402
from sota_recovery.features import CHANNELS, ORIG_FEATURES, waveform_and_features  # noqa: E402


def engineered_names():
    _, _, names = waveform_and_features(np.arange(40.0), np.sin(np.arange(40.0)), (0.0, 1.0, 1.0), 128)
    return names


def make_project(root, n_nom=10, n_anom=4, n_test=3, seed=0):
    root = Path(root)
    rng = np.random.default_rng(seed)
    data = root / "datasets/OPSSAT-AD-v2/original"
    prep = root / "opssat_study/results/sota_supervised_v1/prepared"
    data.mkdir(parents=True, exist_ok=True)
    prep.mkdir(parents=True, exist_ok=True)
    meta, raw = [], []
    base = 1_650_000_000.0
    for ci, ch in enumerate(CHANNELS):
        scale = 10.0 ** (ci % 3 - 1)
        seg = 0
        for kind, n in (("nom", n_nom), ("anom", n_anom), ("test", n_test)):
            for _ in range(n):
                seg += 1
                L = int(rng.integers(24, 64))
                t0 = base + seg * 7200 + ci * 61 + (86400 * 2 if seg % 2 else 0)
                t = t0 + np.cumsum(rng.choice([5.0, 5.0, 5.0, 15.0], L))
                v = scale * (np.sin(np.linspace(0, 6, L) + ci) + 0.1 * rng.standard_normal(L))
                if kind == "anom":
                    v[rng.integers(0, L, 3)] += scale * 8
                train = 0 if kind == "test" else 1
                lab = "NOT_A_LABEL" if kind == "test" else int(kind == "anom")
                row = {"channel": ch, "segment": seg, "anomaly": lab, "train": train}
                for f in ORIG_FEATURES:
                    row[f] = float(rng.normal()) + (0.8 if kind == "anom" else 0.0)
                meta.append(row)
                for tt, vv in zip(t, v):
                    ts = pd.Timestamp(tt, unit="s", tz="UTC").isoformat()
                    if kind == "test":
                        raw.append({"channel": ch, "segment": seg, "timestamp": "garbage", "value": "garbage",
                                    "anomaly": lab, "train": 0})
                    else:
                        raw.append({"channel": ch, "segment": seg, "timestamp": ts, "value": float(vv),
                                    "anomaly": lab, "train": 1})
    m = pd.DataFrame(meta)
    m.to_csv(data / "dataset.csv", index=False)
    pd.DataFrame(raw).to_csv(data / "segments.csv", index=False)
    names = ORIG_FEATURES + engineered_names() + ["channel_" + c for c in CHANNELS]
    spec = {"feature_names": names,
            "source_sha256": {"dataset.csv": common.sha256_file(data / "dataset.csv"),
                              "segments.csv": common.sha256_file(data / "segments.csv")}}
    (prep / "feature_spec.json").write_text(json.dumps(spec))
    ids = np.array([f"{r['channel']}::{r['segment']}" for r in meta])
    split = np.array(["test" if r["train"] == 0 else ("val" if i % 5 == 0 else "train") for i, r in enumerate(meta)])
    np.savez_compressed(prep / "prepared_supervised.npz", Xtab=np.zeros((len(meta), 110), np.float32),
                        Xwave=np.zeros((len(meta), 4, 128), np.float32), y=np.zeros(len(meta), np.int8),
                        channel_idx=np.array([CHANNELS.index(r["channel"]) for r in meta], np.int8),
                        split=split, segment_ids=ids)
    return root
