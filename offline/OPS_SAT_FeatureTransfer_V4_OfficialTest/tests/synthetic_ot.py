"""Synthetic project for the official-test package.

Built on the V4 synthetic generator, then the official-test rows are given
VALID raw data and labels (the V4 generator makes them unparseable on purpose),
plus a fake V4 results folder (manifest + out-of-fold predictions).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import ot_core as oc

V = oc.attach_v4()
sys.path.insert(0, str(V["dir"] / "tests"))
import synthetic as v4_synth  # noqa: E402

V4_MODELS = [m["name"] for m in oc.MODELS]
SEEDS = [42, 1]


def make_project(root):
    root = v4_synth.make_project(Path(root))
    data = root / "datasets/OPSSAT-AD-v2/original"
    meta = pd.read_csv(data / "dataset.csv", dtype={"anomaly": str})
    raw = pd.read_csv(data / "segments.csv", dtype={"anomaly": str, "timestamp": str, "value": str})
    rng = np.random.default_rng(5)
    test = meta.train == 0
    labels = {}
    for i in meta.index[test]:
        labels[(meta.at[i, "channel"], meta.at[i, "segment"])] = int(rng.random() < 0.4)
        meta.at[i, "anomaly"] = str(labels[(meta.at[i, "channel"], meta.at[i, "segment"])])
    base = 1_700_000_000.0
    for (ch, seg), g in raw[raw.train == 0].groupby(["channel", "segment"]):
        n = len(g)
        t = base + seg * 3600 + np.cumsum(np.full(n, 5.0))
        v = np.sin(np.linspace(0, 6, n)) + 0.1 * rng.standard_normal(n)
        if labels[(ch, seg)]:
            v[rng.integers(0, n, 3)] += 8
        raw.loc[g.index, "timestamp"] = [pd.Timestamp(x, unit="s", tz="UTC").isoformat() for x in t]
        raw.loc[g.index, "value"] = [str(x) for x in v]
        raw.loc[g.index, "anomaly"] = str(labels[(ch, seg)])
    meta.to_csv(data / "dataset.csv", index=False)
    raw.to_csv(data / "segments.csv", index=False)
    spec_p = root / "opssat_study/results/sota_supervised_v1/prepared/feature_spec.json"
    spec = json.loads(spec_p.read_text())
    spec["source_sha256"] = {"dataset.csv": oc.sha256_file(data / "dataset.csv"),
                             "segments.csv": oc.sha256_file(data / "segments.csv")}
    spec_p.write_text(json.dumps(spec))
    # fake completed V4 campaign
    v4 = root / oc.V4_RESULTS_REL
    (v4 / "oof_predictions").mkdir(parents=True, exist_ok=True)
    (v4 / "RUN_MANIFEST.json").write_text(json.dumps({"code_fingerprint": V["common"].code_fingerprint()}))
    (v4 / "FAILED_TASKS.json").write_text("[]")
    tr = meta[meta.train == 1].reset_index(drop=True)
    for m in V4_MODELS:
        for s in SEEDS + [7, 123, 2024]:
            y = tr.anomaly.astype(int).to_numpy()
            p = np.clip(0.25 + 0.5 * y + 0.2 * rng.standard_normal(len(y)), 0.001, 0.999)
            pd.DataFrame({"row": np.arange(len(tr)), "segment_id": tr.channel + "::" + tr.segment.astype(str),
                          "channel": tr.channel, "label": y, "outer_fold": 0, "prob": p,
                          "nested_theta": 0.5}).to_csv(v4 / "oof_predictions" / f"{m}_seed{s}.csv", index=False)
    pd.DataFrame({"config": V4_MODELS, **{f"{k}_mean": 0.9 for k in ("f1", "pr_auc", "mcc", "roc_auc")}}).to_csv(
        v4 / "fixed_threshold_summary.csv", index=False)
    return root
