"""Shared core for the OPS-SAT V4 official-test evaluation.

This package REUSES the validated V4 nested-CV code unchanged (feature
extractor, calibration, scaler, models, training loop, metrics, threshold
selection). It imports those modules from the sibling V4 package and checks
that their code fingerprint equals the one recorded in the completed V4 runs.

Protocol (two strictly separated phases):
  Phase 1  train     refit each pre-declared model on ALL 1,594 official
                     training segments; choose the tuned threshold from the
                     V4 cross-validation out-of-fold predictions (training
                     data only); write SEAL.json (hashes of every model,
                     scaler, calibration and threshold). No test data is read.
  Phase 2  evaluate  verify the seal, then read the 529 official test
                     segments (labels included) ONCE and score the sealed
                     models. Every evaluation is logged in EVALUATIONS.jsonl;
                     retraining after an evaluation is refused.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT_DEFAULT = PACKAGE_DIR.parent
V4_DIR_DEFAULT = PROJECT_ROOT_DEFAULT / "OPS_SAT_FeatureTransfer_V4"


def attach_v4(v4_dir=None):
    """Put the V4 package on sys.path and return its modules (unchanged code)."""
    d = Path(v4_dir or os.environ.get("OPSSAT_V4_DIR", V4_DIR_DEFAULT)).resolve()
    if not (d / "train_cv.py").is_file():
        raise FileNotFoundError(f"V4 package not found at {d} (set OPSSAT_V4_DIR or --v4-dir)")
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    import common as v4c  # noqa: E402
    import dataset_adapter, feature_pipeline, metrics, models, nested_thresholds, train_cv  # noqa: E402,E401
    return {"dir": d, "common": v4c, "dataset_adapter": dataset_adapter, "fp": feature_pipeline,
            "metrics": metrics, "models": models, "nested": nested_thresholds, "train_cv": train_cv}


CAMPAIGN_NAME = "OPS_SAT_FeatureTransfer_V4_OfficialTest"
RESULTS_REL = Path("opssat_study/results/offline_campaigns/feature_transfer_fc_ops_v4_official_test")
V4_RESULTS_REL = Path("opssat_study/results/offline_campaigns/feature_transfer_fc_ops_v4_nested_cv")

# ------------------------------------------------------------------ pre-declared protocol
# Fixed BEFORE any official-test label is read. Changing it changes PROTOCOL_SHA and the seal.
MODELS = [
    {"name": "FCNN_18", "role": "primary"},
    {"name": "FCNN_110", "role": "primary"},
    {"name": "OPS_raw", "role": "primary"},
    {"name": "OPS_110", "role": "primary"},
    {"name": "HistGB_18", "role": "control"},
    {"name": "HistGB_110", "role": "control"},
    {"name": "OPS_110_noBoth", "role": "supplementary"},
]
CONTRASTS = [
    {"candidate": "FCNN_110", "baseline": "FCNN_18", "primary_metric": "f1",
     "question": "primary: 110-feature FCNN vs published-18 FCNN"},
    {"candidate": "OPS_110", "baseline": "OPS_raw", "primary_metric": "pr_auc",
     "question": "primary: OpsSatNet with 110 features vs raw waveform"},
    {"candidate": "HistGB_110", "baseline": "HistGB_18", "primary_metric": "pr_auc",
     "question": "classical control: 110 vs 18 features"},
    {"candidate": "FCNN_110", "baseline": "HistGB_110", "primary_metric": "f1",
     "question": "neural vs classical on the same 110 features"},
    {"candidate": "OPS_110", "baseline": "FCNN_110", "primary_metric": "pr_auc",
     "question": "waveform model vs tabular model, both with 110 features"},
    {"candidate": "OPS_110_noBoth", "baseline": "OPS_110", "primary_metric": "pr_auc",
     "question": "supplementary: removing FiLM and attention"},
]
CONTRAST_METRICS = ["f1", "pr_auc", "mcc", "precision", "recall"]
THRESHOLDS = {
    "fixed_0.5": "fixed decision threshold 0.5 (primary, identical to CV reporting)",
    "cv_oof_theta": "F1-maximising threshold on the pooled V4 5-fold out-of-fold predictions of the same "
                    "model and seed (training partition only)",
}
N_BOOT_DEFAULT = 2000
BOOT_SEED = 20241118
N_OFFICIAL_TEST = 529


def protocol_document():
    return {"campaign": CAMPAIGN_NAME, "models": MODELS, "contrasts": CONTRASTS,
            "contrast_metrics": CONTRAST_METRICS, "thresholds": THRESHOLDS,
            "primary_statistic": "metric averaged over the 5 seeds (same seeds as V4 CV)",
            "uncertainty": f"paired bootstrap over test segments, stratified by label, {N_BOOT_DEFAULT} resamples, "
                           "percentile 95% interval of the seed-averaged difference",
            "training": "refit on all 1,594 official training segments with the V4 settings "
                        "(60 epochs, batch 64, AdamW 1e-3/1e-4, cosine, weighted BCE; HistGB as V4)",
            "calibration": "per-channel nominal calibration fitted on all training nominal segments only",
            "official_test_policy": "read only in phase 2, after SEAL.json exists; evaluated once; logged"}


def protocol_sha():
    return sha256_text(json.dumps(protocol_document(), sort_keys=True))


# ------------------------------------------------------------------ hashing / io

def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


OWN_MODULES = ["ot_core.py", "ot_train.py"]  # define the trained models (evaluation code is logged separately)


def own_code_fingerprint():
    return sha256_text(json.dumps({m: sha256_file(PACKAGE_DIR / m) for m in OWN_MODULES}, sort_keys=True))


def log(msg, path=None):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if path is not None:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


# ------------------------------------------------------------------ official-test loader

def load_official_test(paths, with_labels, expect_counts=True):
    """Rows of the official TEST partition (train == 0), dataset.csv order.

    with_labels=False never parses the anomaly column (y = -1); used by the
    pre-seal dry run, which only checks that features can be computed.
    """
    from sota_recovery.features import CHANNELS, ORIG_FEATURES
    import pandas as pd
    rows = []
    with Path(paths["dataset_csv"]).open(newline="") as fh:
        for row in csv.DictReader(fh):
            if str(row["train"]).strip() in ("1", "1.0"):
                continue
            c, seg = str(row["channel"]), str(row["segment"])
            if c not in CHANNELS:
                raise ValueError("Unknown channel " + c)
            y = -1
            if with_labels:
                y = int(float(row["anomaly"]))
                if y not in (0, 1):
                    raise ValueError("Nonbinary test label")
            official = np.asarray([float(row[x]) if row[x] not in ("", "nan", "NaN") else 0.0
                                   for x in ORIG_FEATURES], np.float32)
            rows.append({"id": f"{c}::{seg}", "channel": c, "segment": seg, "y": y, "official": official})
    if expect_counts and len(rows) != N_OFFICIAL_TEST:
        raise ValueError(f"Expected {N_OFFICIAL_TEST} official test segments; got {len(rows)}")
    lookup = {r["id"] for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate test segment ids")
    raws = defaultdict(list)
    with Path(paths["segments_csv"]).open(newline="") as fh:
        for item in csv.DictReader(fh):
            if str(item["train"]).strip() in ("1", "1.0"):
                continue
            key = f"{item['channel']}::{item['segment']}"
            if key not in lookup:
                raise ValueError("Raw test segment absent from metadata: " + key)
            raws[key].append((item["timestamp"], float(item["value"])))
    if set(raws) != lookup:
        raise ValueError("Raw test data/metadata segment-id mismatch")
    for row in rows:
        ts, vs = zip(*raws[row["id"]])
        times = pd.to_datetime(list(ts), utc=True, format="mixed", errors="raise")
        secs = np.asarray(times.astype("int64") / 1e9, dtype=np.float64)
        vs = np.asarray(vs, np.float64)
        order = np.argsort(secs, kind="stable")
        secs, vs = secs[order], vs[order]
        if len(secs) == 0 or (np.diff(secs) <= 0).any():
            raise ValueError("Bad/repeated timestamps: " + row["id"])
        row["t"], row["v"] = secs, vs
    return rows


# ------------------------------------------------------------------ calibration (de)serialisation

def cal_to_json(cal):
    return {ch: [float(a) for a in v] for ch, v in cal.items()}


def cal_from_json(d):
    return {ch: tuple(float(a) for a in v) for ch, v in d.items()}


def write_json(path, obj, v4c):
    v4c.atomic_json(path, obj)


def read_json(path):
    return json.loads(Path(path).read_text())
