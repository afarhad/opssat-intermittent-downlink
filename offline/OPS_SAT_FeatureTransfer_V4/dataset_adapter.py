"""Dataset discovery, hash verification and TRAINING-ONLY loading.

Adapted from OPS_SAT_Offline_V4/data_cv.py::load_training_only (validated V4
code) with two changes only: (1) input paths are discovered instead of being
hard-coded to opssat_study/data/, and (2) segment start/end UTC times are kept
for the grouping-feasibility audit.

Official-test protection: rows with train != 1 are discarded BEFORE their
anomaly label, value or timestamp are parsed. Official-test segment IDs are
read (never labels) solely to prove they are excluded.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import common
from sota_recovery.features import CHANNELS, ORIG_FEATURES

DATA_CANDIDATES = [
    Path("datasets/OPSSAT-AD-v2/original"),
    Path("opssat_study/data"),
]
PREP_REL = Path("opssat_study/results/sota_supervised_v1/prepared")


def discover_inputs(project_root) -> dict:
    """Locate dataset.csv/segments.csv and the prepared contract without copying."""
    root = Path(project_root).resolve()
    found = []
    for cand in DATA_CANDIDATES:
        d = root / cand
        if (d / "dataset.csv").is_file() and (d / "segments.csv").is_file():
            found.append(d)
    if not found:
        raise FileNotFoundError(
            "dataset.csv/segments.csv not found in any of: "
            + ", ".join(str(root / c) for c in DATA_CANDIDATES))
    data_dir = found[0]
    prep = root / PREP_REL
    paths = {
        "project_root": root,
        "data_dir": data_dir,
        "dataset_csv": data_dir / "dataset.csv",
        "segments_csv": data_dir / "segments.csv",
        "prepared_npz": prep / "prepared_supervised.npz",
        "feature_spec": prep / "feature_spec.json",
        "features_py": common.FEATURES_SOURCE,
        "alternative_data_dirs": [str(d) for d in found[1:]],
    }
    for k in ("prepared_npz", "feature_spec"):
        if not paths[k].is_file():
            raise FileNotFoundError(paths[k])
    return paths


def verify_hashes(paths, strict=True) -> dict:
    """Compare actual SHA-256 digests against the specification."""
    actual = {
        "dataset.csv": common.sha256_file(paths["dataset_csv"]),
        "segments.csv": common.sha256_file(paths["segments_csv"]),
        "prepared_supervised.npz": common.sha256_file(paths["prepared_npz"]),
        "feature_spec.json": common.sha256_file(paths["feature_spec"]),
        "features.py": common.sha256_file(paths["features_py"]),
    }
    report = {}
    for name, digest in actual.items():
        report[name] = {"actual": digest, "expected": common.EXPECTED_SHA256[name],
                        "match": digest == common.EXPECTED_SHA256[name]}
    # Duplicate data copies (e.g. opssat_study/data) must be byte-identical.
    for alt in paths.get("alternative_data_dirs", []):
        for f in ("dataset.csv", "segments.csv"):
            p = Path(alt) / f
            report[f"{alt}/{f}"] = {"actual": common.sha256_file(p),
                                    "expected": common.EXPECTED_SHA256[f],
                                    "match": common.sha256_file(p) == common.EXPECTED_SHA256[f]}
    bad = [k for k, v in report.items() if not v["match"]]
    if bad and strict:
        raise ValueError("SHA-256 mismatch (investigate, do not ignore): " + ", ".join(bad))
    return report


def load_feature_names(paths) -> list:
    spec = json.loads(Path(paths["feature_spec"]).read_text())
    names = spec.get("feature_names", [])
    if len(names) != 110 or names[:18] != ORIG_FEATURES or names[-9:] != ["channel_" + c for c in CHANNELS]:
        raise ValueError("Feature schema does not match original 18 + 83 + 9 contract")
    sha = spec.get("source_sha256", {})
    for f, key in (("dataset.csv", "dataset_csv"), ("segments.csv", "segments_csv")):
        if sha.get(f) != common.sha256_file(paths[key]):
            raise ValueError(f"{f} differs from the file used to build feature_spec.json")
    return names


def official_test_ids(paths) -> list:
    """Segment IDs (channel::segment) of the official test partition. Labels are NOT read."""
    out = []
    with Path(paths["dataset_csv"]).open(newline="") as fh:
        for row in csv.DictReader(fh):
            if str(row["train"]).strip() not in ("1", "1.0"):
                out.append(f"{row['channel']}::{row['segment']}")
    return out


def load_training_only(paths, expect_counts=True) -> list:
    """Return list of dict rows for official TRAIN segments, in dataset.csv order.

    Each row: id, channel, segment, y, official (18 published descriptors),
    t (sorted UNIX seconds), v (values), t_start, t_end.
    """
    rows = []
    with Path(paths["dataset_csv"]).open(newline="") as fh:
        reader = csv.DictReader(fh)
        need = set(ORIG_FEATURES + ["channel", "segment", "anomaly", "train"])
        if not need.issubset(reader.fieldnames):
            raise ValueError("Required original metadata columns missing")
        for row in reader:
            if str(row["train"]).strip() not in ("1", "1.0"):
                continue  # official test row discarded before label parsing
            c, seg = str(row["channel"]), str(row["segment"])
            if c not in CHANNELS:
                raise ValueError("Unknown channel " + c)
            y = int(row["anomaly"])
            if y not in (0, 1):
                raise ValueError("Nonbinary training label")
            official = np.asarray(
                [float(row[x]) if row[x] not in ("", "nan", "NaN") else 0.0 for x in ORIG_FEATURES],
                np.float32)
            rows.append({"id": f"{c}::{seg}", "channel": c, "segment": seg, "y": y, "official": official})
    if expect_counts and len(rows) != common.N_OFFICIAL_TRAIN:
        raise ValueError(f"Expected {common.N_OFFICIAL_TRAIN} official training segments; got {len(rows)}")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate metadata segment ids")
    lookup = set(ids)
    raws = defaultdict(list)
    with Path(paths["segments_csv"]).open(newline="") as fh:
        reader = csv.DictReader(fh)
        if not {"channel", "segment", "timestamp", "value", "train"}.issubset(reader.fieldnames):
            raise ValueError("Required raw CSV schema absent")
        for item in reader:
            if str(item["train"]).strip() not in ("1", "1.0"):
                continue  # official test samples never parsed
            key = f"{item['channel']}::{item['segment']}"
            if key not in lookup:
                raise ValueError("Raw segment absent from official train metadata: " + key)
            raws[key].append((item["timestamp"], float(item["value"])))
    if set(raws) != lookup:
        raise ValueError("Raw data/metadata segment-id mismatch")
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
        row["t_start"], row["t_end"] = float(secs[0]), float(secs[-1])
    return rows


def audit_prepared_npz(paths, rows, names) -> dict:
    """Inspect (not guess) the NPZ split encoding and its alignment with dataset.csv.

    Only official-training positions of Xtab are returned for the contract
    check. The NPZ 'y' array (which contains official-test labels) is never read.
    """
    with np.load(paths["prepared_npz"], allow_pickle=False) as z:
        keys = sorted(z.files)
        split = np.asarray(z["split"]).astype(str)
        ids = np.asarray(z["segment_ids"]).astype(str)
        values, counts = np.unique(split, return_counts=True)
        encoding = {str(v): int(c) for v, c in zip(values, counts)}
        test_ids = set(official_test_ids(paths))
        train_ids = {r["id"] for r in rows}
        is_test = np.array([i in test_ids for i in ids])
        test_codes = sorted(set(split[is_test].tolist()))
        train_codes = sorted(set(split[~is_test].tolist()))
        if len(test_codes) != 1 or set(test_codes) & set(train_codes):
            raise ValueError(f"NPZ split encoding does not isolate official test: {encoding}")
        if set(ids[~is_test]) != train_ids or int(is_test.sum()) != len(test_ids):
            raise ValueError("NPZ official-train membership differs from dataset.csv")
        pos = {i: k for k, i in enumerate(ids)}
        train_pos = np.array([pos[r["id"]] for r in rows])
        xtab_train = np.asarray(z["Xtab"][train_pos], np.float32)
        old_split_train = split[train_pos]
    return {
        "npz_keys": keys,
        "split_value_counts": encoding,
        "official_test_code": test_codes[0],
        "official_train_codes": train_codes,
        "n_official_test_ids": len(test_ids),
        "n_official_train_ids": len(train_ids),
        "xtab_train": xtab_train,
        "old_split_train": old_split_train,
    }
