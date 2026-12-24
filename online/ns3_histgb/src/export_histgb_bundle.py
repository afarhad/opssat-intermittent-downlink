"""Export the sealed, locked HistGB detector for the ns-3 ground station (read-only).

Inputs (never modified):
  histgb_study/test_histgb/models/LOCKED_seed42.joblib   sealed model (sha256 checked against SEAL.json)
  histgb_study/test_histgb/features_meta.json             channel calibration fitted on the 1,594 training segments

Outputs (new folder, refuses to overwrite):
  bundle/histgb_trees.csv          every node of the 300 trees (feature, threshold, children, leaf value)
  bundle/channel_calibration.csv   median / robust scale / cadence per channel (same as training)
  bundle/manifest.json             theta, feature columns, clipping, hashes
  golden/reference_scores.csv      Python features (110), raw score, probability, decision for all
                                   2,123 benchmark segments, used only for C++ parity tests

  python/.venv/bin/python online/ns3_histgb/src/export_histgb_bundle.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "offline/opssat_study/results/offline_campaigns/histgb_study/test_histgb"
OUT = ROOT / "online/ns3_histgb"
CHANNELS = ["CADC0872", "CADC0873", "CADC0874", "CADC0884", "CADC0886",
            "CADC0888", "CADC0890", "CADC0892", "CADC0894"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows():
    sys.path.insert(0, str(ROOT / "offline/OPS_SAT_HistGB_Study"))
    import hs_core as hc
    V = hc.attach(ROOT / "offline").attach_v4()
    da, fp = V["dataset_adapter"], V["fp"]
    sys.path.insert(0, str(ROOT / "offline" / hc.V4OT_PKG))
    import ot_core
    paths = da.discover_inputs(ROOT / "offline")
    names = da.load_feature_names(paths)
    train = da.load_training_only(paths, expect_counts=True)
    test = ot_core.load_official_test(paths, with_labels=True)
    return fp, names, train, test


def tree_input(X, cols):
    return np.clip(np.nan_to_num(np.asarray(X)[:, cols], nan=0, posinf=0, neginf=0), -1e7, 1e7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    bundle, golden = a.out / "bundle", a.out / "golden"
    if bundle.exists() or golden.exists():
        raise SystemExit("bundle/ or golden/ already exists; refusing to overwrite")
    from joblib import load
    seal = json.loads((STUDY / "SEAL.json").read_text())
    locked = seal["models"]["LOCKED"]
    mfile = STUDY / "models" / locked["files"][0]
    if sha(mfile) != locked["sha256"][mfile.name]:
        raise SystemExit("sealed model hash mismatch")
    d = load(mfile)
    model, cols, theta = d["model"], list(d["cols"]), float(locked["theta"])
    if cols != list(range(101)) or model.n_iter_ != 300 or model.n_trees_per_iteration_ != 1:
        raise SystemExit("unexpected locked model layout")
    if any(model.is_categorical_ if model.is_categorical_ is not None else []):
        raise SystemExit("categorical splits are not supported")
    meta = json.loads((STUDY / "features_meta.json").read_text())
    cal = {k: tuple(v) for k, v in meta["calibration"].items()}

    bundle.mkdir(parents=True)
    golden.mkdir(parents=True)
    baseline = float(np.asarray(model._baseline_prediction).ravel()[0])
    n_nodes = 0
    with (bundle / "histgb_trees.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tree", "node", "is_leaf", "feature", "threshold", "missing_go_to_left", "left", "right",
                    "value"])
        for t, pred in enumerate(model._predictors):
            nodes = pred[0].nodes
            for k, n in enumerate(nodes):
                if n["is_categorical"]:
                    raise SystemExit("categorical node found")
                w.writerow([t, k, int(n["is_leaf"]), int(n["feature_idx"]), repr(float(n["num_threshold"])),
                            int(n["missing_go_to_left"]), int(n["left"]), int(n["right"]),
                            repr(float(n["value"]))])
                n_nodes += 1
    with (bundle / "channel_calibration.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["channel", "median", "scale", "cadence_seconds"])
        for ch in CHANNELS:
            w.writerow([ch, *[repr(float(v)) for v in cal[ch]]])

    fp, names, train, test = load_rows()
    rows = train + test
    split = ["train"] * len(train) + ["test"] * len(test)
    X = fp.make_features(rows, np.arange(len(rows)), cal, names)
    H = tree_input(X, cols)
    raw = model._raw_predict(H).ravel()
    p = model.predict_proba(H)[:, 1]
    if not np.allclose(1 / (1 + np.exp(-raw)), p, atol=1e-12):
        raise SystemExit("raw score / probability mismatch")
    yhat = (p >= theta).astype(int)
    te = np.array(split) == "test"
    y = np.array([r["y"] for r in rows])
    tp, fp_, fn = int(((yhat == 1) & (y == 1) & te).sum()), int(((yhat == 1) & (y == 0) & te).sum()), \
        int(((yhat == 0) & (y == 1) & te).sum())
    f1 = 2 * tp / (2 * tp + fp_ + fn)
    with (golden / "reference_scores.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["segment_id", "split", "channel", "label", "raw_score", "probability", "decision"]
                   + [f"f{i}" for i in range(110)])
        for i, r in enumerate(rows):
            w.writerow([r["id"], split[i], r["channel"], int(r["y"]), repr(float(raw[i])), repr(float(p[i])),
                        int(yhat[i])] + [repr(float(v)) for v in X[i]])
    manifest = {
        "schema": "opssat-histgb-ground-v1",
        "model": "HistGradientBoostingClassifier (sealed LOCKED_seed42)",
        "config": d["config"], "theta": theta, "feature_columns": cols, "n_features_input": 110,
        "preprocess": "float32 features; nan/inf -> 0; clip to [-1e9, 1e9]; columns 0..100; clip to [-1e7, 1e7]",
        "split_rule": "go left iff x <= threshold (x NaN -> missing_go_to_left); probability = sigmoid(baseline + sum leaves)",
        "baseline_raw": baseline, "n_trees": len(model._predictors), "n_nodes": n_nodes,
        "model_sha256": sha(mfile), "seal_sha256": seal["seal_sha256"],
        "trees_sha256": sha(bundle / "histgb_trees.csv"),
        "calibration_sha256": sha(bundle / "channel_calibration.csv"),
        "calibration_source": "features_meta.json of the sealed HistGB part (nominal training segments, n=1,594 fit)",
        "golden_rows": len(rows), "golden_official_test_f1_at_theta": f1,
        "sklearn_version": __import__("sklearn").__version__,
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("n_trees", "n_nodes", "theta", "golden_rows",
                                               "golden_official_test_f1_at_theta")}, indent=1))


if __name__ == "__main__":
    main()
