#!/usr/bin/env python3
"""Real-data preflight (data inspection and feature checks only; no training).

Writes <results>/preflight_status.json. `train_cv.py --mode full` refuses to
start unless this file reports PASS for the current inputs and code.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import common
import cv_design
import dataset_adapter
import feature_pipeline as fp

CHECKS = []


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


class Ctx:
    pass


@check("python_environment")
def _env(c):
    env = common.env_summary()
    c.env = env
    return True, f"python {env['python']} torch {env['torch']} sklearn {env['sklearn']} cuda={env['cuda_available']} gpu={env['gpu_name']}"


@check("input_discovery")
def _disc(c):
    c.paths = dataset_adapter.discover_inputs(c.root)
    return True, f"data_dir={c.paths['data_dir']} (identical copies: {c.paths['alternative_data_dirs']})"


@check("sha256_inputs")
def _hash(c):
    rep = dataset_adapter.verify_hashes(c.paths, strict=False)
    c.hashes = {k: v["actual"] for k, v in rep.items() if "/" not in k}
    bad = [k for k, v in rep.items() if not v["match"]]
    return not bad, "all match" if not bad else f"MISMATCH: {bad}"


@check("feature_spec_110")
def _spec(c):
    c.names = dataset_adapter.load_feature_names(c.paths)
    spec = fp.spectral_indices(c.names)
    return spec == [95, 96, 97, 98], f"110 names (18+83+9); spectral indices {spec}"


@check("training_only_load")
def _load(c):
    t0 = time.time()
    c.rows = dataset_adapter.load_training_only(c.paths)
    c.test_ids = dataset_adapter.official_test_ids(c.paths)
    y = np.array([r["y"] for r in c.rows])
    n_raw = sum(len(r["v"]) for r in c.rows)
    with open(c.paths["segments_csv"]) as fh:
        total_raw = sum(1 for _ in fh) - 1
    ok = (len(c.rows) == 1594 and len(c.test_ids) == 529 and int(y.sum()) == 321 and int((1 - y).sum()) == 1273
          and total_raw == common.N_RAW_SAMPLES and not ({r["id"] for r in c.rows} & set(c.test_ids)))
    return ok, (f"train={len(c.rows)} (nominal {int((1 - y).sum())}, anomalous {int(y.sum())}), official test={len(c.test_ids)} "
                f"excluded; train raw samples={n_raw}, total raw rows={total_raw}; {time.time() - t0:.1f}s")


@check("npz_split_encoding")
def _npz(c):
    c.npz = dataset_adapter.audit_prepared_npz(c.paths, c.rows, c.names)
    enc = c.npz["split_value_counts"]
    return c.npz["official_test_code"] == "test" and enc.get("test") == 529, \
        f"split values {enc}; official test code '{c.npz['official_test_code']}', train codes {c.npz['official_train_codes']}"


@check("feature_contract_reproduction")
def _contract(c):
    """Recompute all 110 features with the ORIGINAL v1 calibration (nominal 'train'-coded rows)
    and compare with the prepared NPZ Xtab (official-training rows only)."""
    old = c.npz["old_split_train"]
    fit = np.flatnonzero(old == "train")
    cal = fp.fit_channel_calibration(c.rows, fit)
    x = fp.make_features(c.rows, np.arange(len(c.rows)), cal, c.names)
    ref = c.npz["xtab_train"]
    diff = np.abs(x.astype(np.float64) - ref.astype(np.float64))
    rel = diff / np.maximum(1.0, np.abs(ref))
    c.contract_x = x
    worst = int(np.argmax(rel.max(axis=0)))
    ok = bool(np.allclose(x, ref, rtol=1e-5, atol=1e-5)) and np.array_equal(x[:, 101:], ref[:, 101:]) \
        and np.allclose(x[:, :18], ref[:, :18], rtol=1e-6, atol=0)
    return ok, (f"max|diff|={diff.max():.3g}, max rel={rel.max():.3g} (worst feature {worst}:{c.names[worst]}); "
                f"published-18 and one-hot exact; v1 calibration refit from {len(fit)} 'train'-coded rows")


@check("grouping_feasibility")
def _group(c):
    c.feas, c.groups, gname = cv_design.grouping_feasibility(c.rows)
    lines = [f"{k}: groups={v['n_groups']}, largest={v['largest_group_fraction']:.3f}, feasible={v['feasible']} ({v['reason']})"
             for k, v in c.feas["candidates"].items()]
    return True, f"DECISION {c.feas['decision']} -> {c.feas['protocol']}\n      " + "\n      ".join(lines)


@check("outer_and_inner_folds")
def _folds(c):
    c.outer = cv_design.outer_folds(c.rows, c.groups)
    diag, seen = cv_design.validate_folds(c.rows, c.outer, c.test_ids, c.groups)
    ok = sorted(seen) == list(range(len(c.rows)))
    msg = []
    for d in diag:
        msg.append(f"fold{d['fold']}: train {d['n_train']} ({d['train_pos']} anom) / val {d['n_val']} ({d['val_pos']} anom); "
                   f"val missing channels {d['val_channels_missing']}")
    for k, (tr, _) in enumerate(c.outer):
        inner = cv_design.inner_folds(c.rows, tr, k, c.groups)
        cv_design.validate_folds(c.rows, inner, c.test_ids, c.groups, name=f"inner{k}")
        ok &= np.array_equal(np.sort(np.concatenate([v for _, v in inner])), np.sort(tr))
    c.fold_diag = diag
    return ok, "\n      ".join(msg) + "\n      inner 3-fold partitions of every outer-training subset: validated"


@check("fold_local_nominal_calibration")
def _cal(c):
    tr, va = c.outer[0]
    cal = fp.fit_channel_calibration(c.rows, tr)
    rec = fp.calibration_record(c.rows, tr, cal)
    n_nom = sum(1 for i in tr if c.rows[i]["y"] == 0)
    # Changing anomalous or validation values must not change calibration.
    import copy
    rows2 = copy.deepcopy(c.rows)
    for i in list(va) + [i for i in tr if rows2[i]["y"] == 1]:
        rows2[i]["v"] = rows2[i]["v"] * 1000 + 7
    cal2 = fp.fit_channel_calibration(rows2, tr)
    same = all(np.allclose(cal[k], cal2[k]) for k in cal)
    full = fp.fit_channel_calibration(c.rows, np.arange(len(c.rows)))
    differs = any(not np.allclose(cal[k], full[k]) for k in cal)
    fallbacks = [k for k, v in rec["channels"].items() if v["fallback_to_all_nominal"]]
    return same and rec["n_nominal_used"] == n_nom, (f"fold0 uses {n_nom} nominal fit segments only; invariant to anomalous/"
                                                    f"validation values: {same}; differs from all-train calibration: {differs}; "
                                                    f"channels using fallback: {fallbacks}")


@check("raw_waveform_preprocessing")
def _wave(c):
    w = fp.raw_waveforms(c.rows, np.arange(len(c.rows)))
    s = fp.sensor_types(c.rows, np.arange(len(c.rows)))
    ok = w.shape == (len(c.rows), 256) and np.isfinite(w).all() and np.abs(w.mean(1)).max() < 1e-4
    return ok, f"shape {w.shape}, finite, per-segment mean~0 (max |mean| {np.abs(w.mean(1)).max():.2e}); sensor types {np.bincount(s).tolist()}"


@check("model_shapes")
def _models(c):
    import torch
    import models
    out = []
    for cfg in models.make_configs(c.names):
        if cfg["kind"] == "histgb":
            continue
        m = models.make_model(cfg).eval()
        with torch.no_grad():
            z = m(torch.randn(3, models.model_input_dim(cfg)), torch.randn(3, 256), torch.tensor([0, 1, 1]))
        if z.shape != (3,) or not torch.isfinite(z).all():
            return False, f"{cfg['name']} produced {tuple(z.shape)}"
        out.append(cfg["name"])
    return True, f"{len(out)} neural configs -> finite logits shape (B,)"


@check("results_directory_isolation")
def _iso(c):
    out = c.out
    protected = [c.root / "opssat_study/results/offline_campaigns" / n for n in
                 ("feature_transfer_fc_ops_v3", "v4_cv_fullrefit", "v5_raw_grouped", "v3_source_aligned")]
    ok = out not in protected and all(p not in out.parents for p in protected)
    return ok, f"results -> {out} (separate from V3/V4/V5 campaign directories)"


def run(root, out, write=True):
    c = Ctx()
    c.root, c.out = Path(root).resolve(), Path(out).resolve()
    results, all_ok = [], True
    for name, fn in CHECKS:
        try:
            ok, msg = fn(c)
        except Exception as exc:
            ok, msg = False, f"EXCEPTION {exc!r}"
        all_ok &= bool(ok)
        results.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": msg})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}", flush=True)
        if not ok and name in ("input_discovery", "training_only_load", "feature_spec_110"):
            break
    status = {"status": "PASS" if all_ok else "FAIL", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "data_sha256": getattr(c, "hashes", None), "code_fingerprint": common.code_fingerprint(),
              "checks": results, "grouping": getattr(c, "feas", None)}
    if write:
        c.out.mkdir(parents=True, exist_ok=True)
        common.atomic_json(c.out / "preflight_status.json", status)
    print(f"\nPREFLIGHT {status['status']}  ->  {c.out / 'preflight_status.json'}")
    return status


def require_pass(out, data_hashes):
    p = Path(out) / "preflight_status.json"
    if not p.exists():
        raise RuntimeError("preflight_status.json missing: run preflight.py first")
    st = json.loads(p.read_text())
    if st.get("status") != "PASS":
        raise RuntimeError("Preflight status is FAIL; refusing to start the full campaign")
    if st.get("code_fingerprint") != common.code_fingerprint():
        raise RuntimeError("Code changed since preflight; rerun preflight.py")
    if data_hashes is not None and st.get("data_sha256") != data_hashes:
        raise RuntimeError("Input data changed since preflight; rerun preflight.py")
    return st


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=str(common.PROJECT_ROOT_DEFAULT))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else Path(a.project_root) / common.RESULTS_REL
    return 0 if run(a.project_root, out)["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
