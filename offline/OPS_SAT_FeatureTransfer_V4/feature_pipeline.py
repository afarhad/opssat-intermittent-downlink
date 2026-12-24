"""Fold-local preprocessing built on the ORIGINAL feature extractor.

* fit_channel_calibration / make_features: reproduced from the validated
  OPS_SAT_Offline_V4/data_cv.py (same formulas as the original
  sota_recovery.features.make_dataset):
      scale_c = max((Q3_c - Q1_c)/1.349, 1e-9)
      z_i     = clip((v_i - median_c)/scale_c, -50, 50)   [inside waveform_and_features]
      cadence_c = median positive sampling interval
  fitted on NOMINAL observations of the supplied fitting indices only.
* raw_waveforms: identical to OPS_SAT_FeatureTransfer_V3/campaign.py::load_waveforms
  (256-point interpolation over sample index, per-segment z-score). It has no
  fitted parameters, so it cannot leak across folds.
* TabularScaler: RobustScaler(quantile_range=(10, 90)) fitted on the current
  training subset, clip +/-15 (as V3), frozen for validation.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import common
from sota_recovery.features import CHANNELS, waveform_and_features


def fit_channel_calibration(rows, indices) -> dict:
    nominal = [rows[int(i)] for i in indices if rows[int(i)]["y"] == 0]
    if not nominal:
        raise ValueError("No nominal training examples for calibration")
    chans = {}
    for ch in CHANNELS:
        base = [r for r in nominal if r["channel"] == ch]
        fallback = not base
        if fallback:
            base = nominal
        v = np.concatenate([r["v"] for r in base])
        med = float(np.median(v))
        q1, q3 = np.quantile(v, [.25, .75])
        s = max(float((q3 - q1) / 1.349), 1e-9)
        if any(len(r["t"]) > 1 for r in base):
            gaps = np.concatenate([np.diff(r["t"]) for r in base if len(r["t"]) > 1])
        else:
            gaps = np.asarray([1.])
        gaps = gaps[gaps > 0]
        cad = max(float(np.median(gaps)), 1e-6) if len(gaps) else 1.
        chans[ch] = (med, s, cad)
    return chans


def calibration_record(rows, indices, cal) -> dict:
    nominal = [int(i) for i in indices if rows[int(i)]["y"] == 0]
    per_ch = {}
    for ch in CHANNELS:
        n_seg = sum(1 for i in nominal if rows[i]["channel"] == ch)
        per_ch[ch] = {"median": cal[ch][0], "scale": cal[ch][1], "cadence_s": cal[ch][2],
                      "n_nominal_segments": n_seg, "fallback_to_all_nominal": n_seg == 0}
    return {"formula": "scale=max((Q3-Q1)/1.349,1e-9); z=clip((v-median)/scale,-50,50)",
            "fitted_on": "nominal segments of the fitting subset only",
            "n_fit_segments": len(indices), "n_nominal_used": len(nominal),
            "fit_index_hash": common.index_hash(indices), "channels": per_ch}


def make_features(rows, indices, cal, expected_names):
    """110 features in EXACT original order: 18 published + 83 engineered + 9 one-hot."""
    indices = np.asarray(indices, dtype=int)
    result = np.empty((len(indices), 110), np.float32)
    for j, i in enumerate(indices):
        r = rows[int(i)]
        _w, extra, names = waveform_and_features(r["t"], r["v"], cal[r["channel"]], 128)
        if list(expected_names[18:101]) != list(names):
            raise ValueError("ENGINEERED FEATURE NAME/ORDER MISMATCH")
        onehot = np.zeros(9, np.float32)
        onehot[CHANNELS.index(r["channel"])] = 1.
        result[j] = np.concatenate([r["official"], extra, onehot]).astype("float32")
    return np.clip(np.nan_to_num(result, nan=0, posinf=0, neginf=0), -1e9, 1e9)


def feature_extraction_time(rows, cal, names, n=64) -> dict:
    """Per-segment host-CPU time of engineered-feature extraction + waveform resampling."""
    idx = np.arange(min(n, len(rows)))
    t0 = time.perf_counter()
    make_features(rows, idx, cal, names)
    t1 = time.perf_counter()
    raw_waveforms(rows, idx)
    t2 = time.perf_counter()
    k = max(1, len(idx))
    return {"engineered_110_ms_per_segment": 1e3 * (t1 - t0) / k,
            "waveform_256_ms_per_segment": 1e3 * (t2 - t1) / k, "n_segments_timed": int(k)}


def raw_waveforms(rows, indices, length=common.WAVE_LEN):
    """V3 OpsSatNet input: sample-index interpolation to 256 points + z-score."""
    indices = np.asarray(indices, dtype=int)
    waves = np.zeros((len(indices), length), np.float32)
    target = np.linspace(0, 1, length)
    for j, i in enumerate(indices):
        values = rows[int(i)]["v"]
        if len(values) < 2 or not np.isfinite(values).all():
            raise ValueError(f"Invalid waveform {rows[int(i)]['id']}")
        w = np.interp(target, np.linspace(0, 1, len(values)), values)
        waves[j] = ((w - w.mean()) / (w.std() + 1e-8)).astype(np.float32)
    return waves


def sensor_types(rows, indices):
    """Original mapping: first three (magnetometer) channels -> 0, remaining six -> 1."""
    return np.array([0 if rows[int(i)]["channel"] in CHANNELS[:3] else 1 for i in indices], np.int64)


class TabularScaler:
    """RobustScaler(quantile_range=(10,90)) + clip(+/-15); identical to V3 feature_transform."""

    def __init__(self, cols):
        self.cols = list(cols)
        self.center_ = None
        self.scale_ = None

    def fit(self, x):
        from sklearn.preprocessing import RobustScaler
        if not self.cols:
            return self
        sc = RobustScaler(quantile_range=(10, 90)).fit(x[:, self.cols])
        self.center_ = sc.center_.astype(np.float64)
        self.scale_ = sc.scale_.astype(np.float64)
        return self

    def transform(self, x):
        if not self.cols:
            return np.zeros((len(x), 1), np.float32)
        r = (x[:, self.cols].astype(np.float64) - self.center_) / self.scale_
        r = np.nan_to_num(r, nan=0, posinf=15, neginf=-15)
        return np.clip(r, -15, 15).astype(np.float32)

    def state(self):
        return {"indices": self.cols, "quantile_range": [10, 90], "clip": [-15, 15],
                "center": None if self.center_ is None else self.center_.tolist(),
                "scale": None if self.scale_ is None else self.scale_.tolist()}

    @classmethod
    def from_state(cls, st):
        obj = cls(st["indices"])
        if st["center"] is not None:
            obj.center_ = np.asarray(st["center"], np.float64)
            obj.scale_ = np.asarray(st["scale"], np.float64)
        return obj


def spectral_indices(names):
    """Exact original spectral descriptor positions (power_* bands)."""
    idx = [i for i, n in enumerate(names) if n.startswith("power_")]
    if len(idx) != 4:
        raise ValueError(f"Expected four spectral descriptors, found {idx}")
    return idx


def build_context(rows, names, fit_idx, val_idx, cache_path: Path, provenance: dict):
    """Fold-local calibration + 110 features for a (fit, val) pair, cached atomically.

    Labels of val_idx are never accessed here (calibration selects nominal rows
    from fit_idx only).
    """
    f = np.asarray(fit_idx, int)
    v = np.asarray(val_idx, int)
    if set(f.tolist()) & set(v.tolist()):
        raise ValueError("CV leakage: overlapping fit/val indices")
    if {rows[i]["id"] for i in f} & {rows[i]["id"] for i in v}:
        raise ValueError("CV leakage: overlapping fit/val segment IDs")
    cache_path = Path(cache_path)
    key = common.sha256_text("::".join([common.index_hash(f), common.index_hash(v),
                                        provenance["segments.csv"], provenance["dataset.csv"],
                                        provenance["features.py"]]))[:24]
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as z:
            if (str(z["key"]) == key and np.array_equal(z["fit_indices"], f)
                    and np.array_equal(z["val_indices"], v)):
                import json
                return z["X_fit"], z["X_val"], json.loads(str(z["calibration_json"]))
        stale = cache_path.with_name(cache_path.stem + f".stale_{int(time.time())}.npz")
        cache_path.replace(stale)
    cal = fit_channel_calibration(rows, f)
    rec = calibration_record(rows, f, cal)
    xf = make_features(rows, f, cal, names)
    xv = make_features(rows, v, cal, names)
    import json
    common.atomic_npz(cache_path, X_fit=xf, X_val=xv, fit_indices=f, val_indices=v,
                      key=np.array(key), calibration_json=np.array(json.dumps(rec)))
    return xf, xv, rec
