#!/usr/bin/env python3
"""OPS_SAT_FeatureTransfer_V4_NestedCV campaign runner (resumable).

Task = (configuration, outer fold, seed). For every task:
  1. outer context: calibration + 110 features rebuilt from raw telemetry with
     calibration fitted on nominal segments of the OUTER-TRAINING subset only;
  2. tabular RobustScaler(10,90) fitted on the outer-training subset;
  3. model trained for a FIXED budget (60 epochs, batch 64, AdamW 1e-3/1e-4,
     cosine, weighted BCE) -- no early stopping, so outer labels never choose epochs;
  4. outer-validation probabilities scored at the fixed threshold 0.5;
  5. nested threshold (if enabled): 3 inner folds over the outer-training subset,
     each with its OWN calibration + scaler refit on the inner-training part;
     the threshold maximising F1 on the pooled inner OOF predictions is applied
     unchanged to outer validation;
  6. checkpoint saved atomically, reloaded, and prediction parity verified;
  7. DONE.json written last with the task fingerprint and file hashes.

A task is skipped only when DONE.json, checkpoint, predictions and fingerprint
all agree. Any other existing task directory is quarantined under stale/.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import common
import cv_design
import dataset_adapter
import feature_pipeline as fp
import models
from metrics import classification_metrics
from nested_thresholds import select_threshold

PRIMARY_NESTED = {"FCNN_18", "FCNN_27", "FCNN_101", "FCNN_110", "OPS_raw", "OPS_101", "OPS_110",
                  "HistGB_18", "HistGB_101", "HistGB_110"}


def log(msg, path=None):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if path is not None:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


# ----------------------------------------------------------------------------- training core

def _loader(features, waves, sensor, labels, batch, shuffle, seed):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    ds = TensorDataset(torch.tensor(features, dtype=torch.float32), torch.tensor(waves, dtype=torch.float32),
                       torch.tensor(sensor, dtype=torch.long), torch.tensor(labels, dtype=torch.float32))
    # A trailing batch of exactly one sample breaks BatchNorm in training mode;
    # only in that case is it dropped (a random single sample per shuffled epoch).
    drop_last = bool(shuffle and len(ds) % batch == 1)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=0, drop_last=drop_last,
                      generator=torch.Generator().manual_seed(int(seed)))


def predict_proba(model, features, waves, sensor, device):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(features), common.EVAL_BATCH):
            e = s + common.EVAL_BATCH
            logits = model(torch.as_tensor(features[s:e], dtype=torch.float32, device=device),
                           torch.as_tensor(waves[s:e], dtype=torch.float32, device=device),
                           torch.as_tensor(sensor[s:e], dtype=torch.long, device=device))
            out.append(torch.sigmoid(logits).double().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_network(cfg, xtr, wtr, str_, ytr, seed, epochs, device):
    """Fixed-budget training identical to V3 train_one (minus its validation scoring)."""
    import torch
    from torch import nn
    common.seed_all(seed)
    model = models.make_model(cfg).to(device)
    loader = _loader(xtr, wtr, str_, ytr, common.BATCH, True, seed)
    pos = max(1, int(np.sum(ytr)))
    neg = len(ytr) - pos
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=common.LR, weight_decay=common.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    history = []
    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total, n = 0.0, 0
        for f, w, s, t in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(f.to(device), w.to(device), s.to(device)), t.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(t)
            n += len(t)
        history.append({"epoch": epoch + 1, "train_loss": total / max(1, n), "lr": opt.param_groups[0]["lr"]})
        sched.step()
    seconds = time.perf_counter() - t0
    peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    return model, history, seconds, peak


def fit_histgb(cfg, xtr, ytr, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(max_iter=cfg["max_iter"], random_state=int(seed), **models.HISTGB_PARAMS)
    t0 = time.perf_counter()
    clf.fit(xtr[:, cfg["cols"]], ytr)
    return clf, time.perf_counter() - t0


def shuffle_rows(x, seed, n):
    """V3 shuffled control: decouple feature rows from waveforms/labels."""
    rng = np.random.default_rng(seed + 50000 + n)
    return x[rng.permutation(len(x))]


# ----------------------------------------------------------------------------- campaign

class Campaign:
    def __init__(self, project_root, out_dir=None, epochs=common.EPOCHS, seeds=None, config_names=None,
                 folds=None, nested_scope="all", device=None, allow_cpu=False, test_inputs=False,
                 smoke=None, max_tasks=None):
        self.root = Path(project_root).resolve()
        self.out = Path(out_dir).resolve() if out_dir else self.root / common.RESULTS_REL
        self.epochs = int(epochs)
        self.seeds = list(seeds or common.SEEDS)
        self.config_filter = config_names
        self.fold_filter = folds
        self.nested_scope = nested_scope
        self.test_inputs = test_inputs
        self.smoke = smoke  # dict(n_train=, n_val=) or None
        self.max_tasks = max_tasks
        self.allow_cpu = allow_cpu
        self._device_arg = device
        self.require_preflight = False
        self.log_path = None

    # ------------------------------------------------------------------ setup
    def setup(self):
        import torch
        self.out.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out / "training.log"
        if self._device_arg:
            self.device = torch.device(self._device_arg)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type != "cuda" and not self.allow_cpu:
            raise RuntimeError("CUDA unavailable. Nothing was installed or changed. Pass --allow-cpu intentionally.")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        self.paths = dataset_adapter.discover_inputs(self.root)
        self.hash_report = dataset_adapter.verify_hashes(self.paths, strict=not self.test_inputs)
        self.data_hashes = {k: v["actual"] for k, v in self.hash_report.items() if "/" not in k}
        self.names = dataset_adapter.load_feature_names(self.paths)
        self.rows = dataset_adapter.load_training_only(self.paths, expect_counts=not self.test_inputs)
        self.y = np.array([r["y"] for r in self.rows], np.int64)
        self.ids = np.array([r["id"] for r in self.rows])
        self.test_ids = dataset_adapter.official_test_ids(self.paths)
        self.configs = models.make_configs(self.names)
        if self.config_filter:
            unknown = set(self.config_filter) - {c["name"] for c in self.configs}
            if unknown:
                raise ValueError(f"Unknown configurations: {sorted(unknown)}")
            self.configs = [c for c in self.configs if c["name"] in set(self.config_filter)]

        self.feasibility, groups, gname = cv_design.grouping_feasibility(self.rows)
        self.groups = groups
        self.protocol = self.feasibility["protocol"]
        self.outer = cv_design.outer_folds(self.rows, groups)
        diag, seen = cv_design.validate_folds(self.rows, self.outer, self.test_ids, groups)
        if sorted(seen) != list(range(len(self.rows))):
            raise ValueError("Outer folds do not partition the training set")
        self.inner = {}
        for k, (tr, _) in enumerate(self.outer):
            self.inner[k] = cv_design.inner_folds(self.rows, tr, k, groups)
            cv_design.validate_folds(self.rows, self.inner[k], self.test_ids, groups, name=f"inner[{k}]")
            cover = np.sort(np.concatenate([v for _, v in self.inner[k]]))
            if not np.array_equal(cover, np.sort(tr)):
                raise ValueError(f"Inner folds of outer fold {k} do not partition its training subset")
        if self.smoke:
            self._apply_smoke_subset()
        self.fold_diag = diag
        self._write_static_outputs()

    def _apply_smoke_subset(self):
        """Smoke test: one fold, small stratified train/val subsets (both classes)."""
        rng = np.random.default_rng(0)
        tr, va = self.outer[0]

        def strat(idx, n):
            pos = idx[self.y[idx] == 1]
            neg = idx[self.y[idx] == 0]
            npos = max(4, int(round(n * len(pos) / len(idx))))
            return np.sort(np.r_[rng.choice(pos, min(npos, len(pos)), replace=False),
                                 rng.choice(neg, min(n - npos, len(neg)), replace=False)])
        self.outer = [(strat(tr, self.smoke["n_train"]), strat(va, self.smoke["n_val"]))]
        self.inner = {0: cv_design.stratified_folds(self.rows, self.outer[0][0], common.N_INNER, 7)}
        self.fold_filter = [0]

    def _write_static_outputs(self):
        out = self.out
        manifest = {
            "campaign": common.CAMPAIGN_NAME,
            "mode": "smoke" if self.smoke else ("test_inputs" if self.test_inputs else "full"),
            "protocol": self.protocol,
            "grouped_cv_decision": self.feasibility["decision"],
            "independence_limitation": self.feasibility.get("limitation"),
            "n_official_train_segments": len(self.rows),
            "n_official_test_segments_excluded": len(self.test_ids),
            "official_test_used_for_anything": False,
            "outer_folds": common.N_OUTER, "inner_folds": common.N_INNER, "cv_seed": common.CV_SEED,
            "seeds": self.seeds, "epochs": self.epochs, "batch": common.BATCH,
            "optimizer": f"AdamW(lr={common.LR}, weight_decay={common.WEIGHT_DECAY})",
            "schedule": "CosineAnnealingLR(T_max=epochs), fixed budget, no early stopping",
            "loss": "BCEWithLogitsLoss(pos_weight = n_neg/n_pos of current training subset)",
            "fixed_threshold": common.FIXED_THRESHOLD,
            "nested_threshold_grid": [common.THRESHOLD_GRID[0], common.THRESHOLD_GRID[-1], 0.01],
            "nested_scope": self.nested_scope,
            "hyperparameter_status": ("Architectures/hyperparameters were preselected during V3 exploration on a "
                                      "single 1275/319 split; V4 estimates are CONDITIONAL validation of "
                                      "preselected candidates, not an independent architecture search."),
            "architecture_status": "FCNN and OpsSatNet are reconstructions, not verified exact reproductions.",
            "data_sha256": self.data_hashes,
            "input_paths": {k: str(v) for k, v in self.paths.items() if k != "alternative_data_dirs"},
            "fold_index_hashes": [{"train": common.index_hash(a), "val": common.index_hash(b)} for a, b in self.outer],
        }
        mpath = out / "RUN_MANIFEST.json"
        if mpath.exists():
            prev = json.loads(mpath.read_text())
            for key in ("data_sha256", "protocol", "fold_index_hashes", "epochs", "mode"):
                if prev.get(key) != manifest.get(key):
                    raise RuntimeError(f"Existing RUN_MANIFEST.json differs in '{key}'. Refusing to mix results; "
                                       f"use a new --out directory.")
        manifest["code_fingerprint"] = common.code_fingerprint()
        manifest["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        common.atomic_json(mpath, manifest)
        common.atomic_json(out / "SOURCE_HASHES.json", {
            "package_modules": common.source_hashes(), "code_fingerprint": common.code_fingerprint(),
            "inputs": self.hash_report,
            "reused_sources": {
                "original_source/sota_recovery/features.py": "verbatim copy of OPS_SAT_SOTA_RECOVERY/sota_recovery/features.py",
                "models.py FCNN/DilatedBlock/OpsSatNet": "verbatim from OPS_SAT_FeatureTransfer_V3/campaign.py",
                "feature_pipeline.fit_channel_calibration/make_features": "from OPS_SAT_Offline_V4/data_cv.py",
                "cv_design.stratified_folds": "from OPS_SAT_Offline_V4/data_cv.py::make_folds",
                "dataset_adapter.load_training_only": "from OPS_SAT_Offline_V4/data_cv.py (paths generalised)",
                "not_used": "OPS_SAT_Offline_V5 data_cv.py/raw_v5.py (modified feature extractor) deliberately NOT imported",
            }})
        spec = fp.spectral_indices(self.names)
        common.atomic_json(out / "FEATURE_CONTRACT.json", {
            "n_features": 110, "order": "18 published + 83 engineered + 9 channel one-hot (exact original order)",
            "feature_names": self.names,
            "groups": {"published_18": list(range(18)), "engineered_83": list(range(18, 101)),
                       "channel_onehot_9": list(range(101, 110)), "spectral_4": spec},
            "configs": {c["name"]: {"kind": c["kind"], "cols": c["cols"], "role": c["role"], "shuffled": c["shuffled"],
                                    "film": c["film"], "attention": c["attention"], "depth": c["depth"],
                                    "max_iter": c["max_iter"]} for c in models.make_configs(self.names)},
            "sensor_type_mapping": "CADC0872/0873/0874 -> 0; other six channels -> 1",
            "waveform": "values sorted by timestamp, np.interp to 256 points over sample index, per-segment z-score",
            "tabular_scaler": "RobustScaler(quantile_range=(10,90)) fitted on current training subset; clip +/-15",
            "calibration": "fold-local, nominal training segments only; scale=max((Q3-Q1)/1.349,1e-9)",
        })
        frame = cv_design.fold_assignment_frame(self.rows, cv_design.outer_folds(self.rows, self.groups),
                                                self.protocol, self.groups)
        common.atomic_csv(out / "fold_assignments.csv", frame)
        common.atomic_json(out / "cv_feasibility.json", {"feasibility": self.feasibility, "outer_fold_diagnostics": self.fold_diag})
        common.atomic_json(out / "source_and_environment.json", {"environment": common.env_summary(),
                                                                 "device": str(self.device),
                                                                 "package_dir": str(common.PACKAGE_DIR)})

    # ------------------------------------------------------------------ contexts
    def context(self, fold, inner=None):
        """(X_fit, X_val, calibration record) with fold-local calibration (cached)."""
        if inner is None:
            fit, val = self.outer[fold]
            tag = f"fold{fold}_outer"
        else:
            fit, val = self.inner[fold][inner]
            tag = f"fold{fold}_inner{inner}"
        xf, xv, rec = fp.build_context(self.rows, self.names, fit, val,
                                       self.out / "fold_contexts" / f"{tag}.npz", self.data_hashes)
        cal_path = self.out / "fold_calibration" / f"{tag}.json"
        if not cal_path.exists():
            common.atomic_json(cal_path, {**rec, "fold": fold, "inner": inner,
                                          "val_index_hash": common.index_hash(val)})
        return fit, val, xf, xv

    def waves(self, idx):
        if not hasattr(self, "_wave_cache"):
            self._wave_cache = fp.raw_waveforms(self.rows, np.arange(len(self.rows)))
            self._sensor_cache = fp.sensor_types(self.rows, np.arange(len(self.rows)))
        return self._wave_cache[idx], self._sensor_cache[idx]

    # ------------------------------------------------------------------ task bookkeeping
    def nested_enabled(self, cfg):
        if self.smoke or self.nested_scope == "none":
            return False
        return self.nested_scope == "all" or cfg["name"] in PRIMARY_NESTED

    def fingerprint(self, cfg, fold, seed):
        tr, va = self.outer[fold]
        nested = self.nested_enabled(cfg)
        payload = {
            "cfg": cfg, "fold": fold, "seed": seed, "epochs": self.epochs, "batch": common.BATCH,
            "lr": common.LR, "wd": common.WEIGHT_DECAY, "train": common.index_hash(tr), "val": common.index_hash(va),
            "inner": [[common.index_hash(a), common.index_hash(b)] for a, b in self.inner[fold]] if nested else None,
            "grid": common.THRESHOLD_GRID if nested else None,
            "code": common.code_fingerprint(), "data": self.data_hashes,
        }
        return common.sha256_text(json.dumps(payload, sort_keys=True))

    def task_dir(self, cfg, fold, seed):
        return self.out / "runs" / cfg["name"] / f"fold{fold}" / f"seed{seed}"

    def is_complete(self, cfg, fold, seed):
        d = self.task_dir(cfg, fold, seed)
        done = d / "DONE.json"
        if not done.exists():
            return False, "no DONE.json"
        try:
            rec = json.loads(done.read_text())
        except json.JSONDecodeError:
            return False, "corrupt DONE.json"
        if rec.get("fingerprint") != self.fingerprint(cfg, fold, seed):
            return False, "fingerprint mismatch (code/config/fold/data changed)"
        for name, digest in rec.get("files", {}).items():
            p = d / name
            if not p.exists() or common.sha256_file(p) != digest:
                return False, f"file missing or altered: {name}"
        return True, "complete"

    def quarantine(self, cfg, fold, seed, reason):
        d = self.task_dir(cfg, fold, seed)
        if d.exists():
            dest = self.out / "stale" / f"{cfg['name']}_fold{fold}_seed{seed}_{time.strftime('%Y%m%d_%H%M%S')}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(d), str(dest))
            log(f"QUARANTINED {d.relative_to(self.out)} -> {dest.relative_to(self.out)} ({reason})", self.log_path)

    # ------------------------------------------------------------------ one task
    def _fit_predict(self, cfg, seed, fit, val, xf, xv, device):
        """Train on fit, predict val. Returns dict with model/scaler/preds/timing."""
        yf = self.y[fit]
        if cfg["kind"] == "histgb":
            clf, secs = fit_histgb(cfg, xf, yf, seed)
            p = clf.predict_proba(xv[:, cfg["cols"]])[:, 1].astype(np.float64)
            return {"model": clf, "scaler": None, "p": p, "seconds": secs, "history": [], "peak": None}
        scaler = fp.TabularScaler(cfg["cols"]).fit(xf)
        tf, tv = scaler.transform(xf), scaler.transform(xv)
        if cfg["shuffled"]:
            tf, tv = shuffle_rows(tf, seed, len(fit)), shuffle_rows(tv, seed, len(val))
        wf, sf = self.waves(fit)
        wv, sv = self.waves(val)
        model, hist, secs, peak = train_network(cfg, tf, wf, sf, yf.astype(np.float32), seed, self.epochs, device)
        p = predict_proba(model, tv, wv, sv, device)
        return {"model": model, "scaler": scaler, "p": p, "seconds": secs, "history": hist, "peak": peak,
                "tv": tv, "wv": wv, "sv": sv}

    def run_task(self, cfg, fold, seed):
        import torch
        d = self.task_dir(cfg, fold, seed)
        fpid = self.fingerprint(cfg, fold, seed)
        exp_id = f"V4NCV-{cfg['name']}-f{fold}-s{seed}-{fpid[:10]}"
        partial = d.with_name(d.name + ".partial")
        if partial.exists():
            shutil.rmtree(partial)
        partial.mkdir(parents=True)
        fit, val, xf, xv = self.context(fold)
        res = self._fit_predict(cfg, seed, fit, val, xf, xv, self.device)
        p = res["p"]
        if not np.isfinite(p).all():
            raise FloatingPointError("Non-finite validation probabilities")
        fixed = classification_metrics(self.y[val], p, common.FIXED_THRESHOLD)

        # ---- checkpoint + reload parity
        files = {}
        if cfg["kind"] == "histgb":
            import joblib
            ck = partial / "model.joblib"
            joblib.dump({"model": res["model"], "configuration": cfg, "seed": seed, "fingerprint": fpid}, ck)
            re = joblib.load(ck)["model"]
            p2 = re.predict_proba(xv[:, cfg["cols"]])[:, 1]
            files["model.joblib"] = None
        else:
            ck = partial / "model.pt"
            payload = {"state_dict": {k: v.detach().cpu() for k, v in res["model"].state_dict().items()},
                       "configuration": cfg, "scaler": res["scaler"].state(), "seed": seed, "epochs": self.epochs,
                       "fingerprint": fpid, "experiment_id": exp_id, "official_test_evaluated": False}
            common.atomic_torch_save(payload, ck)
            loaded = torch.load(ck, map_location="cpu", weights_only=False)
            m2 = models.make_model(loaded["configuration"])
            m2.load_state_dict(loaded["state_dict"])
            m2.to(self.device)
            sc2 = fp.TabularScaler.from_state(loaded["scaler"])
            tv2 = sc2.transform(xv)
            if cfg["shuffled"]:
                tv2 = shuffle_rows(tv2, seed, len(val))
            p2 = predict_proba(m2, tv2, res["wv"], res["sv"], self.device)
            files["model.pt"] = None
        parity = float(np.max(np.abs(p - p2))) if len(p) else 0.0
        if parity > common.RELOAD_TOLERANCE:
            raise RuntimeError(f"Checkpoint reload parity failed: max|dp|={parity:.3g} > {common.RELOAD_TOLERANCE}")

        # ---- nested threshold (inner folds only)
        nested = None
        if self.nested_enabled(cfg):
            inner_y, inner_p, inner_rows, inner_secs = [], [], [], 0.0
            for j in range(len(self.inner[fold])):
                ifit, ival, ixf, ixv = self.context(fold, j)
                r = self._fit_predict(cfg, seed + 100 * (j + 1), ifit, ival, ixf, ixv, self.device)
                inner_y.append(self.y[ival])
                inner_p.append(r["p"])
                inner_rows.append(ival)
                inner_secs += r["seconds"]
                del r
            iy, ip, irow = np.concatenate(inner_y), np.concatenate(inner_p), np.concatenate(inner_rows)
            if set(irow.tolist()) & set(val.tolist()):
                raise RuntimeError("Inner OOF contains outer-validation rows")
            theta, prov = select_threshold(iy, ip)
            nested = {"theta": theta, "provenance": prov, "inner_training_seconds": inner_secs,
                      "metrics": classification_metrics(self.y[val], p, theta)}
            common.atomic_npz(partial / "inner_oof.npz", rows=irow, labels=iy, probs=ip,
                              segment_ids=self.ids[irow])
            files["inner_oof.npz"] = None

        common.atomic_npz(partial / "outer_pred.npz", rows=val, probs=p, labels=self.y[val],
                          segment_ids=self.ids[val], channels=np.array([self.rows[i]["channel"] for i in val]))
        files["outer_pred.npz"] = None
        if res["scaler"] is not None:
            common.atomic_json(partial / "preprocessor.json", res["scaler"].state())
            files["preprocessor.json"] = None
        if res["history"]:
            import pandas as pd
            common.atomic_csv(partial / "train_log.csv", pd.DataFrame(res["history"]))
            files["train_log.csv"] = None
        record = {
            "experiment_id": exp_id, "config": cfg["name"], "kind": cfg["kind"], "role": cfg["role"],
            "fold": fold, "seed": seed, "protocol": self.protocol, "fingerprint": fpid,
            "n_train": int(len(fit)), "n_val": int(len(val)), "n_train_pos": int(self.y[fit].sum()),
            "n_val_pos": int(self.y[val].sum()), "feature_indices": cfg["cols"],
            "input_shape": {"tabular": [models.model_input_dim(cfg)] if cfg["kind"] != "histgb" else [len(cfg["cols"])],
                            "waveform": [common.WAVE_LEN] if cfg["kind"] == "ops" else None},
            "architecture": None if cfg["kind"] == "histgb" else repr(res["model"]),
            "schedule": {"epochs": self.epochs, "batch": common.BATCH, "lr": common.LR, "wd": common.WEIGHT_DECAY,
                         "cosine_tmax": self.epochs} if cfg["kind"] != "histgb" else {"max_iter": cfg["max_iter"], **models.HISTGB_PARAMS},
            "calibration_file": f"fold_calibration/fold{fold}_outer.json",
            "checkpoint": str((d / ck.name).relative_to(self.out)),
            "training_seconds": res["seconds"], "peak_gpu_bytes": res["peak"], "device": str(self.device),
            "reload_max_abs_diff": parity, "reload_tolerance": common.RELOAD_TOLERANCE,
            "fixed": fixed, "nested": nested,
            "data_sha256": self.data_hashes, "code_fingerprint": common.code_fingerprint(),
            "official_test_evaluated": False,
        }
        common.atomic_json(partial / "record.json", record)
        files["record.json"] = None
        files = {k: common.sha256_file(partial / k) for k in files}
        common.atomic_json(partial / "DONE.json", {"fingerprint": fpid, "experiment_id": exp_id, "files": files,
                                                   "completed": time.strftime("%Y-%m-%dT%H:%M:%S")})
        if d.exists():
            self.quarantine(cfg, fold, seed, "replaced by fresh run")
        partial.replace(d)
        return record

    # ------------------------------------------------------------------ driver
    def tasks(self):
        folds = self.fold_filter if self.fold_filter is not None else range(len(self.outer))
        return [(c, k, s) for k in folds for c in self.configs for s in self.seeds]

    def run(self):
        self.setup()
        if self.require_preflight:
            import preflight
            st = preflight.require_pass(self.out, self.data_hashes)
            log(f"Preflight status verified: PASS ({st['time']})", self.log_path)
        tasks = self.tasks()
        log(f"{common.CAMPAIGN_NAME}: {len(tasks)} tasks | protocol={self.protocol} | device={self.device} | "
            f"epochs={self.epochs} | nested={self.nested_scope}", self.log_path)
        done_n, ran, failures, t_start = 0, 0, [], time.time()
        progress = self.out / "progress.jsonl"
        for cfg, k, s in tasks:
            ok, why = self.is_complete(cfg, k, s)
            if ok:
                done_n += 1
                log(f"SKIP (verified complete) {cfg['name']} fold{k} seed{s}", self.log_path)
                continue
            if self.task_dir(cfg, k, s).exists():
                self.quarantine(cfg, k, s, why)
            if self.max_tasks is not None and ran >= self.max_tasks:
                log(f"STOP: --max-tasks {self.max_tasks} reached (simulated interruption)", self.log_path)
                break
            t0 = time.time()
            try:
                rec = self.run_task(cfg, k, s)
            except KeyboardInterrupt:
                log("INTERRUPTED: completed tasks are intact; rerun to resume.", self.log_path)
                raise
            except Exception as exc:  # record and continue; failures are reported in the summary
                failures.append({"config": cfg["name"], "fold": k, "seed": s, "error": repr(exc)})
                log(f"FAILED {cfg['name']} fold{k} seed{s}: {exc!r}", self.log_path)
                traceback.print_exc()
                with open(progress, "a") as fh:
                    fh.write(json.dumps({"status": "failed", **failures[-1], "time": time.time()}) + "\n")
                continue
            ran += 1
            done_n += 1
            el = time.time() - t_start
            eta = el / ran * (len(tasks) - done_n) if ran else float("nan")
            nm = rec["nested"]["metrics"]["f1"] if rec["nested"] else float("nan")
            log(f"DONE {cfg['name']} fold{k} seed{s} | F1@0.5={rec['fixed']['f1']:.4f} PR-AUC={rec['fixed']['pr_auc']:.4f} "
                f"nestedF1={nm:.4f} | {time.time() - t0:.1f}s | {done_n}/{len(tasks)} | ETA {eta / 3600:.2f} h",
                self.log_path)
            with open(progress, "a") as fh:
                fh.write(json.dumps({"status": "done", "config": cfg["name"], "fold": k, "seed": s,
                                     "experiment_id": rec["experiment_id"], "time": time.time()}) + "\n")
        common.atomic_json(self.out / "FAILED_TASKS.json", failures)
        return {"n_tasks": len(tasks), "completed": done_n, "failures": failures}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", default=str(common.PROJECT_ROOT_DEFAULT))
    ap.add_argument("--out", default=None)
    ap.add_argument("--mode", choices=["full", "smoke"], required=True)
    ap.add_argument("--epochs", type=int, default=common.EPOCHS)
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--folds", nargs="*", type=int, default=None)
    ap.add_argument("--nested-scope", choices=["all", "primary", "none"], default="all")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--max-tasks", type=int, default=None, help="stop after N newly trained tasks (resume testing)")
    a = ap.parse_args(argv)
    if a.mode == "smoke":
        if a.epochs > 2:
            raise SystemExit("Smoke mode is limited to <= 2 epochs")
        out = a.out or str(Path(a.project_root) / common.RESULTS_REL / "_smoke_test")
        camp = Campaign(a.project_root, out, epochs=a.epochs, seeds=[42], config_names=["FCNN_18", "OPS_110"],
                        nested_scope="none", allow_cpu=a.allow_cpu, smoke={"n_train": 192, "n_val": 96},
                        max_tasks=a.max_tasks)
    else:
        camp = Campaign(a.project_root, a.out, epochs=a.epochs, seeds=a.seeds, config_names=a.configs,
                        folds=a.folds, nested_scope=a.nested_scope, allow_cpu=a.allow_cpu, max_tasks=a.max_tasks)
        camp.require_preflight = True
    result = camp.run()
    print(json.dumps({k: v for k, v in result.items() if k != "failures"}, indent=1))
    if result["failures"]:
        print(f"{len(result['failures'])} task(s) FAILED; see FAILED_TASKS.json", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
