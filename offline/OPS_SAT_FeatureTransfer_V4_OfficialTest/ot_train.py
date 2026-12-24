#!/usr/bin/env python3
"""Phase 1: refit the pre-declared models on ALL official training segments and seal them.

No official-test LABEL is read here. (--preflight additionally counts the test
segments and computes their features without labels to prove phase 2 will run.)

Each (model, seed) task is resumable: a task is skipped only when DONE.json,
the checkpoint and the task fingerprint agree. After all tasks finish,
SEAL.json records the SHA-256 of every model, scaler, the calibration, the
training features and the chosen thresholds. Phase 2 refuses to run on a
modified seal, and this script refuses to retrain once the official test has
been evaluated in the same output directory.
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

import ot_core as oc


class Trainer:
    def __init__(self, project_root, out=None, v4_dir=None, v4_results=None, epochs=None, seeds=None,
                 model_names=None, smoke=False, allow_cpu=False, test_inputs=False, max_tasks=None):
        self.V = oc.attach_v4(v4_dir)
        self.c4 = self.V["common"]
        self.root = Path(project_root).resolve()
        self.smoke = smoke
        default_out = self.root / oc.RESULTS_REL / ("_smoke_test" if smoke else "")
        self.out = Path(out).resolve() if out else default_out
        self.v4_results = Path(v4_results).resolve() if v4_results else self.root / oc.V4_RESULTS_REL
        self.epochs = int(epochs if epochs is not None else self.c4.EPOCHS)
        self.seeds = list(seeds or self.c4.SEEDS)
        self.model_names = list(model_names or [m["name"] for m in oc.MODELS])
        self.allow_cpu = allow_cpu
        self.test_inputs = test_inputs
        self.max_tasks = max_tasks
        self.log_path = None

    # ------------------------------------------------------------------ setup
    def check_v4(self):
        """The V4 code must be byte-identical to the code that produced the V4 CV results."""
        man_p = self.v4_results / "RUN_MANIFEST.json"
        if not man_p.is_file():
            raise FileNotFoundError(f"V4 results not found: {man_p}")
        man = oc.read_json(man_p)
        now = self.c4.code_fingerprint()
        if man.get("code_fingerprint") != now:
            raise RuntimeError(f"V4 code fingerprint {now[:16]} differs from the one that produced the V4 CV "
                               f"results ({str(man.get('code_fingerprint'))[:16]}). Restore the V4 package.")
        failed = self.v4_results / "FAILED_TASKS.json"
        if failed.is_file() and oc.read_json(failed):
            raise RuntimeError("V4 campaign has failed tasks; finish it before the official-test evaluation")
        return {"v4_results": str(self.v4_results), "v4_code_fingerprint": now,
                "v4_manifest_sha256": oc.sha256_file(man_p)}

    def setup(self):
        import torch
        self.out.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out / "training.log"
        ev = self.out / "EVALUATIONS.jsonl"
        if ev.exists() and not self.smoke:
            raise RuntimeError(
                f"The official test set has already been evaluated in {self.out} (see EVALUATIONS.jsonl). "
                "Retraining here is refused so that models cannot be changed after seeing test results. "
                "If a new campaign is really needed, use a new --out directory and report it as a second attempt.")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type != "cuda" and not self.allow_cpu:
            raise RuntimeError("CUDA unavailable. Nothing was installed or changed. Pass --allow-cpu intentionally.")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self.v4_info = self.check_v4()
        da = self.V["dataset_adapter"]
        self.paths = da.discover_inputs(self.root)
        rep = da.verify_hashes(self.paths, strict=not self.test_inputs)
        self.data_hashes = {k: v["actual"] for k, v in rep.items() if "/" not in k}
        self.names = da.load_feature_names(self.paths)
        self.rows = da.load_training_only(self.paths, expect_counts=not self.test_inputs)
        self.y = np.array([r["y"] for r in self.rows], np.int64)
        self.ids = np.array([r["id"] for r in self.rows])
        test_ids = set(da.official_test_ids(self.paths))
        if test_ids & set(self.ids.tolist()):
            raise RuntimeError("Official test IDs overlap the training rows")
        cfgs = {c["name"]: c for c in self.V["models"].make_configs(self.names)}
        unknown = set(self.model_names) - set(cfgs)
        if unknown:
            raise ValueError(f"Unknown models: {sorted(unknown)}")
        self.configs = [cfgs[n] for n in self.model_names]
        self.fit_idx = np.arange(len(self.rows))
        if self.smoke:
            self._smoke_split()
        oc.write_json(self.out / "PROTOCOL.json", {**oc.protocol_document(), "protocol_sha256": oc.protocol_sha()},
                      self.c4)
        self._features()

    def _smoke_split(self):
        """Smoke: train on a small stratified subset; a disjoint TRAINING subset acts as pseudo-test."""
        rng = np.random.default_rng(0)
        pos = np.flatnonzero(self.y == 1)
        neg = np.flatnonzero(self.y == 0)
        rng.shuffle(pos)
        rng.shuffle(neg)
        if self.test_inputs:      # tiny synthetic project: half / half
            n_fit_pos, n_fit_neg = len(pos) // 2, len(neg) // 2
            n_te_pos, n_te_neg = len(pos) - n_fit_pos, len(neg) - n_fit_neg
        else:                     # 192 training rows, 96 pseudo-test rows (~20 % anomalies each)
            n_fit_pos, n_fit_neg, n_te_pos, n_te_neg = 40, 152, 20, 76
        fit = np.r_[pos[:n_fit_pos], neg[:n_fit_neg]]
        te = np.r_[pos[n_fit_pos:n_fit_pos + n_te_pos], neg[n_fit_neg:n_fit_neg + n_te_neg]]
        self.fit_idx = np.sort(fit)
        oc.write_json(self.out / "SMOKE_SPLIT.json",
                      {"note": "smoke only: pseudo-test = disjoint official-TRAINING rows; official test labels unused",
                       "fit_rows": self.fit_idx.tolist(), "pseudo_test_rows": np.sort(te).tolist()}, self.c4)

    def _features(self):
        fp = self.V["fp"]
        key = oc.sha256_text(json.dumps([self.c4.index_hash(self.fit_idx), self.data_hashes], sort_keys=True))[:24]
        cache = self.out / "features" / "train_features.npz"
        cal_p = self.out / "features" / "calibration.json"
        if cache.exists() and cal_p.exists():
            with np.load(cache, allow_pickle=False) as z:
                if str(z["key"]) == key:
                    self.X = z["X"]
                    self.cal = oc.cal_from_json(oc.read_json(cal_p)["calibration"])
                    self._waves()
                    return
        self.cal = self.V["fp"].fit_channel_calibration(self.rows, self.fit_idx)
        rec = fp.calibration_record(self.rows, self.fit_idx, self.cal)
        self.X = fp.make_features(self.rows, self.fit_idx, self.cal, self.names)
        oc.write_json(cal_p, {"calibration": oc.cal_to_json(self.cal), "record": rec,
                              "fit_index_hash": self.c4.index_hash(self.fit_idx)}, self.c4)
        self.c4.atomic_npz(cache, X=self.X, fit_rows=self.fit_idx, key=np.array(key))
        self._waves()

    def _waves(self):
        fp = self.V["fp"]
        self.W = fp.raw_waveforms(self.rows, self.fit_idx)
        self.S = fp.sensor_types(self.rows, self.fit_idx)
        self.yf = self.y[self.fit_idx]

    # ------------------------------------------------------------------ thresholds from V4 CV
    def cv_theta(self, cfg, seed):
        """F1-max threshold on the pooled V4 out-of-fold predictions (training partition only)."""
        import pandas as pd
        p = self.v4_results / "oof_predictions" / f"{cfg['name']}_seed{seed}.csv"
        if not p.is_file():
            raise FileNotFoundError(f"V4 out-of-fold predictions missing: {p}")
        df = pd.read_csv(p)
        if not self.smoke:
            if len(df) != len(self.rows) or set(df.segment_id) != set(self.ids.tolist()):
                raise RuntimeError(f"{p.name}: OOF rows do not match the training segments")
            lab = dict(zip(self.ids.tolist(), self.y.tolist()))
            if any(lab[s] != int(v) for s, v in zip(df.segment_id, df.label)):
                raise RuntimeError(f"{p.name}: OOF labels do not match the training labels")
        theta, prov = self.V["nested"].select_threshold(df.label.to_numpy(), df.prob.to_numpy())
        return theta, {**prov, "source_file": str(p), "source_sha256": oc.sha256_file(p)}

    # ------------------------------------------------------------------ tasks
    def fingerprint(self, cfg, seed):
        payload = {"cfg": cfg, "seed": seed, "epochs": self.epochs, "batch": self.c4.BATCH, "lr": self.c4.LR,
                   "wd": self.c4.WEIGHT_DECAY, "fit": self.c4.index_hash(self.fit_idx), "data": self.data_hashes,
                   "v4_code": self.v4_info["v4_code_fingerprint"], "own_code": oc.own_code_fingerprint(),
                   "protocol": oc.protocol_sha(), "smoke": self.smoke}
        return oc.sha256_text(json.dumps(payload, sort_keys=True))

    def task_dir(self, cfg, seed):
        return self.out / "runs" / cfg["name"] / f"seed{seed}"

    def is_complete(self, cfg, seed):
        d = self.task_dir(cfg, seed)
        if not (d / "DONE.json").exists():
            return False, "no DONE.json"
        try:
            rec = oc.read_json(d / "DONE.json")
        except json.JSONDecodeError:
            return False, "corrupt DONE.json"
        if rec.get("fingerprint") != self.fingerprint(cfg, seed):
            return False, "fingerprint mismatch (code/config/data changed)"
        for name, digest in rec.get("files", {}).items():
            if not (d / name).exists() or oc.sha256_file(d / name) != digest:
                return False, f"file missing or altered: {name}"
        return True, "complete"

    def quarantine(self, cfg, seed, why):
        d = self.task_dir(cfg, seed)
        if d.exists():
            dest = self.out / "stale" / f"{cfg['name']}_seed{seed}_{time.strftime('%Y%m%d_%H%M%S')}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(d), str(dest))
            oc.log(f"QUARANTINED {cfg['name']} seed{seed} ({why})", self.log_path)

    def run_task(self, cfg, seed):
        import torch
        tc, fp, models = self.V["train_cv"], self.V["fp"], self.V["models"]
        d = self.task_dir(cfg, seed)
        fpid = self.fingerprint(cfg, seed)
        partial = d.with_name(d.name + ".partial")
        if partial.exists():
            shutil.rmtree(partial)
        partial.mkdir(parents=True)
        theta, theta_prov = self.cv_theta(cfg, seed)
        files = {}
        if cfg["kind"] == "histgb":
            import joblib
            clf, secs = tc.fit_histgb(cfg, self.X, self.yf, seed)
            p = clf.predict_proba(self.X[:, cfg["cols"]])[:, 1].astype(np.float64)
            joblib.dump({"model": clf, "configuration": cfg, "seed": seed, "fingerprint": fpid}, partial / "model.joblib")
            p2 = joblib.load(partial / "model.joblib")["model"].predict_proba(self.X[:, cfg["cols"]])[:, 1]
            files["model.joblib"] = None
            hist, peak = [], None
        else:
            scaler = fp.TabularScaler(cfg["cols"]).fit(self.X)
            tf = scaler.transform(self.X)
            model, hist, secs, peak = tc.train_network(cfg, tf, self.W, self.S, self.yf.astype(np.float32), seed,
                                                       self.epochs, self.device)
            p = tc.predict_proba(model, tf, self.W, self.S, self.device)
            payload = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                       "configuration": cfg, "scaler": scaler.state(), "seed": seed, "epochs": self.epochs,
                       "fingerprint": fpid}
            self.c4.atomic_torch_save(payload, partial / "model.pt")
            ld = torch.load(partial / "model.pt", map_location="cpu", weights_only=False)
            m2 = models.make_model(ld["configuration"])
            m2.load_state_dict(ld["state_dict"])
            m2.to(self.device)
            p2 = tc.predict_proba(m2, fp.TabularScaler.from_state(ld["scaler"]).transform(self.X), self.W, self.S,
                                  self.device)
            files["model.pt"] = None
            self.c4.atomic_json(partial / "preprocessor.json", scaler.state())
            files["preprocessor.json"] = None
        parity = float(np.max(np.abs(p - p2))) if len(p) else 0.0
        if parity > self.c4.RELOAD_TOLERANCE:
            raise RuntimeError(f"Checkpoint reload parity failed: {parity:.3g}")
        if hist:
            import pandas as pd
            self.c4.atomic_csv(partial / "train_log.csv", pd.DataFrame(hist))
            files["train_log.csv"] = None
        train_fit = self.V["metrics"].classification_metrics(self.yf, p, 0.5)
        record = {"config": cfg["name"], "kind": cfg["kind"], "seed": seed, "fingerprint": fpid,
                  "n_train": int(len(self.fit_idx)), "n_train_pos": int(self.yf.sum()), "feature_indices": cfg["cols"],
                  "epochs": self.epochs if cfg["kind"] != "histgb" else None, "training_seconds": secs,
                  "peak_gpu_bytes": peak, "device": str(self.device), "reload_max_abs_diff": parity,
                  "cv_oof_theta": theta, "cv_oof_theta_provenance": theta_prov,
                  "training_set_fit_f1_at_0.5": train_fit["f1"],
                  "official_test_evaluated": False, "smoke": self.smoke}
        self.c4.atomic_json(partial / "record.json", record)
        files["record.json"] = None
        files = {k: oc.sha256_file(partial / k) for k in files}
        self.c4.atomic_json(partial / "DONE.json", {"fingerprint": fpid, "files": files,
                                                    "completed": time.strftime("%Y-%m-%dT%H:%M:%S")})
        if d.exists():
            self.quarantine(cfg, seed, "replaced by fresh run")
        partial.replace(d)
        return record

    # ------------------------------------------------------------------ seal
    def write_seal(self):
        runs = {}
        for cfg in self.configs:
            for s in self.seeds:
                d = self.task_dir(cfg, s)
                done = oc.read_json(d / "DONE.json")
                rec = oc.read_json(d / "record.json")
                runs[f"{cfg['name']}/seed{s}"] = {"files": done["files"], "fingerprint": done["fingerprint"],
                                                  "cv_oof_theta": rec["cv_oof_theta"],
                                                  "reload_max_abs_diff": rec["reload_max_abs_diff"]}
        body = {"campaign": oc.CAMPAIGN_NAME, "smoke": self.smoke, "protocol_sha256": oc.protocol_sha(),
                "models": self.model_names, "seeds": self.seeds, "epochs": self.epochs,
                "calibration_sha256": oc.sha256_file(self.out / "features" / "calibration.json"),
                "train_features_sha256": oc.sha256_file(self.out / "features" / "train_features.npz"),
                "fit_index_hash": self.c4.index_hash(self.fit_idx), "n_train": int(len(self.fit_idx)),
                "data_sha256": self.data_hashes, **self.v4_info, "own_code_fingerprint": oc.own_code_fingerprint(),
                "runs": runs, "sealed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "official_test_labels_read_before_seal": False}
        body["seal_id"] = oc.sha256_text(json.dumps({k: v for k, v in body.items() if k != "sealed_at"},
                                                    sort_keys=True))
        oc.write_json(self.out / "SEAL.json", body, self.c4)
        return body

    # ------------------------------------------------------------------ driver
    def run(self):
        self.setup()
        tasks = [(c, s) for c in self.configs for s in self.seeds]
        oc.log(f"{oc.CAMPAIGN_NAME} phase 1: {len(tasks)} tasks | device={self.device} | epochs={self.epochs} | "
               f"n_train={len(self.fit_idx)} | smoke={self.smoke}", self.log_path)
        done_n, ran, failures = 0, 0, []
        for cfg, s in tasks:
            ok, why = self.is_complete(cfg, s)
            if ok:
                done_n += 1
                oc.log(f"SKIP (verified complete) {cfg['name']} seed{s}", self.log_path)
                continue
            if self.task_dir(cfg, s).exists():
                self.quarantine(cfg, s, why)
            if self.max_tasks is not None and ran >= self.max_tasks:
                oc.log(f"STOP: --max-tasks {self.max_tasks} reached", self.log_path)
                break
            t0 = time.time()
            try:
                rec = self.run_task(cfg, s)
            except KeyboardInterrupt:
                oc.log("INTERRUPTED: completed tasks are intact; rerun to resume.", self.log_path)
                raise
            except Exception as exc:
                failures.append({"config": cfg["name"], "seed": s, "error": repr(exc)})
                oc.log(f"FAILED {cfg['name']} seed{s}: {exc!r}", self.log_path)
                traceback.print_exc()
                continue
            ran += 1
            done_n += 1
            oc.log(f"DONE {cfg['name']} seed{s} | cv-theta={rec['cv_oof_theta']:.2f} | reload diff "
                   f"{rec['reload_max_abs_diff']:.1e} | {time.time() - t0:.1f}s | {done_n}/{len(tasks)}", self.log_path)
        self.c4.atomic_json(self.out / "FAILED_TASKS.json", failures)
        seal = None
        if done_n == len(tasks) and not failures:
            seal = self.write_seal()
            oc.log(f"SEALED: {len(tasks)} models, seal_id={seal['seal_id'][:16]}. Official test still unread.",
                   self.log_path)
        return {"n_tasks": len(tasks), "completed": done_n, "failures": failures,
                "seal_id": seal["seal_id"] if seal else None}


# ------------------------------------------------------------------ preflight

def preflight(project_root, v4_dir=None, v4_results=None, test_inputs=False, allow_cpu=False):
    """Checks inputs and proves phase 2 can run, WITHOUT reading any official-test label."""
    t = Trainer(project_root, out=None, v4_dir=v4_dir, v4_results=v4_results, test_inputs=test_inputs,
                allow_cpu=allow_cpu)
    checks = []

    def check(name, fn):
        try:
            detail = fn()
            checks.append({"check": name, "status": "PASS", "detail": detail})
            print(f"PASS  {name}" + (f"  ({detail})" if detail else ""))
        except Exception as exc:  # noqa: BLE001
            checks.append({"check": name, "status": "FAIL", "detail": repr(exc)})
            print(f"FAIL  {name}: {exc!r}")

    import torch
    check("CUDA available (or --allow-cpu)", lambda: (torch.cuda.get_device_name(0) if torch.cuda.is_available()
                                                      else ("CPU allowed" if allow_cpu else 1 / 0)))
    check("V4 code identical to the code that produced the V4 CV results", lambda: t.check_v4()["v4_code_fingerprint"][:16])
    da = t.V["dataset_adapter"]
    paths = da.discover_inputs(t.root)
    check("input SHA-256 match", lambda: da.verify_hashes(paths, strict=not test_inputs) and "all match")
    names = da.load_feature_names(paths)
    cfgs = {c["name"] for c in t.V["models"].make_configs(names)}
    check("pre-declared models exist in V4", lambda: (set(t.model_names) <= cfgs and f"{len(t.model_names)} models")
          or 1 / 0)

    def oof():
        miss = [f"{m}_seed{s}" for m in t.model_names for s in t.seeds
                if not (t.v4_results / "oof_predictions" / f"{m}_seed{s}.csv").is_file()]
        if miss:
            raise FileNotFoundError(f"missing V4 OOF files: {miss[:5]}")
        return f"{len(t.model_names) * len(t.seeds)} files"
    check("V4 out-of-fold predictions for every model/seed", oof)

    def test_dry():
        rows = da.load_training_only(paths, expect_counts=not test_inputs)
        cal = t.V["fp"].fit_channel_calibration(rows, np.arange(len(rows)))
        te = oc.load_official_test(paths, with_labels=False, expect_counts=not test_inputs)
        X = t.V["fp"].make_features(te, np.arange(len(te)), cal, names)
        W = t.V["fp"].raw_waveforms(te, np.arange(len(te)))
        if not (np.isfinite(X).all() and np.isfinite(W).all()):
            raise ValueError("non-finite test features")
        if {r["id"] for r in te} & {r["id"] for r in rows}:
            raise ValueError("test/train overlap")
        return f"{len(te)} test segments, features {X.shape}, labels NOT read"
    check("official-test features computable (no labels read)", test_dry)
    out = Path(project_root).resolve() / oc.RESULTS_REL
    ev = out / "EVALUATIONS.jsonl"
    check("official test not yet evaluated in the results folder",
          lambda: ("not evaluated" if not ev.exists() else 1 / 0))
    status = "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL"
    out.mkdir(parents=True, exist_ok=True)
    t.c4.atomic_json(out / "preflight_status.json", {"status": status, "checks": checks,
                                                     "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print(f"PREFLIGHT {status}")
    return 0 if status == "PASS" else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", default=str(oc.PROJECT_ROOT_DEFAULT))
    ap.add_argument("--out", default=None)
    ap.add_argument("--v4-dir", default=None)
    ap.add_argument("--v4-results", default=None)
    ap.add_argument("--preflight", action="store_true", help="run checks only")
    ap.add_argument("--smoke", action="store_true", help="<=2 epochs, 1 seed, 2 models, small subset")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--max-tasks", type=int, default=None)
    a = ap.parse_args(argv)
    if a.preflight:
        return preflight(a.project_root, a.v4_dir, a.v4_results, allow_cpu=a.allow_cpu)
    if a.smoke:
        epochs = 2 if a.epochs is None else a.epochs
        if epochs > 2:
            raise SystemExit("Smoke mode is limited to <= 2 epochs")
        t = Trainer(a.project_root, a.out, a.v4_dir, a.v4_results, epochs=epochs, seeds=[42],
                    model_names=["FCNN_18", "OPS_110"], smoke=True, allow_cpu=a.allow_cpu,
                    max_tasks=a.max_tasks)
    else:
        t = Trainer(a.project_root, a.out, a.v4_dir, a.v4_results, epochs=a.epochs, allow_cpu=a.allow_cpu,
                    max_tasks=a.max_tasks)
    res = t.run()
    print(json.dumps({k: v for k, v in res.items() if k != "failures"}, indent=1))
    if res["failures"]:
        print(f"{len(res['failures'])} task(s) FAILED; see FAILED_TASKS.json", file=sys.stderr)
        return 2
    return 0 if res["seal_id"] or a.max_tasks else 3


if __name__ == "__main__":
    sys.exit(main())
