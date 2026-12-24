#!/usr/bin/env python3
"""Resumable V4-protocol training of every MLP and HistGB component of the ensemble grid.

Task = (component configuration, outer fold, seed). 16 MLP configurations
(F18/F27/F101/F110 x D1-D4) and 16 HistGB configurations (same feature sets x
100/250/450/650 trees) are trained on the V4 outer folds with the V4 seeds.
For each task the script stores:
  * outer-validation probabilities of the model trained on the outer-training set;
  * inner out-of-fold probabilities (3 inner folds of the outer-training set),
    used later for nested threshold / weight / architecture selection;
  * the outer checkpoint (+ scaler) with a reload-parity check, and DONE.json.
Ensembles (any MLP x HistGB pair with the same feature set) are formed later by
ens_summarize.py, so the full 4 x 4 x 4 grid costs only 32 component trainings
per fold and seed.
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

import ens_core as ec


class Campaign:
    def __init__(self, project_root, out=None, v4_dir=None, epochs=ec.MLP_EPOCHS, seeds=None, config_names=None,
                 folds=None, allow_cpu=False, test_inputs=False, smoke=None, max_tasks=None):
        self.V = ec.attach_v4(v4_dir)
        self.c4 = self.V["common"]
        self.root = Path(project_root).resolve()
        self.out = Path(out).resolve() if out else self.root / ec.RESULTS_REL
        self.epochs = int(epochs)
        self.seeds = list(seeds or self.c4.SEEDS)
        self.config_filter = config_names
        self.fold_filter = folds
        self.allow_cpu = allow_cpu
        self.test_inputs = test_inputs
        self.smoke = smoke
        self.max_tasks = max_tasks
        self.log_path = None

    # ------------------------------------------------------------------ setup (mirrors V4 Campaign.setup)
    def setup(self):
        import torch
        V, cv, da = self.V, self.V["cv"], self.V["dataset_adapter"]
        self.out.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out / "training.log"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type != "cuda" and not self.allow_cpu:
            raise RuntimeError("CUDA unavailable. Nothing was installed or changed. Pass --allow-cpu intentionally.")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self.paths = da.discover_inputs(self.root)
        rep = da.verify_hashes(self.paths, strict=not self.test_inputs)
        self.data_hashes = {k: v["actual"] for k, v in rep.items() if "/" not in k}
        self.names = da.load_feature_names(self.paths)
        self.rows = da.load_training_only(self.paths, expect_counts=not self.test_inputs)
        self.y = np.array([r["y"] for r in self.rows], np.int64)
        self.ids = np.array([r["id"] for r in self.rows])
        self.test_ids = da.official_test_ids(self.paths)
        feas, groups, _ = cv.grouping_feasibility(self.rows)
        self.protocol = feas["protocol"]
        self.groups = groups
        self.outer = cv.outer_folds(self.rows, groups)
        cv.validate_folds(self.rows, self.outer, self.test_ids, groups)
        self.inner = {k: cv.inner_folds(self.rows, tr, k, groups) for k, (tr, _) in enumerate(self.outer)}
        if self.smoke:
            self._smoke_subset()
        self.stops = {}
        for k in range(len(self.outer)):
            self.stops[(k, None)] = self._stop_split(self.outer[k][0], k, None)
            for j, (itr, _) in enumerate(self.inner[k]):
                self.stops[(k, j)] = self._stop_split(itr, k, j)
        cfgs = ec.all_configs()
        if self.config_filter:
            unknown = set(self.config_filter) - {c["name"] for c in cfgs}
            if unknown:
                raise ValueError(f"Unknown configurations: {sorted(unknown)}")
            cfgs = [c for c in cfgs if c["name"] in set(self.config_filter)]
        self.configs = cfgs
        self.v4_check = self._check_v4_alignment()
        self._write_manifest()

    def _stop_split(self, train_idx, fold, inner):
        """Stratified 1/3 stop split inside a training set; seed fixed per level (shared by configs and seeds)."""
        s = self.c4.CV_SEED + 20000 + 100 * fold + (0 if inner is None else 10 * (inner + 1))
        fit, stop = self.V["cv"].stratified_folds(self.rows, train_idx, ec.STOP_FRACTION_FOLDS, s)[0]
        return fit, stop

    def _smoke_subset(self):
        rng = np.random.default_rng(0)
        tr, va = self.outer[0]

        def strat(idx, n):
            pos, neg = idx[self.y[idx] == 1], idx[self.y[idx] == 0]
            npos = max(6, int(round(n * len(pos) / len(idx))))
            return np.sort(np.r_[rng.choice(pos, min(npos, len(pos)), replace=False),
                                 rng.choice(neg, min(n - npos, len(neg)), replace=False)])
        self.outer = [(strat(tr, self.smoke["n_train"]), strat(va, self.smoke["n_val"]))]
        self.inner = {0: self.V["cv"].stratified_folds(self.rows, self.outer[0][0], self.c4.N_INNER, 7)}
        self.fold_filter = [0]

    def _check_v4_alignment(self):
        """Outer folds must be identical to the V4 campaign (paired comparison)."""
        info = {"v4_code_fingerprint": self.c4.code_fingerprint()}
        if self.smoke or self.test_inputs:
            info["fold_check"] = "skipped (smoke/synthetic)"
            return info
        import pandas as pd
        man = self.root / ec.V4_RESULTS_REL / "RUN_MANIFEST.json"
        fa = self.root / ec.V4_RESULTS_REL / "fold_assignments.csv"
        if not (man.is_file() and fa.is_file()):
            raise FileNotFoundError("V4 nested-CV results (RUN_MANIFEST.json, fold_assignments.csv) are required")
        if json.loads(man.read_text()).get("code_fingerprint") != info["v4_code_fingerprint"]:
            raise RuntimeError("V4 code differs from the code that produced the V4 results; restore it")
        ref = pd.read_csv(fa)
        mine = np.empty(len(self.rows), int)
        for k, (_, va) in enumerate(self.outer):
            mine[va] = k
        if not (ref.segment_id.tolist() == self.ids.tolist() and np.array_equal(ref.outer_fold.to_numpy(), mine)):
            raise RuntimeError("Outer folds differ from V4 fold_assignments.csv; refusing (pairing would break)")
        if self.seeds != list(json.loads(man.read_text())["seeds"]) and not self.config_filter:
            raise RuntimeError("Seeds differ from the V4 campaign")
        info["fold_check"] = "identical to V4 fold_assignments.csv"
        return info

    def _write_manifest(self):
        man = {**ec.design_document(), "protocol": self.protocol, "seeds": self.seeds, "epochs_max": self.epochs,
               "n_train_segments": int(len(self.rows)), "official_test_used": False, "data_sha256": self.data_hashes,
               "v4_alignment": self.v4_check, "own_code_fingerprint": ec.own_code_fingerprint(),
               "smoke": bool(self.smoke), "configs": [c["name"] for c in self.configs]}
        p = self.out / "RUN_MANIFEST.json"
        if p.exists() and not self.smoke:
            old = json.loads(p.read_text())
            for k in ("epochs_max", "seeds", "protocol", "data_sha256"):
                if old.get(k) != man[k]:
                    raise RuntimeError(f"Refusing to mix runs: {k} differs from the existing RUN_MANIFEST.json")
        self.c4.atomic_json(p, man)

    # ------------------------------------------------------------------ contexts (V4 fold-local calibration)
    def context(self, fit, val, tag):
        fp = self.V["fp"]
        xf, xv, rec = fp.build_context(self.rows, self.names, fit, val, self.out / "fold_contexts" / f"{tag}.npz",
                                       self.data_hashes)
        cal = self.out / "fold_calibration" / f"{tag}.json"
        if not cal.exists():
            self.c4.atomic_json(cal, {**rec, "tag": tag, "val_index_hash": self.c4.index_hash(val)})
        return xf, xv

    def level(self, fold, inner):
        if inner is None:
            fit, val = self.outer[fold]
            tag = f"fold{fold}_outer"
        else:
            fit, val = self.inner[fold][inner]
            tag = f"fold{fold}_inner{inner}"
        return fit, val, tag

    # ------------------------------------------------------------------ one model at one level
    def train_level(self, cfg, fold, inner, seed):
        fit, val, tag = self.level(fold, inner)
        cols = ec.feature_cols(self.V, cfg["features"])
        xf, xv = self.context(fit, val, tag)
        mt, mv, ht, hv, scaler = ec.preprocessing(xf, xv, cols)
        yf = self.y[fit]
        t0 = time.perf_counter()
        if cfg["kind"] == "hgb":
            from sklearn.ensemble import HistGradientBoostingClassifier
            clf = HistGradientBoostingClassifier(**ec.HIST_CFG, max_iter=cfg["trees"], random_state=int(seed))
            clf.fit(ht, yf)
            p = clf.predict_proba(hv)[:, 1].astype(float)
            return {"p": p, "val": val, "model": clf, "scaler": None, "hv": hv, "seconds": time.perf_counter() - t0,
                    "info": {"trees_fitted": int(clf.n_iter_)}}
        sfit, stop = self.stops[(fold, inner)]
        sx, sv = self.context(sfit, stop, tag + "_stop")
        sm, svm, _, _, _ = ec.preprocessing(sx, sv, cols)
        widths = ec.WIDTHS[cfg["depth"]]
        pilot, pinfo = ec.fit_nn(sm, self.y[sfit], self.device, widths, seed, total_epochs=self.epochs,
                                 stop_x=svm, stop_y=self.y[stop], batch=ec.MLP_BATCH)
        del pilot
        best = int(pinfo["best_epoch"])
        model, _ = ec.fit_nn(mt, yf, self.device, widths, seed, total_epochs=self.epochs, run_epochs=best,
                             batch=ec.MLP_BATCH)
        p = ec.predict_nn(model, mv, self.device)
        return {"p": p, "val": val, "model": model, "scaler": scaler, "mv": mv, "seconds": time.perf_counter() - t0,
                "info": {"best_epoch": best, "pilot_epochs": pinfo["epochs_completed"],
                         "stop_ap": pinfo["best_stop_ap"], "stop_rows": int(len(stop)),
                         "params": int(sum(v.numel() for v in model.parameters()))}}

    # ------------------------------------------------------------------ bookkeeping
    def fingerprint(self, cfg, fold, seed):
        tr, va = self.outer[fold]
        payload = {"cfg": cfg, "fold": fold, "seed": seed, "epochs": self.epochs, "train": self.c4.index_hash(tr),
                   "val": self.c4.index_hash(va),
                   "inner": [[self.c4.index_hash(a), self.c4.index_hash(b)] for a, b in self.inner[fold]],
                   "stops": {str(k): [self.c4.index_hash(a), self.c4.index_hash(b)]
                             for k, (a, b) in sorted(self.stops.items(), key=lambda x: str(x[0])) if k[0] == fold},
                   "data": self.data_hashes, "v4_code": self.c4.code_fingerprint(),
                   "own_code": ec.own_code_fingerprint()}
        return ec.sha256_text(json.dumps(payload, sort_keys=True))

    def task_dir(self, cfg, fold, seed):
        return self.out / "runs" / cfg["name"] / f"fold{fold}" / f"seed{seed}"

    def is_complete(self, cfg, fold, seed):
        d = self.task_dir(cfg, fold, seed)
        if not (d / "DONE.json").exists():
            return False, "no DONE.json"
        try:
            rec = json.loads((d / "DONE.json").read_text())
        except json.JSONDecodeError:
            return False, "corrupt DONE.json"
        if rec.get("fingerprint") != self.fingerprint(cfg, fold, seed):
            return False, "fingerprint mismatch (code/config/fold/data changed)"
        for name, digest in rec.get("files", {}).items():
            if not (d / name).exists() or ec.sha256_file(d / name) != digest:
                return False, f"file missing or altered: {name}"
        return True, "complete"

    def quarantine(self, cfg, fold, seed, why):
        d = self.task_dir(cfg, fold, seed)
        if d.exists():
            dest = self.out / "stale" / f"{cfg['name']}_fold{fold}_seed{seed}_{time.strftime('%Y%m%d_%H%M%S')}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(d), str(dest))
            self.log(f"QUARANTINED {cfg['name']} fold{fold} seed{seed} ({why})")

    def log(self, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    # ------------------------------------------------------------------ one task
    def run_task(self, cfg, fold, seed):
        import torch
        d = self.task_dir(cfg, fold, seed)
        fpid = self.fingerprint(cfg, fold, seed)
        partial = d.with_name(d.name + ".partial")
        if partial.exists():
            shutil.rmtree(partial)
        partial.mkdir(parents=True)
        outer = self.train_level(cfg, fold, None, seed)
        val = outer["val"]
        p = outer["p"]
        if not np.isfinite(p).all():
            raise FloatingPointError("non-finite outer probabilities")
        files = {}
        if cfg["kind"] == "hgb":
            import joblib
            joblib.dump({"model": outer["model"], "configuration": cfg, "seed": seed, "fingerprint": fpid},
                        partial / "model.joblib")
            p2 = joblib.load(partial / "model.joblib")["model"].predict_proba(outer["hv"])[:, 1]
            files["model.joblib"] = None
        else:
            sc = outer["scaler"]
            payload = {"state_dict": {k: v.detach().cpu() for k, v in outer["model"].state_dict().items()},
                       "widths": ec.WIDTHS[cfg["depth"]], "configuration": cfg, "seed": seed, "fingerprint": fpid,
                       "scaler": {"center": sc.center_.tolist(), "scale": sc.scale_.tolist()},
                       "fit_epochs": outer["info"]["best_epoch"]}
            self.c4.atomic_torch_save(payload, partial / "model.pt")
            ld = torch.load(partial / "model.pt", map_location="cpu", weights_only=False)
            m2 = ec.make_mlp(outer["mv"].shape[1], ld["widths"])
            m2.load_state_dict(ld["state_dict"])
            m2.to(self.device)
            p2 = ec.predict_nn(m2, outer["mv"], self.device)
            files["model.pt"] = None
        parity = float(np.max(np.abs(p - p2))) if len(p) else 0.0
        if parity > self.c4.RELOAD_TOLERANCE:
            raise RuntimeError(f"Checkpoint reload parity failed: {parity:.3g}")
        inner_rows, inner_p, inner_id, inner_info, inner_secs = [], [], [], [], 0.0
        for j in range(len(self.inner[fold])):
            r = self.train_level(cfg, fold, j, seed + 100 * (j + 1))
            inner_rows.append(r["val"])
            inner_p.append(r["p"])
            inner_id.append(np.full(len(r["val"]), j))
            inner_info.append(r["info"])
            inner_secs += r["seconds"]
            del r
        irow = np.concatenate(inner_rows)
        if set(irow.tolist()) & set(val.tolist()):
            raise RuntimeError("Inner OOF contains outer-validation rows")
        if not np.array_equal(np.sort(irow), np.sort(self.outer[fold][0])):
            raise RuntimeError("Inner OOF does not cover the outer-training set exactly once")
        self.c4.atomic_npz(partial / "outer_pred.npz", rows=val, probs=p, labels=self.y[val])
        self.c4.atomic_npz(partial / "inner_oof.npz", rows=irow, probs=np.concatenate(inner_p),
                           labels=self.y[irow], inner_fold=np.concatenate(inner_id))
        files["outer_pred.npz"] = files["inner_oof.npz"] = None
        rec = {"config": cfg["name"], "kind": cfg["kind"], "features": cfg["features"], "depth": cfg.get("depth"),
               "trees": cfg.get("trees"), "fold": fold, "seed": seed, "fingerprint": fpid,
               "n_train": int(len(self.outer[fold][0])), "n_val": int(len(val)), "outer_info": outer["info"],
               "inner_info": inner_info, "outer_seconds": outer["seconds"], "inner_seconds": inner_secs,
               "reload_max_abs_diff": parity, "device": str(self.device), "protocol": self.protocol,
               "official_test_evaluated": False}
        self.c4.atomic_json(partial / "record.json", rec)
        files["record.json"] = None
        files = {k: ec.sha256_file(partial / k) for k in files}
        self.c4.atomic_json(partial / "DONE.json", {"fingerprint": fpid, "files": files,
                                                    "completed": time.strftime("%Y-%m-%dT%H:%M:%S")})
        if d.exists():
            self.quarantine(cfg, fold, seed, "replaced by fresh run")
        partial.replace(d)
        return rec

    def tasks(self):
        folds = self.fold_filter if self.fold_filter is not None else range(len(self.outer))
        # MLP tasks first (longest), fold-major so partial results are usable early
        return [(c, k, s) for k in folds for c in self.configs for s in self.seeds]

    def run(self):
        self.setup()
        tasks = self.tasks()
        self.log(f"{ec.CAMPAIGN_NAME}: {len(tasks)} tasks | device={self.device} | epochs<= {self.epochs} | "
                 f"protocol={self.protocol} | folds: {self.v4_check['fold_check']}")
        done_n, ran, failures, t_start = 0, 0, [], time.time()
        for cfg, k, s in tasks:
            ok, why = self.is_complete(cfg, k, s)
            if ok:
                done_n += 1
                self.log(f"SKIP (verified complete) {cfg['name']} fold{k} seed{s}")
                continue
            if self.task_dir(cfg, k, s).exists():
                self.quarantine(cfg, k, s, why)
            if self.max_tasks is not None and ran >= self.max_tasks:
                self.log(f"STOP: --max-tasks {self.max_tasks} reached")
                break
            t0 = time.time()
            try:
                rec = self.run_task(cfg, k, s)
            except KeyboardInterrupt:
                self.log("INTERRUPTED: completed tasks are intact; rerun to resume.")
                raise
            except Exception as exc:  # noqa: BLE001
                failures.append({"config": cfg["name"], "fold": k, "seed": s, "error": repr(exc)})
                self.log(f"FAILED {cfg['name']} fold{k} seed{s}: {exc!r}")
                traceback.print_exc()
                continue
            ran += 1
            done_n += 1
            el = time.time() - t_start
            eta = el / ran * (len(tasks) - done_n)
            extra = f"epoch={rec['outer_info'].get('best_epoch')}" if cfg["kind"] == "mlp" else ""
            self.log(f"DONE {cfg['name']} fold{k} seed{s} {extra} | {time.time() - t0:.1f}s | {done_n}/{len(tasks)} | "
                     f"ETA {eta / 3600:.2f} h")
        self.c4.atomic_json(self.out / "FAILED_TASKS.json", failures)
        return {"n_tasks": len(tasks), "completed": done_n, "failures": failures}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", default=str(ec.PROJECT_ROOT_DEFAULT))
    ap.add_argument("--out", default=None)
    ap.add_argument("--v4-dir", default=None)
    ap.add_argument("--mode", choices=["full", "smoke", "check"], required=True,
                    help="check = real-data setup only (hashes, V4 fold identity, stop splits); no training")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--folds", nargs="*", type=int, default=None)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--max-tasks", type=int, default=None)
    a = ap.parse_args(argv)
    if a.mode == "check":
        camp = Campaign(a.project_root, a.out, a.v4_dir, allow_cpu=a.allow_cpu)
        camp.setup()
        n = len(camp.configs) * len(camp.seeds) * len(camp.outer)
        print(f"CHECK PASS: device={camp.device}, protocol={camp.protocol}, folds {camp.v4_check['fold_check']}, "
              f"{len(camp.configs)} components x {len(camp.outer)} folds x {len(camp.seeds)} seeds = {n} tasks")
        return 0
    if a.mode == "smoke":
        epochs = 2 if a.epochs is None else a.epochs
        if epochs > 2:
            raise SystemExit("Smoke mode is limited to <= 2 epochs")
        out = a.out or str(Path(a.project_root) / ec.RESULTS_REL / "_smoke_test")
        camp = Campaign(a.project_root, out, a.v4_dir, epochs=epochs, seeds=[42],
                        config_names=a.configs or ["MLP_F110_D3", "MLP_F18_D3", "HGB_F110_H450", "HGB_F18_H450"],
                        allow_cpu=a.allow_cpu, smoke={"n_train": 192, "n_val": 96}, max_tasks=a.max_tasks)
    else:
        camp = Campaign(a.project_root, a.out, a.v4_dir, epochs=a.epochs or ec.MLP_EPOCHS, config_names=a.configs,
                        folds=a.folds, allow_cpu=a.allow_cpu, max_tasks=a.max_tasks)
    res = camp.run()
    print(json.dumps({k: v for k, v in res.items() if k != "failures"}, indent=1))
    if res["failures"]:
        print(f"{len(res['failures'])} task(s) FAILED; see FAILED_TASKS.json", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
