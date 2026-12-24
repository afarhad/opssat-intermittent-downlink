"""Step 2 of the AutoGluon comparison: AutoGluon-Tabular under the HistGB study's nested-CV protocol.

Runs in this package's own environment (OPS_SAT_AutoGluon_CV/.venv, AutoGluon 1.6.3). It imports nothing from the
original packages; it reads the matrices written by ag_export.py and, for the comparison, the stored per-fold results of
the HistGB study (read only). Outputs go to opssat_study/results/offline_campaigns/autogluon_cv/.

Design (fixed before any AutoGluon result exists; hashed into RUN_MANIFEST.json, runs with a different design are
refused):
  * inputs: the 101 descriptors (F101) of the proposed model, with the study's fold-local calibration per level;
  * levels: for each of the 5 outer folds, the outer level and its 3 inner levels (the study's folds), so every
    AutoGluon fit sees exactly the rows and features the corresponding HistGB fit saw;
  * AutoGluon: presets best_quality with its full zero-shot portfolio (110 configurations: LightGBM, CatBoost,
    XGBoost, random forest, extra trees and the two neural networks NN_TORCH and FastAI, on CPU-only PyTorch), 8-fold
    bagging and one stacking layer fixed explicitly (the values best_quality's auto_stack chooses here) and dynamic
    stacking off (its hold-out check can overrun the time budget and abort the fit); eval_metric log_loss; time limit
    3600 s per level (best_quality's own default, and the 1 h budget of the AMLB benchmark); CPU only; no sample
    weights; model seed = run seed (one run per fold by default, as in AMLB); --trees-only drops the neural networks;
  * coverage: every fit records the models AutoGluon planned and trained at each stack level, any model failures,
    and whether the time limit was reached, so a truncated portfolio is visible; --redo-time-cut fits such a fit
    again once (decided from coverage, never from scores) and keeps the cut fit in runs_superseded/;
  * threshold: theta = F1-maximising value on the pooled inner out-of-fold predictions over 0.05..0.95 (step 0.01;
    ties -> closest to 0.5, then smaller), applied to the outer fold; theta = 0.5 and PR-AUC as secondary;
  * comparison: paired over the 5 outer folds against the study's stored fold results (95% t-interval, as in the study).
The official test split is never loaded or scored. 

  OPS_SAT_AutoGluon_CV/.venv/bin/python OPS_SAT_AutoGluon_CV/ag_cv.py --smoke          (run from offline/)
  OPS_SAT_AutoGluon_CV/.venv/bin/python OPS_SAT_AutoGluon_CV/ag_cv.py                  full run (resumable)
  OPS_SAT_AutoGluon_CV/.venv/bin/python OPS_SAT_AutoGluon_CV/ag_cv.py --summary-only   rebuild the tables
"""
import argparse
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent                                                   # offline/
OUT = ROOT / "opssat_study/results/offline_campaigns/autogluon_cv"
STUDY = ROOT / "opssat_study/results/offline_campaigns/histgb_study/cv"
GRID = [round(float(x), 2) for x in np.arange(0.05, 0.951, 0.01)]   # = V4 common.THRESHOLD_GRID
STUDY_SEEDS = [42, 1, 7, 123, 2024]
LEVELS = ["outer", "inner0", "inner1", "inner2"]
TORCH_TYPES = ["NN_TORCH", "FASTAI"]
LOCKED = "HGB_F101_lr0.07_it300_L15_m5_bal"
BASELINES = [LOCKED, "HGB_F110_lr0.035_it450_L15_m14_none", "HGB_SELECTED", "XGBOOST_F110", "LIGHTGBM_F110",
             "CATBOOST_F110", "EXTRATREES_F110", "OPS_raw", "OPS_110", "FCNN_18", "FCNN_110"]
LABEL = "__anomaly__"
FULL_TIME_LIMIT, SMOKE_TIME_LIMIT = 3600, 300
SMOKE_HP = {"GBM": [{}], "XT": [{}], "NN_TORCH": [{}], "FASTAI": [{}]}   # smoke check only: one default config per
                                                                        # family type, same bagging/stacking
VERSIONED = ["autogluon.tabular", "torch", "fastai", "lightgbm", "catboost", "xgboost", "scikit-learn", "numpy",
             "pandas", "ray"]


# ----------------------------------------------------------------------------- helpers (copied from hs_core.py)
def fast_select(y, p, grid):
    """V4 select_threshold, vectorised (F1-max; ties -> smallest |theta - 0.5|, then smaller theta)."""
    y = np.asarray(y).astype(bool)
    g = np.asarray(grid, float)
    pred = np.asarray(p)[None, :] >= g[:, None]
    tp, fp, fn = (pred & y).sum(1), (pred & ~y).sum(1), (~pred & y).sum(1)
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    best = f1.max()
    ties = [float(t) for t, s in zip(g, f1) if np.isclose(s, best, rtol=0, atol=1e-12)]
    return sorted(ties, key=lambda t: (abs(t - 0.5), t))[0], float(best)


def metrics(y, p, th):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y).astype(int)
    pr = (np.asarray(p) >= th).astype(int)
    tp = int(((pr == 1) & (y == 1)).sum()); fp = int(((pr == 1) & (y == 0)).sum())  # noqa: E702
    fn = int(((pr == 0) & (y == 1)).sum()); tn = int(((pr == 0) & (y == 0)).sum())  # noqa: E702
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    two = len(np.unique(y)) > 1
    return {"threshold": float(th), "f1": f1, "precision": prec, "recall": rec, "mcc": mcc,
            "pr_auc": float(average_precision_score(y, p)) if two else np.nan,
            "roc_auc": float(roc_auc_score(y, p)) if two else np.nan, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def contrast(fm, a, b, rule, metric):
    """Paired fold-level contrast, 95% t-interval (as Summary.contrast in hs_cv.py)."""
    from scipy import stats
    da = fm[(fm.model == a) & (fm.rule == rule)].set_index("fold")[metric]
    db = fm[(fm.model == b) & (fm.rule == rule)].set_index("fold")[metric]
    d = (da - db).dropna()
    if len(d) < 2:
        return None
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    lo, hi = d.mean() - h, d.mean() + h
    return {"candidate": a, "baseline": b, "rule": rule, "metric": metric, "candidate_mean": da.mean(),
            "baseline_mean": db.mean(), "mean_diff": d.mean(), "ci95_low": lo, "ci95_high": hi,
            "folds_better": int((d > 0).sum()), "n_folds": len(d),
            "verdict": "A better" if lo > 0 else ("A worse" if hi < 0 else "No clear difference")}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_text(t):
    return hashlib.sha256(t.encode()).hexdigest()


def log(msg, path=None):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if path:
        with open(path, "a") as f:
            f.write(line + "\n")


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def model_family(name):
    """'LightGBM_r131_BAG_L1' -> 'LightGBM'; 'WeightedEnsemble_L2' -> 'WeightedEnsemble'."""
    return re.split(r"_r\d+|_BAG|_L\d|_FULL", name)[0]


def versions():
    out = {}
    for p in VERSIONED:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = None
    return out


def portfolio(presets, excluded, smoke):
    """Configurations per model type that AutoGluon is asked to train at each stack level."""
    if smoke:
        hp = SMOKE_HP
    else:
        from autogluon.tabular.configs.hyperparameter_configs import get_hyperparameter_config
        from autogluon.tabular.configs.presets_configs import tabular_presets_dict
        hp = get_hyperparameter_config(tabular_presets_dict[presets]["hyperparameters"])
    return {t: len(v) if isinstance(v, list) else 1 for t, v in hp.items() if t not in excluded}


def base_models(names, level):
    """Bagged base models of one stack level, e.g. 'CatBoost_r9_BAG_L1' for level 1."""
    return [m for m in names if m.endswith(f"_BAG_L{level}")]


OOB_FAMILIES = ("RandomForest", "ExtraTrees")   # AutoGluon fits these once and uses out-of-bag predictions instead
                                                # of 8 folds (by design), so one child model is complete for them


def real_failures(j):
    """Model failures other than AutoGluon's own time-limit skips (TimeLimitExceeded)."""
    return [f for f in j.get("model_failures", []) if f.get("exc_type") != "TimeLimitExceeded"]


def planned_counts(log_text):
    """AutoGluon's own plan per stack level, read from its log ('Fitting 108 L1 models'). For a binary task AutoGluon
    drops the portfolio's regression-only configurations (one random forest, one extra trees: 108 of 110)."""
    return {int(lv): int(n) for n, lv in re.findall(r"Fitting (\d+) L(\d) models", log_text)}


def fit_log(d):
    p = Path(d) / "autogluon_log.txt"
    return p.read_text(errors="replace") if p.is_file() else ""


def planned(j, log_text=""):
    """(L1, L2) planned models: stored in DONE.json, else read from the fit's log, else the portfolio size. A level
    missing from the log was never started, so the portfolio size counts as planned for it."""
    n = j.get("portfolio_configs_per_level")
    plan = {int(k): v for k, v in (j.get("planned_models_per_level") or planned_counts(log_text)).items()}
    return plan.get(1, n), plan.get(2, n)


def limit_reached(j, time_limit, log_text=""):
    """True if the fit was cut by its time limit: a TimeLimitExceeded skip, planned models missing beyond the real
    failures (AutoGluon skips some for lack of time without recording a failure), bagged models with fewer than 8
    folds, or a fit time at the limit. None for records written before coverage was recorded."""
    if j.get("portfolio_configs_per_level") is None:
        return None
    p1, p2 = planned(j, log_text)
    missing = p1 + p2 - j["l1_models_trained"] - j["l2_models_trained"]
    timed_out = len(j.get("model_failures", [])) > len(real_failures(j))
    short = [m for m in j.get("bags_with_fewer_than_8_folds", []) if not m.startswith(OOB_FAMILIES)]
    return bool(timed_out or missing > len(real_failures(j)) or short or j["fit_seconds"] >= 0.95 * time_limit)


# ----------------------------------------------------------------------------- campaign
class Campaign:
    def __init__(self, a):
        self.a = a
        self.out = OUT / "_smoke" if a.smoke else OUT
        self.npz_path = OUT / "inputs" / f"levels_{a.features}.npz"
        self.man_path = OUT / "inputs" / f"EXPORT_MANIFEST_{a.features}.json"
        if not (self.npz_path.is_file() and self.man_path.is_file()):
            raise FileNotFoundError(f"{self.npz_path} missing: run ag_export.py first (original environment)")
        exp = json.loads(self.man_path.read_text())
        if exp["levels_npz_sha256"] != sha_file(self.npz_path):
            raise RuntimeError("levels npz differs from its export manifest; re-run ag_export.py")
        if exp["official_test_used"] or exp["max_abs_diff_vs_study"] >= 1e-12:
            raise RuntimeError("export manifest failed its checks")
        self.export_sha = exp["levels_npz_sha256"]
        self.z = np.load(self.npz_path, allow_pickle=False)
        self.y = self.z["y"]
        self.names = [str(n) for n in self.z["feature_names"]]
        self.torch_ok = importlib.util.find_spec("torch") is not None
        if not (self.torch_ok or a.trees_only or a.summary_only):
            raise RuntimeError("PyTorch is missing from this environment, so AutoGluon's neural networks cannot run. "
                               "Install the CPU build (see requirements.txt) or pass --trees-only explicitly.")
        self.excluded = TORCH_TYPES if a.trees_only else []
        self.portfolio = portfolio(a.presets, self.excluded, a.smoke)
        self.n_configs = sum(self.portfolio.values())
        self.seeds = [42] if a.smoke else a.seeds
        self.folds = [0] if a.smoke else list(range(int(self.z["n_outer"])))
        self.model_name = f"AUTOGLUON_{a.features}"

    def protocol(self):
        import autogluon.tabular as agt
        a = self.a
        return {"tool": "AutoGluon-Tabular", "autogluon_version": agt.__version__, "presets": a.presets,
                "num_bag_folds": 8, "num_stack_levels": 1, "dynamic_stacking": False,
                "time_limit_s_per_level": a.time_limit, "eval_metric": "log_loss", "num_gpus": 0,
                "excluded_model_types": self.excluded, "portfolio_configs_per_level": self.portfolio,
                "features": a.features, "sample_weight": None,
                "seed_control": "ag_args_ensemble.model_random_seed = run seed (AutoGluon fixes its bagging splits)",
                "levels": "per outer fold: outer + 3 inner levels, the study's folds and fold-local features",
                "theta_rule": "F1-max on pooled inner OOF predictions, grid 0.05..0.95 step 0.01, ties -> closest "
                              "to 0.5 then smaller; applied to the outer fold",
                "secondary": ["theta = 0.5", "PR-AUC"], "comparison": "paired over the 5 outer folds, 95% t-interval",
                "hyperparameters": "SMOKE: one default config per model type" if a.smoke else
                                   "best_quality zero-shot portfolio",
                "export_sha256": self.export_sha, "official_test_used": False}

    def write_manifest(self):
        self.out.mkdir(parents=True, exist_ok=True)
        prot = self.protocol()
        man = {"protocol": prot, "protocol_sha256": sha_text(json.dumps(prot, sort_keys=True)), "seeds": self.seeds,
               "folds": self.folds, "smoke": self.a.smoke, "num_cpus": self.a.num_cpus, "torch_available": self.torch_ok,
               "package_versions": versions(),
               "code_sha256": {n: sha_file(PKG / n) for n in ("ag_export.py", "ag_cv.py")},
               "not_reported_in_paper": True}
        p = self.out / "RUN_MANIFEST.json"
        if p.is_file() and not self.a.smoke:
            old = json.loads(p.read_text())
            if old["protocol_sha256"] != man["protocol_sha256"]:
                raise RuntimeError("Refusing to mix runs: the design differs from the existing RUN_MANIFEST.json "
                                   "(time limit, presets, features, excluded models or AutoGluon version). Use a new "
                                   "output folder or restore the original settings.")
            if old.get("package_versions") not in (None, man["package_versions"]):
                raise RuntimeError(f"Refusing to mix runs: package versions differ from RUN_MANIFEST.json "
                                   f"({old['package_versions']} vs {man['package_versions']}).")
            man["seeds"] = sorted(set(old["seeds"]) | set(self.seeds), key=STUDY_SEEDS.index)
        dump(p, man)
        self.protocol_sha = man["protocol_sha256"]

    def task_dir(self, seed, k, lv):
        return self.out / "runs" / self.model_name / f"seed{seed}" / f"fold{k}" / lv

    def fingerprint(self, seed, k, lv):
        key = f"fold{k}_{lv}"
        rows = sha_text(",".join(map(str, self.z[f"{key}_fit_rows"])) + "|" + ",".join(map(str, self.z[f"{key}_val_rows"])))
        return sha_text(json.dumps({"protocol": self.protocol_sha, "seed": seed, "level": key, "rows": rows}))

    def keep_model(self, seed, k, lv):
        return self.a.keep_models or (lv == "outer" and k == self.folds[0] and seed == self.seeds[0])

    def run_level(self, seed, k, lv):
        from autogluon.tabular import TabularPredictor
        d = self.task_dir(seed, k, lv)
        fpr = self.fingerprint(seed, k, lv)
        done = d / "DONE.json"
        if done.is_file():
            j = json.loads(done.read_text())
            if j.get("fingerprint") == fpr and (d / "pred.npz").is_file() and sha_file(d / "pred.npz") == j["sha"]:
                return "skip"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        key = f"fold{k}_{lv}"
        fit_rows, val_rows = self.z[f"{key}_fit_rows"], self.z[f"{key}_val_rows"]
        tr = pd.DataFrame(self.z[f"{key}_X_fit"], columns=self.names)
        tr[LABEL] = self.y[fit_rows]
        va = pd.DataFrame(self.z[f"{key}_X_val"], columns=self.names)
        t0 = time.perf_counter()
        pred = TabularPredictor(label=LABEL, problem_type="binary", eval_metric="log_loss", positive_class=1,
                                path=str(d / "ag_model"), verbosity=self.a.verbosity)
        kw = dict(presets=self.a.presets, time_limit=self.a.time_limit, num_cpus=self.a.num_cpus, num_gpus=0,
                  num_bag_folds=8, num_stack_levels=1, dynamic_stacking=False,
                  ag_args_ensemble={"model_random_seed": int(seed)})
        if self.excluded:
            kw["excluded_model_types"] = self.excluded
        if self.a.smoke:
            kw["hyperparameters"] = {t: v for t, v in SMOKE_HP.items() if t not in self.excluded}
        aglog = logging.getLogger("autogluon")
        fh = logging.FileHandler(d / "autogluon_log.txt")          # AutoGluon's own log of this fit, kept
        aglog.addHandler(fh)
        load0 = os.getloadavg()[0]
        try:
            pred.fit(tr, **kw)
        finally:
            aglog.removeHandler(fh)
            fh.close()
        load1 = os.getloadavg()[0]
        fit_s = time.perf_counter() - t0
        p = pred.predict_proba(va)[pred.positive_class].to_numpy(float)
        lb = pred.leaderboard(extra_info=True, silent=True)
        keep = [c for c in ("model", "score_val", "eval_metric", "pred_time_val", "fit_time", "stack_level",
                            "can_infer", "fit_order", "num_models", "memory_size") if c in lb.columns]
        lb[keep].to_csv(d / "leaderboard.csv", index=False)
        best = pred.model_best
        used = list(pred._trainer.get_minimum_model_set(best))
        names = list(lb["model"])
        l1, l2 = base_models(names, 1), base_models(names, 2)
        short_bags = sorted(m for m in lb[lb.model.isin(l1 + l2) & (lb.num_models < 8)].model
                            if not m.startswith(OOB_FAMILIES)) if "num_models" in lb else []
        try:
            fails = pred.model_failures()
            fails = [] if fails is None or fails.empty else fails[["model", "exc_type"]].to_dict("records")
        except Exception as e:                      # diagnostics only
            fails = [{"model": "?", "exc_type": f"model_failures() unavailable: {e!r}"}]
        np.savez(d / "pred.npz", val_rows=val_rows, probs=p, labels=self.y[val_rows])
        info = {"fingerprint": fpr, "sha": sha_file(d / "pred.npz"), "fit_seconds": round(fit_s, 1),
                "n_fit": int(len(fit_rows)), "n_val": int(len(val_rows)), "best_model": best,
                "models_in_final_predictor": used, "n_models_trained": int(len(lb)),
                "portfolio_configs_per_level": self.n_configs, "l1_models_trained": len(l1),
                "l2_models_trained": len(l2), "model_failures": fails, "bags_with_fewer_than_8_folds": short_bags,
                "families_in_final_predictor": sorted({model_family(m) for m in used} - {"WeightedEnsemble"}),
                "load_avg_1min_start_end": [round(load0, 1), round(load1, 1)], "cpu_count": os.cpu_count(),
                "model_kept": self.keep_model(seed, k, lv)}
        info["planned_models_per_level"] = planned_counts(fit_log(d))
        p1, p2 = planned(info)
        info["time_limit_reached"] = limit_reached(info, self.a.time_limit)
        del pred
        gc.collect()
        if not info["model_kept"]:
            shutil.rmtree(d / "ag_model", ignore_errors=True)
        dump(done, info)
        return (f"{fit_s:.0f}s, models trained/planned L1 {len(l1)}/{p1} L2 {len(l2)}/{p2}"
                f"{' (TIME LIMIT REACHED)' if info['time_limit_reached'] else ''}, best {best}, "
                f"{len(used)} models in final predictor")

    def other_fitting_process(self):
        """PID of another ag_cv.py process that is fitting (not --summary-only), or None."""
        for p in Path("/proc").iterdir():
            if not p.name.isdigit() or int(p.name) == os.getpid():
                continue
            try:
                args = (p / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            if any(a.endswith(b"ag_cv.py") for a in args) and b"--summary-only" not in args:
                return int(p.name)
        return None

    def supersede_time_cut(self, logf):
        """Move fits that reached the time limit to runs_superseded/, so this run fits them again (once per call).
        The choice uses coverage only (planned vs trained models, cut bags, fit time), never scores."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        moved = 0
        for s in self.seeds:
            for k in self.folds:
                for lv in LEVELS:
                    d = self.task_dir(s, k, lv)
                    if not (d / "DONE.json").is_file():
                        continue
                    if limit_reached(json.loads((d / "DONE.json").read_text()), self.a.time_limit, fit_log(d)):
                        dst = self.out / "runs_superseded" / self.model_name / f"seed{s}" / f"fold{k}" / f"{lv}_{stamp}"
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(d), str(dst))
                        moved += 1
                        log(f"time-limit fit kept in {dst.relative_to(self.out)} and fitted again: seed{s} fold{k} {lv}",
                            logf)
        log(f"--redo-time-cut: {moved} fit(s) reached the time limit and will be fitted again", logf)

    def run(self):
        other = self.other_fitting_process()
        if other:
            raise RuntimeError(f"another ag_cv.py run is fitting (PID {other}); wait for it to finish, e.g. "
                               f"tail --pid={other} -f /dev/null")
        self.write_manifest()
        logf = self.out / "training.log"
        if self.a.redo_time_cut:
            self.supersede_time_cut(logf)
        tasks = [(s, k, lv) for s in self.seeds for k in self.folds for lv in LEVELS]
        log(f"AutoGluon CV | {self.model_name} | {len(tasks)} fits, time limit {self.a.time_limit} s each | "
            f"seeds {self.seeds} | portfolio {self.n_configs} configs per stack level {self.portfolio} | "
            f"official test not used", logf)
        load = os.getloadavg()[0]
        if load > 0.5 * os.cpu_count() and not self.a.smoke:
            log(f"WARNING: machine busy (1-min load {load:.1f} on {os.cpu_count()} cores). AutoGluon trains fewer models "
                f"within its time limit on a busy machine, which understates it. Consider running when the machine is "
                f"free; the load is recorded for every fit.", logf)
        t0 = time.time()
        failed = []
        for i, (s, k, lv) in enumerate(tasks, 1):
            try:
                r = self.run_level(s, k, lv)
            except Exception as e:                  # logged and skipped; re-running the command retries this level
                failed.append(f"seed{s} fold{k} {lv}")
                dump(self.task_dir(s, k, lv) / "FAILED.json", {"error": repr(e), "time": time.ctime()})
                log(f"FAILED seed{s} fold{k} {lv}: {e!r}", logf)
                continue
            eta = (time.time() - t0) / i * (len(tasks) - i) / 3600
            log(f"{'SKIP (complete)' if r == 'skip' else 'DONE'} seed{s} fold{k} {lv} | {r} | {i}/{len(tasks)} | "
                f"ETA {eta:.2f} h", logf)
        if failed:
            log(f"{len(failed)} level(s) failed: {failed}. Re-run the same command to retry them.", logf)
        Summary(self).run()


# ----------------------------------------------------------------------------- summary
class Summary:
    def __init__(self, camp):
        self.c = camp
        self.out = camp.out

    def check_theta_rule(self):
        """The copied threshold rule must reproduce the study's CV F1 of the locked HistGB."""
        f = []
        for k in range(5):
            z = np.load(STUDY / "runs" / LOCKED / f"fold{k}" / "det" / "pred.npz")
            th, _ = fast_select(z["inner_labels"], z["inner_probs"], GRID)
            f.append(metrics(z["outer_labels"], z["outer_probs"], th)["f1"])
        s = pd.read_csv(STUDY / "summary.csv")
        ref = float(s[(s.model == LOCKED) & (s.rule == "nested_theta")].f1_mean.iloc[0])
        assert abs(np.mean(f) - ref) < 1e-12, (np.mean(f), ref)
        return {"locked_cv_f1_recomputed": float(np.mean(f)), "study": ref}

    def per_run(self):
        recs, comp = [], []
        man = json.loads((self.out / "RUN_MANIFEST.json").read_text())
        for s in man["seeds"]:
            for k in self.c.folds:
                dirs = [self.c.task_dir(s, k, lv) for lv in LEVELS]
                if not all((d / "DONE.json").is_file() for d in dirs):
                    continue
                zo = np.load(dirs[0] / "pred.npz")
                zi = [np.load(d / "pred.npz") for d in dirs[1:]]
                il, ip = np.concatenate([z["labels"] for z in zi]), np.concatenate([z["probs"] for z in zi])
                th, inner_f1 = fast_select(il, ip, GRID)
                for rule, t in (("nested_theta", th), ("fixed_0.5", 0.5)):
                    recs.append({"model": self.c.model_name, "fold": k, "seed": s, "rule": rule, "inner_f1": inner_f1,
                                 **metrics(zo["labels"], zo["probs"], t)})
                for lv, d in zip(LEVELS, dirs):
                    j = json.loads((d / "DONE.json").read_text())
                    txt = fit_log(d)
                    p1, p2 = planned(j, txt)
                    comp.append({"seed": s, "fold": k, "level": lv, "best_model": j["best_model"],
                                 "n_models_trained": j["n_models_trained"],
                                 "n_models_final": len(j["models_in_final_predictor"]),
                                 "families": "+".join(j["families_in_final_predictor"]),
                                 "planned_l1": p1, "planned_l2": p2,
                                 "l1_trained": j.get("l1_models_trained"), "l2_trained": j.get("l2_models_trained"),
                                 "failures": len(real_failures(j)),
                                 "time_limit_reached": limit_reached(j, man["protocol"]["time_limit_s_per_level"],
                                                                     txt),
                                 "fit_seconds": j["fit_seconds"], "load_start": j["load_avg_1min_start_end"][0]})
        return pd.DataFrame(recs), pd.DataFrame(comp)

    def run(self):
        chk = self.check_theta_rule()
        pr, comp = self.per_run()
        if pr.empty:
            log("no complete (seed, fold) yet; nothing to summarise")
            return
        pr.to_csv(self.out / "per_run_metrics.csv", index=False)
        comp.to_csv(self.out / "autogluon_models.csv", index=False)
        cols = ["f1", "precision", "recall", "mcc", "pr_auc", "fp", "fn"]
        fm = pr.groupby(["model", "rule", "fold"])[cols].mean().reset_index()
        fm.to_csv(self.out / "fold_means.csv", index=False)
        summ = fm.groupby(["model", "rule"]).agg(f1_mean=("f1", "mean"), f1_sd_folds=("f1", "std"),
                                                 precision_mean=("precision", "mean"), recall_mean=("recall", "mean"),
                                                 pr_auc_mean=("pr_auc", "mean"), fp_mean=("fp", "mean"),
                                                 fn_mean=("fn", "mean"), folds=("fold", "nunique")).reset_index()
        summ.to_csv(self.out / "summary.csv", index=False)
        ref = pd.read_csv(STUDY / "fold_means.csv")
        ref = ref[ref.model.isin(BASELINES)]
        both = pd.concat([fm, ref[fm.columns]], ignore_index=True)
        ctr = [c for b in BASELINES for rule in ("nested_theta", "fixed_0.5") for m in ("f1", "pr_auc")
               if (c := contrast(both, self.c.model_name, b, rule, m)) is not None]
        ctr = pd.DataFrame(ctr)
        if not ctr.empty:
            ctr.to_csv(self.out / "paired_contrasts.csv", index=False)
        self.report(summ, ref, ctr, comp, chk)

    def report(self, summ, ref, ctr, comp, chk):
        man = json.loads((self.out / "RUN_MANIFEST.json").read_text())
        p = man["protocol"]
        L = ["# AutoGluon under the HistGB nested-CV protocol (internal)", "",
             "Official test split not used.", "",
             f"AutoGluon {p['autogluon_version']}, presets `{p['presets']}`, {p['time_limit_s_per_level']} s per fit, "
             f"eval metric {p['eval_metric']}, inputs {p['features']}, seeds {man['seeds']}, excluded model types: "
             f"{', '.join(p['excluded_model_types']) or 'none'}.", "",
             f"Threshold-rule check: locked HistGB CV F1 recomputed {chk['locked_cv_f1_recomputed']:.4f} "
             f"(study {chk['study']:.4f}).", "", "## Cross-validated results (mean over outer folds)", "",
             "| Model | Rule | F1 | SD (folds) | Precision | Recall | PR-AUC | FP | FN | Folds |",
             "|---|---|---|---|---|---|---|---|---|---|"]
        rs = ref.groupby(["model", "rule"]).agg(f1_mean=("f1", "mean"), f1_sd_folds=("f1", "std"),
                                                precision_mean=("precision", "mean"), recall_mean=("recall", "mean"),
                                                pr_auc_mean=("pr_auc", "mean"), fp_mean=("fp", "mean"),
                                                fn_mean=("fn", "mean"), folds=("fold", "nunique")).reset_index()
        for _, r in pd.concat([summ, rs]).iterrows():
            L.append(f"| {r.model} | {r.rule} | {r.f1_mean:.4f} | {r.f1_sd_folds:.4f} | {r.precision_mean:.4f} | "
                     f"{r.recall_mean:.4f} | {r.pr_auc_mean:.4f} | {r.fp_mean:.1f} | {r.fn_mean:.1f} | {r.folds} |")
        if not ctr.empty:
            L += ["", "## Paired contrasts (AutoGluon minus baseline, over outer folds)", "",
                  "| Baseline | Rule | Metric | Diff | 95% CI | Folds better | Verdict |", "|---|---|---|---|---|---|---|"]
            for _, r in ctr.iterrows():
                L.append(f"| {r.baseline} | {r.rule} | {r.metric} | {r.mean_diff:+.4f} | [{r.ci95_low:+.4f}, "
                         f"{r.ci95_high:+.4f}] | {r.folds_better}/{r.n_folds} | {r.verdict} |")
        o = comp[comp.level == "outer"]
        bound = int(comp.time_limit_reached.fillna(True).astype(bool).sum())
        L += ["", "## What AutoGluon built", "",
              f"Portfolio coverage: {bound} of {len(comp)} fits reached the time limit "
              f"({'the full portfolio was trained in every fit' if bound == 0 else 'part of the portfolio was skipped there; see the table'}). "
              f"Mean fit time per level {comp.fit_seconds.mean():.0f} s (limit {p['time_limit_s_per_level']} s); "
              f"models trained per level {comp.n_models_trained.mean():.0f} (mean); models needed by the final "
              f"predictor {o.n_models_final.mean():.0f} (mean over outer levels); machine load at fit start "
              f"{comp.load_start.min():.1f}-{comp.load_start.max():.1f} (1-min average, {os.cpu_count()} cores).", "",
              "| Seed | Fold | Level | L1 trained | L2 trained | Model errors | Time limit reached | Fit (s) | Best model | "
              "Families in final predictor |", "|---|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {r.seed} | {r.fold} | {r.level} | {r.l1_trained}/{r.planned_l1} | {r.l2_trained}/{r.planned_l2} | "
              f"{r.failures} | {'yes' if r.time_limit_reached else 'no'} | {r.fit_seconds:.0f} | {r.best_model} | "
              f"{r.families} |" for _, r in comp.iterrows()]
        (self.out / "AG_CV_SUMMARY.md").write_text("\n".join(L) + "\n")
        log(f"summary written to {self.out / 'AG_CV_SUMMARY.md'}")
        print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="pipeline check: fold 0, seed 42, one default config per "
                    f"model type, {SMOKE_TIME_LIMIT} s per fit, writes to _smoke/")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--features", choices=["F101", "F110"], default="F101")
    ap.add_argument("--seeds", default="42", help="comma list from the study seeds, or 'all' (42,1,7,123,2024)")
    ap.add_argument("--time-limit", type=int, default=None, help=f"seconds per AutoGluon fit (each of the 20 levels); "
                    f"default {FULL_TIME_LIMIT} (best_quality's own default), {SMOKE_TIME_LIMIT} with --smoke")
    ap.add_argument("--presets", default="best_quality")
    ap.add_argument("--trees-only", action="store_true", help="exclude AutoGluon's neural networks (NN_TORCH, FASTAI)")
    ap.add_argument("--redo-time-cut", action="store_true", help="fit again, once, every finished fit that reached "
                    "the time limit (decided from coverage, not scores); the cut fit is kept in runs_superseded/")
    ap.add_argument("--num-cpus", default="auto", help="'auto' (all cores) or an integer")
    ap.add_argument("--keep-models", action="store_true", help="keep every fitted predictor (default: only the "
                    "first outer level, for ag_cost.py)")
    ap.add_argument("--verbosity", type=int, default=2, help="AutoGluon verbosity (2: one line per model; the log "
                    "of every fit is also kept as autogluon_log.txt)")
    a = ap.parse_args()
    a.seeds = STUDY_SEEDS if a.seeds == "all" else [int(s) for s in a.seeds.split(",")]
    if not set(a.seeds) <= set(STUDY_SEEDS):
        ap.error(f"seeds must come from {STUDY_SEEDS}")
    if a.num_cpus != "auto":
        a.num_cpus = int(a.num_cpus)
    if a.time_limit is None:
        a.time_limit = SMOKE_TIME_LIMIT if a.smoke else FULL_TIME_LIMIT
    c = Campaign(a)
    if a.summary_only:
        c.protocol_sha = json.loads((c.out / "RUN_MANIFEST.json").read_text())["protocol_sha256"]
        Summary(c).run()
    else:
        c.run()


if __name__ == "__main__":
    main()
