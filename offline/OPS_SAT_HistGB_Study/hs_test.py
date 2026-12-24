"""Phases 2 and 3: train + SEAL, then score ONCE on the 529 official test segments.

  python hs_test.py --part histgb --train      refit the CV-locked HistGB (+ 4 tree-ensemble baselines) on all
                                              1,594 training segments, seal (official-test labels not read)
  python hs_test.py --part histgb --evaluate   verify the seal, score once on the official test
  python hs_test.py --part sota --train        the user's earlier models (sota_recovery recipe), 5 seeds, seal
  python hs_test.py --part sota --evaluate     verify the seal, score once on the official test
  add --smoke for a mechanics check on a pseudo-test of training rows; --verify re-checks a finished part
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import hs_core as hc

PUBLISHED = [("OpsSatNet-base (Sensors 2026)", 0.960, 0.009, 5), ("OpsSatNet-tiny (Sensors 2026)", 0.952, 0.010, 5),
             ("FCNN (Sci. Data 2025)", 0.946, None, 1)]
BASELINES = {"OPS_raw": True, "FCNN_18": False, "OPS_110": False, "HistGB_110": False}  # name -> primary


class Part:
    def __init__(self, part, root=None, out=None, smoke=False, cv_dir=None, n_boot=None):
        self.part = part
        self.root = hc.env_root(root)
        base = Path(out) if out else self.root / hc.RESULTS_REL
        self.out = base / f"test_{part}" / ("_smoke_test" if smoke else "")
        self.smoke = smoke
        self.cv_dir = Path(cv_dir) if cv_dir else base / "cv" / ("_smoke_test" if smoke else "")
        self.seeds = [42] if smoke else hc.SEEDS
        self.n_boot = n_boot or (200 if smoke else hc.N_BOOT)
        self.res = self.out / "test_results"
        self.logf = self.out / "log.txt"

    # ================================================================== data
    def v4(self):
        ec = hc.attach(self.root)
        return ec.attach_v4()

    def histgb_train_data(self):
        V = self.v4()
        da, fp = V["dataset_adapter"], V["fp"]
        paths = da.discover_inputs(self.root)
        rep = da.verify_hashes(paths, strict=True)
        hashes = {k: v["actual"] for k, v in rep.items() if "/" not in k}
        names = da.load_feature_names(paths)
        rows = da.load_training_only(paths, expect_counts=True)
        y = np.array([r["y"] for r in rows], int)
        fit = np.arange(len(rows))
        pseudo = None
        if self.smoke:
            rng = np.random.default_rng(0)
            pos, neg = rng.permutation(np.flatnonzero(y == 1)), rng.permutation(np.flatnonzero(y == 0))
            fit = np.sort(np.r_[pos[:40], neg[:152]])
            pseudo = np.sort(np.r_[pos[40:60], neg[152:228]])
        cal = fp.fit_channel_calibration(rows, fit)
        X = fp.make_features(rows, fit, cal, names)
        check = None
        cache = self.root / hc.V4OT_RESULTS_REL / "features" / "train_features.npz"
        if not self.smoke and cache.is_file():
            with np.load(cache) as z:
                check = float(np.nanmax(np.abs(np.nan_to_num(z["X"]) - np.nan_to_num(X))))
            if check > 1e-9:
                raise RuntimeError(f"training features differ from the V4 official-test features (max |Δ| {check})")
        return {"V": V, "paths": paths, "hashes": hashes, "names": names, "rows": rows, "y": y, "fit": fit, "X": X,
                "cal": cal, "pseudo": pseudo, "feature_check_vs_v4ot": check}

    @staticmethod
    def tree_input(X, cols):
        return np.clip(np.nan_to_num(np.asarray(X)[:, cols], nan=0, posinf=0, neginf=0), -1e7, 1e7)

    # ================================================================== phase 2: HistGB
    def train_histgb(self):
        lockf = self.cv_dir / "LOCKED_FINAL.json"
        if not lockf.is_file():
            raise FileNotFoundError(f"{lockf} missing: run phase 1 (hs_cv.py) first")
        lock = hc.read_json(lockf)
        if lock["protocol_sha256"] != hc.protocol_sha():
            raise RuntimeError("LOCKED_FINAL.json was produced under a different protocol")
        D = self.histgb_train_data()
        ec = hc.attach(self.root)
        stn, _ = hc.sota(self.root)
        from joblib import dump
        y, X = D["y"][D["fit"]], D["X"]
        models = {}
        c = lock["locked_config"]
        cols = ec.feature_cols(D["V"], c["features"])
        hx = self.tree_input(X, cols)
        md = self.out / "models"
        md.mkdir(parents=True, exist_ok=True)
        seeds = self.seeds if c["kind"] == "hgb_bag" else [42]
        for s in seeds:
            m = hc.make_hgb(c, s).fit(hx, y)
            dump({"model": m, "cols": cols, "config": c, "seed": s}, md / f"LOCKED_seed{s}.joblib")
        models["LOCKED"] = {"files": [f"LOCKED_seed{s}.joblib" for s in seeds], "theta": lock["theta_pooled_oof"],
                            "config": c["name"]}
        fcols = ec.feature_cols(D["V"], "F110")
        fx = self.tree_input(X, fcols)
        for fam in hc.FAMILY:
            k = fam["kind"]
            files = []
            for s in self.seeds:
                m = stn.create_tabular(k, s, "cpu")
                r = lock["family_refit_rounds"].get(fam["name"])
                if r:
                    m.set_params(**({"iterations": r} if k == "catboost" else {"n_estimators": r}))
                    if k == "xgboost":
                        m.set_params(early_stopping_rounds=None)
                m.fit(fx, y)
                dump({"model": m, "cols": fcols, "config": fam, "seed": s}, md / f"{fam['name']}_seed{s}.joblib")
                files.append(f"{fam['name']}_seed{s}.joblib")
            models[fam["name"]] = {"files": files, "theta": lock["family_theta_pooled_oof"].get(fam["name"], 0.5)}
            hc.log(f"trained {fam['name']} x {len(self.seeds)} seeds (rounds {lock['family_refit_rounds'].get(fam['name'])})",
                   self.logf)
        hc.write_json(self.out / "features_meta.json", {"calibration": {k: list(v) for k, v in D["cal"].items()},
                                                        "feature_check_vs_v4ot": D["feature_check_vs_v4ot"],
                                                        "fit_rows": D["fit"].tolist(),
                                                        "pseudo_rows": None if D["pseudo"] is None else D["pseudo"].tolist()})
        return self.seal(models, {"lock_sha256": hc.sha256_file(lockf), "data_sha256": D["hashes"]})

    # ================================================================== phase 3: sota recipe
    def train_sota(self):
        stn, sev = hc.sota(self.root)
        from joblib import dump, load
        import torch
        L = self.root / hc.LOCKED_SOTA_REL
        npz = np.load(L / "prepared" / "prepared_supervised.npz", allow_pickle=True)
        split = npz["split"].astype(str)
        y = np.where(split == "test", -1, npz["y"].astype(int))  # official-test labels discarded
        scaler = load(L / "tab_scaler.joblib")
        X = npz["Xtab"]
        norm = np.clip(np.nan_to_num(scaler.transform(X), nan=0, posinf=0, neginf=0), -15, 15).astype("float32")
        Xt = np.clip(np.nan_to_num(X, nan=0, posinf=0, neginf=0), -1e7, 1e7)
        W, C, ids = npz["Xwave"], npz["channel_idx"], npz["segment_ids"].astype(str)
        tr, val = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
        epochs, mods = 100, hc.SOTA_MODELS
        if self.smoke:
            rng = np.random.default_rng(0)
            pos, neg = rng.permutation(tr[y[tr] == 1]), rng.permutation(tr[y[tr] == 0])
            tr = np.sort(np.r_[pos[:40], neg[:152]])
            epochs, mods = 2, ["mlp", "fusion_transformer", "extratrees", "xgboost"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        md = self.out / "models"
        md.mkdir(parents=True, exist_ok=True)
        models, parity = {}, {}
        for name in mods:
            files, thetas = [], []
            for s in self.seeds:
                f = md / f"{name}_seed{s}"
                if name in ("mlp", "fusion_transformer", "fusion", "fcnn18"):
                    nt = norm[:, :18] if name == "fcnn18" else norm
                    m, _ = stn.train_neural(name, nt[tr], nt[val], W[tr], W[val], C[tr], C[val], y[tr], y[val], s,
                                            device, epochs, 64, f.with_suffix(".pt"))
                    pv = stn.net_probs(m, nt[val], W[val], C[val], device)
                    files.append(f.with_suffix(".pt").name)
                else:
                    try:
                        m = stn.train_tabular(name, Xt[tr], y[tr], Xt[val], y[val], s, device)
                    except Exception as e:  # same fallback as the original pipeline
                        if name == "catboost" and device == "cuda":
                            hc.log(f"CatBoost GPU failed, CPU retry: {str(e)[:120]}", self.logf)
                            m = stn.train_tabular(name, Xt[tr], y[tr], Xt[val], y[val], s, "cpu")
                        else:
                            raise
                    pv = m.predict_proba(Xt[val])[:, 1]
                    dump(m, f.with_suffix(".joblib"))
                    files.append(f.with_suffix(".joblib").name)
                th = float(sev.choose_threshold(y[val], pv))
                thetas.append(th)
                pd.DataFrame({"segment_id": ids[val], "y": y[val], "score": pv}).to_csv(f"{f}_val.csv", index=False)
                if s == 42 and not self.smoke:
                    o = L / "models" / name / "validation_predictions.csv"
                    if o.is_file():
                        od = pd.read_csv(o)
                        if od.segment_id.tolist() == ids[val].tolist():
                            parity[name] = float(np.abs(od.score.to_numpy() - pv).max())
                hc.log(f"trained {name} seed {s} | θ_dev {th:.4f}", self.logf)
            models[name] = {"files": files, "theta": thetas}
        hc.write_json(self.out / "seed42_parity_vs_original_pilot.json", parity)
        meta = {"inputs": {n: hc.sha256_file(L / n) for n in ("prepared/prepared_supervised.npz", "tab_scaler.joblib")},
                "epochs": epochs, "smoke_train_rows": tr.tolist() if self.smoke else None}
        return self.seal(models, meta)

    # ================================================================== seal / verify
    def seal(self, models, extra):
        for m in models.values():
            m["sha256"] = {f: hc.sha256_file(self.out / "models" / f) for f in m["files"]}
        seal = {"part": self.part, "smoke": self.smoke, "seeds": self.seeds, "models": models, **extra,
                "protocol_sha256": hc.protocol_sha(), "own_code": hc.own_fingerprint(),
                "sealed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "official_test_used": False}
        seal["seal_sha256"] = hc.sha256_text(json.dumps(seal, sort_keys=True, default=str))
        hc.write_json(self.out / "SEAL.json", seal)
        hc.log(f"SEALED part {self.part}: {list(models)} | seal {seal['seal_sha256'][:16]}", self.logf)
        return seal

    def verify_seal(self):
        seal = hc.read_json(self.out / "SEAL.json")
        body = {k: v for k, v in seal.items() if k != "seal_sha256"}
        probs = []
        if hc.sha256_text(json.dumps(body, sort_keys=True, default=str)) != seal["seal_sha256"]:
            probs.append("SEAL.json edited after sealing")
        if seal["protocol_sha256"] != hc.protocol_sha():
            probs.append("protocol changed")
        if seal["own_code"] != hc.own_fingerprint():
            probs.append("study code changed after sealing")
        for m in seal["models"].values():
            for f, h in m["sha256"].items():
                if not (self.out / "models" / f).is_file() or hc.sha256_file(self.out / "models" / f) != h:
                    probs.append(f"model file changed: {f}")
        return seal, probs

    def n_evals(self):
        f = self.out / "EVALUATIONS.jsonl"
        return sum(1 for _ in open(f)) if f.is_file() else 0

    # ================================================================== evaluation
    def test_inputs_histgb(self, seal):
        D = self.v4()
        da, fp = D["dataset_adapter"], D["fp"]
        sys.path.insert(0, str(self.root / hc.V4OT_PKG))
        import ot_core
        paths = da.discover_inputs(self.root)
        names = da.load_feature_names(paths)
        meta = hc.read_json(self.out / "features_meta.json")
        cal = {k: tuple(v) for k, v in meta["calibration"].items()}
        if self.smoke:
            rows_all = da.load_training_only(paths, expect_counts=True)
            rows = [rows_all[i] for i in meta["pseudo_rows"]]
        else:
            rows = ot_core.load_official_test(paths, with_labels=True)
        y = np.array([r["y"] for r in rows], int)
        ids = np.array([r["id"] for r in rows])
        X = fp.make_features(rows, np.arange(len(rows)), cal, names)
        return X, y, ids

    def predict_histgb(self, seal, X):
        from joblib import load
        P, TH = {}, {}
        for name, m in seal["models"].items():
            ps = []
            for f in m["files"]:
                d = load(self.out / "models" / f)
                ps.append(d["model"].predict_proba(self.tree_input(X, d["cols"]))[:, 1])
            ps = np.array(ps)
            if name == "LOCKED" and len(ps) > 1:  # bagged: one model = mean of the seeds
                ps = ps.mean(0, keepdims=True)
            P[name] = ps
            TH[name] = np.full(len(ps), float(m["theta"]))
        return P, TH

    def test_inputs_sota(self):
        L = self.root / hc.LOCKED_SOTA_REL
        npz = np.load(L / "prepared" / "prepared_supervised.npz", allow_pickle=True)
        split = npz["split"].astype(str)
        if self.smoke:
            y = npz["y"].astype(int)
            tr = np.flatnonzero(split == "train")
            used = set(hc.read_json(self.out / "SEAL.json")["smoke_train_rows"])
            rest = np.array([i for i in tr if i not in used])
            rng = np.random.default_rng(1)
            idx = np.sort(np.r_[rng.choice(rest[y[rest] == 1], 20, replace=False),
                                rng.choice(rest[y[rest] == 0], 76, replace=False)])
        else:
            idx = np.flatnonzero(split == "test")
        y = npz["y"].astype(int)[idx]  # official-test labels read here only (full mode)
        return npz, idx, y

    def predict_sota(self, seal, npz, idx):
        stn, _ = hc.sota(self.root)
        import torch
        from joblib import load
        L = self.root / hc.LOCKED_SOTA_REL
        scaler = load(L / "tab_scaler.joblib")
        X = npz["Xtab"]
        norm = np.clip(np.nan_to_num(scaler.transform(X), nan=0, posinf=0, neginf=0), -15, 15).astype("float32")
        Xt = np.clip(np.nan_to_num(X, nan=0, posinf=0, neginf=0), -1e7, 1e7)
        W, C = npz["Xwave"], npz["channel_idx"]
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        P, TH = {}, {}
        for name, m in seal["models"].items():
            ps = []
            for f in m["files"]:
                if f.endswith(".pt"):
                    it = torch.load(self.out / "models" / f, map_location=dev, weights_only=False)
                    net = stn.create_net(name, int(it["n_tab"])).to(dev)
                    net.load_state_dict(it["state_dict"])
                    nt = norm[:, :18] if name == "fcnn18" else norm
                    ps.append(stn.net_probs(net, nt[idx], W[idx], C[idx], dev))
                else:
                    ps.append(load(self.out / "models" / f).predict_proba(Xt[idx])[:, 1])
            P[name], TH[name] = np.array(ps), np.asarray(m["theta"], float)
        return P, TH

    def frozen_baselines(self, ids):
        if self.smoke:
            return {}
        t = pd.read_csv(self.root / hc.V4OT_RESULTS_REL / "test_results" / "test_predictions.csv")
        out = {}
        for b in BASELINES:
            out[b] = np.array([t[(t.model == b) & (t.seed == s)].set_index("segment_id").loc[ids, "prob"].to_numpy()
                               for s in hc.SEEDS])
        return out

    def boot(self, y, Pa, tha, Pb, thb, metric):
        rng = np.random.default_rng(hc.BOOT_SEED)
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        IDX = np.hstack([rng.choice(pos, (self.n_boot, len(pos))), rng.choice(neg, (self.n_boot, len(neg)))])
        if metric == "pr_auc":
            from sklearn.metrics import average_precision_score
            f = lambda P, idx: np.mean([average_precision_score(y[idx], p[idx]) for p in P])  # noqa: E731
            return np.array([f(Pa, i) - f(Pb, i) for i in IDX])
        Wc = np.zeros((len(IDX), len(y)), np.int64)
        for b, i in enumerate(IDX):
            Wc[b] = np.bincount(i, minlength=len(y))
        yb = y.astype(bool)

        def f1(P, th):
            pr = P >= np.asarray(th)[:, None]
            tp, fp, fn = Wc @ (pr & yb).T, Wc @ (pr & ~yb).T, Wc @ (~pr & yb).T
            return np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0).mean(1)
        return f1(Pa, tha) - f1(Pb, thb)

    def evaluate(self):
        seal, probs = self.verify_seal()
        if probs:
            raise RuntimeError("Seal verification failed: " + "; ".join(probs))
        if self.smoke:
            shutil.rmtree(self.res, ignore_errors=True)
            (self.out / "EVALUATIONS.jsonl").unlink(missing_ok=True)
        elif self.n_evals() or self.res.exists():
            raise FileExistsError(f"part {self.part} was already evaluated; the official test is scored once")
        if self.part == "histgb":
            X, y, ids = self.test_inputs_histgb(seal)
            P, TH = self.predict_histgb(seal, X)
        else:
            npz, idx, y = self.test_inputs_sota()
            ids = npz["segment_ids"].astype(str)[idx]
            P, TH = self.predict_sota(seal, npz, idx)
        if not self.smoke and (len(y) != 529 or int(y.sum()) != 113):
            raise RuntimeError(f"official test has {len(y)} / {int(y.sum())} anomalies, expected 529 / 113")
        hc.log(f"Evaluating part {self.part} | {'PSEUDO-TEST (smoke)' if self.smoke else 'OFFICIAL TEST'} n={len(y)}",
               self.logf)
        base = self.frozen_baselines(ids)
        recs = []
        for name, Pm in list(P.items()) + list(base.items()):
            rules = {"fixed_0.5": np.full(len(Pm), 0.5)}
            if name in TH:
                rules["cv_or_dev_theta"] = TH[name]
            for rule, th in rules.items():
                for i in range(len(Pm)):
                    recs.append({"model": name, "seed": i, "rule": rule, **hc.metrics(y, Pm[i], th[i])})
        ps = pd.DataFrame(recs)
        summ = ps.groupby(["model", "rule"], sort=False).agg(
            f1_mean=("f1", "mean"), f1_sd=("f1", "std"), f1_min=("f1", "min"), f1_max=("f1", "max"),
            precision=("precision", "mean"), recall=("recall", "mean"), mcc=("mcc", "mean"), pr_auc=("pr_auc", "mean"),
            fp=("fp", "mean"), fn=("fn", "mean"), theta=("threshold", "mean"), runs=("f1", "count")).reset_index()
        con = []
        cands = ["LOCKED"] + [f["name"] for f in hc.FAMILY] if self.part == "histgb" else list(P)
        for a in cands:
            if a not in P:
                continue
            for b in (base if not self.smoke else {}):
                for metric, rule in (("f1", "cv_or_dev_theta"), ("f1", "fixed_0.5"), ("pr_auc", "threshold-free")):
                    tha = TH[a] if rule == "cv_or_dev_theta" else np.full(len(P[a]), 0.5)
                    dd = self.boot(y, P[a], tha, base[b], np.full(len(base[b]), 0.5), metric)
                    lo, hi = np.percentile(dd, [2.5, 97.5])
                    ga = ps[(ps.model == a) & (ps.rule == ("fixed_0.5" if rule != "cv_or_dev_theta" else rule))][metric].mean()
                    gb = ps[(ps.model == b) & (ps.rule == "fixed_0.5")][metric].mean()
                    con.append({"candidate": a, "baseline": b, "metric": metric, "candidate_rule": rule,
                                "candidate_mean": ga, "baseline_mean": gb, "mean_diff": ga - gb, "boot_ci95_low": lo,
                                "boot_ci95_high": hi, "boot_share_A_better": float((dd > 0).mean()),
                                "is_primary": self.part == "histgb" and a == "LOCKED" and b == "OPS_raw"
                                and metric == "f1" and rule == "cv_or_dev_theta",
                                "verdict": "A better" if lo > 0 else ("A worse" if hi < 0 else "No clear difference")})
        con = pd.DataFrame(con, columns=["candidate", "baseline", "metric", "candidate_rule", "candidate_mean",
                                         "baseline_mean", "mean_diff", "boot_ci95_low", "boot_ci95_high",
                                         "boot_share_A_better", "is_primary", "verdict"])
        self.res.mkdir(parents=True)
        ps.to_csv(self.res / "test_metrics_per_seed.csv", index=False)
        summ.to_csv(self.res / "test_summary.csv", index=False)
        con.to_csv(self.res / "test_paired_contrasts.csv", index=False)
        pred = pd.concat([pd.DataFrame({"segment_id": ids, "label": y, "model": n, "seed": i, "prob": Pm[i]})
                          for n, Pm in P.items() for i in range(len(Pm))])
        pred.to_csv(self.res / "test_predictions.csv", index=False)
        self.report(seal, summ, con)
        with open(self.out / "EVALUATIONS.jsonl", "a") as f:
            f.write(json.dumps({"evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seal_sha256": seal["seal_sha256"],
                                "official_test": not self.smoke, "n": int(len(y)),
                                "predictions_sha256": hc.sha256_file(self.res / "test_predictions.csv")}) + "\n")
        hc.log(f"Evaluation logged. Report: {self.res / 'TEST_SUMMARY.md'}", self.logf)
        return summ, con

    def report(self, seal, summ, con):
        f = lambda v, n=4: "—" if v is None or pd.isna(v) else f"{v:.{n}f}"  # noqa: E731
        title = {"histgb": "Locked HistGB (CV-selected) + tree-ensemble baselines, trained on all 1,594 segments",
                 "sota": "The user's earlier models (sota_recovery recipe: 1,275 train / 319 dev-val), 5 seeds"}[self.part]
        L = [f"# {title}", "", f"- {'SMOKE pseudo-test' if self.smoke else 'Official OPSSAT-AD test, 529 segments'}; "
             f"seal `{seal['seal_sha256'][:16]}`; evaluated once.",
             "- Disclosure: this test split has been evaluated before (V4 baselines, the locked ensemble). Everything here "
             "was fixed before this evaluation (phase-1 lock rule / original recipe); nothing is selected on test.", ""]
        if self.part == "histgb":
            lk = seal["models"]["LOCKED"]
            L += [f"- LOCKED = `{lk['config']}`, θ = {lk['theta']:.2f} (pooled CV OOF).", ""]
        L += ["| Model | Rule | F1 | SD | min–max | Precision | Recall | MCC | PR-AUC | FP | FN |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in summ.sort_values("f1_mean", ascending=False).itertuples():
            lab = hc.SOTA_LABEL.get(r.model, r.model)
            L.append(f"| {lab} | {r.rule} | **{f(r.f1_mean)}** | {f(r.f1_sd)} | {f(r.f1_min, 3)}–{f(r.f1_max, 3)} | "
                     f"{f(r.precision)} | {f(r.recall)} | {f(r.mcc)} | {f(r.pr_auc)} | {f(r.fp, 1)} | {f(r.fn, 1)} |")
        if len(con):
            L += ["", "## Paired bootstrap contrasts vs frozen re-implemented baselines (θ = 0.5 for the baselines)", "",
                  "| A − B | Metric | A rule | Δ | 95% CI | Verdict | Primary |", "|---|---|---|---|---|---|---|"]
            for r in con.itertuples():
                L.append(f"| {r.candidate} − {r.baseline} | {r.metric} | {r.candidate_rule} | {r.mean_diff:+.4f} | "
                         f"[{r.boot_ci95_low:+.4f}, {r.boot_ci95_high:+.4f}] | {r.verdict} | {'yes' if r.is_primary else ''} |")
        if not self.smoke:
            L += ["", "## Published references (same split)", ""] + \
                 [f"- {n}: F1 {m:.3f}" + (f" ± {s:.3f} ({k} runs)" if s else " (1 run)") for n, m, s, k in PUBLISHED]
        (self.res / "TEST_SUMMARY.md").write_text("\n".join(L) + "\n")

    def train(self):
        if (self.out / "SEAL.json").is_file() and not self.smoke:
            raise FileExistsError(f"{self.out / 'SEAL.json'} exists: already sealed. Use a new --out.")
        if self.smoke:
            shutil.rmtree(self.out, ignore_errors=True)
        self.out.mkdir(parents=True, exist_ok=True)
        hc.log(f"Training part {self.part} (official-test labels not read)", self.logf)
        return self.train_histgb() if self.part == "histgb" else self.train_sota()


def verify(part, root=None, out=None, smoke=False):
    p = Part(part, root, out, smoke)
    ok = True

    def chk(n, c, d=""):
        nonlocal ok
        ok &= bool(c)
        print(f"{'OK  ' if c else 'FAIL'} {n}" + (f" ({d})" if d else ""))

    seal, probs = p.verify_seal()
    chk("seal intact", not probs, "; ".join(probs))
    chk("official test not used before sealing", seal["official_test_used"] is False)
    n = p.n_evals()
    chk("evaluated exactly once", n == 1, f"{n}")
    if n:
        last = json.loads(open(p.out / "EVALUATIONS.jsonl").read().splitlines()[-1])
        chk("evaluation used this seal", last["seal_sha256"] == seal["seal_sha256"])
        f = p.res / "test_predictions.csv"
        chk("predictions unchanged", f.is_file() and hc.sha256_file(f) == last["predictions_sha256"])
        for nm in ("test_summary.csv", "test_paired_contrasts.csv", "TEST_SUMMARY.md"):
            chk(f"output {nm}", (p.res / nm).is_file())
    print("VERIFY " + ("PASS" if ok else "FAIL"))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["histgb", "sota"], required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--train", action="store_true")
    g.add_argument("--evaluate", action="store_true")
    g.add_argument("--verify", action="store_true")
    ap.add_argument("--project-root")
    ap.add_argument("--out")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-boot", type=int)
    a = ap.parse_args(argv)
    if a.verify:
        return 0 if verify(a.part, a.project_root, a.out, a.smoke) else 1
    p = Part(a.part, a.project_root, a.out, a.smoke, n_boot=a.n_boot)
    p.train() if a.train else p.evaluate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
