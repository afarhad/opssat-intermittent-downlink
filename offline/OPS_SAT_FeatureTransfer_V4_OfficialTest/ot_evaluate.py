#!/usr/bin/env python3
"""Phase 2: score the SEALED models once on the 529 official test segments.

Refuses to run unless SEAL.json exists and every sealed file still has its
recorded SHA-256. Each evaluation is appended to EVALUATIONS.jsonl. A repeat
evaluation of the SAME seal is allowed (it is deterministic, e.g. to rebuild
reports) and logged as a repeat; evaluating a DIFFERENT seal in the same
folder is refused.

--smoke scores a disjoint subset of TRAINING rows (pseudo-test, see
SMOKE_SPLIT.json); no official-test label is read in smoke mode.
--verify only checks an existing evaluation (no scoring).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import ot_core as oc

THR_METRICS = ["f1", "precision", "recall", "mcc"]
REPORT_METRICS = ["f1", "precision", "recall", "mcc", "pr_auc", "roc_auc", "specificity", "fpr", "fp", "fn", "tp", "tn"]


class Evaluator:
    def __init__(self, project_root, out=None, v4_dir=None, smoke=False, allow_cpu=False, test_inputs=False,
                 n_boot=oc.N_BOOT_DEFAULT):
        self.V = oc.attach_v4(v4_dir)
        self.c4 = self.V["common"]
        self.root = Path(project_root).resolve()
        self.smoke = smoke
        self.out = Path(out).resolve() if out else self.root / oc.RESULTS_REL / ("_smoke_test" if smoke else "")
        self.res = self.out / "test_results"
        self.allow_cpu = allow_cpu
        self.test_inputs = test_inputs
        self.n_boot = int(n_boot)

    # ------------------------------------------------------------------ seal
    def verify_seal(self):
        p = self.out / "SEAL.json"
        if not p.is_file():
            raise RuntimeError(f"No SEAL.json in {self.out}: run phase 1 (ot_train.py) to completion first")
        seal = oc.read_json(p)
        body = {k: v for k, v in seal.items() if k not in ("sealed_at", "seal_id")}
        if oc.sha256_text(json.dumps(body, sort_keys=True)) != seal["seal_id"]:
            raise RuntimeError("SEAL.json content does not match its seal_id (edited?)")
        if seal["protocol_sha256"] != oc.protocol_sha():
            raise RuntimeError("Pre-declared protocol in ot_core.py changed after sealing")
        if bool(seal["smoke"]) != self.smoke:
            raise RuntimeError("Seal/smoke mode mismatch")
        if oc.sha256_file(self.out / "features" / "calibration.json") != seal["calibration_sha256"]:
            raise RuntimeError("calibration.json changed after sealing")
        for key, r in seal["runs"].items():
            d = self.out / "runs" / key
            for name, digest in r["files"].items():
                if not (d / name).is_file() or oc.sha256_file(d / name) != digest:
                    raise RuntimeError(f"Sealed file missing or altered: runs/{key}/{name}")
        if self.c4.code_fingerprint() != seal["v4_code_fingerprint"]:
            raise RuntimeError("V4 code changed after sealing")
        return seal

    def check_log(self, seal):
        ev = self.out / "EVALUATIONS.jsonl"
        prior = [json.loads(x) for x in ev.read_text().splitlines() if x.strip()] if ev.exists() else []
        other = [e for e in prior if e["seal_id"] != seal["seal_id"]]
        if other:
            raise RuntimeError("This folder was already evaluated with a DIFFERENT seal; refusing (see EVALUATIONS.jsonl)")
        return len(prior)

    # ------------------------------------------------------------------ data
    def load_test(self, seal):
        da, fp = self.V["dataset_adapter"], self.V["fp"]
        self.paths = da.discover_inputs(self.root)
        rep = da.verify_hashes(self.paths, strict=not self.test_inputs)
        hashes = {k: v["actual"] for k, v in rep.items() if "/" not in k}
        if hashes != seal["data_sha256"]:
            raise RuntimeError("Input data changed after sealing")
        self.names = da.load_feature_names(self.paths)
        cal = oc.cal_from_json(oc.read_json(self.out / "features" / "calibration.json")["calibration"])
        train_rows = da.load_training_only(self.paths, expect_counts=not self.test_inputs)
        if self.smoke:
            split = oc.read_json(self.out / "SMOKE_SPLIT.json")
            idx = np.asarray(split["pseudo_test_rows"], int)
            if set(idx.tolist()) & set(split["fit_rows"]):
                raise RuntimeError("smoke pseudo-test overlaps smoke training rows")
            rows = [train_rows[i] for i in idx]
            self.source = "SMOKE pseudo-test (official-training rows; official test labels NOT read)"
        else:
            rows = oc.load_official_test(self.paths, with_labels=True, expect_counts=not self.test_inputs)
            if {r["id"] for r in rows} & {r["id"] for r in train_rows}:
                raise RuntimeError("Official test overlaps training")
            self.source = "OFFICIAL TEST (529 segments)" if not self.test_inputs else "synthetic test rows"
        ix = np.arange(len(rows))
        self.rows = rows
        self.y = np.array([r["y"] for r in rows], np.int64)
        self.ids = np.array([r["id"] for r in rows])
        self.ch = np.array([r["channel"] for r in rows])
        self.X = fp.make_features(rows, ix, cal, self.names)
        self.W = fp.raw_waveforms(rows, ix)
        self.S = fp.sensor_types(rows, ix)

    # ------------------------------------------------------------------ prediction
    def predict(self, seal):
        import torch
        tc, fp, models = self.V["train_cv"], self.V["fp"], self.V["models"]
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dev.type != "cuda" and not self.allow_cpu:
            raise RuntimeError("CUDA unavailable; pass --allow-cpu intentionally")
        self.P, self.theta = {}, {}
        for m in seal["models"]:
            ps, ts = [], []
            for s in seal["seeds"]:
                key = f"{m}/seed{s}"
                d = self.out / "runs" / key
                if (d / "model.joblib").exists():
                    import joblib
                    ld = joblib.load(d / "model.joblib")
                    p = ld["model"].predict_proba(self.X[:, ld["configuration"]["cols"]])[:, 1]
                else:
                    ld = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
                    net = models.make_model(ld["configuration"])
                    net.load_state_dict(ld["state_dict"])
                    net.to(dev)
                    tv = fp.TabularScaler.from_state(ld["scaler"]).transform(self.X)
                    p = tc.predict_proba(net, tv, self.W, self.S, dev)
                if not np.isfinite(p).all():
                    raise FloatingPointError(f"non-finite probabilities for {key}")
                ps.append(np.asarray(p, np.float64))
                ts.append(seal["runs"][key]["cv_oof_theta"])
            self.P[m] = np.vstack(ps)
            self.theta[m] = np.asarray(ts, float)

    # ------------------------------------------------------------------ metrics
    def per_seed(self, seal):
        cm = self.V["metrics"].classification_metrics
        recs = []
        for m in seal["models"]:
            for k, s in enumerate(seal["seeds"]):
                for tname in oc.THRESHOLDS:
                    th = 0.5 if tname == "fixed_0.5" else float(self.theta[m][k])
                    recs.append({"model": m, "seed": s, "threshold_rule": tname, **cm(self.y, self.P[m][k], th)})
            ens = self.P[m].mean(0)
            recs.append({"model": m, "seed": "ensemble", "threshold_rule": "fixed_0.5", **cm(self.y, ens, 0.5)})
        import pandas as pd
        return pd.DataFrame(recs)

    def summary(self, per_seed, seal):
        import pandas as pd
        role = {x["name"]: x["role"] for x in oc.MODELS}
        rows = []
        ps = per_seed[per_seed.seed != "ensemble"]
        for (m, t), g in ps.groupby(["model", "threshold_rule"], sort=False):
            r = {"model": m, "role": role.get(m, ""), "threshold_rule": t, "seeds": len(g),
                 "mean_threshold": g.threshold.mean()}
            for k in REPORT_METRICS:
                r[f"{k}_mean"] = g[k].mean()
                r[f"{k}_sd_seeds"] = g[k].std(ddof=1) if len(g) > 1 else 0.0
            e = per_seed[(per_seed.model == m) & (per_seed.seed == "ensemble")].iloc[0]
            if t == "fixed_0.5":
                for k in ("f1", "pr_auc", "mcc"):
                    r[f"ensemble_{k}"] = e[k]
            rows.append(r)
        return pd.DataFrame(rows)

    def _boot_indices(self):
        rng = np.random.default_rng(oc.BOOT_SEED)
        pos, neg = np.flatnonzero(self.y == 1), np.flatnonzero(self.y == 0)
        B = self.n_boot
        return np.hstack([rng.choice(pos, (B, len(pos))), rng.choice(neg, (B, len(neg)))])

    def _boot_metric(self, m, metric, rule, IDX, Wc):
        """(B,) bootstrap distribution of the seed-averaged metric for model m."""
        from sklearn.metrics import average_precision_score
        P = self.P[m]
        if metric == "pr_auc":
            out = np.empty((len(IDX), len(P)))
            for b, idx in enumerate(IDX):
                yb = self.y[idx]
                for s in range(len(P)):
                    out[b, s] = average_precision_score(yb, P[s, idx])
            return out.mean(1)
        th = np.full(len(P), 0.5) if rule == "fixed_0.5" else self.theta[m]
        pred = P >= th[:, None]
        y = self.y.astype(bool)
        tp = Wc @ (pred & y).T
        fp = Wc @ (pred & ~y).T
        fn = Wc @ (~pred & y).T
        tn = Wc @ (~pred & ~y).T
        with np.errstate(divide="ignore", invalid="ignore"):
            if metric == "f1":
                v = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
            elif metric == "precision":
                v = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
            elif metric == "recall":
                v = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
            elif metric == "mcc":
                den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
                v = np.where(den > 0, (tp * tn - fp * fn) / den, 0.0)
            else:
                raise ValueError(metric)
        return v.mean(1)

    def contrasts(self, per_seed, seal):
        import pandas as pd
        IDX = self._boot_indices()
        n = len(self.y)
        Wc = np.zeros((len(IDX), n), np.int64)
        for b, idx in enumerate(IDX):
            Wc[b] = np.bincount(idx, minlength=n)
        cache = {}

        def dist(m, metric, rule):
            k = (m, metric, "any" if metric == "pr_auc" else rule)
            if k not in cache:
                cache[k] = self._boot_metric(m, metric, rule, IDX, Wc)
            return cache[k]

        ps = per_seed[per_seed.seed != "ensemble"]
        recs = []
        smoke_only = [{"candidate": "OPS_110", "baseline": "FCNN_18", "primary_metric": "pr_auc",
                       "question": "SMOKE ONLY: mechanics check"}] if self.smoke else []
        for c in oc.CONTRASTS + smoke_only:
            a, b = c["candidate"], c["baseline"]
            if a not in self.P or b not in self.P:
                continue
            for metric in oc.CONTRAST_METRICS:
                rules = ["fixed_0.5"] if metric == "pr_auc" else list(oc.THRESHOLDS)
                for rule in rules:
                    ga = ps[(ps.model == a) & (ps.threshold_rule == rule)].set_index("seed")[metric]
                    gb = ps[(ps.model == b) & (ps.threshold_rule == rule)].set_index("seed")[metric]
                    diff_seed = (ga - gb).dropna()
                    da, db = dist(a, metric, rule), dist(b, metric, rule)
                    dd = da - db
                    lo, hi = np.percentile(dd, [2.5, 97.5])
                    verdict = "A better" if lo > 0 else ("A worse" if hi < 0 else "No clear difference")
                    recs.append({"candidate": a, "baseline": b, "question": c["question"], "metric": metric,
                                 "threshold_rule": "threshold-free" if metric == "pr_auc" else rule,
                                 "is_primary": metric == c["primary_metric"] and rule == "fixed_0.5",
                                 "candidate_mean": ga.mean(), "baseline_mean": gb.mean(),
                                 "mean_diff": diff_seed.mean(), "seeds_positive": int((diff_seed > 0).sum()),
                                 "n_seeds": int(len(diff_seed)), "boot_ci95_low": lo, "boot_ci95_high": hi,
                                 "boot_share_A_better": float((dd > 0).mean()), "n_boot": len(IDX),
                                 "verdict": verdict})
        cols = ["candidate", "baseline", "question", "metric", "threshold_rule", "is_primary", "candidate_mean",
                "baseline_mean", "mean_diff", "seeds_positive", "n_seeds", "boot_ci95_low", "boot_ci95_high",
                "boot_share_A_better", "n_boot", "verdict"]
        return pd.DataFrame(recs, columns=cols)

    def per_channel(self, seal):
        import pandas as pd
        cm = self.V["metrics"].classification_metrics
        recs = []
        for m in seal["models"]:
            for ch in sorted(set(self.ch.tolist())):
                msk = self.ch == ch
                ms = [cm(self.y[msk], self.P[m][k][msk], 0.5) for k in range(len(self.P[m]))]
                r = {"model": m, "channel": ch, "n_segments": int(msk.sum()), "n_anomalies": int(self.y[msk].sum()),
                     "rare_channel_warning": bool(self.y[msk].sum() < 10)}
                for k in ("f1", "precision", "recall", "fp", "fn", "pr_auc"):
                    r[f"{k}_mean"] = float(np.nanmean([x[k] for x in ms])) if not all(
                        np.isnan(x[k]) for x in ms) else float("nan")
                recs.append(r)
        return pd.DataFrame(recs)

    def cv_vs_test(self, summ):
        import pandas as pd
        p = self.root / oc.V4_RESULTS_REL / "fixed_threshold_summary.csv"
        if not p.is_file():
            return pd.DataFrame()
        cv = pd.read_csv(p).set_index("config")
        t = summ[summ.threshold_rule == "fixed_0.5"].set_index("model")
        rows = []
        for m in t.index:
            if m not in cv.index:
                continue
            r = {"model": m}
            for k in ("f1", "pr_auc", "mcc", "roc_auc"):
                r[f"cv_{k}"] = cv.loc[m, f"{k}_mean"]
                r[f"test_{k}"] = t.loc[m, f"{k}_mean"]
                r[f"test_minus_cv_{k}"] = r[f"test_{k}"] - r[f"cv_{k}"]
            rows.append(r)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ report
    def write_report(self, seal, summ, con, cvt, n_prior):
        L = [f"# {oc.CAMPAIGN_NAME} - official-test results", ""]
        L += [f"- Evaluated on: **{self.source}**, n = {len(self.y)}, anomalies = {int(self.y.sum())}.",
              f"- Seal: `{seal['seal_id'][:16]}` ({len(seal['runs'])} sealed models; trained on {seal['n_train']} "
              f"official training segments; sealed {seal['sealed_at']}).",
              f"- Evaluation number in this folder: {n_prior + 1} "
              f"({'first evaluation' if n_prior == 0 else 'repeat of the same seal (deterministic)'}).",
              "- Models, contrasts, metrics and thresholds were pre-declared in PROTOCOL.json before the test was read.",
              "- Primary statistic = mean over 5 seeds; interval = paired, label-stratified bootstrap over test "
              f"segments ({self.n_boot} resamples).", ""]
        if self.smoke:
            L += ["> **SMOKE RUN** - pseudo-test made of training rows, 2-epoch models. Numbers are meaningless.", ""]
        L += ["## Test results at threshold 0.5 (mean ± SD over seeds)", "",
              "| Model | Role | F1 | PR-AUC | ROC-AUC | MCC | FP | FN | Seed-ensemble F1 |", "|---|---|---|---|---|---|---|---|---|"]
        for r in summ[summ.threshold_rule == "fixed_0.5"].itertuples():
            L.append(f"| {r.model} | {r.role} | {r.f1_mean:.4f} ± {r.f1_sd_seeds:.4f} | {r.pr_auc_mean:.4f} ± "
                     f"{r.pr_auc_sd_seeds:.4f} | {r.roc_auc_mean:.4f} | {r.mcc_mean:.4f} | {r.fp_mean:.1f} | "
                     f"{r.fn_mean:.1f} | {r.ensemble_f1:.4f} |")
        L += ["", "## Test results at the CV-chosen threshold (θ from V4 out-of-fold predictions)", "",
              "| Model | mean θ | F1 | MCC | FP | FN |", "|---|---|---|---|---|---|"]
        for r in summ[summ.threshold_rule == "cv_oof_theta"].itertuples():
            L.append(f"| {r.model} | {r.mean_threshold:.2f} | {r.f1_mean:.4f} | {r.mcc_mean:.4f} | {r.fp_mean:.1f} | "
                     f"{r.fn_mean:.1f} |")
        L += ["", "## Pre-declared paired contrasts (primary metric, threshold 0.5)", "",
              "| A − B | Metric | Δ mean | 95% bootstrap CI | seeds A>B | Verdict |", "|---|---|---|---|---|---|"]
        for r in con[con.is_primary].itertuples():
            L.append(f"| {r.candidate} − {r.baseline} | {r.metric} | {r.mean_diff:+.4f} | [{r.boot_ci95_low:+.4f}, "
                     f"{r.boot_ci95_high:+.4f}] | {r.seeds_positive}/{r.n_seeds} | {r.verdict} |")
        if len(cvt):
            L += ["", "## Cross-validation (V4) vs official test, threshold 0.5", "",
                  "| Model | CV F1 | Test F1 | Δ | CV PR-AUC | Test PR-AUC | Δ |", "|---|---|---|---|---|---|---|"]
            for r in cvt.itertuples():
                L.append(f"| {r.model} | {r.cv_f1:.4f} | {r.test_f1:.4f} | {r.test_minus_cv_f1:+.4f} | "
                         f"{r.cv_pr_auc:.4f} | {r.test_pr_auc:.4f} | {r.test_minus_cv_pr_auc:+.4f} |")
        L += ["", "Notes: the bootstrap interval reflects test-set sampling only (seeds are averaged), and the test "
              "set is a single partition defined by the benchmark. The full table of contrasts for all metrics and "
              "both threshold rules is in test_paired_contrasts.csv."]
        (self.res / "TEST_SUMMARY.md").write_text("\n".join(L) + "\n")

    def write_latex(self, summ, con):
        t = summ[summ.threshold_rule == "fixed_0.5"]
        L = [r"\begin{tabular}{lcccc}", r"\toprule", r"Model & F1 & PR-AUC & MCC & FP/FN \\", r"\midrule"]
        for r in t.itertuples():
            L.append(f"{r.model.replace('_', chr(92) + '_')} & {r.f1_mean:.3f} $\\pm$ {r.f1_sd_seeds:.3f} & "
                     f"{r.pr_auc_mean:.3f} $\\pm$ {r.pr_auc_sd_seeds:.3f} & {r.mcc_mean:.3f} & "
                     f"{r.fp_mean:.1f}/{r.fn_mean:.1f} \\\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        (self.res / "table_test_results.tex").write_text("\n".join(L) + "\n")
        L = [r"\begin{tabular}{llccc}", r"\toprule", r"Contrast & Metric & $\Delta$ & 95\% CI & Seeds \\", r"\midrule"]
        for r in con[con.is_primary].itertuples():
            nm = f"{r.candidate} -- {r.baseline}".replace("_", "\\_")
            L.append(f"{nm} & {r.metric.replace('_', '-')} & {r.mean_diff:+.3f} & "
                     f"[{r.boot_ci95_low:+.3f}, {r.boot_ci95_high:+.3f}] & {r.seeds_positive}/{r.n_seeds} \\\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        (self.res / "table_test_contrasts.tex").write_text("\n".join(L) + "\n")

    # ------------------------------------------------------------------ driver
    def run(self):
        import pandas as pd
        seal = self.verify_seal()
        n_prior = self.check_log(seal)
        self.load_test(seal)
        self.predict(seal)
        self.res.mkdir(parents=True, exist_ok=True)
        per_seed = self.per_seed(seal)
        summ = self.summary(per_seed, seal)
        con = self.contrasts(per_seed, seal)
        chan = self.per_channel(seal)
        cvt = self.cv_vs_test(summ)
        preds = []
        for m in seal["models"]:
            for k, s in enumerate(seal["seeds"]):
                preds.append(pd.DataFrame({"segment_id": self.ids, "channel": self.ch, "label": self.y, "model": m,
                                           "seed": s, "prob": self.P[m][k], "cv_oof_theta": self.theta[m][k]}))
        for name, df in [("test_metrics_per_seed.csv", per_seed), ("test_summary.csv", summ),
                         ("test_paired_contrasts.csv", con), ("test_per_channel.csv", chan),
                         ("cv_vs_test.csv", cvt), ("test_predictions.csv", pd.concat(preds, ignore_index=True))]:
            self.c4.atomic_csv(self.res / name, df)
        self.write_report(seal, summ, con, cvt, n_prior)
        self.write_latex(summ, con)
        entry = {"seal_id": seal["seal_id"], "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": self.source,
                 "n": int(len(self.y)), "repeat": n_prior > 0, "evaluate_code_sha256":
                 oc.sha256_file(oc.PACKAGE_DIR / "ot_evaluate.py"), "smoke": self.smoke,
                 "outputs": {p.name: oc.sha256_file(p) for p in sorted(self.res.glob("*")) if p.is_file()}}
        with open(self.out / "EVALUATIONS.jsonl", "a") as fh:
            fh.write(json.dumps(entry) + "\n")
        oc.log(f"EVALUATED {len(seal['runs'])} sealed models on {self.source}; results in {self.res}")
        return summ, con


def verify(project_root, out=None, v4_dir=None, smoke=False, test_inputs=False):
    ev = Evaluator(project_root, out, v4_dir, smoke=smoke, test_inputs=test_inputs)
    ok = True

    def chk(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f" ({detail})" if detail else ""))

    try:
        seal = ev.verify_seal()
        chk("seal intact (all sealed models, scalers, calibration unchanged)", True, seal["seal_id"][:16])
    except Exception as exc:  # noqa: BLE001
        chk("seal intact", False, repr(exc))
        return 1
    n_exp = len(seal["models"]) * len(seal["seeds"])
    chk("all pre-declared model/seed runs sealed", len(seal["runs"]) == n_exp, f"{len(seal['runs'])}/{n_exp}")
    worst = max(r["reload_max_abs_diff"] for r in seal["runs"].values())
    chk("checkpoint reload parity", worst <= ev.c4.RELOAD_TOLERANCE, f"max {worst:.1e}")
    chk("official test labels not read before sealing", seal["official_test_labels_read_before_seal"] is False)
    evp = ev.out / "EVALUATIONS.jsonl"
    entries = [json.loads(x) for x in evp.read_text().splitlines() if x.strip()] if evp.exists() else []
    chk("evaluation log present", bool(entries), f"{len(entries)} evaluation(s)")
    chk("all evaluations used this seal", all(e["seal_id"] == seal["seal_id"] for e in entries))
    if entries:
        last = entries[-1]
        exp_n = oc.N_OFFICIAL_TEST if not (smoke or test_inputs) else last["n"]
        chk("evaluated segment count", last["n"] == exp_n, f"n={last['n']}")
        for name, digest in last["outputs"].items():
            p = ev.res / name
            chk(f"output {name} matches logged hash", p.is_file() and oc.sha256_file(p) == digest)
    print("VERIFY PASS" if ok else "VERIFY FAIL")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", default=str(oc.PROJECT_ROOT_DEFAULT))
    ap.add_argument("--out", default=None)
    ap.add_argument("--v4-dir", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--n-boot", type=int, default=oc.N_BOOT_DEFAULT)
    ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args(argv)
    if a.verify:
        return verify(a.project_root, a.out, a.v4_dir, smoke=a.smoke)
    Evaluator(a.project_root, a.out, a.v4_dir, smoke=a.smoke, allow_cpu=a.allow_cpu, n_boot=a.n_boot).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
