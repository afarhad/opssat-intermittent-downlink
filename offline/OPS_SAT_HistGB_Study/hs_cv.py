"""Phase 1: HistGB grid + tree-ensemble family under the V4 nested-CV protocol (training partition only).

  python hs_cv.py                 train every task (resumable), then summarise and lock
  python hs_cv.py --summary-only  rebuild tables and LOCKED_FINAL.json from completed tasks
  python hs_cv.py --smoke         tiny subset of fold 0, 4 configurations, writes to _smoke_test/
  python hs_cv.py --verify        check completeness, V4 alignment, the lock file and the default-HistGB consistency
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import hs_core as hc

SMOKE_CONFIGS = [hc.DEFAULT_NAME, "HGB_F110_lr0.07_it300_L7_m30_bal", "HGB_BAG_F110", "XGBOOST_F110"]


class CV:
    def __init__(self, root=None, out=None, smoke=False, configs=None, test_inputs=False):
        self.root = hc.env_root(root)
        self.ec = hc.attach(self.root)
        import ens_train
        base = Path(out) if out else self.root / hc.RESULTS_REL / "cv"
        self.out = base / "_smoke_test" if smoke else base
        self.smoke = smoke
        self.cfgs = [c for c in hc.all_cv_configs() if (configs or (SMOKE_CONFIGS if smoke else None)) is None
                     or c["name"] in (configs or SMOKE_CONFIGS)]
        self.seeds = [42] if smoke else hc.SEEDS
        hs = self

        class Camp(ens_train.Campaign):
            def _write_manifest(self):
                man = {"protocol_sha256": hc.protocol_sha(), "protocol": hc.protocol_document(), "smoke": hs.smoke,
                       "seeds": hs.seeds, "configs": [c["name"] for c in hs.cfgs], "data_sha256": self.data_hashes,
                       "v4_alignment": self.v4_check, "own_code": hc.own_fingerprint(), "official_test_used": False}
                p = self.out / "RUN_MANIFEST.json"
                if p.exists() and not hs.smoke:
                    old = hc.read_json(p)
                    for k in ("protocol_sha256", "seeds", "data_sha256"):
                        if old.get(k) != man[k]:
                            raise RuntimeError(f"Refusing to mix runs: {k} differs from the existing RUN_MANIFEST.json")
                hc.write_json(p, man)

        self.camp = Camp(self.root, out=self.out, allow_cpu=True, test_inputs=test_inputs,
                         smoke={"n_train": 192, "n_val": 96} if smoke else None)
        self.logf = None

    # ------------------------------------------------------------------ one level
    def feats(self, fit, val, tag, fs):
        xf, xv = self.camp.context(fit, val, tag)
        cols = self.ec.feature_cols(self.camp.V, fs)
        _, _, ht, hv, _ = self.ec.preprocessing(xf, xv, cols)
        return ht, hv

    def family_model(self, kind, seed, rounds=None):
        stn, _ = hc.sota(self.root)
        m = stn.create_tabular(kind, seed, "cpu")
        if rounds is not None:
            if kind == "catboost":
                m.set_params(iterations=int(rounds))
            else:
                m.set_params(n_estimators=int(rounds))
            if kind == "xgboost":
                m.set_params(early_stopping_rounds=None)
        return m

    def fit_level(self, c, fold, inner, seed):
        fit, val, tag = self.camp.level(fold, inner)
        y = self.camp.y
        ht, hv = self.feats(fit, val, tag, c["features"])
        info = {}
        if c["kind"] == "hgb":
            p = hc.make_hgb(c, seed).fit(ht, y[fit]).predict_proba(hv)[:, 1]
        elif c["kind"] == "hgb_bag":
            p = np.mean([hc.make_hgb(c, s).fit(ht, y[fit]).predict_proba(hv)[:, 1] for s in self.seeds], 0)
        elif c["kind"] == "extratrees":
            p = self.family_model("extratrees", seed).fit(ht, y[fit]).predict_proba(hv)[:, 1]
        else:  # early stopping on a stop split inside the training fold, then refit on the whole fold
            sfit, stop = self.camp.stops[(fold, inner)]
            sx, sv = self.feats(sfit, stop, tag + "_stop", c["features"])
            m = self.family_model(c["kind"], seed)
            if c["kind"] == "xgboost":
                m.set_params(early_stopping_rounds=110)
                m.fit(sx, y[sfit], eval_set=[(sv, y[stop])], verbose=False)
                rounds = int(m.best_iteration) + 1
            elif c["kind"] == "lightgbm":
                import lightgbm as lgb
                m.fit(sx, y[sfit], eval_set=[(sv, y[stop])], callbacks=[lgb.early_stopping(90, verbose=False)])
                rounds = int(m.best_iteration_ or m.n_estimators)
            else:
                m.fit(sx, y[sfit], eval_set=(sv, y[stop]), early_stopping_rounds=125, verbose=False)
                rounds = int(m.get_best_iteration()) + 1
            info["rounds"] = rounds
            p = self.family_model(c["kind"], seed, rounds).fit(ht, y[fit]).predict_proba(hv)[:, 1]
        return np.asarray(p, float), val, info

    # ------------------------------------------------------------------ tasks
    def tasks(self):
        out = []
        for c in self.cfgs:
            seeds = [None] if c["kind"] in ("hgb", "hgb_bag") else self.seeds
            for k in (self.camp.fold_filter or range(len(self.camp.outer))):
                for s in seeds:
                    out.append((c, k, s))
        return out

    def task_dir(self, c, k, s):
        return self.out / "runs" / c["name"] / f"fold{k}" / ("det" if s is None else f"seed{s}")

    def fingerprint(self, c, k, s):
        tr, va = self.camp.outer[k]
        return hc.sha256_text(hc.json.dumps({"cfg": c, "fold": k, "seed": s, "train": self.camp.c4.index_hash(tr),
                                             "val": self.camp.c4.index_hash(va), "protocol": hc.protocol_sha()},
                                            sort_keys=True, default=str))

    def run_task(self, c, k, s):
        d = self.task_dir(c, k, s)
        fpr = self.fingerprint(c, k, s)
        done = d / "DONE.json"
        if done.is_file():
            j = hc.read_json(done)
            if j.get("fingerprint") == fpr and (d / "pred.npz").is_file() and hc.sha256_file(d / "pred.npz") == j["sha"]:
                return "skip"
        if d.exists():
            st = self.out / "stale" / f"{c['name']}_fold{k}_{s}_{int(time.time())}"
            st.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(d), str(st))
        d.mkdir(parents=True)
        t0 = time.perf_counter()
        seed = 42 if s is None else s
        po, vo, info = self.fit_level(c, k, None, seed)
        irows, iprobs, rounds = [], [], [info.get("rounds")]
        for j in range(len(self.camp.inner[k])):
            pi, vi, ii = self.fit_level(c, k, j, seed + 100 * (j + 1))
            irows.append(vi)
            iprobs.append(pi)
            rounds.append(ii.get("rounds"))
        y = self.camp.y
        np.savez(d / "pred.npz", outer_rows=vo, outer_probs=po, outer_labels=y[vo],
                 inner_rows=np.concatenate(irows), inner_probs=np.concatenate(iprobs),
                 inner_labels=y[np.concatenate(irows)])
        hc.write_json(d / "DONE.json", {"fingerprint": fpr, "sha": hc.sha256_file(d / "pred.npz"),
                                        "seconds": time.perf_counter() - t0, "rounds": rounds})
        return f"{time.perf_counter() - t0:.1f}s"

    def run(self):
        self.camp.setup()
        self.logf = self.out / "training.log"
        T = self.tasks()
        hc.log(f"Phase 1 CV | {len(self.cfgs)} configurations | {len(T)} tasks | official test not used", self.logf)
        t0 = time.time()
        for i, (c, k, s) in enumerate(T, 1):
            r = self.run_task(c, k, s)
            if r == "skip":
                hc.log(f"SKIP (verified complete) {c['name']} fold{k} {s}", self.logf)
            elif i % 10 == 0 or i == len(T) or self.smoke:
                eta = (time.time() - t0) / i * (len(T) - i) / 3600
                hc.log(f"DONE {c['name']} fold{k} {s} | {r} | {i}/{len(T)} | ETA {eta:.2f} h", self.logf)
        return Summary(self).run()


def rank_for_lock(fm):
    """Pre-declared lock rule: grid + HGB_BAG_F110 ranked by mean outer-fold F1 at nested θ;
    ties -> the default configuration, then smaller max_iter x max_leaf_nodes, then F110, then grid order."""
    cands = hc.hgb_grid() + [hc.BAG]
    f = fm[fm.rule == "nested_theta"].groupby("model").f1.mean()
    rows = [{"model": c["name"], "cv_f1_nested": f[c["name"]], "notdef": c["name"] != hc.DEFAULT_NAME,
             "size": c["max_iter"] * c["max_leaf_nodes"], "not_f110": c["features"] != "F110", "order": i}
            for i, c in enumerate(cands) if c["name"] in f.index]
    return pd.DataFrame(rows).sort_values(["cv_f1_nested", "notdef", "size", "not_f110", "order"],
                                          ascending=[False, True, True, True, True])


class Summary:
    def __init__(self, cv):
        self.cv = cv
        self.out = cv.out
        self.grid = np.asarray(cv.camp.c4.THRESHOLD_GRID, float)

    def per_run(self):
        recs, oof = [], {}
        for c, k, s in self.cv.tasks():
            d = self.cv.task_dir(c, k, s)
            if not (d / "DONE.json").is_file():
                continue
            z = np.load(d / "pred.npz")
            th, inner_f1 = hc.fast_select(z["inner_labels"], z["inner_probs"], self.grid)
            for rule, t in (("nested_theta", th), ("fixed_0.5", 0.5)):
                recs.append({"model": c["name"], "kind": c["kind"], "fold": k, "seed": s, "rule": rule,
                             "inner_f1": inner_f1, **hc.metrics(z["outer_labels"], z["outer_probs"], t)})
            oof.setdefault(c["name"], []).append((z["outer_rows"], z["outer_probs"], z["outer_labels"], k, s))
        return pd.DataFrame(recs), oof

    def selected(self, pr):
        """HGB_SELECTED: per fold, the grid configuration with the best inner-OOF F1 (ties -> default, smaller)."""
        g = pr[(pr.kind == "hgb") & (pr.rule == "nested_theta")]
        cfg = {c["name"]: c for c in hc.hgb_grid()}
        rows, choice = [], []
        for k, d in g.groupby("fold"):
            d = d.assign(size=[cfg[m]["max_iter"] * cfg[m]["max_leaf_nodes"] for m in d.model],
                         notdef=[m != hc.DEFAULT_NAME for m in d.model])
            best = d.sort_values(["inner_f1", "notdef", "size"], ascending=[False, True, True]).iloc[0]
            choice.append({"fold": k, "chosen": best.model, "inner_f1": best.inner_f1, "theta": best.threshold})
            rows.append({**best.drop(["size", "notdef"]).to_dict(), "model": "HGB_SELECTED", "kind": "selected"})
        return pd.DataFrame(rows), pd.DataFrame(choice)

    def fold_means(self, pr):
        return pr.groupby(["model", "rule", "fold"], sort=False)[["f1", "precision", "recall", "mcc", "pr_auc", "fp",
                                                                 "fn"]].mean().reset_index()

    def baselines(self):
        root = self.cv.root
        out = []
        v4 = root / hc.V4_RESULTS_REL / "per_fold_seed_metrics.csv"
        if v4.is_file() and not self.cv.smoke:
            v = pd.read_csv(v4)
            for b in ("OPS_raw", "OPS_110", "FCNN_18", "FCNN_110", "HistGB_110"):
                d = v[v.config == b].groupby("fold")
                f5 = d[["f1", "mcc", "pr_auc", "precision", "recall", "fp", "fn"]].mean()
                fn_ = d[["nested_f1", "nested_mcc", "pr_auc", "nested_precision", "nested_recall", "nested_fp",
                         "nested_fn"]].mean()
                fn_.columns = ["f1", "mcc", "pr_auc", "precision", "recall", "fp", "fn"]
                for rule, t in (("fixed_0.5", f5), ("nested_theta", fn_)):
                    out += [{"model": b, "rule": rule, "fold": k, **r.to_dict()} for k, r in t.iterrows()]
        ens = root / hc.ENS_RESULTS_REL / "per_run_metrics.csv"
        if ens.is_file() and not self.cv.smoke:
            e = pd.read_csv(ens)
            for m, lab in (("MLP_F110_D3", "MLP_F110_D3 (user's MLP)"), ("ENS_F110_D3_H450", "ENS_F110_D3_H450")):
                for rule in ("fixed_0.5", "nested_theta"):
                    d = e[(e.model == m) & (e.rule == rule)].groupby("fold")[["f1", "mcc", "pr_auc", "precision",
                                                                             "recall", "fp", "fn"]].mean()
                    out += [{"model": lab, "rule": rule, "fold": k, **r.to_dict()} for k, r in d.iterrows()]
        return pd.DataFrame(out)

    @staticmethod
    def contrast(fm, a, b, rule, metric):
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

    def lock(self, fm, oof):
        cands = hc.hgb_grid() + [hc.BAG]
        r = rank_for_lock(fm)
        f = fm[fm.rule == "nested_theta"].groupby("model").f1.mean()
        best = r.iloc[0].model
        cfg = next(c for c in cands if c["name"] == best)
        parts = oof[best]
        y = np.concatenate([p[2] for p in parts])
        p = np.concatenate([p[1] for p in parts])
        th, f1 = hc.fast_select(y, p, self.grid)
        rounds = {}
        for fam in hc.FAMILY:
            rr = []
            for c, k, s in self.cv.tasks():
                if c["name"] == fam["name"]:
                    dj = self.cv.task_dir(c, k, s) / "DONE.json"
                    if dj.is_file() and hc.read_json(dj)["rounds"][0] is not None:
                        rr.append(hc.read_json(dj)["rounds"][0])
            rounds[fam["name"]] = int(np.median(rr)) if rr else None
        fam_theta = {}
        for fam in hc.FAMILY:
            if fam["name"] in oof:
                per = {}
                for rows_, probs_, labels_, k_, s_ in oof[fam["name"]]:
                    per.setdefault(k_, []).append((rows_, probs_, labels_))
                yy = np.concatenate([v[0][2] for v in per.values()])
                pp = np.concatenate([np.mean([q[1] for q in v], 0) for v in per.values()])
                fam_theta[fam["name"]] = hc.fast_select(yy, pp, self.grid)[0]
        lock = {"locked_config": cfg, "family_theta_pooled_oof": fam_theta, "cv_mean_f1_nested": float(r.iloc[0].cv_f1_nested),
                "theta_pooled_oof": th, "pooled_oof_f1_at_theta": f1, "family_refit_rounds": rounds,
                "default_cv_mean_f1_nested": float(f.get(hc.DEFAULT_NAME, np.nan)),
                "rule": hc.protocol_document()["lock_rule"], "protocol_sha256": hc.protocol_sha(),
                "ranking_top10": r.head(10)[["model", "cv_f1_nested"]].to_dict("records"),
                "locked_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "official_test_used": False}
        hc.write_json(self.out / "LOCKED_FINAL.json", lock)
        return lock

    def consistency(self, pr):
        """The default grid configuration is exactly V4 HistGB_110 (same features, folds and settings)."""
        v4 = self.cv.root / hc.V4_RESULTS_REL / "per_fold_seed_metrics.csv"
        if self.cv.smoke or not v4.is_file():
            return {"status": "skipped"}
        v = pd.read_csv(v4)
        a = pr[(pr.model == hc.DEFAULT_NAME) & (pr.rule == "fixed_0.5")].set_index("fold").f1
        b = v[(v.config == "HistGB_110")].groupby("fold").f1.mean()
        diff = float((a - b).abs().max())
        return {"status": "PASS" if diff < 1e-9 else "FAIL", "max_abs_diff_f1": diff}

    def run(self):
        pr, oof = self.per_run()
        if pr.empty:
            raise RuntimeError("No completed tasks")
        sel, choice = self.selected(pr)
        prs = pd.concat([pr, sel], ignore_index=True)
        fm = pd.concat([self.fold_means(prs), self.baselines()], ignore_index=True)
        summ = fm.groupby(["model", "rule"], sort=False).agg(
            f1_mean=("f1", "mean"), f1_sd_folds=("f1", "std"), precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"), mcc_mean=("mcc", "mean"), pr_auc_mean=("pr_auc", "mean"),
            fp_mean=("fp", "mean"), fn_mean=("fn", "mean"), folds=("fold", "count")).reset_index()
        lock = self.lock(fm, oof)
        locked = lock["locked_config"]["name"]
        cands = [locked, "HGB_SELECTED", hc.DEFAULT_NAME, "HGB_BAG_F110"] + [f["name"] for f in hc.FAMILY]
        if self.cv.smoke:
            cands = [locked, "HGB_SELECTED"]
            bases = [hc.DEFAULT_NAME]
        else:
            bases = ["OPS_raw", "OPS_110", "FCNN_18", "FCNN_110", "MLP_F110_D3 (user's MLP)", "ENS_F110_D3_H450"]
        con = []
        for a in dict.fromkeys(cands):
            for b in bases:
                if a == b:
                    continue
                for rule in ("fixed_0.5", "nested_theta"):
                    for met in ("f1", "pr_auc", "mcc"):
                        if met == "pr_auc" and rule == "nested_theta":
                            continue
                        r = self.contrast(fm, a, b, rule, met)
                        if r:
                            con.append(r)
        con = pd.DataFrame(con, columns=["candidate", "baseline", "rule", "metric", "candidate_mean", "baseline_mean",
                                         "mean_diff", "ci95_low", "ci95_high", "folds_better", "n_folds", "verdict"])
        cons = self.consistency(pr)
        prs.to_csv(self.out / "per_run_metrics.csv", index=False)
        fm.to_csv(self.out / "fold_means.csv", index=False)
        summ.to_csv(self.out / "summary.csv", index=False)
        con.to_csv(self.out / "paired_contrasts.csv", index=False)
        choice.to_csv(self.out / "hgb_selected_choices.csv", index=False)
        hc.write_json(self.out / "consistency_with_v4.json", cons)
        self.report(summ, con, lock, choice, cons)
        hc.log(f"Summary written. Locked for phase 2: {locked} (CV F1 nested {lock['cv_mean_f1_nested']:.4f}, "
               f"θ {lock['theta_pooled_oof']:.2f})", self.cv.logf)
        return lock

    def report(self, summ, con, lock, choice, cons):
        f = lambda v: "—" if pd.isna(v) else f"{v:.4f}"  # noqa: E731
        s = summ.set_index(["model", "rule"])
        top = summ[(summ.rule == "nested_theta")].sort_values("f1_mean", ascending=False)
        L = ["# HistGB study, phase 1 (V4 nested CV, training partition only)", "",
             f"- Configurations: {len(self.cv.cfgs)}; seeds {self.cv.seeds}; official test not used.",
             f"- Default grid configuration vs V4 HistGB_110: {cons}.",
             f"- **Locked for phase 2:** `{lock['locked_config']['name']}` (mean CV F1 at nested θ "
             f"{lock['cv_mean_f1_nested']:.4f}; default {lock['default_cv_mean_f1_nested']:.4f}); final θ = "
             f"{lock['theta_pooled_oof']:.2f} from pooled OOF.", "",
             "## Top 15 models by CV F1 at nested θ (mean over folds)", "",
             "| Model | F1 nested θ | SD | F1 θ 0.5 | PR-AUC | MCC |", "|---|---|---|---|---|---|"]
        for r in top.head(15).itertuples():
            f5 = s.loc[(r.model, "fixed_0.5"), "f1_mean"] if (r.model, "fixed_0.5") in s.index else np.nan
            L.append(f"| {r.model} | **{f(r.f1_mean)}** | {f(r.f1_sd_folds)} | {f(f5)} | {f(r.pr_auc_mean)} | "
                     f"{f(r.mcc_mean)} |")
        L += ["", "## Paired contrasts (fold = paired unit, 95% t-interval)", "",
              "| A − B | Rule | Metric | Δ | 95% CI | Folds A better | Verdict |", "|---|---|---|---|---|---|---|"]
        for r in con[con.metric == "f1"].itertuples():
            L.append(f"| {r.candidate} − {r.baseline} | {r.rule} | {r.metric} | {r.mean_diff:+.4f} | "
                     f"[{r.ci95_low:+.4f}, {r.ci95_high:+.4f}] | {r.folds_better}/{r.n_folds} | {r.verdict} |")
        L += ["", "## HGB_SELECTED choices", ""] + [f"- fold {r.fold}: {r.chosen} (inner F1 {r.inner_f1:.4f})"
                                                    for r in choice.itertuples()]
        L += ["", "HGB_SELECTED is the honest CV estimate of a tuned HistGB. The locked configuration's own CV mean is "
                  "optimistic (it was chosen as the best of 145); phase 2 tests it once on the official test."]
        (self.out / "CV_SUMMARY.md").write_text("\n".join(L) + "\n")


def verify(root=None, out=None, smoke=False):
    cv = CV(root, out, smoke)
    cv.camp.setup()
    ok = True

    def chk(n, c, d=""):
        nonlocal ok
        ok &= bool(c)
        print(f"{'OK  ' if c else 'FAIL'} {n}" + (f" ({d})" if d else ""))

    T = cv.tasks()
    done = sum((cv.task_dir(c, k, s) / "DONE.json").is_file() for c, k, s in T)
    chk("all tasks complete", done == len(T), f"{done}/{len(T)}")
    chk("official test not used", hc.read_json(cv.out / "RUN_MANIFEST.json")["official_test_used"] is False)
    chk("V4 fold alignment", smoke or "identical" in str(cv.camp.v4_check.get("fold_check")), cv.camp.v4_check.get("fold_check"))
    lk = cv.out / "LOCKED_FINAL.json"
    chk("LOCKED_FINAL.json written", lk.is_file())
    if lk.is_file():
        chk("lock uses current protocol", hc.read_json(lk)["protocol_sha256"] == hc.protocol_sha())
    if not smoke:
        cons = hc.read_json(cv.out / "consistency_with_v4.json")
        chk("default HistGB reproduces V4 HistGB_110", cons.get("status") == "PASS", str(cons))
    for nm in ("summary.csv", "paired_contrasts.csv", "CV_SUMMARY.md"):
        chk(f"output {nm}", (cv.out / nm).is_file())
    print("VERIFY " + ("PASS" if ok else "FAIL"))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root")
    ap.add_argument("--out")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--configs", nargs="*")
    a = ap.parse_args(argv)
    if a.verify:
        return 0 if verify(a.project_root, a.out, a.smoke) else 1
    cv = CV(a.project_root, a.out, a.smoke, a.configs)
    if a.summary_only:
        cv.camp.setup()
        cv.logf = cv.out / "training.log"
        Summary(cv).run()
    else:
        cv.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
