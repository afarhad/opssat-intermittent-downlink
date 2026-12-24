#!/usr/bin/env python3
"""Build every ensemble from the saved component predictions and write all ablation tables.

Reads only runs/*/fold*/seed*/{outer_pred,inner_oof}.npz of this campaign and the
V4 per_fold_seed_metrics.csv (for the paired FCNN / OpsSatNet / HistGB comparison).

Threshold rules (applied per outer fold and seed):
  fixed_0.5           0.5
  original_theta      0.38876 (the original SOTA threshold)
  nested_theta        F1-max theta on the inner out-of-fold predictions (V4 grid 0.05-0.95)
  nested_alpha_theta  ensemble weight alpha (0..1, step 0.1) and theta chosen jointly on inner OOF
Nested selection:
  ENS_SELECTED        among all 64 ensembles, the one (with its nested theta) that has the best
                      inner-OOF F1 is applied to the outer fold
  ENS_SELECTED_F110   same, restricted to the 16 F110 ensembles
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import ens_core as ec

RULES = ["fixed_0.5", "original_theta", "nested_theta", "nested_alpha_theta"]
METRICS = ["f1", "precision", "recall", "mcc", "pr_auc", "roc_auc", "specificity", "fp", "fn", "tp", "tn"]
LOWER_BETTER = {"fp", "fn"}


# ------------------------------------------------------------------ fast nested threshold (same rule as V4)
def fast_select(y, p, grid):
    """F1-max threshold over grid; ties -> smallest |theta-0.5|, then smaller theta (V4 select_threshold)."""
    y = np.asarray(y).astype(bool)
    g = np.asarray(grid, float)
    pred = np.asarray(p)[None, :] >= g[:, None]
    tp = (pred & y).sum(1)
    fp = (pred & ~y).sum(1)
    fn = (~pred & y).sum(1)
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    best = f1.max()
    ties = [float(t) for t, s in zip(g, f1) if np.isclose(s, best, rtol=0, atol=1e-12)]
    theta = sorted(ties, key=lambda t: (abs(t - 0.5), t))[0]
    return theta, float(best)


class Summary:
    def __init__(self, project_root, out=None, v4_dir=None):
        self.V = ec.attach_v4(v4_dir)
        self.c4 = self.V["common"]
        self.cm = self.V["metrics"].classification_metrics
        self.root = Path(project_root).resolve()
        self.out = Path(out).resolve() if out else self.root / ec.RESULTS_REL
        self.grid = self.c4.THRESHOLD_GRID
        self.man = json.loads((self.out / "RUN_MANIFEST.json").read_text())
        self.smoke = bool(self.man.get("smoke"))

    # ------------------------------------------------------------------ load
    def load(self):
        self.outer, self.inner = {}, {}
        for done in sorted((self.out / "runs").glob("*/fold*/seed*/DONE.json")):
            d = done.parent
            cfg, fold, seed = d.parts[-3], int(d.parts[-2][4:]), int(d.parts[-1][4:])
            with np.load(d / "outer_pred.npz") as z:
                self.outer[(cfg, fold, seed)] = (z["rows"], z["labels"], z["probs"])
            with np.load(d / "inner_oof.npz") as z:
                self.inner[(cfg, fold, seed)] = (z["rows"], z["labels"], z["probs"])
        if not self.outer:
            raise RuntimeError("No completed runs found")
        self.folds = sorted({k[1] for k in self.outer})
        self.seeds = sorted({k[2] for k in self.outer})
        self.cfgs = sorted({k[0] for k in self.outer})
        self.records = [json.loads((p.parent / "record.json").read_text())
                        for p in (self.out / "runs").glob("*/fold*/seed*/DONE.json")]

    def have(self, cfg):
        return all((cfg, f, s) in self.outer for f in self.folds for s in self.seeds)

    def pair(self, mlp, hgb, fold, seed):
        ro, yo, po_m = self.outer[(mlp, fold, seed)]
        ro2, _, po_h = self.outer[(hgb, fold, seed)]
        ri, yi, pi_m = self.inner[(mlp, fold, seed)]
        ri2, _, pi_h = self.inner[(hgb, fold, seed)]
        if not (np.array_equal(ro, ro2) and np.array_equal(ri, ri2)):
            raise RuntimeError(f"Row mismatch between {mlp} and {hgb} (fold {fold}, seed {seed})")
        return yo, po_m, po_h, yi, pi_m, pi_h

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, name, meta, yo, po, yi, pi, fold, seed, alpha_parts=None):
        rows = []
        th_nested, inner_f1 = fast_select(yi, pi, self.grid)
        for rule, th in (("fixed_0.5", 0.5), ("original_theta", ec.THETA_ORIGINAL), ("nested_theta", th_nested)):
            rows.append({"model": name, **meta, "rule": rule, "fold": fold, "seed": seed, "theta": th,
                         "alpha": meta.get("alpha"), "inner_f1": inner_f1 if rule == "nested_theta" else None,
                         **{k: v for k, v in self.cm(yo, po, th).items() if k in METRICS}})
        if alpha_parts is not None:
            po_m, po_h, pi_m, pi_h = alpha_parts
            best = None
            for a in ec.ALPHA_GRID:
                t, f = fast_select(yi, a * pi_m + (1 - a) * pi_h, self.grid)
                key = (f, -abs(a - ec.ALPHA_ORIGINAL), -abs(t - 0.5))
                if best is None or key > best[0]:
                    best = (key, a, t, f)
            _, a, t, f = best
            rows.append({"model": name, **meta, "rule": "nested_alpha_theta", "fold": fold, "seed": seed, "theta": t,
                         "alpha": a, "inner_f1": f,
                         **{k: v for k, v in self.cm(yo, a * po_m + (1 - a) * po_h, t).items() if k in METRICS}})
        return rows, (th_nested, inner_f1)

    def run_all(self):
        recs, self.choice_pool = [], {}
        for c in [x for x in ec.all_configs() if self.have(x["name"])]:
            meta = {"family": c["kind"].upper(), "features": c["features"], "depth": c.get("depth"),
                    "trees": c.get("trees")}
            for f in self.folds:
                for s in self.seeds:
                    ro, yo, po = self.outer[(c["name"], f, s)]
                    ri, yi, pi = self.inner[(c["name"], f, s)]
                    r, _ = self.evaluate(c["name"], meta, yo, po, yi, pi, f, s)
                    recs += r
        for fs in ec.FEATURE_SETS:
            for d in ec.DEPTHS:
                for t in ec.TREES:
                    mlp, hgb = f"MLP_{fs}_{d}", f"HGB_{fs}_H{t}"
                    if not (self.have(mlp) and self.have(hgb)):
                        continue
                    name = ec.ens_name(fs, d, t)
                    meta = {"family": "ENS", "features": fs, "depth": d, "trees": t, "alpha": ec.ALPHA_ORIGINAL}
                    for f in self.folds:
                        for s in self.seeds:
                            yo, po_m, po_h, yi, pi_m, pi_h = self.pair(mlp, hgb, f, s)
                            po, pi = 0.5 * po_m + 0.5 * po_h, 0.5 * pi_m + 0.5 * pi_h
                            r, (th, inf1) = self.evaluate(name, meta, yo, po, yi, pi, f, s,
                                                          alpha_parts=(po_m, po_h, pi_m, pi_h))
                            recs += r
                            self.choice_pool[(name, f, s)] = (inf1, th, yo, po, meta)
        self.per_run = pd.DataFrame(recs)
        self.nested_selection()

    def nested_selection(self):
        recs, choices = [], []
        n_params = {d: i for i, d in enumerate(ec.DEPTHS)}
        for label, filt in (("ENS_SELECTED", lambda m: True), ("ENS_SELECTED_F110", lambda m: m["features"] == "F110")):
            for f in self.folds:
                for s in self.seeds:
                    cands = [(k[0], v) for k, v in self.choice_pool.items() if k[1] == f and k[2] == s and filt(v[4])]
                    if not cands:
                        continue
                    # best inner F1; ties -> proposed, then smaller model (depth, trees)
                    cands.sort(key=lambda kv: (-kv[1][0], kv[0] != ec.PROPOSED_NAME,
                                               n_params[kv[1][4]["depth"]], kv[1][4]["trees"]))
                    name, (inf1, th, yo, po, meta) = cands[0]
                    choices.append({"selector": label, "fold": f, "seed": s, "chosen": name, "theta": th,
                                    "inner_f1": inf1})
                    # one summary row per selector: the per-run choice goes in "chosen", not in the grouping keys
                    recs.append({"model": label, "family": "SELECTED",
                                 "features": "F110" if label.endswith("F110") else "any",
                                 "depth": "nested", "trees": np.nan, "chosen": name,
                                 "rule": "nested_theta", "fold": f,
                                 "seed": s, "theta": th, "alpha": 0.5, "inner_f1": inf1,
                                 **{k: v for k, v in self.cm(yo, po, th).items() if k in METRICS}})
        if recs:
            self.per_run = pd.concat([self.per_run, pd.DataFrame(recs)], ignore_index=True)
        self.choices = pd.DataFrame(choices)

    # ------------------------------------------------------------------ summaries
    def summary(self):
        g = self.per_run.groupby(["model", "family", "features", "depth", "trees", "rule"], dropna=False, sort=False)
        rows = []
        for key, d in g:
            r = dict(zip(["model", "family", "features", "depth", "trees", "rule"], key))
            r["runs"] = len(d)
            r["theta_mean"] = d.theta.mean()
            r["alpha_mean"] = d.alpha.mean() if d.alpha.notna().any() else None
            fm = d.groupby("fold")
            for k in ["f1", "precision", "recall", "mcc", "pr_auc", "roc_auc", "fp", "fn"]:
                r[f"{k}_mean"] = d[k].mean()
                r[f"{k}_sd_folds"] = fm[k].mean().std(ddof=1) if d.fold.nunique() > 1 else np.nan
                r[f"{k}_sd_seeds"] = d.groupby("seed")[k].mean().std(ddof=1) if d.seed.nunique() > 1 else np.nan
            rows.append(r)
        self.summ = pd.DataFrame(rows)
        return self.summ

    def v4_runs(self):
        p = self.root / ec.V4_RESULTS_REL / "per_fold_seed_metrics.csv"
        if not p.is_file() or self.smoke:
            return pd.DataFrame()
        v4 = pd.read_csv(p)
        out = []
        for _, r in v4.iterrows():
            base = {"model": r.config, "family": "V4_" + r.kind.upper(), "fold": r.fold, "seed": r.seed}
            out.append({**base, "rule": "fixed_0.5", **{k: r[k] for k in ("f1", "precision", "recall", "mcc",
                                                                           "pr_auc", "roc_auc", "fp", "fn")}})
            out.append({**base, "rule": "nested_theta", "f1": r.nested_f1, "precision": r.nested_precision,
                        "recall": r.nested_recall, "mcc": r.nested_mcc, "pr_auc": r.pr_auc, "roc_auc": r.roc_auc,
                        "fp": r.nested_fp, "fn": r.nested_fn})
        return pd.DataFrame(out)

    def contrast(self, data, a, b, rule_a, rule_b, metric):
        da = data[(data.model == a) & (data.rule == rule_a)]
        db = data[(data.model == b) & (data.rule == rule_b)]
        if da.empty or db.empty:
            return None
        ma = da.groupby("fold")[metric].mean()
        mb = db.groupby("fold")[metric].mean()
        common = ma.index.intersection(mb.index)
        if len(common) == 0:
            return None
        d = (ma[common] - mb[common]).to_numpy(float)
        n = len(d)
        mean = float(d.mean())
        if n > 1:
            from scipy import stats
            sd = float(d.std(ddof=1))
            half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
        else:
            sd, half = np.nan, np.nan
        lo, hi = mean - half, mean + half
        good = (hi < 0) if metric in LOWER_BETTER else (lo > 0)
        bad = (lo > 0) if metric in LOWER_BETTER else (hi < 0)
        return {"candidate": a, "baseline": b, "rule_candidate": rule_a, "rule_baseline": rule_b, "metric": metric,
                "n_folds": n, "candidate_mean": float(ma[common].mean()), "baseline_mean": float(mb[common].mean()),
                "mean_diff": mean, "sd_over_folds": sd, "ci95_low": lo, "ci95_high": hi,
                "folds_better": int((d < 0).sum() if metric in LOWER_BETTER else (d > 0).sum()),
                "verdict": "A better" if good else ("A worse" if bad else "No clear difference"),
                "per_fold_diff": json.dumps([round(x, 6) for x in d])}

    def contrasts(self):
        P = ec.PROPOSED_NAME
        allrun = pd.concat([self.per_run, self.v4_runs()], ignore_index=True)
        rows = []

        def add(group, a, b, rules, metrics):
            for ra, rb in rules:
                for m in metrics:
                    c = self.contrast(allrun, a, b, ra, rb, m)
                    if c:
                        rows.append({"group": group, **c})
        same = [("fixed_0.5", "fixed_0.5"), ("nested_theta", "nested_theta")]
        core = ["f1", "pr_auc", "mcc", "precision", "recall", "fp", "fn"]
        for base in ["FCNN_110", "FCNN_18", "OPS_110", "OPS_raw", "OPS_110_noBoth", "HistGB_110"]:
            add("A. proposed vs V4 baselines", P, base, same, core)
            add("A2. nested-selected ensemble vs V4 baselines", "ENS_SELECTED", base, [("nested_theta", "nested_theta")],
                ["f1", "pr_auc", "mcc"])
        for comp in ["MLP_F110_D3", "HGB_F110_H450"]:
            add("B. proposed vs its own components", P, comp, same, core)
        for fs in ["F18", "F27", "F101"]:
            add("C. feature ablation (ensemble)", P, ec.ens_name(fs, "D3", 450), same, core)
            add("C2. feature ablation (MLP alone)", "MLP_F110_D3", f"MLP_{fs}_D3", same, ["f1", "pr_auc", "mcc"])
            add("C3. feature ablation (HistGB alone)", "HGB_F110_H450", f"HGB_{fs}_H450", same, ["f1", "pr_auc", "mcc"])
        for d in ["D1", "D2", "D4"]:
            add("D. MLP depth (ensemble)", ec.ens_name("F110", d, 450), P, same, ["f1", "pr_auc", "mcc"])
            add("D2. MLP depth (MLP alone)", f"MLP_F110_{d}", "MLP_F110_D3", same, ["f1", "pr_auc", "mcc"])
        for t in [100, 250, 650]:
            add("E. HistGB trees (ensemble)", ec.ens_name("F110", "D3", t), P, same, ["f1", "pr_auc", "mcc"])
            add("E2. HistGB trees (HistGB alone)", f"HGB_F110_H{t}", "HGB_F110_H450", same, ["f1", "pr_auc", "mcc"])
        add("F. threshold rule (proposed)", P, P, [("nested_theta", "fixed_0.5"), ("original_theta", "fixed_0.5"),
                                                   ("nested_alpha_theta", "nested_theta")], ["f1", "mcc", "fp", "fn"])
        add("G. tuned vs fixed architecture", "ENS_SELECTED", P, [("nested_theta", "nested_theta")], ["f1", "pr_auc"])
        self.con = pd.DataFrame(rows)
        return self.con

    def grid_table(self):
        e = self.summ[(self.summ.family == "ENS")]
        out = []
        for rule in ["fixed_0.5", "nested_theta"]:
            for _, r in e[e.rule == rule].iterrows():
                out.append({"rule": rule, "features": r.features, "depth": r.depth, "trees": int(r.trees),
                            "f1_mean": r.f1_mean, "f1_sd_folds": r.f1_sd_folds, "pr_auc_mean": r.pr_auc_mean,
                            "mcc_mean": r.mcc_mean, "fp_mean": r.fp_mean, "fn_mean": r.fn_mean})
        self.grid_df = pd.DataFrame(out)
        return self.grid_df

    def theta_sweep(self):
        grid = [round(x, 2) for x in np.arange(0.05, 0.951, 0.05)]
        models = {ec.PROPOSED_NAME: ("MLP_F110_D3", "HGB_F110_H450"), "MLP_F110_D3": ("MLP_F110_D3", None),
                  "HGB_F110_H450": ("HGB_F110_H450", None), ec.ens_name("F18", "D3", 450): ("MLP_F18_D3", "HGB_F18_H450")}
        out = []
        for name, (a, b) in models.items():
            if not self.have(a) or (b and not self.have(b)):
                continue
            for s in self.seeds:
                ys, ps = [], []
                for f in self.folds:
                    _, y, pa = self.outer[(a, f, s)]
                    p = pa if b is None else 0.5 * pa + 0.5 * self.outer[(b, f, s)][2]
                    ys.append(y)
                    ps.append(p)
                y, p = np.concatenate(ys), np.concatenate(ps)
                for t in grid:
                    m = self.cm(y, p, t)
                    out.append({"model": name, "seed": s, "theta": t, **{k: m[k] for k in ("f1", "precision", "recall",
                                                                                         "mcc", "fp", "fn")}})
        self.sweep = pd.DataFrame(out)
        return self.sweep

    def consistency(self):
        """HGB_F110_H450 uses the same features, folds and HistGB settings as V4 HistGB_110: results must match."""
        v4 = self.v4_runs()
        if v4.empty or not self.have("HGB_F110_H450"):
            return {"status": "skipped"}
        a = self.per_run[(self.per_run.model == "HGB_F110_H450") & (self.per_run.rule == "fixed_0.5")]
        b = v4[(v4.model == "HistGB_110") & (v4.rule == "fixed_0.5")]
        m = a.merge(b, on=["fold", "seed"], suffixes=("", "_v4"))
        diff = float(max((m.f1 - m.f1_v4).abs().max(), (m.pr_auc - m.pr_auc_v4).abs().max()))
        return {"status": "PASS" if diff < 1e-9 else "DIFFERENT", "max_abs_diff_f1_prauc": diff, "n": int(len(m))}

    # ------------------------------------------------------------------ report
    def write(self):
        self.c4.atomic_csv(self.out / "per_run_metrics.csv", self.per_run)
        self.c4.atomic_csv(self.out / "summary.csv", self.summ)
        self.c4.atomic_csv(self.out / "paired_contrasts.csv", self.con)
        self.c4.atomic_csv(self.out / "ensemble_grid.csv", self.grid_df)
        self.c4.atomic_csv(self.out / "theta_sweep_oof.csv", self.sweep)
        self.c4.atomic_csv(self.out / "nested_selection_choices.csv", self.choices)
        comp = pd.DataFrame(self.records)
        if not comp.empty:
            comp["best_epoch"] = comp.outer_info.apply(lambda d: d.get("best_epoch"))
            comp["params"] = comp.outer_info.apply(lambda d: d.get("params"))
            self.c4.atomic_csv(self.out / "component_training.csv",
                               comp[["config", "kind", "features", "depth", "trees", "fold", "seed", "best_epoch",
                                     "params", "outer_seconds", "inner_seconds", "reload_max_abs_diff"]])
        cons = self.consistency()
        self.c4.atomic_json(self.out / "consistency_with_v4.json", cons)
        S = self.summ
        P = ec.PROPOSED_NAME

        def row(model, rule):
            r = S[(S.model == model) & (S.rule == rule)]
            return r.iloc[0] if len(r) else None
        L = [f"# {ec.CAMPAIGN_NAME} — experiment summary", ""]
        if self.smoke:
            L += ["> **SMOKE RUN** (2 epochs, one fold subset). Numbers are meaningless.", ""]
        L += [f"- Proposed model: **{P}** (original MLP 512-256-96 + HistGB 450, mean of probabilities).",
              f"- Folds/seeds: {len(self.folds)} outer folds × {len(self.seeds)} seeds; V4 fold check: "
              f"{self.man['v4_alignment']['fold_check']}.",
              f"- Consistency with V4 HistGB_110: {cons.get('status')} "
              f"(max |Δ| = {cons.get('max_abs_diff_f1_prauc', 'n/a')}).",
              "- Official test set: not used. Results are training-partition CV estimates (segment-stratified, "
              "SECONDARY protocol, no temporal claim).", ""]
        L += ["## Proposed vs baselines (mean over folds × seeds)", "",
              "| Model | F1 @0.5 | F1 @ nested θ | PR-AUC | MCC @0.5 | FP | FN |", "|---|---|---|---|---|---|---|"]
        v4 = self.v4_runs()
        for m in [P, "ENS_SELECTED", "MLP_F110_D3", "HGB_F110_H450"]:
            a, b = row(m, "fixed_0.5"), row(m, "nested_theta")
            if b is None:
                continue
            f05 = f"{a.f1_mean:.4f}" if a is not None else "—"
            L.append(f"| {m} | {f05} | {b.f1_mean:.4f} | {b.pr_auc_mean:.4f} | "
                     f"{(a.mcc_mean if a is not None else b.mcc_mean):.4f} | "
                     f"{(a.fp_mean if a is not None else b.fp_mean):.1f} | {(a.fn_mean if a is not None else b.fn_mean):.1f} |")
        if not v4.empty:
            for m in ["FCNN_18", "FCNN_110", "OPS_raw", "OPS_110", "OPS_110_noBoth", "HistGB_110"]:
                a = v4[(v4.model == m) & (v4.rule == "fixed_0.5")]
                b = v4[(v4.model == m) & (v4.rule == "nested_theta")]
                L.append(f"| V4 {m} | {a.f1.mean():.4f} | {b.f1.mean():.4f} | {a.pr_auc.mean():.4f} | "
                         f"{a.mcc.mean():.4f} | {a.fp.mean():.1f} | {a.fn.mean():.1f} |")
        L += ["", "## Paired contrasts: proposed vs baselines (fold = paired unit, descriptive 95% t-interval)", "",
              "| A − B | Rule | Metric | Δ | 95% interval | Folds A better | Verdict |", "|---|---|---|---|---|---|---|"]
        for r in self.con[self.con.group.str.startswith("A.") & self.con.metric.isin(["f1", "pr_auc"])].itertuples():
            L.append(f"| {r.candidate} − {r.baseline} | {r.rule_candidate} | {r.metric} | {r.mean_diff:+.4f} | "
                     f"[{r.ci95_low:+.4f}, {r.ci95_high:+.4f}] | {r.folds_better}/{r.n_folds} | {r.verdict} |")
        L += ["", "## Ablations (ensemble, nested θ)", "", "| Contrast | Metric | Δ | 95% interval | Verdict |",
              "|---|---|---|---|---|"]
        abl = self.con[self.con.group.str[0].isin(list("CDEFG")) & (self.con.rule_candidate.isin(
            ["nested_theta", "original_theta", "nested_alpha_theta"])) & self.con.metric.isin(["f1", "pr_auc"])]
        for r in abl.itertuples():
            L.append(f"| {r.candidate} ({r.rule_candidate}) − {r.baseline} ({r.rule_baseline}) | {r.metric} | "
                     f"{r.mean_diff:+.4f} | [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}] | {r.verdict} |")
        if len(self.choices):
            top = self.choices[self.choices.selector == "ENS_SELECTED"].chosen.value_counts().head(5)
            L += ["", "## Nested architecture selection (ENS_SELECTED)", ""] + \
                 [f"- {k}: chosen in {v} of {len(self.choices[self.choices.selector == 'ENS_SELECTED'])} fold×seed runs"
                  for k, v in top.items()]
        L += ["", "Interpretation guardrails: 5 folds give limited power; intervals are descriptive. The proposed "
              "configuration was fixed before this run; the 64-ensemble grid is an ablation, and picking its best "
              "cell after the fact would be optimistic — use ENS_SELECTED (nested) for a tuned-ensemble estimate."]
        (self.out / "EXPERIMENT_SUMMARY.md").write_text("\n".join(L) + "\n")

    def run(self):
        self.load()
        self.run_all()
        self.summary()
        self.contrasts()
        self.grid_table()
        self.theta_sweep()
        self.write()
        print(f"summary written to {self.out}")
        return 0


def verify(project_root, out=None, v4_dir=None, expect_complete=False):
    V = ec.attach_v4(v4_dir)
    root = Path(project_root).resolve()
    out = Path(out).resolve() if out else root / ec.RESULTS_REL
    ok = True

    def chk(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f" ({detail})" if detail else ""))
    man = json.loads((out / "RUN_MANIFEST.json").read_text())
    chk("manifest: official test unused", man.get("official_test_used") is False)
    chk("V4 code unchanged", V["common"].code_fingerprint() == man["v4_alignment"]["v4_code_fingerprint"])
    dones = list((out / "runs").glob("*/fold*/seed*/DONE.json"))
    bad = []
    worst = 0.0
    for d in dones:
        rec = json.loads(d.read_text())
        for name, digest in rec["files"].items():
            if ec.sha256_file(d.parent / name) != digest:
                bad.append(str(d.parent))
        r = json.loads((d.parent / "record.json").read_text())
        worst = max(worst, r["reload_max_abs_diff"])
    chk("all completed runs have intact files", not bad, f"{len(dones)} runs")
    chk("checkpoint reload parity", worst <= V["common"].RELOAD_TOLERANCE, f"max {worst:.1e}")
    n_exp = len(man["configs"]) * len(man["seeds"]) * (1 if man.get("smoke") else V["common"].N_OUTER)
    if expect_complete:
        chk("all tasks complete", len(dones) == n_exp, f"{len(dones)}/{n_exp}")
    failed = json.loads((out / "FAILED_TASKS.json").read_text()) if (out / "FAILED_TASKS.json").exists() else []
    chk("no failed tasks", not failed, f"{len(failed)}")
    if str(man["v4_alignment"].get("fold_check", "")).startswith("identical"):
        fa = pd.read_csv(root / ec.V4_RESULTS_REL / "fold_assignments.csv")
        fold_of = dict(zip(fa.row, fa.outer_fold))
        mism = 0
        for d in dones:
            k = int(d.parent.parts[-2][4:])
            with np.load(d.parent / "outer_pred.npz") as z:
                mism += sum(fold_of[int(r)] != k for r in z["rows"])
        chk("outer-validation rows match V4 folds", mism == 0)
    for f in ("summary.csv", "paired_contrasts.csv", "ensemble_grid.csv", "per_run_metrics.csv", "EXPERIMENT_SUMMARY.md"):
        chk(f"summary output {f}", (out / f).exists())
    cons = out / "consistency_with_v4.json"
    if cons.exists() and not man.get("smoke"):
        c = json.loads(cons.read_text())
        chk("HGB_F110_H450 reproduces V4 HistGB_110", c.get("status") in ("PASS", "skipped"), json.dumps(c))
    print("VERIFY PASS" if ok else "VERIFY FAIL")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", default=str(ec.PROJECT_ROOT_DEFAULT))
    ap.add_argument("--out", default=None)
    ap.add_argument("--v4-dir", default=None)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--expect-complete", action="store_true")
    a = ap.parse_args(argv)
    if a.verify:
        return verify(a.project_root, a.out, a.v4_dir, a.expect_complete)
    return Summary(a.project_root, a.out, a.v4_dir).run()


if __name__ == "__main__":
    sys.exit(main())
