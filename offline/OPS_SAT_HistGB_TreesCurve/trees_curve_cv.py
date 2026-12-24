"""Number-of-trees curve of the locked HistGB, under the nested-CV protocol (training partition only).

The locked configuration HGB_F101_lr0.07_it300_L15_m5_bal is refitted exactly as in OPS_SAT_HistGB_Study
(same folds, features, preprocessing and seeds: outer fit seed 42, inner fit seeds 142, 242, 342). Its staged
predictions give the model after M = 1..300 trees without refitting. For every M:
  * F1 at the nested threshold: theta re-selected from the inner out-of-fold predictions of the same M
    (grid 0.05..0.95, step 0.01, ties towards 0.5), then applied to the outer fold; mean over the five outer folds;
  * F1 at the locked theta = 0.45 and PR-AUC (threshold-free), mean over folds;
  * comparisons per segment: internal nodes visited on the way to the leaves of the first M trees, averaged over
    the outer validation segments (each of the 1,594 training segments once).
Check: at M = 300 the outer probabilities must equal the stored predictions of the study, and the nested F1 must
equal the study's CV F1 of the locked model (0.9358).

The official test split is not loaded or scored. Nothing in the existing study is modified; outputs go to a new
folder opssat_study/results/offline_campaigns/histgb_trees_curve/.

  python/.venv/bin/python OPS_SAT_HistGB_TreesCurve/trees_curve_cv.py        (run from offline/)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]                       # offline/
sys.path.insert(0, str(ROOT / "OPS_SAT_HistGB_Study"))
import hs_core as hc  # noqa: E402
import hs_cv  # noqa: E402

LOCKED = "HGB_F101_lr0.07_it300_L15_m5_bal"
STUDY = ROOT / hc.RESULTS_REL / "cv"
OUT = ROOT / "opssat_study/results/offline_campaigns/histgb_trees_curve"
GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
REPORT_M = [1, 5, 10, 25, 50, 75, 100, 150, 200, 250, 300]


def staged(model, X):
    return np.vstack([p[:, 1] for p in model.staged_predict_proba(X)])        # (M, n)


def comparisons(model, X):
    """Internal nodes visited per sample in each tree, shape (M, n); raw-value thresholds as in predict."""
    X = np.asarray(X, float)
    out = []
    for it in model._predictors:
        nodes = it[0].nodes
        cur = np.zeros(len(X), dtype=np.int64)
        cnt = np.zeros(len(X), dtype=np.int64)
        while True:
            internal = ~nodes["is_leaf"][cur].astype(bool)
            if not internal.any():
                break
            idx = np.where(internal)[0]
            nd = nodes[cur[idx]]
            v = X[idx, nd["feature_idx"]]
            left = np.where(np.isnan(v), nd["missing_go_to_left"].astype(bool), v <= nd["num_threshold"])
            cur[idx] = np.where(left, nd["left"], nd["right"])
            cnt[idx] += 1
        out.append(cnt)
    return np.vstack(out)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    cv = hs_cv.CV(root=ROOT, out=OUT / "_cv_workdir", configs=[LOCKED])
    c = [x for x in cv.cfgs if x["name"] == LOCKED][0]
    cv.camp.setup()                          # loads the training partition and the study's folds
    y = cv.camp.y
    rows, folds, meta = [], [], []
    comp_sum, comp_n = None, 0
    for k in range(len(cv.camp.outer)):
        fit, val, tag = cv.camp.level(k, None)
        ht, hv = cv.feats(fit, val, tag, c["features"])
        m = hc.make_hgb(c, 42).fit(ht, y[fit])
        po = staged(m, hv)
        ref = np.load(STUDY / "runs" / LOCKED / f"fold{k}" / "det" / "pred.npz")
        assert np.array_equal(ref["outer_rows"], val), f"fold {k}: outer rows differ"
        maxdiff = float(np.abs(po[-1] - ref["outer_probs"]).max())
        assert maxdiff < 1e-12, f"fold {k}: 300-tree probabilities differ from the study ({maxdiff})"
        cmp_ = comparisons(m, hv)
        comp_sum = cmp_.cumsum(0).sum(1) if comp_sum is None else comp_sum + cmp_.cumsum(0).sum(1)
        comp_n += hv.shape[0]
        inner_p, inner_y = [], []
        for j in range(len(cv.camp.inner[k])):
            fi, vi, tg = cv.camp.level(k, j)
            hti, hvi = cv.feats(fi, vi, tg, c["features"])
            mi = hc.make_hgb(c, 42 + 100 * (j + 1)).fit(hti, y[fi])
            inner_p.append(staged(mi, hvi))
            inner_y.append(y[vi])
        ip, iy = np.hstack(inner_p), np.concatenate(inner_y)
        for M in range(1, po.shape[0] + 1):
            th, _ = hc.fast_select(iy, ip[M - 1], GRID)
            mn = hc.metrics(y[val], po[M - 1], th)
            m45 = hc.metrics(y[val], po[M - 1], 0.45)
            rows.append(dict(fold=k, trees=M, nested_theta=th, f1_nested=mn["f1"], f1_theta045=m45["f1"],
                             pr_auc=mn["pr_auc"], precision_nested=mn["precision"], recall_nested=mn["recall"]))
        meta.append(dict(fold=k, n_fit=len(fit), n_val=len(val), max_abs_diff_vs_study=maxdiff))
        print(f"fold {k}: done ({time.perf_counter() - t0:.0f} s), max |p - study| = {maxdiff:.1e}", flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "per_fold_curve.csv", index=False)
    curve = per.groupby("trees").agg(f1_nested_mean=("f1_nested", "mean"), f1_nested_sd=("f1_nested", "std"),
                                     f1_theta045_mean=("f1_theta045", "mean"), pr_auc_mean=("pr_auc", "mean"),
                                     pr_auc_sd=("pr_auc", "std")).reset_index()
    curve["comparisons_per_segment"] = comp_sum / comp_n
    curve.to_csv(OUT / "trees_curve.csv", index=False)
    study = pd.read_csv(STUDY / "summary.csv")
    ref_f1 = float(study[(study.model == LOCKED) & (study.rule == "nested_theta")].f1_mean.iloc[0])
    got = float(curve[curve.trees == 300].f1_nested_mean.iloc[0])
    assert abs(got - ref_f1) < 1e-12, (got, ref_f1)
    summary = {"model": LOCKED, "official_test_used": False, "folds": meta,
               "check_f1_nested_at_300_vs_study": {"study": ref_f1, "recomputed": got},
               "seconds": time.perf_counter() - t0,
               "table": curve[curve.trees.isin(REPORT_M)].round(4).to_dict(orient="records")}
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=1))
    print(curve[curve.trees.isin(REPORT_M)].round(4).to_string(index=False))
    print("check at 300 trees: study", round(ref_f1, 4), "recomputed", round(got, 4))


if __name__ == "__main__":
    main()
