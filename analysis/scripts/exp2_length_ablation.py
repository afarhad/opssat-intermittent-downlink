"""Experiment 2: does the detector rely on segment length and duration? (training partition only)

Step 1  --declare : writes the removal rule and the removed descriptors. Uses descriptor values only; labels and scores
                    are not used. Must be run before step 2.
Step 2  (default) : five outer / three inner folds of OPS_SAT_HistGB_Study, final HistGB settings unchanged, no tuning.
                    F1 at the threshold selected on the inner folds (rule of the paper), F1 at the frozen 0.45, PR-AUC.
The official test split is never loaded for scoring. Original packages are imported read-only.

  python/.venv/bin/python analysis/scripts/exp2_length_ablation.py --declare
  python/.venv/bin/python analysis/scripts/exp2_length_ablation.py
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # jobs run in parallel, one thread each
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "offline/OPS_SAT_HistGB_Study"))
import hs_core as hc  # noqa: E402
import hs_cv  # noqa: E402

OUT = ROOT / "analysis/results/exp2_length_ablation"
STUDY = ROOT / "offline" / hc.RESULTS_REL / "cv"
FINAL = "HGB_F101_lr0.07_it300_L15_m5_bal"
GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
RHO = 0.7
R0 = ["len", "n", "duration", "duration_s", "len_weighted"]
R1 = ["gaps_squared", "var_div_duration", "var_div_len", "n_peaks", "smooth10_n_peaks", "smooth20_n_peaks",
      "diff_peaks", "diff2_peaks"]
R2 = [f"{a}_{b}_{r}" for r in (4, 8, 16, 32) for a in ("last", "first") for b in ("mean", "std")]
RULE = f"""# Experiment 2: removal rule for configuration (d)

Written before any ablation score was computed. Labels and scores are not used by the rule.

Configuration (c) removes explicit length and duration (R0). Configuration (d) removes R0 and every descriptor that
meets at least one of these conditions:

- **R1, by formula:** a count or a sum over the samples that is not divided by the number of samples, or a quantity
  divided by length or duration.
- **R2, by padding:** the value is set to zero when the segment has fewer samples than the window (4, 8, 16 or 32), so
  the zeros reveal a short segment.
- **R3, by association:** absolute Spearman correlation with the number of samples or with the duration of at least
  {RHO}, over the 1,594 training segments.

(d) is the main result. (d1) = R0 + R1 and (d2) = R0 + R1 + R2 are reported only to show the intermediate steps.
R0 includes both copies of length (`len`, `n`) and of duration (`duration`, `duration_s`), and `len_weighted`, which is
length multiplied by the sampling interval.

For (a), length (`len`) and duration (`duration`) are given to a logistic regression (standardized inputs, balanced class
weights, scikit-learn defaults) as the simple classifier, and to HistGB with the final settings.
"""


def load():
    cv = hs_cv.CV(root=ROOT / "offline", out=OUT / "_cv_workdir", configs=[FINAL])
    cv.camp.setup()
    return cv, list(cv.camp.names)


def declare():
    if (OUT / "per_fold.csv").exists():
        raise SystemExit("scores already exist; the rule is not rewritten")
    cv, names = load()
    from sota_recovery.features import CHANNELS  # noqa: F401  (same extractor as the study)
    allrows = np.arange(len(cv.camp.rows))
    fp = cv.camp.V["fp"]
    X = fp.make_features(cv.camp.rows, allrows, fp.fit_channel_calibration(cv.camp.rows, allrows), names)
    rho = lambda i, j: abs(stats.spearmanr(X[:, i], X[:, j]).statistic)  # noqa: E731
    iN, iD, rec = names.index("len"), names.index("duration"), []
    for i, nm in enumerate(names[:101]):
        a, b = (rho(i, k) if np.ptp(X[:, i]) > 0 else 0.0 for k in (iN, iD))
        why = [r for r, s in (("R0", nm in R0), ("R1", nm in R1), ("R2", nm in R2), ("R3", max(a, b) >= RHO)) if s]
        rec.append(dict(index=i, descriptor=nm, abs_rho_length=a, abs_rho_duration=b, reasons="+".join(why),
                        removed_c="R0" in why, removed_d=bool(why)))
    d = pd.DataFrame(rec)
    assert set(R0 + R1 + R2) <= set(d.descriptor)
    d.to_csv(OUT / "descriptor_removal.csv", index=False, float_format="%.4f")
    lst = d[d.removed_d]
    (OUT / "RULE.md").write_text(RULE + f"\n## Removed descriptors ({len(lst)} of 101; {101 - len(lst)} remain)\n\n"
                                 + "| Descriptor | Condition | abs. rho, length | abs. rho, duration |\n|---|---|---|---|\n"
                                 + "".join(f"| `{r.descriptor}` | {r.reasons} | {r.abs_rho_length:.2f} | "
                                           f"{r.abs_rho_duration:.2f} |\n" for r in lst.itertuples()))
    print(lst.to_string(index=False))
    print("removed", len(lst))


_CV = None


def configs(names):
    d = pd.read_csv(OUT / "descriptor_removal.csv", keep_default_na=False)
    drop = lambda L: [i for i in range(101) if names[i] not in set(L)]  # noqa: E731
    two = [names.index("len"), names.index("duration")]
    return {"a_length_duration_logreg": ("lr", two), "a_length_duration_histgb": ("hgb", two),
            "b_all_101": ("hgb", list(range(101))), "c_without_length_duration": ("hgb", drop(R0)),
            "d1_without_R0_R1": ("hgb", drop(R0 + R1)), "d2_without_R0_R1_R2": ("hgb", drop(R0 + R1 + R2)),
            "d_without_length_dependent": ("hgb", drop(d[d.removed_d].descriptor))}


def fit_predict(cv, kind, cols, fit, val, tag, seed):
    xf, xv = cv.camp.context(fit, val, tag)
    _, _, a, b, _ = cv.ec.preprocessing(xf, xv, cols)
    if kind == "lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
    else:
        m = hc.make_hgb([c for c in hc.hgb_grid() if c["name"] == FINAL][0], seed)
    return m.fit(a, cv.camp.y[fit]).predict_proba(b)[:, 1]


def job(arg):
    """One configuration in one outer fold: outer fit (seed 42) and three inner fits, as in OPS_SAT_HistGB_Study."""
    name, kind, cols, k = arg
    cv, y = _CV, _CV.camp.y  # inherited from the parent process
    fit, val, tag = cv.camp.level(k, None)
    p = fit_predict(cv, kind, cols, fit, val, tag, 42)
    if name == "b_all_101":  # must reproduce the stored predictions of the final model
        ref = np.load(STUDY / "runs" / FINAL / f"fold{k}" / "det" / "pred.npz")
        assert np.array_equal(ref["outer_rows"], val) and np.abs(ref["outer_probs"] - p).max() < 1e-12
    ip, iy = [], []
    for j in range(len(cv.camp.inner[k])):
        fi, vi, tg = cv.camp.level(k, j)
        ip.append(fit_predict(cv, kind, cols, fi, vi, tg, 42 + 100 * (j + 1)))
        iy.append(y[vi])
    th, _ = hc.fast_select(np.concatenate(iy), np.concatenate(ip), GRID)
    m, f = hc.metrics(y[val], p, th), hc.metrics(y[val], p, 0.45)
    row = dict(config=name, inputs=len(cols), fold=k, theta_nested=th, f1=m["f1"], precision=m["precision"],
               recall=m["recall"], pr_auc=m["pr_auc"], f1_theta045=f["f1"], n_val=len(val), n_anomalous=int(y[val].sum()))
    return row, pd.DataFrame(dict(config=name, fold=k, row=val, segment_id=cv.camp.ids[val], label=y[val], score=p,
                                  flagged=(p >= th).astype(int)))


def run():
    global _CV
    if not (OUT / "RULE.md").exists():
        raise SystemExit("run --declare first")
    t0 = time.time()
    _CV, names = load()
    y = _CV.camp.y
    n = len(_CV.camp.outer)
    for k in range(n):  # build the cached fold features once, before the parallel jobs read them
        for j in [None] + list(range(len(_CV.camp.inner[k]))):
            _CV.camp.context(*_CV.camp.level(k, j))
    print(f"features ready {time.time() - t0:.0f} s", flush=True)
    import multiprocessing as mp
    jobs = [(c, kind, cols, k) for c, (kind, cols) in configs(names).items() for k in range(n)]
    with ProcessPoolExecutor(6, mp_context=mp.get_context("fork")) as ex:
        res = list(ex.map(job, jobs))
    rows, oof = [r[0] for r in res], [r[1] for r in res]
    print(f"{len(jobs)} jobs done {time.time() - t0:.0f} s", flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "per_fold.csv", index=False)
    pd.concat(oof).to_csv(OUT / "oof_predictions.csv", index=False)
    s = per.groupby("config", sort=False).agg(inputs=("inputs", "first"), f1_mean=("f1", "mean"), f1_sd=("f1", "std"),
                                              pr_auc_mean=("pr_auc", "mean"), pr_auc_sd=("pr_auc", "std"),
                                              precision_mean=("precision", "mean"), recall_mean=("recall", "mean"),
                                              f1_theta045_mean=("f1_theta045", "mean"),
                                              f1_theta045_sd=("f1_theta045", "std"))
    base = per[per.config == "b_all_101"].set_index("fold")
    for met in ("f1", "pr_auc"):  # fold-paired t intervals, as in the paper
        for c in s.index:
            z = (per[per.config == c].set_index("fold")[met] - base[met]).to_numpy()
            h = 0 if c == "b_all_101" else stats.t.ppf(.975, len(z) - 1) * z.std(ddof=1) / np.sqrt(len(z))
            s.loc[c, [f"d_{met}", f"d_{met}_lo", f"d_{met}_hi"]] = z.mean(), z.mean() - h, z.mean() + h
    s.to_csv(OUT / "summary.csv")
    prev = float(y.mean())
    stored = pd.read_csv(STUDY / "summary.csv").query("model == @FINAL and rule == 'nested_theta'").iloc[0]
    print(s.round(4).T.to_string())
    print(f"check (b): F1 {s.loc['b_all_101', 'f1_mean']:.4f} stored {stored.f1_mean:.4f}; PR-AUC "
          f"{s.loc['b_all_101', 'pr_auc_mean']:.4f} stored {stored.pr_auc_mean:.4f}; anomaly share (chance PR-AUC) {prev:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--declare", action="store_true")
    declare() if ap.parse_args().declare else run()
