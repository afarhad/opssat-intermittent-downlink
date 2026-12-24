"""Paired test bootstrap with every model at its own selected threshold.

Uses stored predictions only; no model is trained, refitted or re-run, and nothing is selected on the test split:
  * locked HistGB: histgb_study/test_histgb/test_results/test_predictions.csv (model LOCKED, theta = 0.45, the
    threshold fixed by the predeclared rule on pooled CV out-of-fold predictions);
  * re-implemented baselines: feature_transfer_fc_ops_v4_official_test/test_results/test_predictions.csv, five seeds,
    each with its own CV-selected threshold (column cv_oof_theta, chosen by the same rule on training data only).
The bootstrap is the study's own (OPS_SAT_HistGB_Study/hs_test.py, Test.boot): 2,000 label-stratified resamples of the
529 segments with seed 20261119, seed-averaged scores. As a check, the script first reproduces the stored contrasts
(HistGB at 0.45 vs baselines at 0.5) exactly, then computes the matched contrasts.

Writes opssat_study/results/offline_campaigns/histgb_matched_theta/{matched_theta_contrasts.csv, SUMMARY.json}.

  ../python/.venv/bin/python OPS_SAT_HistGB_MatchedTheta/matched_theta_bootstrap.py      (run from offline/)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "OPS_SAT_HistGB_Study"))
import hs_core as hc  # noqa: E402

RES = ROOT / "opssat_study/results/offline_campaigns"
OUT = RES / "histgb_matched_theta"
BASELINES = ["OPS_raw", "FCNN_18", "OPS_110", "HistGB_110"]


def boot(y, Pa, tha, Pb, thb, metric, n_boot=hc.N_BOOT):
    """Identical to OPS_SAT_HistGB_Study/hs_test.py Test.boot."""
    rng = np.random.default_rng(hc.BOOT_SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    IDX = np.hstack([rng.choice(pos, (n_boot, len(pos))), rng.choice(neg, (n_boot, len(neg)))])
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


def mean_f1(y, P, th):
    return float(np.mean([hc.metrics(y, p, t)["f1"] for p, t in zip(P, th)]))


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    lk = pd.read_csv(RES / "histgb_study/test_histgb/test_results/test_predictions.csv")
    lk = lk[lk.model == "LOCKED"]
    ids, y = lk.segment_id.astype(str).to_numpy(), lk.label.to_numpy().astype(int)
    assert len(y) == 529 and y.sum() == 113
    Pa, tha = lk.prob.to_numpy()[None, :], np.array([0.45])
    v4 = pd.read_csv(RES / "feature_transfer_fc_ops_v4_official_test/test_results/test_predictions.csv")
    stored = pd.read_csv(RES / "histgb_study/test_histgb/test_results/test_paired_contrasts.csv")
    rows = []
    for b in BASELINES:
        sub = [v4[(v4.model == b) & (v4.seed == s)].set_index("segment_id") for s in hc.SEEDS]
        assert all((t.loc[ids, "label"].to_numpy() == y).all() for t in sub)
        Pb = np.array([t.loc[ids, "prob"].to_numpy() for t in sub])
        thb = np.array([float(t["cv_oof_theta"].iloc[0]) for t in sub])
        # check: reproduce the stored contrast (HistGB 0.45 vs baseline 0.5)
        dd = boot(y, Pa, tha, Pb, np.full(len(Pb), 0.5), "f1")
        lo, hi = np.percentile(dd, [2.5, 97.5])
        ref = stored[(stored.candidate == "LOCKED") & (stored.baseline == b) & (stored.metric == "f1")
                     & (stored.candidate_rule == "cv_or_dev_theta")].iloc[0]
        assert abs(lo - ref.boot_ci95_low) < 1e-12 and abs(hi - ref.boot_ci95_high) < 1e-12, (b, lo, hi)
        # matched: both at their own selected thresholds
        dd = boot(y, Pa, tha, Pb, thb, "f1")
        lo, hi = np.percentile(dd, [2.5, 97.5])
        fa, fb = mean_f1(y, Pa, tha), mean_f1(y, Pb, thb)
        rows.append({"candidate": "LOCKED", "baseline": b, "metric": "f1", "rule": "both_selected_theta",
                     "candidate_theta": 0.45, "baseline_theta_seeds": " ".join(f"{t:.2f}" for t in thb),
                     "baseline_theta_mean": float(thb.mean()), "candidate_f1": fa, "baseline_f1_mean": fb,
                     "mean_diff": fa - fb, "boot_ci95_low": lo, "boot_ci95_high": hi,
                     "boot_share_A_better": float((dd > 0).mean()),
                     "verdict": "A better" if lo > 0 else ("A worse" if hi < 0 else "No clear difference")})
        print(f"{b:10s} theta_b={thb.mean():.3f}  F1 {fa:.4f} vs {fb:.4f}  d={fa - fb:+.4f} [{lo:+.4f}, {hi:+.4f}]  "
              f"{rows[-1]['verdict']}")
    pd.DataFrame(rows).to_csv(OUT / "matched_theta_contrasts.csv", index=False)
    (OUT / "SUMMARY.json").write_text(json.dumps({
        "inputs": "stored test predictions only; no model run; nothing selected on test",
        "check_stored_contrasts_reproduced": True, "n_boot": hc.N_BOOT, "boot_seed": hc.BOOT_SEED,
        "rows": rows}, indent=1))
    print("stored contrasts reproduced exactly; results in", OUT)


if __name__ == "__main__":
    main()
