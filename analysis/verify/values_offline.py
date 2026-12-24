"""Source values of the offline part, recomputed from stored predictions, per-fold metrics, the data set and the stored model."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
C = ROOT / "offline/opssat_study/results/offline_campaigns"
V = {}


def met(y, p, th):
    h = p >= th
    tp, fp, fn = (h & (y == 1)).sum(), (h & (y == 0)).sum(), (~h & (y == 1)).sum()
    return dict(f1=2 * tp / (2 * tp + fp + fn), prec=tp / (tp + fp) if tp + fp else 0, rec=tp / (tp + fn), mcc=matthews_corrcoef(y, h), pr=average_precision_score(y, p), roc=roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan, tp=tp, fp=fp, fn=fn)


# ---- data set
s = pd.read_csv(ROOT / "datasets/OPSSAT-AD-v2/original/segments.csv")
d = pd.read_csv(ROOT / "datasets/OPSSAT-AD-v2/original/dataset.csv")
V["meas"], V["seg"], V["anom"] = len(s), len(d), int(d.anomaly.sum())
V["chan"] = d.groupby("channel").anomaly.agg(["size", "sum"]).assign(rate=lambda x: 100 * x["sum"] / x["size"])
tr = d[d.train == 1]
te = d[d.train == 0]
V["n_tr"], V["a_tr"], V["n_te"], V["a_te"], V["samples_te"] = len(tr), int(tr.anomaly.sum()), len(te), int(te.anomaly.sum()), int(te["len"].sum())
s["t"] = pd.to_datetime(s.timestamp, format="ISO8601")
iv = s[s.train == 1].groupby("segment").agg(a=("t", "min"), b=("t", "max"), y=("anomaly", "first")).sort_values("a")
for gap in (600, 3600, 21600):
    end = iv.b.cummax().shift()
    grp = ((iv.a - end).dt.total_seconds() > gap).cumsum()
    k = grp.value_counts().index[0]
    V[f"session{gap}"] = (100 * (grp == k).mean(), 100 * iv.y[grp == k].sum() / iv.y.sum())

# ---- cross-validation: mean and SD over the outer folds of the seed-averaged fold values
cv = {}


def add(name, q, f="f1"):
    g = q.groupby("fold")[[f, "pr_auc"]].mean()
    cv[name] = (g[f].mean(), g[f].std(), g.pr_auc.mean())


n = pd.read_csv(C / "feature_transfer_fc_ops_v4_nested_cv/nested_threshold_results.csv")
for m, q in n.groupby("config"):
    add(m, q, "nested_f1")
h = pd.read_csv(C / "histgb_study/cv/per_run_metrics.csv").query("rule == 'nested_theta'")
for m, q in h.groupby("model"):
    add(m, q)
a = pd.read_csv(C / "autogluon_cv/per_run_metrics.csv").query("rule == 'nested_theta'")
add("AG", a)
V["ag_err"], V["hgb_err"] = int(a[["fp", "fn"]].to_numpy().sum()), int(h[h.model == "HGB_F101_lr0.07_it300_L15_m5_bal"][["fp", "fn"]].to_numpy().sum())
e = pd.read_csv(C / "feature_transfer_v4_mlp_histgb_ensemble/per_run_metrics.csv")
V["ens_rows"] = {}
for (m, r), q in e.groupby(["model", "rule"]):
    add(f"E:{m}:{r}", q)
V["cv"] = cv
grid = h[h.model.str.startswith("HGB_F1")].groupby("model").f1.mean()
x = grid.index.str.extract(r"HGB_(F\d+)_lr([\d.]+)_it(\d+)_L(\d+)_m(\d+)_(\w+)")
x.columns = ["F", "lr", "it", "L", "m", "w"]
x["f1"] = grid.to_numpy()
V["grid"] = x
ch = pd.read_csv(C / "autogluon_cv/autogluon_models.csv")
V["ag"] = ch

# ---- official test, from the stored probabilities
T = {}
t4 = pd.read_csv(C / "feature_transfer_fc_ops_v4_official_test/test_results/test_predictions.csv")
for m in ("FCNN_18", "OPS_raw", "OPS_110", "HistGB_110", "HistGB_18"):
    for rule in ("half", "sel"):
        r = pd.DataFrame([met(q.label.to_numpy(), q.prob.to_numpy(), .5 if rule == "half" else q.cv_oof_theta.iloc[0]) for _, q in t4[t4.model == m].groupby("seed")])
        T[m, rule] = {**r.mean().to_dict(), "sd": r.f1.std(), "theta": t4[t4.model == m].groupby("seed").cv_oof_theta.first().mean()}
th = pd.read_csv(C / "histgb_study/test_histgb/test_results/test_predictions.csv")
for m, thr in (("LOCKED", .45), ("LOCKED", .5), ("XGBOOST_F110", .4), ("LIGHTGBM_F110", .53), ("CATBOOST_F110", .27), ("EXTRATREES_F110", .4)):
    r = pd.DataFrame([met(q.label.to_numpy(), q.prob.to_numpy(), thr) for _, q in th[th.model == m].groupby("seed")])
    T[m, thr] = {**r.mean().to_dict(), "sd": r.f1.std()}
ts = pd.read_csv(C / "histgb_study/test_sota/test_results/test_summary.csv").query("rule == 'cv_or_dev_theta'").set_index("model")
V["sota"] = ts
V["ens_test"] = pd.read_csv(C / "ensemble_seed_replication_official_test/test_results/test_summary.csv").query("threshold_rule == 'dev_val_theta'").set_index("model")
V["T"] = T
L = th[th.model == "LOCKED"].copy()
y, p = L.label.to_numpy(), L.prob.to_numpy()
rng = np.random.default_rng(20261119)
pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
idx = np.hstack([rng.choice(pos, (2000, len(pos))), rng.choice(neg, (2000, len(neg)))])
V["boot_f1"] = np.percentile([met(y[i], p[i], .45)["f1"] for i in idx], [2.5, 97.5])
L["ch"] = L.segment_id.str.split("::").str[0]
V["chan_hgb"] = {c: met(q.label.to_numpy(), q.prob.to_numpy(), .45)["f1"] for c, q in L.groupby("ch") if q.label.sum()}
V["chan_err"] = L.assign(e=(L.prob >= .45) != (L.label == 1)).groupby("ch").e.sum()
V["chan_n"] = L.groupby("ch").label.agg(["size", "sum"])
V["chan_base"] = {(m, c): np.mean([met(q.label.to_numpy(), q.prob.to_numpy(), .5)["f1"] for _, q in t4[(t4.model == m) & (t4.channel == c)].groupby("seed")]) for m in ("FCNN_18", "OPS_raw") for c in V["chan_hgb"]}
V["pair"] = pd.read_csv(C / "histgb_study/test_histgb/test_results/test_paired_contrasts.csv").set_index(["candidate", "baseline", "metric", "candidate_rule"])
V["match"] = pd.read_csv(C / "histgb_matched_theta/matched_theta_contrasts.csv").set_index("baseline")
V["cvpair"] = pd.read_csv(C / "histgb_study/cv/paired_contrasts.csv").set_index(["candidate", "baseline", "rule", "metric"])
V["agpair"] = pd.read_csv(C / "autogluon_cv/paired_contrasts.csv").set_index(["baseline", "rule", "metric"])
V["v4pair"] = pd.read_csv(C / "feature_transfer_fc_ops_v4_official_test/test_results/test_paired_contrasts.csv")
V["trees"] = pd.read_csv(C / "histgb_trees_curve/trees_curve.csv").set_index("trees")
V["theta"] = pd.read_csv(ROOT / "figures/source_data/theta_sensitivity_cv_oof.csv")
V["cplx"] = pd.read_csv(C / "feature_transfer_fc_ops_v4_nested_cv/model_complexity.csv").set_index("config")
m = joblib.load(C / "histgb_study/test_histgb/models/LOCKED_seed42.joblib")
V["model"] = m
pub = json.loads(json.dumps({}))
if __name__ == "__main__":
    pd.set_option("display.width", 220)
    for k in ("meas", "seg", "anom", "n_tr", "a_tr", "n_te", "a_te", "samples_te", "session600", "session3600", "session21600", "ag_err", "hgb_err", "boot_f1", "chan", "chan_hgb", "chan_n", "chan_err", "chan_base"):
        print(k, V[k])
    print(pd.DataFrame({k: v for k, v in cv.items() if not k.startswith(("E:", "HGB_F1"))}, index=["f1", "sd", "pr"]).T.round(4).to_string())
    print(pd.DataFrame(T).T.round(4).to_string())
    print(ts.iloc[:, :12].round(4).to_string()); print(V["ens_test"].round(4).to_string())
    print(pd.DataFrame({k: v for k, v in cv.items() if k.startswith("E:")}, index=["f1", "sd", "pr"]).T.round(4).query("0.910<f1<0.912 or 0.926<f1<0.928").head(40).to_string())
    print(ch[ch.level == "outer"].to_string()); print(ch.fit_seconds.min() / 60, ch.fit_seconds.max() / 60)
    print(type(m), m if not isinstance(m, dict) else m.keys()); print(V["theta"].head(3)); print(V["cplx"].loc[["FCNN_18", "OPS_raw", "OPS_110"], ["trainable_parameters", "total_macs", "model_file_bytes"]])
    print(grid.min(), grid.max(), grid.median(), len(grid))
