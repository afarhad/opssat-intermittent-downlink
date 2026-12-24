#!/usr/bin/env python3
"""Aggregate completed V4 nested-CV tasks into tables, figures, LaTeX and the summary.

Uncertainty convention: the paired unit is the OUTER FOLD. For each fold the
candidate-minus-baseline difference is averaged over the five matched seeds;
the five fold differences give the mean and a descriptive t-interval (df = 4).
Folds share ~75% of training data, so this interval is NOT a valid
significance test across independent datasets; seed variability is reported
separately (SD over seeds of the fold-averaged difference).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import common
from metrics import classification_metrics

CONTRASTS = [
    ("FCNN_110", "FCNN_18", "primary: 110-feature FCNN vs published-18 FCNN"),
    ("FCNN_101", "FCNN_18", "engineered representation without channel indicators"),
    ("FCNN_110", "FCNN_101", "contribution of channel indicators"),
    ("FCNN_27", "FCNN_18", "channel indicators alone"),
    ("OPS_110", "OPS_raw", "primary: PR-AUC of OpsSatNet with 110 features vs raw waveform"),
    ("OPS_101", "OPS_raw", "engineered context without channel one-hot"),
    ("OPS_110", "OPS_110_shuffled", "correctly matched vs shuffled engineered features"),
    ("OPS_110_drop_spectral", "OPS_110", "removing spectral descriptors"),
    ("OPS_18", "OPS_raw", "published-18 context for OpsSatNet"),
    ("FCNN_110_depth4", "FCNN_110", "depth-4 FCNN"),
    ("OPS_110_noFiLM", "OPS_110", "remove FiLM"),
    ("OPS_110_noAttention", "OPS_110", "remove attention pooling"),
    ("OPS_110_noBoth", "OPS_110", "remove FiLM and attention"),
    ("HistGB_110", "HistGB_18", "classical control: 110 vs 18"),
    ("HistGB_101", "HistGB_18", "classical control: 101 vs 18"),
    ("FCNN_110", "HistGB_110", "FCNN vs HistGB on 110 features"),
]
CONTRAST_METRICS = ["f1", "pr_auc", "roc_auc", "mcc", "precision", "recall", "fp", "fn"]
FEATURE_SETS = ["FCNN_18", "FCNN_27", "FCNN_101", "FCNN_110", "OPS_raw", "OPS_18", "OPS_101", "OPS_110",
                "OPS_110_drop_spectral", "OPS_110_shuffled", "HistGB_18", "HistGB_101", "HistGB_110", "HistGB_110_it650"]
ARCH_SETS = [("FCNN_110", ["FCNN_110_depth4"]),
             ("OPS_110", ["OPS_110_noFiLM", "OPS_110_noAttention", "OPS_110_noBoth"])]
SUMMARY_METRICS = ["f1", "precision", "recall", "mcc", "pr_auc", "roc_auc", "specificity", "fpr", "tn", "fp", "fn", "tp"]


def load_records(out: Path):
    rows, preds = [], {}
    for done in sorted((out / "runs").glob("*/fold*/seed*/DONE.json")):
        d = done.parent
        rec = json.loads((d / "record.json").read_text())
        flat = {"experiment_id": rec["experiment_id"], "config": rec["config"], "kind": rec["kind"],
                "role": rec["role"], "fold": rec["fold"], "seed": rec["seed"], "n_train": rec["n_train"],
                "n_val": rec["n_val"], "training_seconds": rec["training_seconds"],
                "peak_gpu_bytes": rec["peak_gpu_bytes"], "reload_max_abs_diff": rec["reload_max_abs_diff"]}
        flat.update({k: rec["fixed"][k] for k in SUMMARY_METRICS})
        if rec["nested"]:
            flat["nested_theta"] = rec["nested"]["theta"]
            flat["nested_inner_f1"] = rec["nested"]["provenance"]["inner_oof_score"]
            flat.update({f"nested_{k}": rec["nested"]["metrics"][k] for k in SUMMARY_METRICS})
        rows.append(flat)
        with np.load(d / "outer_pred.npz", allow_pickle=False) as z:
            preds[(rec["config"], rec["fold"], rec["seed"])] = {k: z[k] for k in z.files}
    return pd.DataFrame(rows), preds


def tcrit(df):
    from scipy import stats
    return float(stats.t.ppf(0.975, df)) if df > 0 else float("nan")


def config_summary(df, preds, n_folds, seeds):
    out = []
    for cfg, g in df.groupby("config", sort=False):
        r = {"config": cfg, "role": g.role.iloc[0], "kind": g.kind.iloc[0], "runs_completed": len(g),
             "runs_expected": n_folds * len(seeds)}
        for m in SUMMARY_METRICS:
            r[f"{m}_mean"] = g[m].mean()
            r[f"{m}_sd_all_runs"] = g[m].std(ddof=1)
            r[f"{m}_sd_over_folds"] = g.groupby("fold")[m].mean().std(ddof=1)
            r[f"{m}_sd_over_seeds"] = g.groupby("seed")[m].mean().std(ddof=1)
        # Pooled out-of-fold metrics per seed (only when all folds of a seed are complete).
        pooled = []
        for s in seeds:
            parts = [preds.get((cfg, k, s)) for k in range(n_folds)]
            if all(p is not None for p in parts):
                yy = np.concatenate([p["labels"] for p in parts])
                pp = np.concatenate([p["probs"] for p in parts])
                pooled.append(classification_metrics(yy, pp, common.FIXED_THRESHOLD))
        r["pooled_oof_seeds"] = len(pooled)
        for m in ("f1", "pr_auc", "roc_auc", "mcc", "fp", "fn"):
            r[f"pooled_oof_{m}_mean"] = float(np.mean([p[m] for p in pooled])) if pooled else np.nan
            r[f"pooled_oof_{m}_sd_seeds"] = float(np.std([p[m] for p in pooled], ddof=1)) if len(pooled) > 1 else np.nan
        r["training_seconds_mean"] = g.training_seconds.mean()
        r["max_reload_abs_diff"] = g.reload_max_abs_diff.max()
        out.append(r)
    return pd.DataFrame(out)


def paired(df, complexity, n_folds):
    out = []
    for cand, base, note in CONTRASTS:
        a = df[df.config == cand].set_index(["fold", "seed"])
        b = df[df.config == base].set_index(["fold", "seed"])
        common_idx = a.index.intersection(b.index)
        if len(common_idx) == 0:
            continue
        for m in CONTRAST_METRICS + (["nested_f1"] if "nested_f1" in df else []):
            if m not in a or m not in b:
                continue
            diff = (a.loc[common_idx, m] - b.loc[common_idx, m]).dropna()
            if diff.empty:
                continue
            dd = diff.reset_index()
            fold_d = dd.groupby("fold")[m].mean()
            seed_d = dd.groupby("seed")[m].mean()
            k = len(fold_d)
            mean = float(fold_d.mean())
            sd = float(fold_d.std(ddof=1)) if k > 1 else np.nan
            half = tcrit(k - 1) * sd / np.sqrt(k) if k > 1 else np.nan
            r = {"candidate": cand, "baseline": base, "contrast": note, "metric": m,
                 "n_pairs": int(len(diff)), "n_folds": k, "n_seeds": int(len(seed_d)),
                 "mean_diff": mean, "sd_over_folds": sd,
                 "ci95_low_descriptive": mean - half if k > 1 else np.nan,
                 "ci95_high_descriptive": mean + half if k > 1 else np.nan,
                 "folds_positive": int((fold_d > 0).sum()), "folds_negative": int((fold_d < 0).sum()),
                 "sd_over_seeds": float(seed_d.std(ddof=1)) if len(seed_d) > 1 else np.nan,
                 "seeds_positive": int((seed_d > 0).sum()),
                 "per_fold_diff": json.dumps([round(float(x), 6) for x in fold_d.tolist()]),
                 "complete": bool(k == n_folds),
                 "uncertainty_note": "fold is paired unit; folds overlap in training data; descriptive only"}
            if complexity is not None and cand in complexity.index and base in complexity.index:
                for c in ("trainable_parameters", "total_macs", "flops_lower_bound"):
                    va, vb = complexity.loc[cand, c], complexity.loc[base, c]
                    r[f"{c}_increase"] = (va - vb) if pd.notna(va) and pd.notna(vb) else np.nan
            out.append(r)
    return pd.DataFrame(out)


def per_channel(preds, n_folds, seeds):
    out = []
    configs = sorted({k[0] for k in preds})
    for cfg in configs:
        for s in seeds:
            parts = [preds.get((cfg, k, s)) for k in range(n_folds)]
            parts = [p for p in parts if p is not None]
            if not parts:
                continue
            ch = np.concatenate([p["channels"] for p in parts])
            yy = np.concatenate([p["labels"] for p in parts])
            pp = np.concatenate([p["probs"] for p in parts])
            for c in sorted(set(ch.tolist())):
                use = ch == c
                m = classification_metrics(yy[use], pp[use], common.FIXED_THRESHOLD)
                out.append({"config": cfg, "seed": s, "channel": c, "folds_included": len(parts),
                            "n_segments": int(use.sum()), "n_anomalies": int(yy[use].sum()),
                            "rare_channel_warning": bool(use.sum() < 30 or yy[use].sum() < 5), **m})
    return pd.DataFrame(out)


def write_oof(out: Path, preds, df, n_folds, seeds):
    d = out / "oof_predictions"
    d.mkdir(exist_ok=True)
    theta = {(r.config, r.fold, r.seed): getattr(r, "nested_theta", np.nan) for r in df.itertuples()}
    for cfg in sorted({k[0] for k in preds}):
        for s in seeds:
            parts = []
            for k in range(n_folds):
                p = preds.get((cfg, k, s))
                if p is None:
                    continue
                parts.append(pd.DataFrame({"row": p["rows"], "segment_id": p["segment_ids"], "channel": p["channels"],
                                           "label": p["labels"], "outer_fold": k, "prob": p["probs"],
                                           "nested_theta": theta.get((cfg, k, s), np.nan)}))
            if parts:
                common.atomic_csv(d / f"{cfg}_seed{s}.csv", pd.concat(parts).sort_values("row"))


def compute_complexity(out: Path, df, project_root):
    """Parameters, MACs, FLOP lower bound, latency, file size, training time, feature time."""
    import torch
    import models
    import dataset_adapter
    import feature_pipeline as fp
    names = json.loads((out / "FEATURE_CONTRACT.json").read_text())["feature_names"]
    configs = models.make_configs(names)
    feat_time = {}
    try:
        paths = dataset_adapter.discover_inputs(project_root)
        rows = dataset_adapter.load_training_only(paths, expect_counts=False)
        cal_file = out / "fold_calibration" / "fold0_outer.json"
        cal = {c: (v["median"], v["scale"], v["cadence_s"]) for c, v in json.loads(cal_file.read_text())["channels"].items()}
        feat_time = fp.feature_extraction_time(rows, cal, names, n=128)
    except Exception as exc:  # timing is auxiliary; never fail the summary on it
        feat_time = {"error": repr(exc)}
    cuda = torch.cuda.is_available()
    torch.set_num_threads(1)
    res = []
    present = set(df.config) if len(df) else set()
    for cfg in configs:
        if cfg["name"] not in present:
            continue
        g = df[df.config == cfg["name"]]
        ck = sorted((out / "runs" / cfg["name"]).glob("fold*/seed*/model.*"))
        r = {"config": cfg["name"], "kind": cfg["kind"], "n_features": len(cfg["cols"]),
             "model_file_bytes": ck[0].stat().st_size if ck else np.nan,
             "training_seconds_mean": g.training_seconds.mean(), "training_seconds_sd": g.training_seconds.std(ddof=1),
             "peak_gpu_mb_mean": g.peak_gpu_bytes.mean() / 2 ** 20 if g.peak_gpu_bytes.notna().any() else np.nan,
             "feature_extraction_ms_per_segment_110": feat_time.get("engineered_110_ms_per_segment", np.nan),
             "waveform_preprocessing_ms_per_segment": feat_time.get("waveform_256_ms_per_segment", np.nan),
             "cpu_threads_for_latency": 1,
             "latency_note": "host CPU / GPU forward pass only, batch 1, warm; NOT MCU latency; preprocessing separate"}
        if cfg["kind"] == "histgb":
            import joblib
            import time
            r.update(trainable_parameters=np.nan, dense_macs=np.nan, conv_macs=np.nan, total_macs=np.nan,
                     flops_lower_bound=np.nan, flop_convention="N/A for tree ensembles (not zero)")
            if ck:
                clf = joblib.load(ck[0])["model"]
                x = np.zeros((1, len(cfg["cols"])))
                for _ in range(10):
                    clf.predict_proba(x)
                arr = []
                for _ in range(100):
                    t0 = time.perf_counter_ns()
                    clf.predict_proba(x)
                    arr.append((time.perf_counter_ns() - t0) / 1e6)
                r.update(cpu_latency_ms_p50=float(np.median(arr)), cpu_latency_ms_p95=float(np.percentile(arr, 95)),
                         hist_trees=int(clf.n_iter_))
        else:
            m = models.make_model(cfg)
            r.update(models.complexity(cfg, m))
            r["cpu_latency_ms_p50"], r["cpu_latency_ms_p95"] = models.latency(m, len(cfg["cols"]), torch.device("cpu"))
            if cuda:
                r["gpu_latency_ms_p50"], r["gpu_latency_ms_p95"] = models.latency(models.make_model(cfg), len(cfg["cols"]),
                                                                                  torch.device("cuda"))
        res.append(r)
    return pd.DataFrame(res)


def figures(out: Path, summ, df, pair):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = out / "figures"
    fd.mkdir(exist_ok=True)
    prim = [c for c in ["FCNN_18", "FCNN_27", "FCNN_101", "FCNN_110", "OPS_raw", "OPS_101", "OPS_110",
                        "HistGB_18", "HistGB_110"] if c in set(df.config)]
    for metric in ("f1", "pr_auc"):
        fig, ax = plt.subplots(figsize=(8, 3.6))
        for i, c in enumerate(prim):
            fm = df[df.config == c].groupby("fold")[metric].mean()
            ax.bar(i, fm.mean(), color="#4C72B0" if c.startswith("FCNN") else "#55A868" if c.startswith("OPS") else "#8C8C8C",
                   alpha=.75)
            ax.scatter(np.full(len(fm), i) + np.linspace(-.15, .15, len(fm)), fm.values, s=12, color="k", zorder=3)
        ax.set_xticks(range(len(prim)))
        ax.set_xticklabels(prim, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(f"{metric.upper()} (outer folds, seed-averaged)")
        lo = df[df.config.isin(prim)][metric].min()
        ax.set_ylim(max(0, lo - 0.05), 1.0)
        ax.set_title(f"V4 nested CV: {metric.upper()} at threshold 0.5 (dots = folds)", fontsize=9)
        fig.tight_layout()
        fig.savefig(fd / f"primary_{metric}.pdf")
        fig.savefig(fd / f"primary_{metric}.png", dpi=160)
        plt.close(fig)
    if pair is not None and len(pair):
        for metric in ("f1", "pr_auc"):
            p = pair[pair.metric == metric]
            if p.empty:
                continue
            fig, ax = plt.subplots(figsize=(7, 0.35 * len(p) + 1))
            lab = [f"{a} - {b}" for a, b in zip(p.candidate, p.baseline)]
            ax.errorbar(p.mean_diff, range(len(p)), xerr=[p.mean_diff - p.ci95_low_descriptive,
                                                         p.ci95_high_descriptive - p.mean_diff], fmt="o", ms=4)
            for i, s in enumerate(p.per_fold_diff):
                v = json.loads(s)
                ax.scatter(v, np.full(len(v), i), s=8, color="grey", zorder=1)
            ax.axvline(0, color="k", lw=.8)
            ax.set_yticks(range(len(p)))
            ax.set_yticklabels(lab, fontsize=7)
            ax.set_xlabel(f"paired {metric.upper()} difference (fold mean, descriptive 95% t-interval)")
            fig.tight_layout()
            fig.savefig(fd / f"paired_{metric}.pdf")
            fig.savefig(fd / f"paired_{metric}.png", dpi=160)
            plt.close(fig)


def latex(out: Path, summ, pair, cx):
    td = out / "latex_tables"
    td.mkdir(exist_ok=True)

    def f(x, n=3):
        return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{OPS-SAT V4 training-only 5-fold CV (segment-disjoint, channel/class-stratified; "
             r"5 paired seeds; threshold 0.5). Mean $\pm$ SD over folds of seed-averaged scores. "
             r"Development estimates of reconstructed, preselected architectures, not official-test results.}",
             r"\begin{tabular}{lrrrrr}\toprule", r"Model & F1 & PR-AUC & ROC-AUC & MCC & Runs\\\midrule"]
    for r in summ.itertuples():
        lines.append(f"{r.config.replace('_', chr(92) + '_')} & {f(r.f1_mean)}$\\pm${f(r.f1_sd_over_folds)} & "
                     f"{f(r.pr_auc_mean)}$\\pm${f(r.pr_auc_sd_over_folds)} & {f(r.roc_auc_mean)} & {f(r.mcc_mean)} & "
                     f"{r.runs_completed}/{r.runs_expected}\\\\")
    lines += [r"\bottomrule\end{tabular}\label{tab:v4_cv}\end{table}"]
    common.atomic_write_text(td / "table_cv_summary.tex", "\n".join(lines) + "\n")
    if pair is not None and len(pair):
        p = pair[pair.metric.isin(["f1", "pr_auc"])]
        lines = [r"\begin{table}[t]\centering\small",
                 r"\caption{Paired differences (candidate $-$ baseline). Fold = paired unit (seed-averaged); "
                 r"interval is a descriptive $t_{4}$ interval because folds share training data.}",
                 r"\begin{tabular}{llrrrc}\toprule",
                 r"Candidate & Baseline & Metric & $\Delta$ & 95\% interval & Folds $>0$\\\midrule"]
        for r in p.itertuples():
            lines.append(f"{r.candidate.replace('_', chr(92) + '_')} & {r.baseline.replace('_', chr(92) + '_')} & "
                         f"{r.metric.replace('_', '-').upper()} & {r.mean_diff:+.4f} & "
                         f"[{f(r.ci95_low_descriptive, 4)}, {f(r.ci95_high_descriptive, 4)}] & {r.folds_positive}/{r.n_folds}\\\\")
        lines += [r"\bottomrule\end{tabular}\label{tab:v4_paired}\end{table}"]
        common.atomic_write_text(td / "table_paired.tex", "\n".join(lines) + "\n")
    if cx is not None and len(cx):
        lines = [r"\begin{table}[t]\centering\small",
                 r"\caption{Model complexity. FLOPs = 2$\times$(dense+conv MACs), batch 1, lower bound (normalisation, "
                 r"activations, attention weighting excluded). Host latencies are not MCU latencies.}",
                 r"\begin{tabular}{lrrrr}\toprule", r"Model & Params & MACs & CPU ms (p50) & Train s\\\midrule"]
        for r in cx.itertuples():
            par = "--" if not np.isfinite(r.trainable_parameters) else f"{int(r.trainable_parameters):,}"
            mac = "--" if not np.isfinite(r.total_macs) else f"{int(r.total_macs):,}"
            lines.append(f"{r.config.replace('_', chr(92) + '_')} & {par} & {mac} & {f(getattr(r, 'cpu_latency_ms_p50', np.nan))} & "
                         f"{f(r.training_seconds_mean, 1)}\\\\")
        lines += [r"\bottomrule\end{tabular}\label{tab:v4_complexity}\end{table}"]
        common.atomic_write_text(td / "table_complexity.tex", "\n".join(lines) + "\n")


def experiment_summary(out, manifest, summ, pair, df, failed, nested_summ, expected_tasks):
    L = [f"# {common.CAMPAIGN_NAME} — Experiment summary", ""]
    L += ["## Status", "",
          f"- Completed tasks: **{len(df)}** of {expected_tasks} expected.",
          f"- Failed tasks: **{len(failed)}**" + (" (see FAILED_TASKS.json)" if failed else ""),
          f"- Mode: `{manifest.get('mode')}`; epochs: {manifest.get('epochs')}; seeds: {manifest.get('seeds')}.",
          "- Official test set (529 segments): **excluded** from calibration, training, thresholds, metrics and comparisons.",
          ""]
    L += ["## Validation protocol", "",
          f"- Decision: **{manifest.get('grouped_cv_decision')}** → protocol `{manifest.get('protocol')}`."]
    if manifest.get("independence_limitation"):
        L += [f"- **Limitation:** {manifest['independence_limitation']}",
              "- These are therefore *segment-disjoint* (not grouped) estimates and are labelled SECONDARY protocol."]
    L += [f"- {manifest.get('hyperparameter_status')}", f"- {manifest.get('architecture_status')}",
          "- Nested thresholds were chosen on inner-fold OOF predictions only and applied unchanged to outer folds.",
          "- All numbers below are training-partition cross-validation estimates and remain **exploratory**; "
          "they are not official-test results and not comparable to published figures.", ""]
    if len(summ):
        L += ["## Fixed-threshold (0.5) results", "",
              "| Config | Role | Runs | F1 | SD(folds) | PR-AUC | SD(folds) | ROC-AUC | MCC | FP | FN |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in summ.itertuples():
            L.append(f"| {r.config} | {r.role} | {r.runs_completed}/{r.runs_expected} | {r.f1_mean:.4f} | "
                     f"{r.f1_sd_over_folds:.4f} | {r.pr_auc_mean:.4f} | {r.pr_auc_sd_over_folds:.4f} | "
                     f"{r.roc_auc_mean:.4f} | {r.mcc_mean:.4f} | {r.fp_mean:.1f} | {r.fn_mean:.1f} |")
        L.append("")
    if nested_summ is not None and len(nested_summ):
        L += ["## Nested-threshold results (inner-fold selected θ)", "", "| Config | Runs | θ mean | F1 | PR-AUC |",
              "|---|---|---|---|---|"]
        for r in nested_summ.itertuples():
            L.append(f"| {r.config} | {r.runs} | {r.theta_mean:.3f} | {r.nested_f1_mean:.4f} | {r.pr_auc_mean:.4f} |")
        L.append("")
    if pair is not None and len(pair):
        L += ["## Main paired contrasts (fold = paired unit; descriptive intervals)", "",
              "| Candidate − Baseline | Metric | Δ mean | 95% t-interval (df=k−1) | folds >0 | SD over seeds |",
              "|---|---|---|---|---|---|"]
        for r in pair[pair.metric.isin(["f1", "pr_auc", "fp", "fn"])].itertuples():
            L.append(f"| {r.candidate} − {r.baseline} | {r.metric} | {r.mean_diff:+.4f} | "
                     f"[{r.ci95_low_descriptive:+.4f}, {r.ci95_high_descriptive:+.4f}] | {r.folds_positive}/{r.n_folds} | "
                     f"{r.sd_over_seeds:.4f} |")
        L += ["", "Interpretation guardrails: five folds give limited power; the 25 fold×seed runs are correlated and are "
              "not 25 independent datasets. Treat intervals as descriptive.", ""]
    common.atomic_write_text(out / "EXPERIMENT_SUMMARY.md", "\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=str(common.PROJECT_ROOT_DEFAULT))
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-complexity", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else Path(a.project_root) / common.RESULTS_REL
    manifest = json.loads((out / "RUN_MANIFEST.json").read_text())
    df, preds = load_records(out)
    if df.empty:
        print("No completed tasks found", file=sys.stderr)
        return 1
    seeds = manifest["seeds"]
    n_folds = len(manifest["fold_index_hashes"])
    failed = json.loads((out / "FAILED_TASKS.json").read_text()) if (out / "FAILED_TASKS.json").exists() else []
    contract = json.loads((out / "FEATURE_CONTRACT.json").read_text())
    expected_tasks = len(contract["configs"]) * n_folds * len(seeds) if manifest["mode"] == "full" else len(df)
    order = [c for c in contract["configs"] if c in set(df.config)]
    df["config"] = pd.Categorical(df.config, order, ordered=True)
    df = df.sort_values(["config", "fold", "seed"]).reset_index(drop=True)
    df["config"] = df.config.astype(str)
    common.atomic_csv(out / "per_fold_seed_metrics.csv", df)
    summ = config_summary(df, preds, n_folds, seeds)
    common.atomic_csv(out / "fixed_threshold_summary.csv", summ)
    nested_summ = None
    if "nested_theta" in df:
        nd = df.dropna(subset=["nested_theta"])
        cols = ["experiment_id", "config", "role", "fold", "seed", "nested_theta", "nested_inner_f1"] + \
               [f"nested_{m}" for m in SUMMARY_METRICS] + ["f1", "pr_auc"]
        common.atomic_csv(out / "nested_threshold_results.csv", nd[cols])
        nested_summ = nd.groupby("config", sort=False).agg(runs=("nested_f1", "size"), theta_mean=("nested_theta", "mean"),
                                                           theta_sd=("nested_theta", "std"),
                                                           nested_f1_mean=("nested_f1", "mean"),
                                                           fixed_f1_mean=("f1", "mean"),
                                                           pr_auc_mean=("pr_auc", "mean")).reset_index()
        common.atomic_csv(out / "nested_threshold_summary.csv", nested_summ)
    cx = None
    if not a.no_complexity:
        cx = compute_complexity(out, df, a.project_root)
        common.atomic_csv(out / "model_complexity.csv", cx)
    pair = paired(df, cx.set_index("config") if cx is not None and len(cx) else None, n_folds)
    if pair.empty:
        pair = pd.DataFrame(columns=["candidate", "baseline", "contrast", "metric", "n_pairs", "n_folds", "mean_diff",
                                     "note"])
    common.atomic_csv(out / "paired_improvements.csv", pair)
    feat = summ[summ.config.isin(FEATURE_SETS)].copy()
    ref = {"fcnn": "FCNN_18", "ops": "OPS_raw", "histgb": "HistGB_18"}
    for m in ("f1", "pr_auc"):
        feat[f"{m}_delta_vs_family_baseline"] = [
            r[f"{m}_mean"] - summ.set_index("config").loc[ref[r["kind"]], f"{m}_mean"]
            if ref[r["kind"]] in set(summ.config) else np.nan for _, r in feat.iterrows()]
    common.atomic_csv(out / "feature_ablation_summary.csv", feat)
    arch_rows = []
    s_idx = summ.set_index("config")
    for base, variants in ARCH_SETS:
        for v in [base] + variants:
            if v in s_idx.index:
                rr = s_idx.loc[v]
                arch_rows.append({"reference": base, "config": v, "runs": rr.runs_completed,
                                  **{f"{m}_mean": rr[f"{m}_mean"] for m in ("f1", "pr_auc", "roc_auc", "mcc")},
                                  "f1_delta_vs_reference": rr.f1_mean - s_idx.loc[base].f1_mean if base in s_idx.index else np.nan,
                                  "pr_auc_delta_vs_reference": rr.pr_auc_mean - s_idx.loc[base].pr_auc_mean if base in s_idx.index else np.nan})
    if arch_rows:
        common.atomic_csv(out / "architecture_ablation_summary.csv", pd.DataFrame(arch_rows))
    pc = per_channel(preds, n_folds, seeds)
    common.atomic_csv(out / "per_channel_results.csv", pc)
    write_oof(out, preds, df, n_folds, seeds)
    figures(out, summ, df, pair)
    latex(out, summ, pair, cx)
    experiment_summary(out, manifest, summ, pair, df, failed, nested_summ, expected_tasks)
    print(f"Summary written: {out} ({len(df)} completed tasks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
