"""Model cost for the ensemble campaign, using the same conventions as V4 (OPS_SAT_FeatureTransfer_V4/models.py).

MLP:    trainable parameters; batch-one MACs of every nn.Linear (forward hooks, as V4 count_macs);
        FLOPs lower bound = 2 x MACs (excludes LayerNorm, GELU, input scaling -> lower bound, as V4);
        warm batch-one latency, torch.set_num_threads(1), CPU and GPU (as V4 latency()).
HistGB: no MACs (trees compare, they do not multiply-accumulate). Reported instead:
        trees, internal (split) nodes, leaves, stored values (2 per split: feature index + threshold, 1 per leaf),
        expected comparisons per sample = sum over trees of the training-count-weighted leaf depth,
        worst-case comparisons = sum over trees of the maximum leaf depth. Averaged over all 25 saved models.
        CPU latency: predict_proba on one zero row, 10 warm-up + 100 timed calls (as V4).
Ensemble: parameters / MACs = MLP part; comparisons = HistGB part; latency measured end to end
        (scaling + MLP forward + HistGB predict_proba + averaging), CPU, one thread.

Reads saved models only; never trains. Writes <results>/model_complexity.csv.
"""
import argparse
import glob
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import ens_core as ec

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True, type=Path)
args = ap.parse_args()
RUNS = args.results / "runs"
torch.set_num_threads(1)
CUDA = torch.cuda.is_available()
NF = {"F18": 18, "F27": 27, "F101": 101, "F110": 110}


def load_mlp(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    center = np.asarray(ck["scaler"]["center"], np.float64)
    scale = np.asarray(ck["scaler"]["scale"], np.float64)
    m = ec.make_mlp(len(center), ck["widths"])
    m.load_state_dict(ck["state_dict"])
    # RobustScaler transform + clip, exactly as ens_core.preprocessing
    sc = lambda x: np.clip(np.nan_to_num((x - center) / scale, nan=0, posinf=0, neginf=0), -15, 15)  # noqa: E731
    return m.eval(), sc


def macs(model, d):
    tot, hooks = [0], []

    def hook(mod, inp, out):
        tot[0] += out.numel() * mod.in_features

    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(hook))
    with torch.no_grad():
        model(torch.zeros(1, d))
    for h in hooks:
        h.remove()
    return tot[0]


def lat_torch(model, d, device, repeats=200, warmup=20):
    model = model.to(device).eval()
    x = torch.zeros(1, d, device=device)
    sync = (lambda: torch.cuda.synchronize()) if device.type == "cuda" else (lambda: None)
    arr = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        sync()
        for _ in range(repeats):
            t0 = time.perf_counter_ns()
            model(x)
            sync()
            arr.append((time.perf_counter_ns() - t0) / 1e6)
    model.to("cpu")
    return float(np.median(arr)), float(np.percentile(arr, 95))


def lat_call(fn, repeats=100, warmup=10):
    for _ in range(warmup):
        fn()
    arr = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        arr.append((time.perf_counter_ns() - t0) / 1e6)
    return float(np.median(arr)), float(np.percentile(arr, 95))


def tree_stats(clf):
    internal = leaves = 0
    exp_cmp = worst = 0.0
    for it in clf._predictors:
        nodes = it[0].nodes
        lf = nodes[nodes["is_leaf"] == 1]
        internal += int((nodes["is_leaf"] == 0).sum())
        leaves += len(lf)
        exp_cmp += float((lf["count"] * lf["depth"]).sum() / max(1, lf["count"].sum()))
        worst += float(lf["depth"].max())
    return {"trees": len(clf._predictors), "split_nodes": internal, "leaves": leaves,
            "stored_values": 2 * internal + leaves, "expected_comparisons": exp_cmp, "worst_comparisons": worst}


rows = []
# ------------------------------------------------------------------ MLP components
for fs in NF:
    for d in ec.DEPTHS:
        name = f"MLP_{fs}_{d}"
        paths = sorted(glob.glob(str(RUNS / name / "fold*/seed*/model.pt")))
        m, _ = load_mlp(paths[0])
        mac = macs(m, NF[fs])
        r = {"model": name, "kind": "MLP", "features": fs, "n_features": NF[fs], "depth": d, "trees": None,
             "trainable_parameters": sum(p.numel() for p in m.parameters() if p.requires_grad),
             "macs": mac, "flops_lower_bound": 2 * mac, "model_file_bytes": Path(paths[0]).stat().st_size,
             "n_saved_models": len(paths)}
        r["cpu_latency_ms_p50"], r["cpu_latency_ms_p95"] = lat_torch(m, NF[fs], torch.device("cpu"))
        if CUDA:
            r["gpu_latency_ms_p50"], r["gpu_latency_ms_p95"] = lat_torch(m, NF[fs], torch.device("cuda"))
        rows.append(r)
        print(name, r["trainable_parameters"], mac, round(r["cpu_latency_ms_p50"], 4))

# ------------------------------------------------------------------ HistGB components
for fs in NF:
    for t in ec.TREES:
        name = f"HGB_{fs}_H{t}"
        paths = sorted(glob.glob(str(RUNS / name / "fold*/seed*/model.joblib")))
        st = pd.DataFrame([tree_stats(joblib.load(p)["model"]) for p in paths]).mean()
        clf = joblib.load(paths[0])["model"]
        x = np.zeros((1, NF[fs]))
        r = {"model": name, "kind": "HistGB", "features": fs, "n_features": NF[fs], "depth": None, "trees": t,
             "trainable_parameters": None, "macs": None, "flops_lower_bound": None,
             "model_file_bytes": Path(paths[0]).stat().st_size, "n_saved_models": len(paths), **st.to_dict()}
        r["cpu_latency_ms_p50"], r["cpu_latency_ms_p95"] = lat_call(lambda: clf.predict_proba(x))
        rows.append(r)
        print(name, round(st.expected_comparisons), round(st.stored_values), round(r["cpu_latency_ms_p50"], 4))

comp = pd.DataFrame(rows).set_index("model")

# ------------------------------------------------------------------ ensembles (all 64 by sum; latency for key ones)
KEY = {"ENS_F110_D3_H450", "ENS_F110_D2_H450", "ENS_F110_D2_H650", "ENS_F18_D3_H450", "ENS_F101_D3_H450"}
for fs in NF:
    for d in ec.DEPTHS:
        for t in ec.TREES:
            name, mn, hn = f"ENS_{fs}_{d}_H{t}", f"MLP_{fs}_{d}", f"HGB_{fs}_H{t}"
            a, b = comp.loc[mn], comp.loc[hn]
            r = {"model": name, "kind": "ENS", "features": fs, "n_features": NF[fs], "depth": d, "trees": t,
                 "trainable_parameters": a.trainable_parameters, "macs": a.macs, "flops_lower_bound": a.flops_lower_bound,
                 "model_file_bytes": a.model_file_bytes + b.model_file_bytes, "n_saved_models": a.n_saved_models}
            for k in ("split_nodes", "leaves", "stored_values", "expected_comparisons", "worst_comparisons"):
                r[k] = b[k]
            r["trees"] = t
            if name in KEY:
                m, sc = load_mlp(sorted(glob.glob(str(RUNS / mn / "fold*/seed*/model.pt")))[0])
                clf = joblib.load(sorted(glob.glob(str(RUNS / hn / "fold*/seed*/model.joblib")))[0])["model"]
                xr = np.zeros((1, NF[fs]))

                def run(m=m, sc=sc, clf=clf, xr=xr):
                    with torch.inference_mode():
                        pm = torch.sigmoid(m(torch.from_numpy(sc(xr).astype(np.float32)))).item()
                    ph = clf.predict_proba(np.clip(xr, -1e7, 1e7))[0, 1]
                    return 0.5 * (pm + ph)

                r["cpu_latency_ms_p50"], r["cpu_latency_ms_p95"] = lat_call(run, repeats=200, warmup=20)
                print(name, round(r["cpu_latency_ms_p50"], 4))
            rows.append(r)

# ------------------------------------------------------------------ V4 baselines, re-timed in this session
# Parameters / MACs from V4's own models.complexity (identical to V4 model_complexity.csv); latency re-measured
# here with V4's own models.latency so every model is timed in the same session on the same machine.
v4 = ec.attach_v4()
V4R = args.results.parent / "feature_transfer_fc_ops_v4_nested_cv"
import json  # noqa: E402
names = json.loads((V4R / "FEATURE_CONTRACT.json").read_text())["feature_names"]
cfgs = {c["name"]: c for c in v4["models"].make_configs(names)}
for name in ("FCNN_18", "FCNN_27", "FCNN_101", "FCNN_110", "OPS_raw", "OPS_18", "OPS_101", "OPS_110",
             "OPS_110_noBoth"):
    cfg = cfgs[name]
    torch.manual_seed(0)
    m = v4["models"].make_model(cfg)
    cx = v4["models"].complexity(cfg, m)
    ck = sorted((V4R / "runs" / name).glob("fold*/seed*/model.*"))
    r = {"model": name, "kind": "V4_" + cfg["kind"].upper(), "features": name.split("_", 1)[1],
         "n_features": len(cfg["cols"]), "depth": None, "trees": None,
         "trainable_parameters": cx["trainable_parameters"], "macs": cx["total_macs"],
         "flops_lower_bound": cx["flops_lower_bound"], "dense_macs": cx["dense_macs"], "conv_macs": cx["conv_macs"],
         "model_file_bytes": ck[0].stat().st_size if ck else None, "n_saved_models": len(ck)}
    r["cpu_latency_ms_p50"], r["cpu_latency_ms_p95"] = v4["models"].latency(m, len(cfg["cols"]), torch.device("cpu"))
    rows.append(r)
    print(name, r["trainable_parameters"], r["macs"], round(r["cpu_latency_ms_p50"], 4))
# V4 HistGB_110 has the same settings, features and folds as HGB_F110_H450 (predictions verified identical)
h = dict(next(x for x in rows if x["model"] == "HGB_F110_H450"))
h.update(model="HistGB_110", kind="V4_HISTGB", features="110")
rows.append(h)

out = pd.DataFrame(rows)
out["convention"] = np.where(out.kind == "HistGB", "trees: comparisons, no MACs",
                             "FLOPs = 2 x Linear MACs, batch 1 (lower bound, as V4); ENS adds HistGB comparisons")
out.to_csv(args.results / "model_complexity.csv", index=False)
print("wrote", args.results / "model_complexity.csv", len(out))
