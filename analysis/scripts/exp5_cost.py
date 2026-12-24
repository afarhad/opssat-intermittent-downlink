"""Experiment 5: cost per segment of HistGB (proposed), FCNN, OpsSatNet and XGBoost, all in Python.

Same machine, same process, one CPU thread, batch size 1, the same 1,594 TRAINING segments, starting from the raw samples
(times and values) and ending at the anomaly decision. The stored official-test models (seed 42) are loaded, not trained.
The official test partition is not read.

  HistGB    18 benchmark statistics + 83 engineered descriptors        -> scikit-learn predict_proba
  XGBoost   the same + 9 channel indicators (110 inputs)               -> XGBClassifier.predict_proba
  FCNN      18 benchmark statistics + stored robust scaler             -> PyTorch, CPU
  OpsSatNet 256-point resampling + z-score + sensor type               -> PyTorch, CPU

The project code reads the 18 statistics ready-made from dataset.csv, so they are computed here (stats18) and checked
against dataset.csv first. All other preparation uses the original functions.
Stages (input preparation, inference) are timed inside one call; end-to-end is the time of the whole call.
Order "mixed": models in a new random order for every segment, so that background load affects them equally, but each
model finds the CPU caches filled by the others. Order "block": each model alone, with its own warm-up, blocks in random
order (the usual benchmark setting). Wall time is the
reported quantity; CPU time of the thread is stored as a check of the influence of other processes.

  python/.venv/bin/python analysis/scripts/exp5_cost.py [--repeats 5] [--tag idle]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"  # before any numeric import

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from time import perf_counter_ns as wall, thread_time_ns as cpu  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from joblib import load  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ROOT = Path(__file__).resolve().parents[2]
OFF = ROOT / "offline"
sys.path.insert(0, str(OFF / "OPS_SAT_HistGB_Study"))
import hs_core as hc  # noqa: E402

V = hc.attach(OFF).attach_v4()
da, fp, md = V["dataset_adapter"], V["fp"], V["models"]
from sota_recovery.features import CHANNELS, ORIG_FEATURES, waveform_and_features  # noqa: E402

CAMP = OFF / "opssat_study/results/offline_campaigns"
HG, OT = CAMP / "histgb_study/test_histgb", CAMP / "feature_transfer_fc_ops_v4_official_test/runs"
OUT = ROOT / "analysis/results/exp5_cost"
NAMES = {"HistGB": "HistGB, proposed (101)", "XGBoost": "XGBoost (110)", "FCNN": "FCNN (18)", "OpsSatNet": "OpsSatNet (raw)"}


def peaks(x):
    return len(find_peaks(x, prominence=0.1 * (x.max() - x.min()))[0]) if len(x) > 2 else 0


def stats18(t, v, step):
    """The 18 benchmark statistics in ORIG_FEATURES order (definitions as in feature_builder.hpp)."""
    n, m = len(v), v.mean()
    c = v - m
    c2 = c * c
    var = c2.mean()
    sd = var ** .5
    skew, kurt = ((c2 * c).mean() / (var * sd), (c2 * c2).mean() / (var * var) - 3) if sd > 0 else (0., 0.)
    dur = float(np.floor(t[-1] - t[0] + 1e-6) % 86400)
    gap = np.floor(np.diff(t) + 1e-6) % 86400
    d1 = np.diff(v)
    d2 = np.diff(d1)
    return np.array([m, var, sd, skew, kurt, n, dur, n * step, (gap * gap).sum(), var / dur if dur > 0 else 0., var / n,
                     peaks(v), peaks(np.convolve(v, np.full(10, .1), "same")), peaks(np.convolve(v, np.full(20, .05), "same")),
                     peaks(d1) if len(d1) else 0, peaks(d2) if len(d2) else 0,
                     d1.var() if len(d1) else 0., d2.var() if len(d2) else 0.], np.float32)


def tree_x(r, cal, onehot):
    x = np.zeros((1, 110 if onehot else 101), np.float32)
    x[0, :18] = stats18(r["t"], r["v"], r["step"])
    x[0, 18:101] = waveform_and_features(r["t"], r["v"], cal[r["channel"]], 128)[1]
    if onehot:
        x[0, 101 + CHANNELS.index(r["channel"])] = 1
    x = np.clip(np.nan_to_num(x, nan=0, posinf=0, neginf=0), -1e9, 1e9)
    return np.clip(x, -1e7, 1e7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--tag", default="")
    ap.add_argument("--order", choices=["mixed", "block"], default="mixed",
                    help="mixed: new model order for every segment; block: each model alone, with its own warm-up")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sfx = f"_{a.tag}" if a.tag else ""
    paths = da.discover_inputs(OFF)
    rows = da.load_training_only(paths, expect_counts=True)
    step = pd.read_csv(paths["dataset_csv"], usecols=["channel", "segment", "train", "sampling"]).query("train == 1")
    step = {f"{c}::{s}": float(k) for c, s, k in zip(step.channel, step.segment, step.sampling)}
    for r in rows:
        r["step"] = step[r["id"]]
    cal = {k: tuple(v) for k, v in json.loads((HG / "features_meta.json").read_text())["calibration"].items()}

    # ---- frozen models
    lk = load(HG / "models/LOCKED_seed42.joblib")
    hgb, xgb = lk["model"], load(HG / "models/XGBOOST_F110_seed42.joblib")["model"]
    assert lk["cols"] == list(range(101))
    xgb.set_params(n_jobs=1)
    nets, scaler = {}, {}
    cfgs = {c["name"]: c for c in md.make_configs(da.load_feature_names(paths))}
    for k, nm in (("FCNN", "FCNN_18"), ("OpsSatNet", "OPS_raw")):
        d = OT / nm / "seed42"
        nets[k] = md.make_model(cfgs[nm])
        nets[k].load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=False)["state_dict"])
        nets[k].eval()
        scaler[k] = fp.TabularScaler.from_state(json.loads((d / "preprocessor.json").read_text()))
    seal = json.loads((HG / "SEAL.json").read_text())["models"]
    theta = {"HistGB": seal["LOCKED"]["theta"], "XGBoost": seal["XGBOOST_F110"]["theta"], "FCNN": .5, "OpsSatNet": .5}

    # ---- one complete call per model: raw samples -> (input ready) -> decision
    dummy_w, dummy_f, zero = torch.zeros(1, 256), torch.zeros(1, 1), torch.zeros(1, dtype=torch.int64)

    def prep(k, r):
        if k in ("HistGB", "XGBoost"):
            return tree_x(r, cal, k == "XGBoost")
        if k == "FCNN":
            x = np.clip(np.nan_to_num(stats18(r["t"], r["v"], r["step"])[None], nan=0, posinf=0, neginf=0), -1e9, 1e9)
            return torch.from_numpy(scaler[k].transform(x)), dummy_w, zero
        return dummy_f, torch.from_numpy(fp.raw_waveforms([r], [0])), torch.from_numpy(fp.sensor_types([r], [0]))

    def infer(k, x):
        if k == "HistGB":
            p = hgb.predict_proba(x)[0, 1]
        elif k == "XGBoost":
            p = xgb.predict_proba(x)[0, 1]
        else:
            p = torch.sigmoid(nets[k](*x)).item()
        return p, p >= theta[k]

    # ---- check of the inputs before any timing
    S = np.array([stats18(r["t"], r["v"], r["step"]) for r in rows])
    B = np.array([r["official"] for r in rows])
    bad = np.abs(S - B) > 1e-4 * np.maximum(np.abs(B), 1e-12)
    chk = pd.DataFrame(dict(descriptor=ORIG_FEATURES, segments_differing=bad.sum(0),
                            max_abs_diff=np.abs(S - B).max(0)))
    names = da.load_feature_names(paths)
    X = fp.make_features(rows, np.arange(len(rows)), cal, names)
    W = torch.from_numpy(fp.raw_waveforms(rows, np.arange(len(rows))))
    sens = torch.from_numpy(fp.sensor_types(rows, np.arange(len(rows))))
    with torch.inference_mode():
        T = np.clip(X, -1e7, 1e7)
        orig = {"HistGB": hgb.predict_proba(T[:, :101])[:, 1], "XGBoost": xgb.predict_proba(T)[:, 1],
                "FCNN": torch.sigmoid(nets["FCNN"](torch.from_numpy(scaler["FCNN"].transform(X)), W, sens)).numpy(),
                "OpsSatNet": torch.sigmoid(nets["OpsSatNet"](torch.zeros(len(X), 1), W, sens)).numpy()}
        here = {k: np.array([infer(k, prep(k, r))[0] for r in rows]) for k in NAMES}
    print(chk.to_string(index=False))
    agree = {k: dict(decisions_differing=int(((here[k] >= theta[k]) != (orig[k] >= theta[k])).sum()),
                     max_abs_probability_diff=float(np.abs(here[k] - orig[k]).max())) for k in NAMES}
    print("batch-1 path against the original pipeline (1,594 training segments):", json.dumps(agree, indent=1))
    chk.to_csv(OUT / "stats18_check.csv", index=False)

    # ---- timing
    rng, keys, rec = np.random.default_rng(0), list(NAMES), []
    load0 = os.getloadavg()
    with torch.inference_mode():
        for i in rng.integers(0, len(rows), a.warmup):
            for k in keys:
                infer(k, prep(k, rows[i]))
        for rep in range(a.repeats):
            if a.order == "mixed":
                calls = [(i, j) for i in rng.permutation(len(rows)) for j in rng.permutation(4)]
            else:
                calls = [(i, j) for j in rng.permutation(4) for i in [*(-1 - rng.integers(0, len(rows), a.warmup)),
                                                                    *rng.permutation(len(rows))]]
            for i, j in calls:
                    k, r = keys[j], rows[i if i >= 0 else -1 - i]
                    c0, w0 = cpu(), wall()
                    x = prep(k, r)
                    w1 = wall()
                    infer(k, x)
                    w2, c2 = wall(), cpu()
                    if i < 0:  # warm-up call
                        continue
                    rec.append((k, rep, i, len(r["v"]), (w1 - w0) / 1e6, (w2 - w1) / 1e6, (w2 - w0) / 1e6, (c2 - c0) / 1e6))
    d = pd.DataFrame(rec, columns=["model", "repeat", "segment", "samples", "prep_ms", "infer_ms", "e2e_ms", "e2e_cpu_ms"])
    d.to_csv(OUT / f"timings{sfx}.csv.gz", index=False)
    size = {"HistGB": [HG / "models/LOCKED_seed42.joblib"], "XGBoost": [HG / "models/XGBOOST_F110_seed42.joblib"],
            "FCNN": [OT / "FCNN_18/seed42/model.pt"], "OpsSatNet": [OT / "OPS_raw/seed42/model.pt"]}
    par = {"HistGB": f"{hgb.n_iter_} trees", "XGBoost": f"{xgb.get_booster().num_boosted_rounds()} trees",
           **{k: f"{sum(p.numel() for p in n.parameters())} parameters" for k, n in nets.items()}}
    out = []
    for k in keys:
        g = d[d.model == k]
        r = dict(model=NAMES[k], calls=len(g))
        for c in ("prep_ms", "infer_ms", "e2e_ms", "e2e_cpu_ms"):
            r[c[:-3] + "_median_ms"], r[c[:-3] + "_p95_ms"] = g[c].median(), g[c].quantile(.95)
        q = g.groupby("repeat").e2e_ms.median()
        r.update(e2e_median_min_over_repeats=q.min(), e2e_median_max_over_repeats=q.max(),
                 size_kB=sum(f.stat().st_size for f in size[k]) / 1000, structure=par[k])
        out.append(r)
    out = pd.DataFrame(out)
    out.to_csv(OUT / f"summary{sfx}.csv", index=False)
    print(out.round(3).to_string(index=False))
    import sklearn
    import xgboost
    json.dump(dict(order=a.order, cpu=next(x.split(":")[1].strip() for x in open("/proc/cpuinfo") if "model name" in x), threads=1, batch=1,
                   warmup_calls_per_model=a.warmup, repeats=a.repeats, segments=len(rows), load_average_start=load0,
                   load_average_end=os.getloadavg(), python=platform.python_version(), numpy=np.__version__,
                   torch=torch.__version__, sklearn=sklearn.__version__, xgboost=xgboost.__version__, agreement=agree),
              open(OUT / f"environment{sfx}.json", "w"), indent=1)
    print("load average:", load0, os.getloadavg())


if __name__ == "__main__":
    main()
