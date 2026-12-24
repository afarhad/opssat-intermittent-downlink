"""Independent recomputation of the online results from the raw logs (no code shared with analyze_run.py / exp1 / exp34).

  python/.venv/bin/python analysis/verify/recompute_online.py   -> analysis/verify/online_recomputed.csv
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
M, X = ROOT / "online/results/matrix_v1", ROOT / "online/results/matrix_extra"
SC = {"S0": M, "PER005": X, "PER010": X, "S1": M, "S2": M, "EL05_PER020": X, "S3": M}
T = pd.read_csv(M / "replay_truth_used.csv")
G = pd.read_csv(ROOT / "online/ns3_histgb/golden/reference_scores.csv", usecols=["segment_id", "decision", "probability"]).set_index("segment_id")
NS = 1e9


def f1(y, p):
    tp, fp, fn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
    return (2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan), (tp / (tp + fp) if tp + fp else np.nan), tp


def run(job):
    s, r = job
    d = pd.read_csv(r / "ground_unit_decisions.csv")
    fr = pd.read_csv(r / "spacecraft_frames.csv")
    rx = pd.read_csv(r / "ground_frames_rx.csv")
    st, se = fr[fr.event == "stored"], fr[fr.event == "sent_to_feeder_mac"]
    ok = rx[(rx.status == "valid") & (rx.intake == "accepted")].drop_duplicates(["unit", "frame_index"])
    n = st.groupby("unit").size()
    got = ok.groupby("unit").size().reindex(n.index, fill_value=0)
    smp = ok.groupby("unit").n_samples.sum().reindex(n.index, fill_value=0)
    t = T.set_index("unit").copy()
    comp = (got == n).reindex(t.index)
    miss = (got == 0).reindex(t.index)
    few = (~comp & ~miss & (smp < 4).reindex(t.index))
    part = ~comp & ~miss & ~few
    c = d[d.outcome == "classified"].set_index("unit")
    assert set(c.index) == set(t.index[comp | part]), (s, r)
    assert set(c.index[c.status == "complete"]) == set(t.index[comp])
    y, p = t.label.astype(bool), c.anomalous.reindex(t.index, fill_value=0).astype(bool)
    o = dict(scenario=s, seed=int(r.name[-2:]), frames=len(st), sent=len(se), delivered=100 * len(ok) / len(st), complete=comp.sum(), partial=part.sum(), few=few.sum(), missing=miss.sum(),
             complete_pct=100 * comp.mean(), complete_anom=100 * comp[y].mean(), complete_nom=100 * comp[~y].mean(), anom_share_complete=100 * y[comp].mean())
    o["f1_complete"], o["prec_complete"], tpc = f1(y[comp], p[comp])
    _, o["prec_partial"], tpp = f1(y[part], p[part]) if part.any() else (0, np.nan, 0)
    o["f1_all"] = f1(y[comp | part], p[comp | part])[0]
    o["recall_complete_only"], o["recall_partial_also"] = tpc / y.sum(), (tpc + tpp) / y.sum()
    g = G.loc[t.segment_id[comp]]
    o["offline_mismatch"] = int((g.decision.to_numpy() != p[comp].to_numpy()).sum())
    o["max_prob_diff"] = np.abs(g.probability.to_numpy() - c.probability.reindex(t.index[comp]).to_numpy()).max()
    lat = (c.decision_ns - t.last_acquisition_ns.reindex(c.index)) / NS / 3600
    cc = c.status == "complete"
    o.update(lat_med_all=lat.median(), lat_p95_all=lat.quantile(.95), lat_med_c=lat[cc].median(), lat_p95_c=lat[cc].quantile(.95), lat_max=lat.max())
    dt = lat[(c.anomalous == 1) & y.reindex(c.index)]
    o["lat_med_detected_anomalies"] = dt.median()
    o.update(feature_us=c.feature_us.median(), trees_us=c.inference_us.median(), wall_min=pd.read_csv(r / "run_summary.csv").wall_seconds[0] / 60)
    m = ok.merge(se[["unit", "frame_index", "time_ns"]], on=["unit", "frame_index"], suffixes=("", "_tx"))
    o["link_ms"] = ((m.time_ns - m.time_ns_tx) / 1e6).median()
    tx = se.time_ns / NS
    for i, (a, b) in enumerate([(0, 5000), (5000, 11000), (11000, 20000), (20000, 38000), (38000, 42000)], 1):
        o[f"frames_pass{i}"] = int(((tx >= a) & (tx < b)).sum())
        o[f"decided_pass{i}"] = int(((c.decision_ns / NS >= a) & (c.decision_ns / NS < b)).sum())
    # ---- reporting: states on the union of all breakpoints, evaluated at interval midpoints
    pl = pd.read_csv((X / "contact_plan_el05" if s.startswith("EL05") else M / "contact_plan") / "expected_contact.csv")
    W = [(a / 1e3, b / 1e3) for a, b, e in pl.itertuples(index=False) if e]
    for tau, grace in [(1800, 120), (1800, 60), (1800, 180), (300, 120), (900, 120), (3600, 120), (7200, 120)]:
        z = dict.fromkeys(("T", "L", "Lao", "fn", "fnao", "fa", "faao", "an", "anao", "TA", "none", "stale", "sil"), 0.)
        flagged = set()
        for ch, q in t.groupby("channel"):
            q = q.sort_values("last_acquisition_ns")
            e, lab = q.last_acquisition_ns.to_numpy() / NS, q.label.to_numpy()
            lo, hi = q.first_acquisition_ns.min() / NS, e.max()
            k = c[cc & (c.apid == ch)].sort_values("decision_ns")
            D, E, A = k.decision_ns.to_numpy() / NS, k.last_acq_ns.to_numpy() / NS, k.anomalous.to_numpy()
            newest = np.maximum.accumulate(E) if len(E) else E
            assert (newest == E).all()
            bp = np.unique(np.clip(np.r_[lo, hi, e, D, E + tau, [a for a, b in W], [a + grace for a, b in W], [b for a, b in W]], lo, hi))
            mid, dt = (bp[1:] + bp[:-1]) / 2, np.diff(bp) / 3600
            i, j = np.searchsorted(D, mid) - 1, np.searchsorted(e, mid) - 1
            ref = np.where(j >= 0, lab[j], -1)
            has = i >= 0
            sh = np.where(has, A[i] if len(A) else 0, -1)
            fresh = has & (mid - (E[i] if len(E) else 0) <= tau)
            con = np.any([(mid >= a + grace) & (mid < b) for a, b in W], axis=0)
            for key, v in dict(T=dt, L=dt * fresh, Lao=dt * has, fn=dt * (fresh & (sh == 0) & (ref == 1)), fnao=dt * ((sh == 0) & (ref == 1)), fa=dt * (fresh & (sh == 1) & (ref == 0)),
                               faao=dt * ((sh == 1) & (ref == 0)), an=dt * (fresh & (sh == 1) & (ref == 1)), anao=dt * ((sh == 1) & (ref == 1)), TA=dt * (ref == 1), none=dt * ~has,
                               stale=dt * (has & ~fresh), sil=dt * (has & ~fresh & con)).items():
                z[key] += v.sum()
            w3 = (mid > 11000) & (mid < 20000)
            if (dt * (has & ~fresh & con & w3)).sum() > 1e-9:
                flagged.add(ch)
        u = "" if (tau, grace) == (1800, 120) else f"_t{tau // 60}_g{grace}"
        o.update({f"T{u}": z["T"], f"cov_aa{u}": 100 * z["L"] / z["T"], f"cov_ao{u}": 100 * z["Lao"] / z["T"], f"err_aa{u}": 100 * (z["fn"] + z["fa"]) / z["L"], f"err_ao{u}": 100 * (z["fnao"] + z["faao"]) / z["Lao"],
                  f"fn_aa{u}": z["fn"], f"fn_ao{u}": z["fnao"], f"fa_aa{u}": z["fa"], f"fa_ao{u}": z["faao"], f"an_aa{u}": 100 * z["an"] / z["TA"], f"an_ao{u}": 100 * z["anao"] / z["TA"],
                  f"nolabel{u}": 100 * z["none"] / z["T"], f"stale{u}": 100 * z["stale"] / z["T"], f"silence{u}": 100 * z["sil"] / z["T"], f"silent_ch_pass3{u}": len(flagged)})
    return o


if __name__ == "__main__":
    jobs = [(s, r) for s, b in SC.items() for r in sorted((b / s).glob("seed_??"))]
    with ProcessPoolExecutor(12) as ex:
        R = pd.DataFrame(list(ex.map(run, jobs)))
    R.to_csv(ROOT / "analysis/verify/online_recomputed.csv", index=False)
    m = R.groupby("scenario", sort=False).mean(numeric_only=True)
    print(len(R), "runs; offline mismatches", R.offline_mismatch.sum(), "max probability difference", R.max_prob_diff.max())
    # comparison with the CSV files behind the tables
    P = pd.read_csv(ROOT / "analysis/results/exp34_per_elevation/per_seed.csv").set_index(["scenario", "seed"])
    K = pd.read_csv(ROOT / "analysis/results/exp1_risk_coverage/per_seed_with_extra.csv").query("tau_min == 30").set_index(["scenario", "seed", "policy"])
    r = R.set_index(["scenario", "seed"])
    ao, aa = (K.xs(p, level="policy").loc[r.index] for p in ("always_shown", "contact"))
    P = P.loc[r.index]
    cmp = {"delivered": 100 * P.frame_delivery_ratio, "complete": P.units_complete, "partial": P.units_partial, "few": P.units_insufficient, "missing": P.units_missing, "f1_complete": P.f1_complete if "f1_complete" in P else None,
           "recall_complete_only": P.recall_system_complete_only, "recall_partial_also": P.recall_system, "f1_all": P.f1_classified, "lat_med_c": P.latency_median_complete_s / 3600, "lat_p95_c": P.latency_p95_complete_s / 3600,
           "lat_med_all": P.latency_median_s / 3600, "lat_p95_all": P.latency_p95_s / 3600, "cov_ao": 100 * ao.coverage, "cov_aa": 100 * aa.coverage, "err_ao": 100 * ao.conditional_error, "err_aa": 100 * aa.conditional_error,
           "fn_ao": ao.false_nominal_h, "fn_aa": aa.false_nominal_h, "fa_ao": ao.false_anomalous_h, "fa_aa": aa.false_anomalous_h, "an_ao": 100 * ao.anomalous_time_shown, "an_aa": 100 * aa.anomalous_time_shown,
           "nolabel": 100 * ao.no_label_yet, "stale": 100 * aa.withheld, "silence": 100 * aa.W_silence_h / aa["T_h"]}
    for k, v in cmp.items():
        print(f"{k:22s} largest difference from the stored CSV over {len(r)} runs: {np.nanmax(np.abs(r[k] - v)):.2e}")
    print(m.round(3).T.to_string())
