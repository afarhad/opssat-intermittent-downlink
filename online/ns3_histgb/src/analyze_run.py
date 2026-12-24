"""Independent evaluator for one ns-3 HistGB ground-station run.

Reads only the run's logs plus evaluator-side references (never used by the simulator):
  replay truth (unit -> benchmark segment, label), the sealed model (for an independent
  re-score of the ground features), the offline golden decisions, and the contact plan.

Per-run outputs (JSON-serialisable dict) cover:
  delivery      frames/samples delivered, unit completeness
  detection     precision/recall/F1/MCC on classified, complete and partial units; system recall
  parity        C++ vs Python score/decision on the ground features; complete units vs offline decisions
  latency       acquisition-end -> decision, split into onboard wait, link and ground wait
  reporting     occupancy of each policy state (from the simulator log, re-derived independently)
  exposure      time the display contradicts the truth of the newest acquired unit, per policy
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HB = ROOT / "online/ns3_histgb"
NS = 1_000_000_000
STATES = ["nominal", "anomalous", "unknown", "contact_deferred", "unexpected_silence"]


def prf(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp, fp, fn, tn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum()), int((~y & ~p).sum())
    pr = tp / (tp + fp) if tp + fp else float("nan")
    rc = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else float("nan")
    return {"n": int(len(y)), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": pr, "recall": rc, "f1": f1,
            "mcc": mcc}


def load_plan(path):
    p = pd.read_csv(path)
    return [(int(r.start_ms) * 1_000_000, int(r.end_ms) * 1_000_000, bool(r.expected)) for r in p.itertuples()]


def contact_flags(plan, t, grace_ns):
    for a, b, e in plan:
        if a <= t < b:
            return e, e and t - a >= grace_ns
    raise ValueError("time outside plan")


def reporting_breakpoints(plan, grace_ns, horizon):
    bp = set()
    for a, b, e in plan:
        if 0 < a < horizon:
            bp.add(a)
        if e and a + grace_ns < b:
            bp.add(a + grace_ns)
    return bp


def derive_display(dec, apid, plan, tau_ns, grace_ns, horizon, include_partial=False):
    """Independent piecewise-constant reconstruction of the three policies for one channel.

    Returns a list of (t_start, t_end, anomaly_only, freshness_only, contact_aware, stale).
    Only complete units drive the display unless include_partial is set.
    """
    d = dec[(dec.apid == apid) & (dec.outcome == "classified")]
    if not include_partial:
        d = d[d.status == "complete"]
    d = d.sort_values("decision_ns", kind="stable")
    shown = []  # (decision_ns, evidence_ns, anomalous)
    best = -1
    for r in d.itertuples():
        if r.last_acq_ns > best:  # display follows the newest evidence only
            shown.append((int(r.decision_ns), int(r.last_acq_ns), bool(r.anomalous)))
            best = r.last_acq_ns
    bps = {0, horizon} | reporting_breakpoints(plan, grace_ns, horizon)
    for dn, ev, _ in shown:
        bps.add(dn)
        if ev + tau_ns + 1 < horizon:
            bps.add(ev + tau_ns + 1)
    bps = sorted(b for b in bps if 0 <= b <= horizon)
    out = []
    k = -1
    for a, b in zip(bps[:-1], bps[1:]):
        while k + 1 < len(shown) and shown[k + 1][0] <= a:
            k += 1
        if k < 0:
            s = ("unknown", "unknown", "unknown")
        else:
            _, ev, an = shown[k]
            lab = "anomalous" if an else "nominal"
            if a - ev <= tau_ns:
                s = (lab, lab, lab)
            else:
                _, cg = contact_flags(plan, a, grace_ns)
                s = (lab, "unknown", "unexpected_silence" if cg else "contact_deferred")
        out.append((a, b, *s, k >= 0 and a - shown[k][1] > tau_ns))
    return out


def truth_segments(truth, apid, horizon):
    """Label of the newest unit whose acquisition has ended (onboard truth), piecewise constant."""
    t = truth[truth.channel == apid].sort_values("last_acquisition_ns")
    cuts = [(0, None)] + [(int(r.last_acquisition_ns), int(r.label)) for r in t.itertuples()]
    out = []
    for (a, lab), (b, _) in zip(cuts, cuts[1:] + [(horizon, None)]):
        if b > a:
            out.append((a, min(b, horizon), lab))
    return out


def overlay(display, truth):
    """Integrate display x truth over time. Returns dict of seconds per (policy, category)."""
    res = {}
    for pol_idx, pol in enumerate(["anomaly_only", "freshness_only", "contact_aware"]):
        acc = {"truth_anomalous_shown_nominal": 0, "truth_nominal_shown_anomalous": 0, "correct_confident": 0,
               "uncertain": 0, "no_truth_yet": 0}
        i = j = 0
        while i < len(display) and j < len(truth):
            a = max(display[i][0], truth[j][0])
            b = min(display[i][1], truth[j][1])
            if b > a:
                shown, lab = display[i][2 + pol_idx], truth[j][2]
                dt = (b - a) / NS
                if lab is None:
                    acc["no_truth_yet"] += dt
                elif shown in ("nominal", "anomalous"):
                    if (shown == "anomalous") == bool(lab):
                        acc["correct_confident"] += dt
                    elif lab:
                        acc["truth_anomalous_shown_nominal"] += dt
                    else:
                        acc["truth_nominal_shown_anomalous"] += dt
                else:
                    acc["uncertain"] += dt
            if display[i][1] <= truth[j][1]:
                i += 1
            else:
                j += 1
        res[pol] = acc
    return res


def clip(display, lo, hi):
    """Restrict piecewise segments to [lo, hi)."""
    out = []
    for seg in display:
        a, b = max(seg[0], lo), min(seg[1], hi)
        if b > a:
            out.append((a, b, *seg[2:]))
    return out


def active_window(truth, apid):
    """Period in which the channel produces telemetry: first to last onboard acquisition."""
    t = truth[truth.channel == apid]
    return int(t.first_acquisition_ns.min()), int(t.last_acquisition_ns.max())


def occupancy(display):
    occ = {p: {s: 0.0 for s in STATES + ["stale_label"]} for p in ("anomaly_only", "freshness_only", "contact_aware")}
    for a, b, ao, fo, ca, stale in display:
        dt = (b - a) / NS
        occ["anomaly_only"]["stale_label" if stale else ao] += dt
        occ["freshness_only"][fo] += dt
        occ["contact_aware"][ca] += dt
    return occ


def sim_log_display(rep, apid, horizon):
    r = rep[rep.apid == apid].sort_values("time_ns", kind="stable")
    rows = list(r.itertuples())
    out = []
    if rows and rows[0].time_ns > 0:  # before the ground application starts nothing is known
        out.append((0, int(rows[0].time_ns), "unknown", "unknown", "unknown", False))
    for x, y in zip(rows, rows[1:] + [None]):
        b = horizon if y is None else int(y.time_ns)
        if b > x.time_ns:
            out.append((int(x.time_ns), b, x.anomaly_only, x.freshness_only, x.contact_aware, bool(x.stale)))
    return out


def analyze(run: Path, truth_csv: Path, plan_csv: Path, taus_s=(300, 900, 1800, 3600, 7200), model=None,
            golden=None):
    par = pd.read_csv(run / "run_parameters.csv").iloc[0]
    summ = pd.read_csv(run / "run_summary.csv").iloc[0]
    horizon = int(par.horizon_ms) * 1_000_000
    tau_ns, grace_ns = int(par.tau_s * NS), int(par.grace_s * NS)
    truth = pd.read_csv(truth_csv)
    plan = load_plan(plan_csv)
    sc = pd.read_csv(run / "spacecraft_frames.csv")
    rx = pd.read_csv(run / "ground_frames_rx.csv")
    dec = pd.read_csv(run / "ground_unit_decisions.csv")
    rep = pd.read_csv(run / "ground_reporting_transitions.csv")
    out = {"run": str(run), "params": {k: (v.item() if hasattr(v, "item") else v) for k, v in par.items()},
           "summary": {k: (v.item() if hasattr(v, "item") else v) for k, v in summ.items()}}

    # ---------------- delivery
    sent = sc[sc.event == "sent_to_feeder_mac"]
    acc = rx[(rx.status == "valid") & (rx.intake == "accepted")]
    n_samples_src = int(truth.n_samples.sum())
    frames_formed = int((sc.event.isin(["stored", "store_overflow"])).sum())
    out["delivery"] = {
        "frames_formed": frames_formed, "frames_sent": int(len(sent)), "frames_delivered_unique": int(len(acc)),
        "frame_delivery_ratio_sent": len(acc) / len(sent) if len(sent) else float("nan"),
        "frame_delivery_ratio_formed": len(acc) / frames_formed if frames_formed else float("nan"),
        "samples_delivered": int(acc.n_samples.sum()), "sample_delivery_ratio": acc.n_samples.sum() / n_samples_src,
        "frames_invalid": int((rx.status == "invalid").sum()), "frames_left_onboard": int(summ.frames_left_onboard),
        "store_overflow": int(summ.frames_store_overflow)}

    # ---------------- units
    m = truth.merge(dec, on="unit", how="left", suffixes=("", "_g"))
    m["category"] = np.select(
        [m.outcome.isna(), m.outcome == "insufficient_samples", m.status == "complete"],
        ["missing", "insufficient", "complete"], default="partial")
    m["completeness"] = m.samples_received.fillna(0) / m.n_samples
    cats = m.category.value_counts().to_dict()
    out["units"] = {"n": int(len(m)), **{f"n_{c}": int(cats.get(c, 0)) for c in
                                         ("complete", "partial", "insufficient", "missing")},
                    "anomalous_units": int(m.label.sum()),
                    "mean_completeness": float(m.completeness.mean()),
                    "partial_by_status": m[m.category == "partial"].status.value_counts().to_dict()}

    # ---------------- detection
    cl = m[m.outcome == "classified"].copy()
    cl["anomalous"] = cl.anomalous.astype(int)
    det = {"classified": prf(cl.label, cl.anomalous),
           "complete": prf(cl[cl.category == "complete"].label, cl[cl.category == "complete"].anomalous),
           "partial": prf(cl[cl.category == "partial"].label, cl[cl.category == "partial"].anomalous)}
    # system view over all units: anomalies without a ground decision count as missed
    sys_pred = m.anomalous.fillna(0).astype(int).where(m.outcome == "classified", 0)
    det["system_all_units"] = prf(m.label, sys_pred)  # partial units classified too
    det["system_complete_only"] = prf(m.label, sys_pred.where(m.category == "complete", 0))
    bins = [0, 0.25, 0.5, 0.75, 0.999999, 1.0]
    cl["cbin"] = pd.cut(cl.completeness, [0] + bins[1:], include_lowest=True,
                        labels=["<=25%", "25-50%", "50-75%", "75-<100%", "100%"])
    det["by_completeness"] = {str(k): prf(g.label, g.anomalous) for k, g in cl.groupby("cbin", observed=True)}
    out["detection"] = det

    # ---------------- parity
    par_out = {}
    if golden is not None:
        g = cl.merge(golden[["segment_id", "decision", "probability"]], on="segment_id", how="left")
        comp = g[g.category == "complete"]
        par_out["complete_units_decision_agreement_with_offline"] = float((comp.anomalous == comp.decision).mean()) \
            if len(comp) else float("nan")
        par_out["complete_units_max_abs_prob_diff_vs_offline"] = float((comp.probability_x - comp.probability_y).abs().max()) \
            if len(comp) else float("nan")
    if model is not None:
        feat = pd.read_csv(run / "ground_unit_features.csv")
        X = feat[[f"f{i}" for i in range(101)]].to_numpy(np.float32).astype(np.float64)
        X = np.clip(np.nan_to_num(X, nan=0, posinf=0, neginf=0), -1e7, 1e7)
        pp = model.predict_proba(X)[:, 1]
        cmp = feat[["unit"]].assign(p_py=pp).merge(dec[["unit", "probability", "anomalous"]], on="unit")
        par_out["python_rescore_max_abs_prob_diff"] = float((cmp.p_py - cmp.probability).abs().max())
        par_out["python_rescore_decision_disagreements"] = int(((cmp.p_py >= 0.45).astype(int) != cmp.anomalous).sum())
    out["parity"] = par_out

    # ---------------- latency (seconds)
    last_frame_sent = sent.groupby("unit").time_ns.max()
    last_rx = acc.groupby("unit").time_ns.max()
    cl["lat_total_s"] = (cl.decision_ns - cl.last_acquisition_ns) / NS
    cl["lat_onboard_s"] = (cl.unit.map(last_frame_sent) - cl.last_acquisition_ns) / NS
    cl["lat_link_s"] = (cl.unit.map(last_rx) - cl.unit.map(last_frame_sent)) / NS
    cl["lat_ground_s"] = (cl.decision_ns - cl.unit.map(last_rx)) / NS

    def q(x):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        return {"n": int(len(x)), "mean": float(x.mean()) if len(x) else float("nan"),
                "median": float(np.median(x)) if len(x) else float("nan"),
                "p95": float(np.quantile(x, .95)) if len(x) else float("nan"),
                "max": float(x.max()) if len(x) else float("nan")}
    out["latency"] = {k: q(cl[k]) for k in ("lat_total_s", "lat_onboard_s", "lat_link_s", "lat_ground_s")}
    tp = cl[(cl.label == 1) & (cl.anomalous == 1)]
    out["latency"]["anomaly_detection_s"] = q(tp.lat_total_s)
    out["compute"] = {"feature_us": q(cl.feature_us), "inference_us": q(cl.inference_us),
                      "comparisons": q(cl.comparisons)}
    cl[["unit", "segment_id", "label", "channel", "category", "completeness", "status", "anomalous",
        "probability", "lat_total_s", "lat_onboard_s", "lat_link_s", "lat_ground_s"]].to_csv(
        run / "eval_units.csv", index=False)

    # ---------------- reporting: simulator log vs independent derivation, then tau sensitivity
    # Occupancy and exposure are integrated over each channel's active window (the replay of some
    # channels ends early; afterwards their display is stale by construction, not because of the link).
    dec_cl = dec.copy()
    incl = str(par.get("partial_units", "withhold")) == "display"
    disagree, occ_sim, occ_ref = 0.0, {}, {}
    windows = {apid: active_window(truth, apid) for apid in range(9)}
    total = sum(b - a for a, b in windows.values()) / NS
    for apid in range(9):
        ref = derive_display(dec_cl, apid, plan, tau_ns, grace_ns, horizon, incl)
        sim = sim_log_display(rep, apid, horizon)
        # compare on a merged grid
        grid = sorted({x[0] for x in ref} | {x[0] for x in sim} | {horizon})
        for a, b in zip(grid[:-1], grid[1:]):
            s1 = next(x for x in ref if x[0] <= a < x[1])[2:5]
            s2 = next(x for x in sim if x[0] <= a < x[1])[2:5]
            if tuple(s1) != tuple(s2):
                disagree += (b - a) / NS
        for pol, d in occupancy(clip(sim, *windows[apid])).items():
            for s, v in d.items():
                occ_sim.setdefault(pol, {}).setdefault(s, 0.0)
                occ_sim[pol][s] += v
    out["reporting"] = {"policy_state_disagreement_seconds": disagree, "active_channel_seconds": total,
                        "occupancy_fraction": {p: {s: v / total for s, v in d.items()} for p, d in occ_sim.items()}}
    def evaluate_display(tau_s, include_partial):
        occ, expo = {}, {}
        for apid in range(9):
            lo, hi = windows[apid]
            disp = clip(derive_display(dec_cl, apid, plan, int(tau_s * NS), grace_ns, horizon, include_partial),
                        lo, hi)
            for pol, d in occupancy(disp).items():
                for s, v in d.items():
                    occ.setdefault(pol, {}).setdefault(s, 0.0)
                    occ[pol][s] += v
            for pol, d in overlay(disp, clip(truth_segments(truth, apid, horizon), lo, hi)).items():
                for s, v in d.items():
                    expo.setdefault(pol, {}).setdefault(s, 0.0)
                    expo[pol][s] += v
        return {"occupancy_fraction": {p: {s: v / total for s, v in d.items()} for p, d in occ.items()},
                "exposure_seconds": expo}

    taus = sorted(set(taus_s) | {int(par.tau_s)})
    out["reporting"]["tau_sensitivity"] = {str(t): evaluate_display(t, incl) for t in taus}
    out["reporting"]["alternative_partial_policy"] = {
        "include_partial": not incl, **evaluate_display(int(par.tau_s), not incl)}
    out["reporting"]["tau_primary_s"] = float(par.tau_s)
    return out


def load_model():
    import joblib
    d = joblib.load(ROOT / "offline/opssat_study/results/offline_campaigns/histgb_study/test_histgb/models/LOCKED_seed42.joblib")
    return d["model"]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--truth", type=Path, default=HB / "configs/replay_truth.csv")
    ap.add_argument("--plan", type=Path, required=True)
    a = ap.parse_args()
    golden = pd.read_csv(HB / "golden/reference_scores.csv", usecols=["segment_id", "decision", "probability"])
    res = analyze(a.run, a.truth, a.plan, model=load_model(), golden=golden)
    (a.run / "eval_summary.json").write_text(json.dumps(res, indent=1, default=float))
    brief = {k: res[k] for k in ("delivery", "units", "parity")}
    brief["f1"] = {k: res["detection"][k]["f1"] for k in ("classified", "complete", "partial", "system_all_units")}
    brief["latency_median_s"] = {k: v["median"] for k, v in res["latency"].items()}
    brief["report_disagreement_s"] = res["reporting"]["policy_state_disagreement_seconds"]
    print(json.dumps(brief, indent=1, default=float))
