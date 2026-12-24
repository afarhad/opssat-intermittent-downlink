"""Aggregate the HistGB ground-station matrix: per-seed metrics, scenario means with 95% t-intervals,
paired differences against S0, and the paper figures/tables.

  python/.venv/bin/python online/ns3_histgb/src/aggregate_matrix.py --matrix <dir> [--out <dir>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_run import HB, ROOT, analyze, load_model  # noqa: E402

sys.path.insert(0, str(ROOT / "figures/scripts"))
from figure_style import journal_style as _journal_style, four_sides, save_pdf  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


def journal_style():
    """Paper style with the body font of the manuscript (Nimbus Roman / Times) and Times-style maths."""
    _journal_style()
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
                         "mathtext.fontset": "stix"})

SCEN_LABEL = {"S0": "S0 clear", "S1": "S1 PER 0.2", "S2": "S2 PER 0.5", "S3": "S3 outage"}
POL_LABEL = {"anomaly_only": "Anomaly-only", "freshness_only": "Freshness-only", "contact_aware": "Contact-aware"}
STATE_COLOR = {"nominal": "#2F6F9F", "anomalous": "#B23A3A", "stale_label": "#C9A227", "unknown": "#BDBDBD",
               "contact_deferred": "#7E9C6B", "unexpected_silence": "#5B4E86"}
STATE_LABEL = {"nominal": "fresh nominal", "anomalous": "fresh anomalous", "stale_label": "stale label",
               "unknown": "unknown", "contact_deferred": "contact-deferred", "unexpected_silence": "unexpected silence"}


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    m = x.mean()
    if len(x) < 2 or x.std(ddof=1) == 0:
        return m, m, m
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def flat(res, scen, seed):
    d, det, lat = res["delivery"], res["detection"], res["latency"]
    rep = res["reporting"]
    occ = rep["occupancy_fraction"]
    tau = str(int(rep["tau_primary_s"]))
    expo = rep["tau_sensitivity"][tau]["exposure_seconds"]
    row = {"scenario": scen, "seed": seed,
           "frame_delivery_ratio": d["frame_delivery_ratio_sent"], "sample_delivery_ratio": d["sample_delivery_ratio"],
           "units_complete": res["units"]["n_complete"], "units_partial": res["units"]["n_partial"],
           "units_insufficient": res["units"]["n_insufficient"], "units_missing": res["units"]["n_missing"],
           "mean_completeness": res["units"]["mean_completeness"],
           "f1_classified": det["classified"]["f1"], "precision_classified": det["classified"]["precision"],
           "recall_classified": det["classified"]["recall"], "mcc_classified": det["classified"]["mcc"],
           "f1_complete": det["complete"]["f1"], "f1_partial": det["partial"]["f1"],
           "recall_system": det["system_all_units"]["recall"], "f1_system": det["system_all_units"]["f1"],
           "recall_system_complete_only": det["system_complete_only"]["recall"],
           "f1_system_complete_only": det["system_complete_only"]["f1"],
           "precision_partial": det["partial"]["precision"], "n_partial_classified": det["partial"]["n"],
           "latency_median_s": lat["lat_total_s"]["median"], "latency_p95_s": lat["lat_total_s"]["p95"],
           "onboard_wait_median_s": lat["lat_onboard_s"]["median"], "link_median_s": lat["lat_link_s"]["median"],
           "anomaly_latency_median_s": lat["anomaly_detection_s"]["median"],
           "feature_us_median": res["compute"]["feature_us"]["median"],
           "inference_us_median": res["compute"]["inference_us"]["median"],
           "report_disagreement_s": rep["policy_state_disagreement_seconds"],
           "parity_complete_vs_offline": res["parity"].get("complete_units_decision_agreement_with_offline"),
           "parity_python_rescore_disagreements": res["parity"].get("python_rescore_decision_disagreements"),
           "wall_seconds": res["summary"]["wall_seconds"]}
    for pol, dd in occ.items():
        for s, v in dd.items():
            row[f"occ_{pol}_{s}"] = v
    alt = rep["alternative_partial_policy"]
    for pol, dd in alt["exposure_seconds"].items():
        row[f"alt_partial_miss_exposure_h_{pol}"] = dd["truth_anomalous_shown_nominal"] / 3600
        row[f"alt_partial_false_exposure_h_{pol}"] = dd["truth_nominal_shown_anomalous"] / 3600
    for pol, dd in expo.items():
        row[f"miss_exposure_h_{pol}"] = dd["truth_anomalous_shown_nominal"] / 3600
        row[f"false_exposure_h_{pol}"] = dd["truth_nominal_shown_anomalous"] / 3600
        row[f"uncertain_h_{pol}"] = dd["uncertain"] / 3600
        row[f"correct_h_{pol}"] = dd["correct_confident"] / 3600
    return row


def fig_detection(df, out):
    journal_style()
    sc = [s for s in SCEN_LABEL if s in set(df.scenario)]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.0))
    x = np.arange(len(sc))
    # (a) delivery and completeness
    for k, (col, lab, hatch) in enumerate((("frame_delivery_ratio", "frames delivered", ""),
                                           ("sample_delivery_ratio", "samples delivered", "//"))):
        m = [ci(df[df.scenario == s][col]) for s in sc]
        ax[0].bar(x + (k - .5) * .36, [v[0] for v in m], .36, color="#D9D9D9" if k else "#8FA9C2", edgecolor="k",
                  lw=.6, hatch=hatch, label=lab, yerr=[[v[0] - v[1] for v in m], [v[2] - v[0] for v in m]], capsize=2)
    ax[0].set_ylim(0, 1.05)
    ax[0].set_ylabel("Fraction")
    ax[0].legend(frameon=False, fontsize=6.4, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2)
    # (b) unit outcome
    bottom = np.zeros(len(sc))
    for col, lab, colr in (("units_complete", "complete", "#2F6F9F"), ("units_partial", "partial", "#9CB9D3"),
                           ("units_insufficient", "<4 samples", "#E0C27A"), ("units_missing", "missing", "#BDBDBD")):
        v = np.array([df[df.scenario == s][col].mean() for s in sc])
        ax[1].bar(x, v, .6, bottom=bottom, color=colr, edgecolor="k", lw=.5, label=lab)
        bottom += v
    ax[1].set_ylabel("Telemetry units (of 529)")
    ax[1].legend(frameon=False, fontsize=6.4, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2)
    # (c) detection
    series = (("f1_complete", "F1, complete units", "o", "#1F4E79"),
              ("f1_classified", "F1, partial units also classified", "s", "#9A9A9A"),
              ("recall_system_complete_only", "recall of all anomalies, complete only", "D", "#B23A3A"),
              ("recall_system", "recall of all anomalies, partial also", "v", "#E08A8A"))
    for k, (col, lab, mk, colr) in enumerate(series):
        m = [ci(df[df.scenario == s][col]) for s in sc]
        ax[2].errorbar(x + (k - 1.5) * .1, [v[0] for v in m], yerr=[[v[0] - v[1] for v in m], [v[2] - v[0] for v in m]],
                       fmt=mk, ms=3.5, capsize=2, color=colr, label=lab, lw=.8)
    ax[2].axhline(0.969, color="#1F4E79", lw=.7, ls=":", label="offline F1 on the test split (0.969)")
    ax[2].set_ylabel("Score")
    ax[2].set_ylim(0, 1.05)
    ax[2].legend(frameon=False, fontsize=5.6, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=1)
    for a, t in zip(ax, ("(a) Delivery", "(b) Unit outcome at the ground", "(c) Ground-station detection")):
        a.set_xticks(x, [SCEN_LABEL[s] for s in sc], fontsize=6.8, rotation=15)
        four_sides(a)
        a.set_xlabel(t, fontsize=8.2, labelpad=4)
    fig.subplots_adjust(left=.07, right=.99, bottom=.22, top=.74, wspace=.38)
    save_pdf(fig, out)


def fig_latency(units, plan, out):
    journal_style()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1, 1.25]})
    for s, colr in zip(SCEN_LABEL, ("#1F4E79", "#6C8EBF", "#B23A3A", "#7E9C6B")):
        u = units[(units.scenario == s)]
        if u.empty:
            continue
        v = np.sort(u.lat_total_s.to_numpy() / 3600)
        ax[0].step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=colr, lw=1.1, label=SCEN_LABEL[s])
    ax[0].set_xlabel("Acquisition end to ground decision (h)")
    ax[0].set_ylabel("Cumulative fraction of units")
    ax[0].legend(frameon=False, fontsize=6.8, loc="lower right")
    four_sides(ax[0])
    u = units[(units.scenario == "S0") & (units.seed == units.seed.min())]
    for a, b, e in plan:
        if e:
            ax[1].axvspan(a / 3.6e12, b / 3.6e12, color="#DDE8F0", lw=0)
    sc = ax[1].scatter(u.last_acq_h, u.decision_h, s=6, c=np.where(u.label == 1, "#B23A3A", "#2F6F9F"), lw=0)
    ax[1].plot([0, u.decision_h.max()], [0, u.decision_h.max()], color="#888888", lw=.6, ls="--")
    ax[1].set_xlabel("Acquisition end onboard (h)")
    ax[1].set_ylabel("Ground decision (h)")
    four_sides(ax[1])
    ax[0].text(.5, -.32, "(a) Decision latency", transform=ax[0].transAxes, ha="center", fontsize=8.2)
    ax[1].text(.5, -.32, "(b) S0: decisions arrive in passes (shaded)", transform=ax[1].transAxes, ha="center",
               fontsize=8.2)
    fig.subplots_adjust(left=.08, right=.99, bottom=.27, top=.97, wspace=.28)
    save_pdf(fig, out)


def fig_reporting(df, sens, timeline, plan, horizon, out):
    journal_style()
    fig = plt.figure(figsize=(7.2, 4.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=.62, wspace=.3)
    # (a) timeline of one channel in S3
    a = fig.add_subplot(gs[0, :])
    for x0, x1, e in plan:
        if e:
            a.axvspan(x0 / 3.6e12, x1 / 3.6e12, color="#DDE8F0", lw=0)
    rows = [("truth", 3), ("anomaly_only", 2), ("freshness_only", 1), ("contact_aware", 0)]
    for name, yy in rows:
        for seg in timeline[name]:
            t0, t1, st = seg
            a.broken_barh([(t0 / 3.6e12, (t1 - t0) / 3.6e12)], (yy - .35, .7), color=STATE_COLOR.get(st, "#FFFFFF"),
                          lw=0)
    a.set_yticks([3, 2, 1, 0], ["Truth (newest unit)", "Anomaly-only", "Freshness-only", "Contact-aware"],
                 fontsize=7)
    a.set_xlim(0, horizon / 3.6e12)
    a.set_xlabel("Simulation time (h); shaded = expected contact", fontsize=7.6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=STATE_COLOR[k]) for k in STATE_COLOR]
    a.legend(handles, [STATE_LABEL[k] for k in STATE_COLOR], ncol=6, fontsize=6.3, frameon=False,
             loc="upper center", bbox_to_anchor=(.5, 1.25))
    a.text(.5, -.42, f"(a) Display of channel {timeline['channel']} in S3 (spacecraft transmitter outage)",
           transform=a.transAxes, ha="center", fontsize=8.2)
    # (b) occupancy per policy (S0 vs S3)
    b = fig.add_subplot(gs[1, 0])
    labels, k = [], 0
    for s in ("S0", "S3"):
        if s not in set(df.scenario):
            continue
        for pol in POL_LABEL:
            left = 0
            for st in STATE_COLOR:
                col = f"occ_{pol}_{st}"
                if col not in df:
                    continue
                v = df[df.scenario == s][col].mean()
                b.barh(k, v, left=left, color=STATE_COLOR[st], edgecolor="k", lw=.3)
                left += v
            labels.append(f"{s} {POL_LABEL[pol]}")
            k += 1
    b.set_yticks(range(k), labels, fontsize=6.4)
    b.invert_yaxis()
    b.set_xlim(0, 1)
    b.set_xlabel("Fraction of channel-time", fontsize=7.6)
    b.text(.5, -.33, "(b) Policy state occupancy", transform=b.transAxes, ha="center", fontsize=8.2)
    # (c) truth-contradicting confident display vs tau
    c = fig.add_subplot(gs[1, 1])
    for pol, ls, colr, mk in zip(POL_LABEL, ("-", "--", ":"), ("#B23A3A", "#2F6F9F", "#397650"), ("o", "s", "^")):
        sub = sens[(sens.policy == pol) & (sens.scenario == "S0")].groupby("tau_s").wrong_h.mean()
        c.plot(sub.index / 60, sub.values, ls=ls, marker=mk, ms=3.5, color=colr, label=POL_LABEL[pol])
    c.set_xscale("log")
    c.set_xlabel(r"Freshness limit $\tau$ (min)", fontsize=7.6)
    c.set_ylabel("Misleading display (channel-h)", fontsize=7.4)
    c.legend(frameon=False, fontsize=6.6)
    four_sides(c)
    c.text(.5, -.33, "(c) S0: confident label contradicting truth", transform=c.transAxes, ha="center",
           fontsize=8.2)
    fig.subplots_adjust(left=.14, right=.99, top=.93, bottom=.14)
    save_pdf(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--truth", type=Path, help="default: <matrix>/replay_truth_used.csv")
    a = ap.parse_args()
    a.truth = a.truth or a.matrix / "replay_truth_used.csv"
    out = a.out or a.matrix / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    plan_csv = a.matrix / "contact_plan/expected_contact.csv"
    from analyze_run import load_plan
    plan = load_plan(plan_csv)
    model = load_model()
    golden = pd.read_csv(HB / "golden/reference_scores.csv", usecols=["segment_id", "decision", "probability"])
    rows, unit_rows, sens_rows, results = [], [], [], {}
    for scen_dir in sorted(p for p in a.matrix.iterdir() if p.is_dir() and p.name in SCEN_LABEL):
        for run in sorted(scen_dir.glob("seed_??")):
            if not (run / "run_summary.csv").is_file():
                continue
            seed = int(run.name[-2:])
            res = analyze(run, a.truth, plan_csv, model=model, golden=golden)
            (run / "eval_summary.json").write_text(json.dumps(res, indent=1, default=float))
            results[(scen_dir.name, seed)] = res
            rows.append(flat(res, scen_dir.name, seed))
            u = pd.read_csv(run / "eval_units.csv").assign(scenario=scen_dir.name, seed=seed)
            dec = pd.read_csv(run / "ground_unit_decisions.csv")[["unit", "decision_ns", "last_acq_ns"]]
            u = u.merge(dec, on="unit")
            u["decision_h"], u["last_acq_h"] = u.decision_ns / 3.6e12, u.last_acq_ns / 3.6e12
            unit_rows.append(u)
            for tau, d in res["reporting"]["tau_sensitivity"].items():
                for pol, e in d["exposure_seconds"].items():
                    sens_rows.append({"scenario": scen_dir.name, "seed": seed, "tau_s": int(tau), "policy": pol,
                                      "wrong_h": (e["truth_anomalous_shown_nominal"]
                                                  + e["truth_nominal_shown_anomalous"]) / 3600,
                                      "miss_h": e["truth_anomalous_shown_nominal"] / 3600,
                                      "uncertain_h": e["uncertain"] / 3600})
    if not rows:
        raise SystemExit("no completed runs found")
    df = pd.DataFrame(rows)
    units = pd.concat(unit_rows)
    sens = pd.DataFrame(sens_rows)
    df.to_csv(out / "per_seed_metrics.csv", index=False)
    units.to_csv(out / "per_unit_decisions.csv", index=False)
    sens.to_csv(out / "tau_sensitivity.csv", index=False)
    agg = []
    for s, g in df.groupby("scenario"):
        for col in df.columns.drop(["scenario", "seed"]):
            m, lo, hi = ci(pd.to_numeric(g[col], errors="coerce"))
            agg.append({"scenario": s, "metric": col, "n_seeds": len(g), "mean": m, "ci_low": lo, "ci_high": hi})
    agg = pd.DataFrame(agg)
    agg.to_csv(out / "aggregate_metrics.csv", index=False)
    paired = []
    if "S0" in set(df.scenario):
        base = df[df.scenario == "S0"].set_index("seed")
        for s in sorted(set(df.scenario) - {"S0"}):
            g = df[df.scenario == s].set_index("seed")
            common = base.index.intersection(g.index)
            for col in ("f1_classified", "recall_system", "frame_delivery_ratio", "latency_median_s",
                        "anomaly_latency_median_s"):
                m, lo, hi = ci(g.loc[common, col] - base.loc[common, col])
                paired.append({"contrast": f"{s}-S0", "metric": col, "n": len(common), "mean": m, "ci_low": lo,
                               "ci_high": hi})
    pd.DataFrame(paired).to_csv(out / "paired_vs_S0.csv", index=False)
    main_cols = ["frame_delivery_ratio", "sample_delivery_ratio", "units_complete", "units_partial",
                 "units_missing", "f1_complete", "f1_classified", "precision_classified", "recall_classified",
                 "precision_partial", "recall_system_complete_only", "recall_system", "latency_median_s", "latency_p95_s", "anomaly_latency_median_s",
                 "occ_anomaly_only_stale_label", "occ_freshness_only_unknown", "occ_contact_aware_contact_deferred",
                 "occ_contact_aware_unexpected_silence", "miss_exposure_h_anomaly_only",
                 "miss_exposure_h_contact_aware", "inference_us_median", "feature_us_median"]
    tab = agg[agg.metric.isin(main_cols)].copy()
    tab["value"] = tab.apply(lambda r: f"{r['mean']:.4g} [{r.ci_low:.4g}, {r.ci_high:.4g}]", axis=1)
    tab.pivot(index="metric", columns="scenario", values="value").reindex(main_cols).to_csv(out / "main_table.csv")
    # figures
    fig_detection(df, out / "fig_online_detection.pdf")
    fig_latency(units, plan, out / "fig_online_latency.pdf")
    horizon = int(next(iter(results.values()))["params"]["horizon_ms"]) * 1_000_000
    key = ("S3", 1) if ("S3", 1) in results else next(iter(results))
    run = Path(results[key]["run"])
    from analyze_run import derive_display, truth_segments
    dec = pd.read_csv(run / "ground_unit_decisions.csv")
    truth = pd.read_csv(a.truth)
    pr = results[key]["params"]
    ch = 1
    disp = derive_display(dec, ch, plan, int(pr["tau_s"] * 1e9), int(pr["grace_s"] * 1e9), horizon,
                          str(pr.get("partial_units", "withhold")) == "display")
    tl = {"channel": f"CADC08{[72, 73, 74, 84, 86, 88, 90, 92, 94][ch]}",
          "truth": [(x, y, "unknown" if lab is None else ("anomalous" if lab else "nominal"))
                    for x, y, lab in truth_segments(truth, ch, horizon)],
          "anomaly_only": [(r[0], r[1], "stale_label" if r[5] else r[2]) for r in disp],
          "freshness_only": [(r[0], r[1], r[3]) for r in disp],
          "contact_aware": [(r[0], r[1], r[4]) for r in disp]}
    fig_reporting(df, sens, tl, plan, horizon, out / "fig_online_reporting.pdf")
    print(pd.read_csv(out / "main_table.csv").to_string(index=False))
    print("parity: complete-unit agreement with offline", df.parity_complete_vs_offline.min(),
          "| python re-score disagreements", df.parity_python_rescore_disagreements.max(),
          "| reporting log vs independent derivation (s)", df.report_disagreement_s.max())


if __name__ == "__main__":
    main()
