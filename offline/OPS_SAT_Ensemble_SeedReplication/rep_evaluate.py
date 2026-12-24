"""Phase 2: verify the seal, then score the sealed five-seed ensembles ONCE on the 529 official test segments.

  python rep_evaluate.py              one-shot evaluation (refuses if this folder was already evaluated)
  python rep_evaluate.py --verify     re-check the seal and the logged outputs (no scoring)
  python rep_evaluate.py --smoke      mechanics check on a pseudo-test of development-training rows
                                      (official-test labels are NOT read)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import rep_core as rc
from rep_train import Phase1


class Phase2:
    def __init__(self, root=None, out=None, locked_dir=None, data_dir=None, v4ot_dir=None, smoke=False, n_boot=None):
        self.root = rc.env_root(root)
        self.p1 = Phase1(root, out, locked_dir, data_dir, smoke=smoke)
        self.out = self.p1.out
        self.smoke = smoke
        self.v4ot = Path(v4ot_dir) if v4ot_dir else self.root / rc.V4OT_REL
        self.n_boot = n_boot or (200 if smoke else rc.N_BOOT)
        self.res = self.out / "test_results"
        self.logf = self.out / "evaluation.log"

    # ------------------------------------------------------------------ seal
    def verify_seal(self):
        f = self.out / "SEAL.json"
        if not f.is_file():
            raise FileNotFoundError(f"No SEAL.json in {self.out}: run phase 1 first")
        seal = rc.read_json(f)
        body = {k: v for k, v in seal.items() if k != "seal_sha256"}
        problems = []
        if rc.sha256_text(json.dumps(body, sort_keys=True)) != seal["seal_sha256"]:
            problems.append("SEAL.json content changed after sealing")
        if seal["protocol_sha256"] != rc.protocol_sha():
            problems.append("protocol changed after sealing")
        if seal["inputs"] != self.p1.input_hashes():
            problems.append("locked inputs changed after sealing")
        if seal["sota_code"] != rc.sota_fingerprint(self.root):
            problems.append("sota_recovery code changed after sealing")
        if seal["own_code"] != rc.own_fingerprint():
            problems.append("replication code changed after sealing")
        for s, m in seal["models"].items():
            d = self.out / "models" / f"seed{s}"
            for n in ("mlp.pt", "histgb.joblib"):
                if not (d / n).is_file() or rc.sha256_file(d / n) != m[n]:
                    problems.append(f"sealed model changed: seed{s}/{n}")
        if bool(seal.get("smoke")) != self.smoke:
            problems.append("smoke/full mismatch")
        return seal, problems

    def n_evaluations(self):
        f = self.out / "EVALUATIONS.jsonl"
        return sum(1 for _ in open(f)) if f.is_file() else 0

    # ------------------------------------------------------------------ data
    def load_test(self):
        D = self.p1.load()  # official-test labels are -1 in D
        npz = np.load(self.p1.locked / "prepared" / "prepared_supervised.npz", allow_pickle=True)
        if self.smoke:
            # pseudo-test: development-training rows that the smoke models did not train on
            tr_all = np.flatnonzero(D["split"] == "train")
            rest = np.setdiff1d(tr_all, D["tr"])
            rng = np.random.default_rng(7)
            idx = np.sort(np.concatenate([rng.choice(rest[D["y"][rest] == c], n, replace=False)
                                          for c, n in ((0, 72), (1, 24))]))
            y = D["y"][idx]
        else:
            idx = np.flatnonzero(D["split"] == "test")
            y = npz["y"].astype(int)[idx]  # the only place official-test labels are read
            if len(idx) != 529 or int(y.sum()) != 113:
                raise RuntimeError(f"official test has {len(idx)} segments / {int(y.sum())} anomalies, expected 529/113")
        return D, idx, y

    def predict(self, D, idx, seal, device):
        import torch
        from joblib import load
        stn, _ = rc.attach_sota(self.root)
        PM, PH = [], []
        for s in seal["seeds"]:
            d = self.out / "models" / f"seed{s}"
            item = torch.load(d / "mlp.pt", map_location=device, weights_only=False)
            m = stn.create_net("mlp", int(item["n_tab"])).to(device)
            m.load_state_dict(item["state_dict"])
            m.eval()
            PM.append(stn.net_probs(m, D["norm"][idx], D["W"][idx], D["C"][idx], device))
            PH.append(load(d / "histgb.joblib").predict_proba(D["Xtree"][idx])[:, 1])
        PM, PH = np.array(PM), np.array(PH)
        return PM, PH, (PM + PH) / 2

    def baselines(self, ids):
        """Frozen per-seed official-test predictions of our re-implemented baselines (θ = 0.5, their protocol)."""
        if self.smoke:
            return {}
        t = pd.read_csv(self.v4ot / "test_results" / "test_predictions.csv")
        out = {}
        for b in rc.V4OT_BASELINES:
            rows = []
            for s in rc.SEEDS:
                d = t[(t.model == b) & (t.seed == s)].set_index("segment_id")
                if len(d) != len(ids):
                    break
                rows.append(d.loc[ids, "prob"].to_numpy())
            if len(rows) == len(rc.SEEDS):
                out[b] = np.array(rows)
        return out

    # ------------------------------------------------------------------ metrics
    def per_seed(self, y, P, thetas, seeds, label):
        _, sev = rc.attach_sota(self.root)
        recs = []
        for i, s in enumerate(seeds):
            for rule, th in thetas.items():
                t = th[i] if np.ndim(th) else th
                m = sev.evaluate(y, P[i], t)
                recs.append({"model": label, "seed": s, "threshold_rule": rule, **m})
        return recs

    def boot_idx(self, y):
        rng = np.random.default_rng(rc.BOOT_SEED)
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        return np.hstack([rng.choice(pos, (self.n_boot, len(pos))), rng.choice(neg, (self.n_boot, len(neg)))])

    @staticmethod
    def boot_metric(y, P, th, metric, IDX, Wc):
        """(B,) bootstrap distribution of the seed-averaged metric; th = per-seed thresholds."""
        if metric == "pr_auc":
            from sklearn.metrics import average_precision_score
            return np.array([np.mean([average_precision_score(y[idx], P[s, idx]) for s in range(len(P))])
                             for idx in IDX])
        pred = P >= np.asarray(th, float)[:, None]
        yb = y.astype(bool)
        tp, fp, fn = Wc @ (pred & yb).T, Wc @ (pred & ~yb).T, Wc @ (~pred & yb).T
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        return v.mean(1)

    def contrasts(self, y, P_ens, th_primary, base, ps):
        IDX = self.boot_idx(y)
        Wc = np.zeros((len(IDX), len(y)), np.int64)
        for b, idx in enumerate(IDX):
            Wc[b] = np.bincount(idx, minlength=len(y))
        plan = list(rc.CONTRASTS)
        if self.smoke:
            plan = [{"baseline": "MLP_part", "metric": m, "primary": m == "f1", "question": "SMOKE ONLY: mechanics"}
                    for m in ("f1", "pr_auc")]
        recs = []
        for c in plan:
            b = c["baseline"]
            if b not in base:
                continue
            Pb = base[b]
            for rule, tha in (("dev_val_theta", th_primary), ("fixed_0.5", np.full(len(P_ens), .5))):
                if c["metric"] == "pr_auc" and rule != "dev_val_theta":
                    continue
                da = self.boot_metric(y, P_ens, tha, c["metric"], IDX, Wc)
                db = self.boot_metric(y, Pb, np.full(len(Pb), .5), c["metric"], IDX, Wc)
                dd = da - db
                lo, hi = np.percentile(dd, [2.5, 97.5])
                ga = ps[(ps.model == "ENSEMBLE") & (ps.threshold_rule == rule)].set_index("seed")[c["metric"]]
                gb = ps[(ps.model == b) & (ps.threshold_rule == "fixed_0.5")].set_index("seed")[c["metric"]]
                diff = (ga - gb).dropna()
                recs.append({"candidate": "ENSEMBLE", "baseline": b, "question": c["question"], "metric": c["metric"],
                             "candidate_rule": "threshold-free" if c["metric"] == "pr_auc" else rule,
                             "baseline_rule": "threshold-free" if c["metric"] == "pr_auc" else "fixed_0.5",
                             "is_primary": bool(c["primary"]) and rule == rc.PRIMARY_RULE,
                             "candidate_mean": ga.mean(), "baseline_mean": gb.mean(), "mean_diff": diff.mean(),
                             "seeds_positive": int((diff > 0).sum()), "n_seeds": int(len(diff)),
                             "boot_ci95_low": lo, "boot_ci95_high": hi, "boot_share_A_better": float((dd > 0).mean()),
                             "n_boot": self.n_boot,
                             "verdict": "A better" if lo > 0 else ("A worse" if hi < 0 else "No clear difference")})
        return pd.DataFrame(recs)

    @staticmethod
    def published(summ):
        from scipy import stats
        row = summ[(summ.model == "ENSEMBLE") & (summ.threshold_rule == rc.PRIMARY_RULE)].iloc[0]
        m1, s1, n1 = row.f1_mean, row.f1_sd, 5
        recs = []
        for p in rc.PUBLISHED:
            r = {"reference": p["model"], "input": p["input"], "protocol": p["protocol"], "reference_f1": p["f1_mean"],
                 "reference_sd": p["f1_sd"], "reference_runs": p["n_runs"], "ours_f1_mean": m1, "ours_f1_sd": s1,
                 "difference": m1 - p["f1_mean"]}
            if p["f1_sd"]:
                se = np.sqrt(s1 ** 2 / n1 + p["f1_sd"] ** 2 / p["n_runs"])
                dfw = se ** 4 / ((s1 ** 2 / n1) ** 2 / (n1 - 1) + (p["f1_sd"] ** 2 / p["n_runs"]) ** 2 / (p["n_runs"] - 1))
                t = (m1 - p["f1_mean"]) / se if se > 0 else np.nan
                r.update(welch_t=t, welch_df=dfw, welch_p_two_sided=float(2 * stats.t.sf(abs(t), dfw)))
            else:
                r.update(seeds_above_reference=None)
            recs.append(r)
        return pd.DataFrame(recs)

    # ------------------------------------------------------------------ run
    def run(self):
        import torch
        seal, problems = self.verify_seal()
        if problems:
            raise RuntimeError("Seal verification failed: " + "; ".join(problems))
        n_prior = self.n_evaluations()
        if self.smoke:
            if self.res.exists():
                import shutil
                shutil.rmtree(self.res)
            (self.out / "EVALUATIONS.jsonl").unlink(missing_ok=True)
            n_prior = 0
        elif n_prior or self.res.exists():
            raise FileExistsError(f"{self.out} was already evaluated ({n_prior} logged). The official test is scored "
                                  "once per sealed run; refusing.")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        D, idx, y = self.load_test()
        ids = D["ids"][idx]
        rc.log(f"Phase 2 | seal {seal['seal_sha256'][:16]} | {'PSEUDO-TEST (smoke)' if self.smoke else 'OFFICIAL TEST'} "
               f"n = {len(y)}, anomalies = {int(y.sum())}", self.logf)
        PM, PH, PE = self.predict(D, idx, seal, device)
        seeds = seal["seeds"]
        th_dev = np.array([seal["models"][str(s)]["theta_dev_val"] for s in seeds])
        rules = {"dev_val_theta": th_dev, "fixed_0.5": 0.5, "locked_theta": rc.LOCKED_THETA}
        recs = self.per_seed(y, PE, rules, seeds, "ENSEMBLE")
        recs += self.per_seed(y, PM, {"fixed_0.5": .5}, seeds, "MLP_part")
        recs += self.per_seed(y, PH, {"fixed_0.5": .5}, seeds, "HistGB_part")
        base = self.baselines(ids)
        if self.smoke:
            base = {"MLP_part": PM}
        for b, Pb in base.items():
            if b != "MLP_part":
                recs += self.per_seed(y, Pb, {"fixed_0.5": .5}, rc.SEEDS, b)
        # seed-bagged ensemble (secondary): mean of the 5 MLPs and HistGB, θ chosen on bagged dev-val predictions
        _, sev = rc.attach_sota(self.root)
        bag = (PM.mean(0) + PH.mean(0)) / 2
        bagm = sev.evaluate(y, bag, seal["theta_seed_bagged"])
        ps = pd.DataFrame(recs)
        g = ps.groupby(["model", "threshold_rule"], sort=False)
        summ = g.agg(**{f"{k}_mean": (k, "mean") for k in ("f1", "precision", "recall", "mcc", "pr_auc", "roc_auc",
                                                           "fp", "fn", "threshold")},
                     f1_sd=("f1", "std"), f1_min=("f1", "min"), f1_max=("f1", "max"),
                     seeds=("seed", "count")).reset_index()
        con = self.contrasts(y, PE, th_dev, base, ps)
        pub = None if self.smoke else self.published(summ)
        self.res.mkdir(parents=True)
        ps.to_csv(self.res / "test_metrics_per_seed.csv", index=False)
        summ.to_csv(self.res / "test_summary.csv", index=False)
        con.to_csv(self.res / "test_paired_contrasts.csv", index=False)
        if pub is not None:
            pub.to_csv(self.res / "published_comparison.csv", index=False)
        rc.write_json(self.res / "seed_bagged.json", {**bagm, "rule": "θ chosen on bagged development-validation"})
        pred = pd.DataFrame({"segment_id": np.repeat(ids, len(seeds)), "label": np.repeat(y, len(seeds)),
                             "seed": np.tile(seeds, len(ids)),
                             "mlp": PM.T.ravel(), "histgb": PH.T.ravel(), "ensemble": PE.T.ravel()})
        pred.to_csv(self.res / "test_predictions.csv", index=False)
        self.report(seal, summ, con, pub, bagm)
        entry = {"evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seal_sha256": seal["seal_sha256"],
                 "official_test": not self.smoke, "n": int(len(y)), "evaluation_number": n_prior + 1,
                 "predictions_sha256": rc.sha256_file(self.res / "test_predictions.csv")}
        with open(self.out / "EVALUATIONS.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
        rc.log(f"Evaluation logged (#{n_prior + 1}). Report: {self.res / 'REPLICATION_SUMMARY.md'}", self.logf)
        return summ, con

    def report(self, seal, summ, con, pub, bagm):
        par = self.out / "seed42_parity.json"
        par = rc.read_json(par) if par.is_file() else None
        f = lambda v, n=4: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{n}f}"  # noqa: E731
        L = [f"# Seed replication of the locked MLP + HistGB ensemble ({'SMOKE, pseudo-test' if self.smoke else 'official OPSSAT-AD test, 529 segments'})",
             "", f"- Seal `{seal['seal_sha256'][:16]}`, sealed {seal['sealed_at']}; seeds {seal['seeds']}.",
             "- Recipe unchanged from the locked run (sota_supervised_v1): fixed seed-42 development split, MLP "
             "512-256-96 + HistGB 450 on 110 features, mean of probabilities, θ chosen on development-validation.",
             "- Disclosure: this test split was evaluated once before for this recipe (seed 42) and for the V4 baselines; "
             "nothing was changed or selected here, only the training seed.", ""]
        if par:
            L += [f"- Seed-42 retrain vs the locked models: {par['note']} (θ {f(par['theta_dev_val_seed42'], 5)} vs locked "
                  f"{f(rc.LOCKED_THETA, 5)}).", ""]
        L += ["## Test results (mean ± SD over seeds)", "",
              "| Model | θ rule | F1 | SD | min–max | Precision | Recall | MCC | PR-AUC | FP | FN |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in summ.itertuples():
            L.append(f"| {r.model} | {r.threshold_rule} | **{f(r.f1_mean)}** | {f(r.f1_sd)} | {f(r.f1_min, 3)}–{f(r.f1_max, 3)} | "
                     f"{f(r.precision_mean)} | {f(r.recall_mean)} | {f(r.mcc_mean)} | {f(r.pr_auc_mean)} | "
                     f"{f(r.fp_mean, 1)} | {f(r.fn_mean, 1)} |")
        L += ["", f"Seed-bagged ensemble (secondary): F1 {f(bagm['f1'])}, MCC {f(bagm['mcc'])}, FP {bagm['fp']}, "
                  f"FN {bagm['fn']} at θ {f(seal['theta_seed_bagged'])}.",
              f"Original locked one-shot (seed 42, reference): F1 {f(rc.ORIGINAL_ONE_SHOT['f1'])}, FP 3, FN 5.", ""]
        L += ["## Paired contrasts on the same test segments (label-stratified bootstrap)", "",
              "| Ours − baseline | Metric | Ours rule | Δ | 95% CI | seeds ours > baseline | Verdict | Primary |",
              "|---|---|---|---|---|---|---|---|"]
        for r in con.itertuples():
            L.append(f"| ENSEMBLE − {r.baseline} | {r.metric} | {r.candidate_rule} | {r.mean_diff:+.4f} | "
                     f"[{r.boot_ci95_low:+.4f}, {r.boot_ci95_high:+.4f}] | {r.seeds_positive}/{r.n_seeds} | {r.verdict} | "
                     f"{'yes' if r.is_primary else ''} |")
        if pub is not None:
            L += ["", "## Against the published numbers (same split; descriptive, summary statistics only)", "",
                  "| Reference | Its F1 | Ours (mean ± SD) | Difference | Welch p (two-sided) |", "|---|---|---|---|---|"]
            for r in pub.itertuples():
                ref = f"{r.reference_f1:.3f}" + (f" ± {r.reference_sd:.3f}" if r.reference_sd else " (1 run)")
                pv = getattr(r, "welch_p_two_sided", None)
                L.append(f"| {r.reference} | {ref} | {r.ours_f1_mean:.4f} ± {r.ours_f1_sd:.4f} | {r.difference:+.4f} | "
                         f"{f(pv, 3)} |")
        L += ["", "Notes: the locked recipe trains on the 1,275 development-training segments (319 held for early "
                  "stopping and θ); OpsSatNet and our V4 baselines train on all 1,594 training segments with θ = 0.5. "
                  "Five seeds on one test split measure run-to-run variation, not variation across missions."]
        (self.res / "REPLICATION_SUMMARY.md").write_text("\n".join(L) + "\n")


def verify(root=None, out=None, smoke=False, locked_dir=None, data_dir=None):
    ph = Phase2(root, out, locked_dir, data_dir, smoke=smoke)
    ok = True

    def chk(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f" ({detail})" if detail else ""))

    seal, problems = ph.verify_seal()
    chk("seal intact (models, code, inputs, protocol)", not problems, "; ".join(problems))
    chk("five seeds sealed" if not smoke else "smoke seed sealed", len(seal["models"]) == (1 if smoke else 5))
    chk("official test not used before sealing", seal.get("official_test_used") is False)
    n = ph.n_evaluations()
    chk("evaluated exactly once", n == 1, f"{n} logged")
    if n:
        last = json.loads(open(ph.out / "EVALUATIONS.jsonl").read().splitlines()[-1])
        chk("evaluation used this seal", last["seal_sha256"] == seal["seal_sha256"])
        f = ph.res / "test_predictions.csv"
        chk("test predictions unchanged since evaluation", f.is_file() and rc.sha256_file(f) == last["predictions_sha256"])
        for nm in ("test_summary.csv", "test_paired_contrasts.csv", "test_metrics_per_seed.csv", "REPLICATION_SUMMARY.md"):
            chk(f"output {nm}", (ph.res / nm).is_file())
        if not smoke:
            con = pd.read_csv(ph.res / "test_paired_contrasts.csv")
            chk("primary contrast present", bool(con.is_primary.any()))
    print("VERIFY " + ("PASS" if ok else "FAIL"))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root")
    ap.add_argument("--out")
    ap.add_argument("--locked-dir")
    ap.add_argument("--data-dir")
    ap.add_argument("--v4ot-dir")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--n-boot", type=int)
    a = ap.parse_args(argv)
    if a.verify:
        return 0 if verify(a.project_root, a.out, a.smoke, a.locked_dir, a.data_dir) else 1
    Phase2(a.project_root, a.out, a.locked_dir, a.data_dir, a.v4ot_dir, a.smoke, a.n_boot).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
