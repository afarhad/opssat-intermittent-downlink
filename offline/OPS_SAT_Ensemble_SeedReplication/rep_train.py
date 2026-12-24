"""Phase 1: retrain the locked MLP + HistGB recipe with five seeds, choose θ on development-validation, then SEAL.

Official-test labels are never used here: they are overwritten with -1 immediately after loading, and only the
development-training and development-validation rows are passed to any training or threshold code.

  python rep_train.py --preflight           checks only (hashes, locked recipe, code fingerprints, data counts)
  python rep_train.py                       full phase 1 (resumable) + seal
  python rep_train.py --smoke               2 epochs, seed 42, 192 training rows, writes to _smoke_test/
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import rep_core as rc


class Phase1:
    def __init__(self, root=None, out=None, locked_dir=None, data_dir=None, smoke=False, allow_cpu=False,
                 seeds=None, epochs=None, max_train=0):
        self.root = rc.env_root(root)
        self.locked = Path(locked_dir) if locked_dir else self.root / rc.LOCKED_REL
        self.data = Path(data_dir) if data_dir else self.root / rc.DATA_REL
        self.smoke = smoke
        self.out = rc.results_dir(self.root, smoke, out)
        self.allow_cpu = allow_cpu or smoke
        self.seeds = seeds or ([42] if smoke else rc.SEEDS)
        self.epochs = epochs or (2 if smoke else rc.EPOCHS)
        self.max_train = max_train or (192 if smoke else 0)
        self.logf = None

    # ------------------------------------------------------------------ inputs
    def input_hashes(self):
        p = self.locked
        return {"prepared_supervised.npz": rc.sha256_file(p / "prepared" / "prepared_supervised.npz"),
                "feature_spec.json": rc.sha256_file(p / "prepared" / "feature_spec.json"),
                "tab_scaler.joblib": rc.sha256_file(p / "tab_scaler.joblib"),
                "locked_selection.json": rc.sha256_file(p / "locked_selection.json")}

    def preflight(self):
        problems = []
        lock = rc.read_json(self.locked / "locked_selection.json")
        if lock.get("models") != ["mlp", "histgb"]:
            problems.append(f"locked models are {lock.get('models')}, expected ['mlp', 'histgb']")
        if abs(float(lock.get("threshold", -1)) - rc.LOCKED_THETA) > 1e-12:
            problems.append(f"locked threshold {lock.get('threshold')} != {rc.LOCKED_THETA}")
        spec = rc.read_json(self.locked / "prepared" / "feature_spec.json")
        if int(spec["seed"]) != 42:
            problems.append(f"prepared split seed {spec['seed']} != 42")
        for name, h in spec["source_sha256"].items():
            f = self.data / name
            if not f.is_file():
                problems.append(f"source file missing: {f}")
            elif rc.sha256_file(f) != h:
                problems.append(f"source file changed since preparation: {name}")
        npz = np.load(self.locked / "prepared" / "prepared_supervised.npz", allow_pickle=True)
        split = npz["split"]
        counts = {k: int((split == k).sum()) for k in ("train", "val", "test")}
        if not self.smoke and counts != {"train": 1275, "val": 319, "test": 529}:
            problems.append(f"partition counts {counts} != 1275/319/529")
        if npz["Xtab"].shape[1] != 110:
            problems.append(f"{npz['Xtab'].shape[1]} features, expected 110")
        stn, _ = rc.attach_sota(self.root)
        if stn.create_tabular("histgb", 0, "cpu").get_params()["max_iter"] != 450:
            problems.append("sota_recovery histgb is not the 450-tree configuration")
        return problems, counts, spec

    def load(self):
        npz = np.load(self.locked / "prepared" / "prepared_supervised.npz", allow_pickle=True)
        split = npz["split"].astype(str)
        y = np.where(split == "test", -1, npz["y"].astype(int))  # official-test labels are discarded here
        from joblib import load
        scaler = load(self.locked / "tab_scaler.joblib")
        X = npz["Xtab"]
        norm = np.clip(np.nan_to_num(scaler.transform(X), nan=0, posinf=0, neginf=0), -15, 15).astype("float32")
        Xtree = np.clip(np.nan_to_num(X, nan=0, posinf=0, neginf=0), -1e7, 1e7)
        tr, val = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
        if self.max_train:  # smoke only: stratified subset of development-training rows
            rng = np.random.default_rng(42)
            keep = []
            for c in (0, 1):
                ids = tr[y[tr] == c]
                keep += rng.choice(ids, min(len(ids), round(self.max_train * len(ids) / len(tr))), replace=False).tolist()
            tr = np.sort(np.array(keep))
        assert (y[tr] >= 0).all() and (y[val] >= 0).all()
        return {"split": split, "y": y, "norm": norm, "Xtree": Xtree, "W": npz["Xwave"], "C": npz["channel_idx"],
                "ids": npz["segment_ids"].astype(str), "tr": tr, "val": val}

    # ------------------------------------------------------------------ manifest
    def manifest(self, device):
        return {"campaign": "OPS_SAT_Ensemble_SeedReplication", "smoke": self.smoke, "seeds": self.seeds,
                "epochs": self.epochs, "batch": rc.BATCH, "max_train": self.max_train, "device": device,
                "protocol_sha256": rc.protocol_sha(), "inputs": self.input_hashes(),
                "sota_code": rc.sota_fingerprint(self.root), "own_code": rc.own_fingerprint(),
                "official_test_used": False}

    def check_manifest(self, man):
        f = self.out / "RUN_MANIFEST.json"
        if f.is_file():
            old = rc.read_json(f)
            keys = ("seeds", "epochs", "batch", "max_train", "protocol_sha256", "inputs", "sota_code", "own_code")
            diff = [k for k in keys if old.get(k) != man.get(k)]
            if diff:
                raise RuntimeError(f"Existing run in {self.out} has different settings ({diff}). Use a new --out; "
                                   "runs are never mixed.")
        rc.write_json(f, man)

    # ------------------------------------------------------------------ one seed
    def done_ok(self, d, seed):
        f = d / "DONE.json"
        if not f.is_file():
            return False
        done = rc.read_json(f)
        try:
            return (done["seed"] == seed and done["protocol_sha256"] == rc.protocol_sha()
                    and all(rc.sha256_file(d / n) == h for n, h in done["files"].items()))
        except (KeyError, FileNotFoundError):
            return False

    def train_seed(self, D, seed, device):
        import torch
        from joblib import dump
        stn, sev = rc.attach_sota(self.root)
        d = self.out / "models" / f"seed{seed}"
        if self.done_ok(d, seed):
            rc.log(f"SKIP (verified complete) seed {seed}", self.logf)
            return rc.read_json(d / "record.json")
        if d.exists():
            stale = self.out / "stale" / f"seed{seed}_{int(time.time())}"
            stale.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(d), str(stale))
        d.mkdir(parents=True)
        tr, val, y = D["tr"], D["val"], D["y"]
        t0 = time.perf_counter()
        mlp, hist = stn.train_neural("mlp", D["norm"][tr], D["norm"][val], D["W"][tr], D["W"][val], D["C"][tr],
                                     D["C"][val], y[tr], y[val], seed, device, self.epochs, rc.BATCH, d / "mlp.pt")
        pm = stn.net_probs(mlp, D["norm"][val], D["W"][val], D["C"][val], device)
        t_mlp = time.perf_counter() - t0
        # reload parity of the saved MLP checkpoint
        item = torch.load(d / "mlp.pt", map_location=device, weights_only=False)
        m2 = stn.create_net("mlp", int(item["n_tab"])).to(device)
        m2.load_state_dict(item["state_dict"])
        reload_diff = float(np.abs(stn.net_probs(m2, D["norm"][val], D["W"][val], D["C"][val], device) - pm).max())
        t1 = time.perf_counter()
        hgb = stn.train_tabular("histgb", D["Xtree"][tr], y[tr], D["Xtree"][val], y[val], seed, device)
        ph = hgb.predict_proba(D["Xtree"][val])[:, 1]
        dump(hgb, d / "histgb.joblib")
        t_hgb = time.perf_counter() - t1
        ens = (pm + ph) / 2
        theta = float(sev.choose_threshold(y[val], ens))
        valm = sev.evaluate(y[val], ens, theta)
        pd.DataFrame({"segment_id": D["ids"][val], "y": y[val], "mlp": pm, "histgb": ph, "ensemble": ens}).to_csv(
            d / "validation_predictions.csv", index=False)
        rec = {"seed": seed, "theta_dev_val": theta, "validation": valm, "mlp_epochs_trained": len(hist),
               "mlp_best_val_ap": float(item["val_ap_best"]), "mlp_seconds": t_mlp, "histgb_seconds": t_hgb,
               "reload_max_abs_diff": reload_diff, "n_train": int(len(tr)), "n_val": int(len(val)), "device": device}
        rc.write_json(d / "record.json", rec)
        files = {n: rc.sha256_file(d / n) for n in ("mlp.pt", "histgb.joblib", "validation_predictions.csv",
                                                    "record.json")}
        rc.write_json(d / "DONE.json", {"seed": seed, "protocol_sha256": rc.protocol_sha(), "files": files})
        rc.log(f"DONE seed {seed} | θ_dev = {theta:.4f} | dev-val F1 = {valm['f1']:.4f} | MLP epochs {len(hist)} | "
               f"{t_mlp + t_hgb:.1f}s", self.logf)
        return rec

    def parity_seed42(self):
        """Compare the seed-42 retrain with the original locked models on development-validation (not a gate)."""
        d = self.out / "models" / "seed42"
        if self.smoke or not (d / "validation_predictions.csv").is_file():
            return None
        new = pd.read_csv(d / "validation_predictions.csv")
        out = {}
        for name, col in (("mlp", "mlp"), ("histgb", "histgb")):
            f = self.locked / "models" / name / "validation_predictions.csv"
            if f.is_file():
                old = pd.read_csv(f)
                if old.segment_id.tolist() == new.segment_id.tolist():
                    out[f"{name}_max_abs_diff"] = float(np.abs(old.score.to_numpy() - new[col].to_numpy()).max())
        out["theta_dev_val_seed42"] = rc.read_json(d / "record.json")["theta_dev_val"]
        out["theta_locked"] = rc.LOCKED_THETA
        out["theta_abs_diff"] = abs(out["theta_dev_val_seed42"] - rc.LOCKED_THETA)
        out["exact"] = bool(out.get("mlp_max_abs_diff", 1) < 1e-6 and out.get("histgb_max_abs_diff", 1) < 1e-9
                            and out["theta_abs_diff"] < 1e-9)
        out["note"] = ("exact: the seed-42 retrain reproduces the locked models" if out["exact"] else
                       "not bit-identical (e.g. a different PyTorch/CUDA build than on 2026-11-12); the replication "
                       "uses the retrained models for all five seeds, and the original one-shot result stays a "
                       "separate, disclosed row")
        rc.write_json(self.out / "seed42_parity.json", out)
        return out

    def seal(self, D, recs, device):
        import pandas as pd  # noqa: F811
        _, sev = rc.attach_sota(self.root)
        vals = [pd.read_csv(self.out / "models" / f"seed{s}" / "validation_predictions.csv") for s in self.seeds]
        pm_bag = np.mean([v.mlp.to_numpy() for v in vals], 0)
        ph_bag = np.mean([v.histgb.to_numpy() for v in vals], 0)
        yv = vals[0].y.to_numpy()
        theta_bag = float(sev.choose_threshold(yv, (pm_bag + ph_bag) / 2))
        models = {}
        for s in self.seeds:
            d = self.out / "models" / f"seed{s}"
            models[str(s)] = {"mlp.pt": rc.sha256_file(d / "mlp.pt"), "histgb.joblib": rc.sha256_file(d / "histgb.joblib"),
                              "theta_dev_val": rc.read_json(d / "record.json")["theta_dev_val"]}
        seal = {"sealed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "smoke": self.smoke, "seeds": self.seeds,
                "protocol_sha256": rc.protocol_sha(), "models": models, "theta_seed_bagged": theta_bag,
                "inputs": self.input_hashes(), "sota_code": rc.sota_fingerprint(self.root),
                "own_code": rc.own_fingerprint(), "device": device, "official_test_used": False}
        seal["seal_sha256"] = rc.sha256_text(rc.json.dumps(seal, sort_keys=True))
        rc.write_json(self.out / "SEAL.json", seal)
        rc.log(f"SEALED {len(models)} seeds | seal {seal['seal_sha256'][:16]} | θ (seed-bagged) = {theta_bag:.4f}",
               self.logf)
        return seal

    def run(self):
        import torch
        problems, counts, _ = self.preflight()
        if problems:
            raise RuntimeError("Preflight failed: " + "; ".join(problems))
        if torch.cuda.is_available():
            device = "cuda"
        elif self.allow_cpu:
            device = "cpu"
        else:
            raise RuntimeError("CUDA not available; the locked models were trained on CUDA (use --allow-cpu to override)")
        self.out.mkdir(parents=True, exist_ok=True)
        if (self.out / "SEAL.json").is_file() and not self.smoke:
            raise FileExistsError(f"{self.out / 'SEAL.json'} exists: phase 1 is already sealed. Use a new --out.")
        self.logf = self.out / "training.log"
        self.check_manifest(self.manifest(device))
        if self.smoke:  # smoke runs are re-sealed; completed seeds are still reused
            (self.out / "SEAL.json").unlink(missing_ok=True)
        D = self.load()
        rc.log(f"Phase 1 | seeds {self.seeds} | epochs {self.epochs} | dev-train {len(D['tr'])} | dev-val "
               f"{len(D['val'])} | device {device} | official-test labels discarded", self.logf)
        recs = [self.train_seed(D, s, device) for s in self.seeds]
        par = self.parity_seed42()
        if par:
            rc.log(f"Seed-42 parity vs locked models: {par['note']} (MLP max |Δ| {par.get('mlp_max_abs_diff')}, "
                   f"HistGB max |Δ| {par.get('histgb_max_abs_diff')}, θ {par['theta_dev_val_seed42']:.5f})", self.logf)
        return self.seal(D, recs, device)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root")
    ap.add_argument("--out")
    ap.add_argument("--locked-dir")
    ap.add_argument("--data-dir")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args(argv)
    ph = Phase1(a.project_root, a.out, a.locked_dir, a.data_dir, smoke=a.smoke, allow_cpu=a.allow_cpu)
    if a.preflight:
        problems, counts, spec = ph.preflight()
        print(f"partitions {counts}; features {len(spec['feature_names'])}; prepared split seed {spec['seed']}")
        print(f"locked recipe: {ph.locked / 'locked_selection.json'} (mlp + histgb, θ = {rc.LOCKED_THETA})")
        for p in problems:
            print("FAIL", p)
        print("PREFLIGHT " + ("FAILED" if problems else "PASS"))
        return 1 if problems else 0
    ph.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
