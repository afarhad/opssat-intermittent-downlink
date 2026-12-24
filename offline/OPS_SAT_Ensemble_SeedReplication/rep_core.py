"""Shared constants and helpers for the 5-seed official-test replication of the locked MLP + HistGB ensemble.

The locked recipe (opssat_study/results/sota_supervised_v1, locked before its one official-test evaluation):
  * data: the prepared OPSSAT-AD inputs in sota_supervised_v1/prepared (110 features, fixed seed-42 development
    split: 1,275 development-training / 319 development-validation / 529 official test segments);
  * MLP: sota_recovery TabularMLP 512-256-96 on RobustScaler(10-90) features fitted on development-training
    (sota_supervised_v1/tab_scaler.joblib), trained by sota_recovery.train.train_neural (AdamW 7e-4, cosine,
    batch 64, early stopping on development-validation AP, patience 18, max 100 epochs);
  * HistGB: sota_recovery.train.create_tabular('histgb') (450 trees) on clipped raw features;
  * ensemble: mean of the two probabilities; threshold = sota_recovery.evaluate.choose_threshold on the
    development-validation ensemble predictions.

This replication changes only the training seed (42, 1, 7, 123, 2024 = the seeds used by OpsSatNet). All code is
imported unchanged from OPS_SAT_SOTA_RECOVERY and fingerprint-checked.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT_DEFAULT = PKG.parent
SOTA_PKG_REL = "OPS_SAT_SOTA_RECOVERY"
LOCKED_REL = "opssat_study/results/sota_supervised_v1"
DATA_REL = "opssat_study/data"
V4OT_REL = "opssat_study/results/offline_campaigns/feature_transfer_fc_ops_v4_official_test"
RESULTS_REL = "opssat_study/results/offline_campaigns/ensemble_seed_replication_official_test"

SEEDS = [42, 1, 7, 123, 2024]
EPOCHS = 100
BATCH = 64
LOCKED_THETA = 0.38876103526787764
N_BOOT = 2000
BOOT_SEED = 20261118

# The original locked one-shot result (sota_supervised_v1/OFFICIAL_TEST_ONCE/test_metrics.json, seed 42)
ORIGINAL_ONE_SHOT = {"f1": 0.9642857142857143, "precision": 0.972972972972973, "recall": 0.9557522123893806,
                     "mcc": 0.9547556018098129, "pr_auc": 0.9910521108966751, "fp": 3, "fn": 5,
                     "threshold": LOCKED_THETA}
# Published references on the same official 529-segment test split
PUBLISHED = [
    {"model": "OpsSatNet-base (Sensors 2026, Table 3)", "input": "raw signal", "f1_mean": 0.960, "f1_sd": 0.009,
     "n_runs": 5, "precision": 0.978, "recall": 0.943, "mcc": 0.950, "protocol": "1,594 training segments, 60 epochs, θ = 0.5"},
    {"model": "OpsSatNet-tiny (Sensors 2026, Table 3)", "input": "raw signal", "f1_mean": 0.952, "f1_sd": 0.010,
     "n_runs": 5, "precision": 0.951, "recall": 0.954, "mcc": 0.940, "protocol": "1,594 training segments, 60 epochs, θ = 0.5"},
    {"model": "FCNN (Sci. Data 2025, Table 2)", "input": "18 features", "f1_mean": 0.946, "f1_sd": None,
     "n_runs": 1, "precision": 0.963, "recall": 0.929, "mcc": 0.932, "protocol": "single run"},
]
# Frozen per-seed official-test predictions of our re-implementations (V4 official test, evaluated once, seal 04d963e0)
V4OT_BASELINES = {"OPS_raw": "re-implemented OpsSatNet, raw signal (existing method)",
                  "FCNN_18": "re-implemented FCNN, 18 published features (existing method)",
                  "OPS_110": "OpsSatNet + our 110 features (our variant, supplementary)",
                  "HistGB_110": "HistGB, 110 features (supplementary)"}

RULES = {
    "dev_val_theta": "θ chosen per seed on development-validation (the locked recipe's rule) - PRIMARY",
    "fixed_0.5": "θ = 0.5 (OpsSatNet's protocol)",
    "locked_theta": "θ = 0.38876 (the value locked for the original seed-42 run)",
}
PRIMARY_RULE = "dev_val_theta"
PRIMARY_CONTRAST = ("ENSEMBLE", "OPS_raw", "f1")
CONTRASTS = [
    {"baseline": "OPS_raw", "metric": "f1", "primary": True,
     "question": "Does the locked ensemble beat the existing OpsSatNet (raw signal) on test F1?"},
    {"baseline": "FCNN_18", "metric": "f1", "primary": False,
     "question": "Does it beat the existing FCNN (18 features)?"},
    {"baseline": "OPS_raw", "metric": "pr_auc", "primary": False, "question": "Ranking quality vs OpsSatNet"},
    {"baseline": "FCNN_18", "metric": "pr_auc", "primary": False, "question": "Ranking quality vs FCNN"},
    {"baseline": "OPS_110", "metric": "f1", "primary": False, "question": "Supplementary: vs our OpsSatNet-110 variant"},
    {"baseline": "HistGB_110", "metric": "f1", "primary": False, "question": "Supplementary: vs HistGB alone"},
]


def protocol_document():
    return {
        "campaign": "OPS_SAT_Ensemble_SeedReplication",
        "purpose": "Seed replication of the locked MLP + HistGB recipe on the official OPSSAT-AD test split, to "
                   "report mean ± SD over the same five seeds OpsSatNet used.",
        "disclosure": "The official test split was already evaluated once for this recipe (seed 42, "
                      "sota_supervised_v1/OFFICIAL_TEST_ONCE) and once for the V4 baselines. Nothing in the recipe "
                      "is changed or selected here; only the training seed varies. Report as a seed replication.",
        "seeds": SEEDS, "epochs_max": EPOCHS, "batch": BATCH,
        "data": "sota_supervised_v1/prepared (fixed seed-42 development split; unchanged)",
        "threshold_rules": RULES, "primary_rule": PRIMARY_RULE,
        "contrasts": CONTRASTS,
        "secondary": ["seed-bagged ensemble (mean of the 5 MLPs + HistGB; θ chosen on development-validation)",
                      "descriptive comparison with published means (Welch t from summary statistics)"],
        "statistics": f"Primary statistic = mean over 5 seeds. Paired comparison with our re-implemented baselines on "
                      f"the same 529 segments: label-stratified bootstrap over test segments, {N_BOOT} resamples, "
                      f"seed {BOOT_SEED}. Baselines use their own protocol (θ = 0.5).",
        "reporting": "All rows and contrasts are reported whatever the outcome.",
    }


def protocol_sha():
    return sha256_text(json.dumps(protocol_document(), sort_keys=True))


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def sota_code_files(root):
    d = Path(root) / SOTA_PKG_REL / "sota_recovery"
    return {n: d / n for n in ("train.py", "models.py", "evaluate.py", "features.py")}


def sota_fingerprint(root):
    return {n: sha256_file(p) for n, p in sota_code_files(root).items()}


def own_fingerprint():
    return {n: sha256_file(PKG / n) for n in ("rep_core.py", "rep_train.py", "rep_evaluate.py")}


def attach_sota(root):
    d = str(Path(root) / SOTA_PKG_REL)
    if d not in sys.path:
        sys.path.insert(0, d)
    from sota_recovery import evaluate as sev  # noqa: E402
    from sota_recovery import train as stn  # noqa: E402
    return stn, sev


def log(msg, path=None):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if path:
        with open(path, "a") as f:
            f.write(line + "\n")


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def read_json(path):
    return json.loads(Path(path).read_text())


def results_dir(root, smoke=False, out=None):
    base = Path(out) if out else Path(root) / RESULTS_REL
    return base / "_smoke_test" if smoke else base


def env_root(root):
    return Path(root or os.environ.get("OPSSAT_ROOT", ROOT_DEFAULT)).resolve()
