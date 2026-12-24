"""Shared design for the HistGB study (pre-declared; hashed into every manifest and seal).

Phase 1  (hs_cv.py, training partition only, V4 nested-CV protocol)
  * HistGB grid: 2 feature sets x 4 (learning rate, trees) x 3 leaf counts x 3 min-leaf sizes x 2 class weights
    = 144 configurations (deterministic: one fit per level, seed-independent).
  * HGB_BAG_F110: the default HistGB with max_features = 0.5, averaged over the 5 V4 seeds.
  * Tree-ensemble family on F110 (5 seeds): XGBoost, LightGBM, CatBoost (sota_recovery settings, early stopping on a
    stop split inside the training fold, then refit for that many rounds) and ExtraTrees (sota_recovery settings).
  * HGB_SELECTED: per outer fold, the grid configuration with the best inner-OOF F1 (leak-free tuned HistGB).
  * Lock rule for phase 2 (written before any result exists): the grid or bagged configuration with the highest
    mean outer-fold F1 at nested θ; ties -> the default, then fewer trees x leaves, then F110. θ for the final model = the
    F1-optimal θ on its pooled outer OOF predictions (V4 grid and tie-break).
Phase 2  (hs_test.py --part histgb): refit the locked configuration on all 1,594 training segments (V4 official-test
  features and calibration), seal, evaluate ONCE on the 529 official test segments; the four tree-ensemble baselines
  on F110 are refitted and evaluated alongside (pre-declared, never tuned on test).
Phase 3  (hs_test.py --part sota): the user's earlier models (sota_recovery recipe: 1,275 development-training,
  319 development-validation for early stopping and θ) with 5 seeds, sealed, evaluated ONCE.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
ROOT_DEFAULT = PKG.parent
ENS_PKG = "OPS_SAT_FeatureTransfer_V4_Ensemble"
V4_PKG = "OPS_SAT_FeatureTransfer_V4"
V4OT_PKG = "OPS_SAT_FeatureTransfer_V4_OfficialTest"
SOTA_PKG = "OPS_SAT_SOTA_RECOVERY"
RESULTS_REL = "opssat_study/results/offline_campaigns/histgb_study"
V4_RESULTS_REL = "opssat_study/results/offline_campaigns/feature_transfer_fc_ops_v4_nested_cv"
ENS_RESULTS_REL = "opssat_study/results/offline_campaigns/feature_transfer_v4_mlp_histgb_ensemble"
V4OT_RESULTS_REL = "opssat_study/results/offline_campaigns/feature_transfer_fc_ops_v4_official_test"
LOCKED_SOTA_REL = "opssat_study/results/sota_supervised_v1"

SEEDS = [42, 1, 7, 123, 2024]
L2 = 5.0
LR_ITERS = [(0.02, 1000), (0.035, 450), (0.035, 650), (0.07, 300)]
LEAVES = [7, 15, 31]
MIN_LEAF = [5, 14, 30]
CLASS_WEIGHT = [None, "balanced"]
FEATURE_SETS = ["F101", "F110"]
DEFAULT = {"features": "F110", "learning_rate": 0.035, "max_iter": 450, "max_leaf_nodes": 15, "min_samples_leaf": 14,
           "class_weight": None}
N_BOOT = 2000
BOOT_SEED = 20261119
SOTA_MODELS = ["mlp", "fusion_transformer", "extratrees", "fusion", "fcnn18", "histgb", "xgboost", "lightgbm",
               "catboost"]
SOTA_LABEL = {"mlp": "MLP (110 features)", "fusion_transformer": "CNN-Transformer fusion (waveform + 110 features)",
              "extratrees": "ExtraTrees (110 features)", "fusion": "CNN fusion (waveform + 110 features)",
              "fcnn18": "FCNN (18 features, our implementation)", "histgb": "HistGB (110 features)",
              "xgboost": "XGBoost (110 features)", "lightgbm": "LightGBM (110 features)",
              "catboost": "CatBoost (110 features)"}


def hgb_name(c):
    cw = "bal" if c["class_weight"] == "balanced" else "none"
    return f"HGB_{c['features']}_lr{c['learning_rate']}_it{c['max_iter']}_L{c['max_leaf_nodes']}_m{c['min_samples_leaf']}_{cw}"


def hgb_grid():
    out = []
    for fs in FEATURE_SETS:
        for lr, it in LR_ITERS:
            for lv in LEAVES:
                for ml in MIN_LEAF:
                    for cw in CLASS_WEIGHT:
                        c = {"kind": "hgb", "features": fs, "learning_rate": lr, "max_iter": it, "max_leaf_nodes": lv,
                             "min_samples_leaf": ml, "class_weight": cw}
                        c["name"] = hgb_name(c)
                        out.append(c)
    return out


DEFAULT_NAME = hgb_name(DEFAULT)
BAG = {"kind": "hgb_bag", "name": "HGB_BAG_F110", **DEFAULT, "max_features": 0.5}
FAMILY = [{"kind": k, "name": f"{k.upper()}_F110", "features": "F110"} for k in ("xgboost", "lightgbm", "catboost",
                                                                                 "extratrees")]


def all_cv_configs():
    return hgb_grid() + [BAG] + FAMILY


def make_hgb(c, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    kw = dict(learning_rate=c["learning_rate"], max_iter=c["max_iter"], max_leaf_nodes=c["max_leaf_nodes"],
              min_samples_leaf=c["min_samples_leaf"], l2_regularization=L2, early_stopping=False,
              class_weight=c["class_weight"], random_state=int(seed))
    if c.get("max_features"):
        kw["max_features"] = c["max_features"]
    return HistGradientBoostingClassifier(**kw)


def protocol_document():
    return {"campaign": "OPS_SAT_HistGB_Study", "seeds": SEEDS, "grid": {"lr_iters": LR_ITERS, "leaves": LEAVES,
            "min_leaf": MIN_LEAF, "class_weight": CLASS_WEIGHT, "features": FEATURE_SETS, "l2": L2},
            "default": DEFAULT_NAME, "bag": BAG, "family": [f["name"] for f in FAMILY],
            "lock_rule": "max mean outer-fold F1 at nested θ over grid + HGB_BAG_F110; ties -> default, then smaller "
                         "max_iter x max_leaf_nodes, then F110, then grid order; final θ = F1-optimal θ on pooled "
                         "outer OOF (V4 grid, tie-break)",
            "family_refit_rounds": "median early-stopping round over the 25 CV outer levels",
            "test_primary": "LOCKED HistGB test F1 vs OPS_raw (frozen V4 official-test predictions), bootstrap",
            "sota_protocol": "sota_recovery recipe, 5 seeds, θ on development-validation; θ = 0.5 secondary",
            "n_boot": N_BOOT, "boot_seed": BOOT_SEED, "reporting": "every row reported whatever the outcome"}


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(t):
    return hashlib.sha256(t.encode()).hexdigest()


def protocol_sha():
    return sha256_text(json.dumps(protocol_document(), sort_keys=True, default=str))


def own_fingerprint():
    return {n: sha256_file(PKG / n) for n in ("hs_core.py", "hs_cv.py", "hs_test.py")}


def env_root(root=None):
    return Path(root or os.environ.get("OPSSAT_ROOT", ROOT_DEFAULT)).resolve()


def attach(root):
    """Import the ensemble package (and through it V4), the V4 official-test core and sota_recovery."""
    root = Path(root)
    for p in (root / ENS_PKG, root / V4OT_PKG, root / SOTA_PKG):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import ens_core  # noqa: E402
    return ens_core


def sota(root):
    """Import OPS_SAT_SOTA_RECOVERY/sota_recovery (V4 puts a different copy, original_source/, on sys.path)."""
    want = Path(root) / SOTA_PKG / "sota_recovery"
    mod = sys.modules.get("sota_recovery")
    if mod is not None and Path(list(mod.__path__)[0]).resolve() != want.resolve():
        for k in [k for k in sys.modules if k == "sota_recovery" or k.startswith("sota_recovery.")]:
            del sys.modules[k]
    p = str(Path(root) / SOTA_PKG)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
    import importlib
    stn = importlib.import_module("sota_recovery.train")
    sev = importlib.import_module("sota_recovery.evaluate")
    assert Path(stn.__file__).resolve().parent == want.resolve(), stn.__file__
    return stn, sev


def fast_select(y, p, grid):
    """V4 select_threshold, vectorised (F1-max; ties -> smallest |θ - 0.5|, then smaller θ)."""
    y = np.asarray(y).astype(bool)
    g = np.asarray(grid, float)
    pred = np.asarray(p)[None, :] >= g[:, None]
    tp, fp, fn = (pred & y).sum(1), (pred & ~y).sum(1), (~pred & y).sum(1)
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    best = f1.max()
    ties = [float(t) for t, s in zip(g, f1) if np.isclose(s, best, rtol=0, atol=1e-12)]
    return sorted(ties, key=lambda t: (abs(t - 0.5), t))[0], float(best)


def metrics(y, p, th):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y).astype(int)
    pr = (np.asarray(p) >= th).astype(int)
    tp = int(((pr == 1) & (y == 1)).sum()); fp = int(((pr == 1) & (y == 0)).sum())  # noqa: E702
    fn = int(((pr == 0) & (y == 1)).sum()); tn = int(((pr == 0) & (y == 0)).sum())  # noqa: E702
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    two = len(np.unique(y)) > 1
    return {"threshold": float(th), "f1": f1, "precision": prec, "recall": rec, "mcc": mcc,
            "pr_auc": float(average_precision_score(y, p)) if two else np.nan,
            "roc_auc": float(roc_auc_score(y, p)) if two else np.nan, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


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
