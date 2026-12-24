"""Core of the V4-protocol MLP + HistGB ensemble campaign.

The proposed model is the ORIGINAL OPS-SAT SOTA ensemble (sota_recovery/train.py):
  * TabularMLP 512-256-96 (LayerNorm + GELU + dropout 0.2), AdamW lr 7e-4 / wd 1e-3,
    cosine T_max=100 (eta_min 1e-5), batch 64, grad-clip 1.5,
    pos_weight = clip(n_neg/n_pos, 1, 4), early stopping on average precision (patience 18);
  * HistGradientBoosting 450 trees (lr 0.035, 15 leaves, min leaf 14, L2 5), raw features;
  * ensemble = mean of the two probabilities; original threshold 0.38876.

The MLP builder, preprocessing and training loop are copied UNCHANGED from the
validated source-aligned implementation OPS_SAT_Offline_V5/learn_cv.py and
v3_reference_core.py (D1/D2/D4 are the same depth variants used there).

Everything else - data loading, fold-local calibration, the 5 outer / 3 inner
folds, seeds, metrics, threshold selection - is the V4 nested-CV code, imported
unchanged from the sibling OPS_SAT_FeatureTransfer_V4 package, so results are
paired fold-by-fold with the V4 FCNN / OpsSatNet / HistGB runs.

Early stopping never sees outer-validation labels: at every level (outer or inner)
a stratified 1/3 'stop split' INSIDE that level's training set chooses the epoch,
then the MLP is refit on the whole training set for that many epochs (V5 rule).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT_DEFAULT = PACKAGE_DIR.parent
V4_DIR_DEFAULT = PROJECT_ROOT_DEFAULT / "OPS_SAT_FeatureTransfer_V4"
CAMPAIGN_NAME = "OPS_SAT_FeatureTransfer_V4_Ensemble"
RESULTS_REL = Path("opssat_study/results/offline_campaigns/feature_transfer_v4_mlp_histgb_ensemble")
V4_RESULTS_REL = Path("opssat_study/results/offline_campaigns/feature_transfer_fc_ops_v4_nested_cv")


def attach_v4(v4_dir=None):
    d = Path(v4_dir or os.environ.get("OPSSAT_V4_DIR", V4_DIR_DEFAULT)).resolve()
    if not (d / "train_cv.py").is_file():
        raise FileNotFoundError(f"V4 package not found at {d}")
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    import common as v4c  # noqa: E402
    import cv_design, dataset_adapter, feature_pipeline, metrics, models, nested_thresholds  # noqa: E401,E402
    return {"dir": d, "common": v4c, "cv": cv_design, "dataset_adapter": dataset_adapter, "fp": feature_pipeline,
            "metrics": metrics, "models": models, "nested": nested_thresholds}


# ------------------------------------------------------------------ pre-declared design
WIDTHS = {"D1": [512], "D2": [512, 256], "D3": [512, 256, 96], "D4": [512, 256, 128, 64]}
HIST_CFG = {"learning_rate": 0.035, "max_leaf_nodes": 15, "min_samples_leaf": 14, "l2_regularization": 5.0,
            "early_stopping": False}
MLP_EPOCHS = 100
MLP_BATCH = 64
STOP_FRACTION_FOLDS = 3          # stop split = one of 3 stratified folds of the level's training set
THETA_ORIGINAL = 0.38876103526787764
ALPHA_ORIGINAL = 0.5             # ensemble weight of the MLP (original = plain mean)
ALPHA_GRID = [round(a, 1) for a in np.arange(0.0, 1.01, 0.1)]
FEATURE_SETS = ["F18", "F27", "F101", "F110"]
DEPTHS = ["D1", "D2", "D3", "D4"]
TREES = [100, 250, 450, 650]
PROPOSED = {"features": "F110", "depth": "D3", "trees": 450}


def feature_cols(V, name):
    return list(getattr(V["models"], name))


def mlp_configs():
    return [{"name": f"MLP_{fs}_{d}", "kind": "mlp", "features": fs, "depth": d} for fs in FEATURE_SETS for d in DEPTHS]


def hgb_configs():
    return [{"name": f"HGB_{fs}_H{t}", "kind": "hgb", "features": fs, "trees": t} for fs in FEATURE_SETS for t in TREES]


def all_configs():
    return mlp_configs() + hgb_configs()


def ens_name(fs, d, t):
    return f"ENS_{fs}_{d}_H{t}"


PROPOSED_NAME = ens_name(PROPOSED["features"], PROPOSED["depth"], PROPOSED["trees"])


# ------------------------------------------------------------------ copied from OPS_SAT_Offline_V5 (unchanged)
def preprocessing(xfit, xdev, cols):
    """Match the ORIGINAL SOTA pipeline: fit RobustScaler on float32 raw X,
    transform first; nan_to_num/clip afterwards. The original prepared Xtab
    is float32, and this dtype is preserved for scaler fitting.
    """
    from sklearn.preprocessing import RobustScaler
    a = np.asarray(xfit[:, cols])
    b = np.asarray(xdev[:, cols])
    scaler = RobustScaler(quantile_range=(10., 90.)).fit(a)
    x_tr = np.clip(np.nan_to_num(scaler.transform(a), nan=0, posinf=0, neginf=0), -15, 15).astype('float32')
    x_va = np.clip(np.nan_to_num(scaler.transform(b), nan=0, posinf=0, neginf=0), -15, 15).astype('float32')
    h_tr = np.clip(np.nan_to_num(a, nan=0, posinf=0, neginf=0), -1e7, 1e7)
    h_va = np.clip(np.nan_to_num(b, nan=0, posinf=0, neginf=0), -1e7, 1e7)
    if not all(np.isfinite(q).all() for q in (x_tr, x_va, h_tr, h_va)):
        raise ValueError('Nonfinite after transformations')
    return x_tr, x_va, h_tr, h_va, scaler


def fix_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Preserve original sota_recovery.train.seed_all RNG behavior.


def make_mlp(input_dim, widths, dropout=.20):
    """Original-source-compatible D3: GELU on final hidden layer, NO final
    hidden dropout. First two hidden blocks may have LayerNorm/dropout.
    D1/D2/D4 are consistent depth variants, not originals.
    """
    import torch.nn as nn
    blocks=[]
    sizes=[int(input_dim)]+[int(w) for w in widths]
    for i,(di,do) in enumerate(zip(sizes[:-1],sizes[1:])):
        blocks.append(nn.Linear(di,do))
        if i<len(widths)-1:
            blocks.append(nn.LayerNorm(do))
        blocks.append(nn.GELU())
        if i<len(widths)-1:
            blocks.append(nn.Dropout(dropout))
    blocks.append(nn.Linear(sizes[-1],1))
    return nn.Sequential(*blocks)


def fit_nn(xfit,yfit, device, widths, seed, total_epochs=100,stop_x=None,stop_y=None,run_epochs=None, batch=64):
    import torch
    from sklearn.metrics import average_precision_score
    fix_seed(seed)
    model=make_mlp(xfit.shape[1],widths).to(device)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(np.asarray(xfit,np.float32)),torch.from_numpy(np.asarray(yfit,np.float32)))
    dl=torch.utils.data.DataLoader(ds,batch_size=batch,shuffle=True,num_workers=0,drop_last=False)
    npos=int(np.sum(yfit));nneg=len(yfit)-npos
    if not 0<npos<len(yfit):raise ValueError('Insufficient classes to train MLP')
    criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([min(4.,max(1.,nneg/max(1,npos)))],dtype=torch.float32,device=device))
    optim=torch.optim.AdamW(model.parameters(),lr=7e-4,weight_decay=1e-3)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=total_epochs,eta_min=1e-5)
    best=-float('inf');best_ep=1;bad=0;hist=[]
    n_epoch=total_epochs if stop_x is not None else int(run_epochs)
    if n_epoch<=0 or n_epoch>total_epochs:raise ValueError('Bad epoch budget')
    for epoch in range(1,n_epoch+1):
        model.train();losses=[]
        for bx,by in dl:
            bx=bx.to(device);by=by.to(device)
            optim.zero_grad(set_to_none=True);logits=model(bx).reshape(-1)
            loss=criterion(logits,by);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.5)
            optim.step();losses.append(float(loss.item()))
        sched.step()
        entry={'epoch':epoch,'training_loss':float(np.mean(losses))}
        if stop_x is not None:
            model.eval();arr=[]
            with torch.no_grad():
                for j in range(0,len(stop_x),256):
                    x=torch.from_numpy(np.asarray(stop_x[j:j+256],np.float32)).to(device)
                    arr.append(torch.sigmoid(model(x).reshape(-1)).cpu().numpy())
            p=np.concatenate(arr)
            ap=float(average_precision_score(stop_y,p))
            entry['stop_ap']=ap
            if ap>best+1e-5:best=ap;best_ep=epoch;bad=0
            else:bad+=1
            hist.append(entry)
            if bad>=18:break
        else:hist.append(entry)
    model.eval()
    return model,{'best_epoch':int(best_ep) if stop_x is not None else int(n_epoch),
                  'best_stop_ap':float(best) if stop_x is not None else None,
                  'epochs_completed':len(hist),'history':hist}


def predict_nn(model,x,device):
    import torch
    model.eval();vals=[]
    with torch.inference_mode():
        for j in range(0,len(x),256):
            a=torch.as_tensor(np.asarray(x[j:j+256],np.float32),device=device)
            vals.append(torch.sigmoid(model(a).reshape(-1)).cpu().numpy())
    return np.concatenate(vals).astype(float)
# ------------------------------------------------------------------ end of copied code


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(t):
    return hashlib.sha256(t.encode()).hexdigest()


OWN_MODULES = ["ens_core.py", "ens_train.py"]


def own_code_fingerprint():
    return sha256_text(json.dumps({m: sha256_file(PACKAGE_DIR / m) for m in OWN_MODULES}, sort_keys=True))


def design_document():
    return {"campaign": CAMPAIGN_NAME, "proposed": PROPOSED_NAME, "widths": WIDTHS, "hist_cfg": HIST_CFG,
            "mlp": {"epochs_max": MLP_EPOCHS, "batch": MLP_BATCH, "optimizer": "AdamW(lr=7e-4, wd=1e-3)",
                    "schedule": "CosineAnnealingLR(T_max=100, eta_min=1e-5)", "grad_clip": 1.5,
                    "pos_weight": "clip(n_neg/n_pos, 1, 4)", "early_stopping": "AP on a stratified 1/3 stop split "
                    "inside the current training set, patience 18; then refit on the whole training set for the "
                    "chosen number of epochs"},
            "feature_sets": FEATURE_SETS, "depths": DEPTHS, "trees": TREES,
            "ensemble": "p = alpha * p_MLP + (1 - alpha) * p_HistGB, alpha = 0.5 (original mean)",
            "threshold_rules": {"fixed_0.5": "0.5", "original_theta": THETA_ORIGINAL,
                                "nested_theta": "F1-max on inner OOF (V4 grid 0.05-0.95)",
                                "nested_alpha_theta": "alpha (0..1 step 0.1) and theta chosen jointly on inner OOF"},
            "nested_selection": "per outer fold and seed, the (features, depth, trees) ensemble and theta with the "
                                "best inner-OOF F1 is applied to the outer fold (honest estimate of a tuned ensemble)",
            "comparison": "paired by fold with the V4 FCNN / OpsSatNet / HistGB runs (same folds and seeds)",
            "official_test": "not used"}
