"""Classification metrics. PR-AUC = sklearn.metrics.average_precision_score."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)

METRIC_KEYS = ["f1", "precision", "recall", "mcc", "pr_auc", "roc_auc", "specificity", "fpr",
               "tn", "fp", "fn", "tp"]


def classification_metrics(y, p, threshold=0.5) -> dict:
    y = np.asarray(y).astype(np.int64).reshape(-1)
    p = np.asarray(p, np.float64).reshape(-1)
    if len(y) != len(p):
        raise ValueError("label/probability length mismatch")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid probabilities (non-finite or outside [0,1])")
    pred = (p >= threshold).astype(np.int64)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    both = len(np.unique(y)) == 2
    return {
        "threshold": float(threshold),
        "n": int(len(y)), "n_pos": int(y.sum()),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "pr_auc": float(average_precision_score(y, p)) if both else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if both else float("nan"),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "fpr": float(fp / (tn + fp)) if tn + fp else float("nan"),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
