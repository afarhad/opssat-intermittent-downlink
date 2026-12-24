"""Nested threshold selection.

select_threshold() receives ONLY inner out-of-fold labels/probabilities (the
three inner validation folds, which together cover the outer-training subset
exactly once). Its signature has no access to outer-validation data; the
chosen threshold is then applied unchanged to outer-validation probabilities
by apply_threshold().
"""
from __future__ import annotations

import numpy as np

import common
from metrics import classification_metrics


def select_threshold(inner_y, inner_p, grid=None, criterion="f1"):
    """Maximise F1 over the predeclared grid on inner OOF predictions.

    Tie-break: smallest |theta - 0.5|, then smaller theta. Returns
    (theta, provenance dict).
    """
    grid = list(common.THRESHOLD_GRID if grid is None else grid)
    inner_y = np.asarray(inner_y).astype(int)
    inner_p = np.asarray(inner_p, np.float64)
    if len(np.unique(inner_y)) < 2:
        raise ValueError("Inner OOF predictions need both classes for threshold selection")
    scores = [classification_metrics(inner_y, inner_p, t)[criterion] for t in grid]
    best = max(scores)
    ties = [t for t, s in zip(grid, scores) if np.isclose(s, best, rtol=0, atol=1e-12)]
    theta = sorted(ties, key=lambda t: (abs(t - 0.5), t))[0]
    prov = {"criterion": criterion, "grid_min": grid[0], "grid_max": grid[-1], "grid_size": len(grid),
            "selected_threshold": float(theta), "inner_oof_score": float(best),
            "n_tied": len(ties), "n_inner_oof": int(len(inner_y)), "source": "inner_oof_only"}
    return float(theta), prov


def apply_threshold(outer_y, outer_p, theta):
    return classification_metrics(outer_y, outer_p, theta)
