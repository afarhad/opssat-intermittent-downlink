"""Cross-validation design: grouped-CV feasibility audit, outer/inner folds, validation.

Grouping candidates are evaluated BEFORE the protocol is chosen:
  * UTC-day groups: union of calendar days touched by a segment (a segment
    crossing midnight joins both days) -- the rule of OPS_SAT_Offline_V5/data_cv.py
    ::assign_groups, re-implemented here WITHOUT importing raw_v5.py.
  * observation sessions: connected components of segment time intervals,
    across all channels, separated by gaps > G (G = 10 min, 1 h, 6 h).
Grouped CV is accepted only if all predeclared criteria hold (see
GROUPED_CRITERIA). Otherwise the campaign records why and uses the V4
segment-disjoint channel/class-stratified algorithm, explicitly labelled
SECONDARY protocol, and makes no temporal-generalisation claim.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

import common

GROUPED_CRITERIA = {
    "min_groups": common.N_OUTER,
    "max_fold_fraction": 0.35,          # nominal outer fold = 0.20 of segments
    "max_val_fraction_of_positives": 0.50,
    "both_classes_train_and_val": True,
}
SESSION_GAPS_S = {"session_gap_10min": 600, "session_gap_1h": 3600, "session_gap_6h": 21600}


def utc_day_groups(rows):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        a, b = int(r["t_start"] // 86400), int(r["t_end"] // 86400)
        for d in range(a, b + 1):
            parent[find(d)] = find(a)
    return np.array([f"day{find(int(r['t_start'] // 86400))}" for r in rows])


def session_groups(rows, gap_s):
    order = np.argsort([r["t_start"] for r in rows], kind="stable")
    gid = np.empty(len(rows), dtype=object)
    sid, end = -1, -np.inf
    for i in order:
        if rows[i]["t_start"] > end + gap_s:
            sid += 1
        end = max(end, rows[i]["t_end"])
        gid[i] = f"s{sid}"
    return gid.astype(str)


def _try_grouped(y, groups, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    n_groups = len(np.unique(groups))
    out = {"n_groups": int(n_groups)}
    sizes = pd.Series(groups).value_counts()
    pos = pd.Series(y).groupby(groups).sum()
    out["largest_group_fraction"] = float(sizes.max() / len(y))
    out["largest_group_positive_fraction"] = float(pos.max() / max(1, y.sum()))
    if n_groups < GROUPED_CRITERIA["min_groups"]:
        out.update(feasible=False, reason=f"only {n_groups} groups (<{common.N_OUTER})")
        return out, None
    best = None
    for retry in range(200):
        cv = StratifiedGroupKFold(n_splits=common.N_OUTER, shuffle=True, random_state=seed + retry)
        idx = np.arange(len(y))
        folds = [(a, b) for a, b in cv.split(idx, y, groups)]
        ok_cls = all(len(set(y[a])) == 2 and len(set(y[b])) == 2 for a, b in folds)
        maxfrac = max(len(b) for _, b in folds) / len(y)
        maxpos = max(y[b].sum() for _, b in folds) / max(1, y.sum())
        score = (ok_cls, -maxfrac)
        if best is None or score > best[0]:
            best = (score, folds, maxfrac, maxpos, ok_cls)
    _, folds, maxfrac, maxpos, ok_cls = best
    reasons = []
    if not ok_cls:
        reasons.append("a fold lacks one class in train or validation")
    if maxfrac > GROUPED_CRITERIA["max_fold_fraction"]:
        reasons.append(f"largest fold holds {maxfrac:.3f} of segments (> {GROUPED_CRITERIA['max_fold_fraction']})")
    if maxpos > GROUPED_CRITERIA["max_val_fraction_of_positives"]:
        reasons.append(f"one validation fold holds {maxpos:.3f} of all anomalies "
                       f"(> {GROUPED_CRITERIA['max_val_fraction_of_positives']}); its training split would lose most positives")
    out.update(best_max_fold_fraction=float(maxfrac), best_max_val_positive_fraction=float(maxpos),
               both_classes_everywhere=bool(ok_cls), feasible=not reasons,
               reason="; ".join(reasons) if reasons else "all criteria satisfied")
    return out, (folds if not reasons else None)


def grouping_feasibility(rows, seed=common.CV_SEED):
    """Evaluate grouped CV candidates. Returns (report, chosen_groups or None, chosen_name)."""
    y = np.array([r["y"] for r in rows])
    candidates = {"utc_day_connected": utc_day_groups(rows)}
    for name, gap in SESSION_GAPS_S.items():
        candidates[name] = session_groups(rows, gap)
    report = {"criteria": GROUPED_CRITERIA, "candidates": {}}
    chosen = None
    for name, g in candidates.items():
        res, folds = _try_grouped(y, g, seed)
        report["candidates"][name] = res
        if folds is not None and chosen is None:
            chosen = (name, g)
    # Per-group composition of the primary (UTC-day) grouping for the record.
    g = candidates["utc_day_connected"]
    comp = pd.DataFrame({"group": g, "y": y, "channel": [r["channel"] for r in rows]}) \
        .groupby("group").agg(n=("y", "size"), anomalies=("y", "sum"), channels=("channel", "nunique"))
    report["utc_day_group_composition"] = comp.sort_values("n", ascending=False).reset_index().to_dict("records")
    if chosen is None:
        report["decision"] = "GROUPED_CV_INFEASIBLE"
        report["protocol"] = "SECONDARY_segment_disjoint_channel_class_stratified"
        report["limitation"] = ("Folds are segment-disjoint but not temporally independent: segments from the same "
                                "UTC day / continuous observation session (and simultaneous channels) can fall in "
                                "both training and validation. Results do NOT demonstrate temporal generalisation.")
        return report, None, None
    report["decision"] = "GROUPED_CV_FEASIBLE"
    report["protocol"] = f"PRIMARY_grouped_{chosen[0]}"
    return report, chosen[1], chosen[0]


def stratified_folds(rows, indices, n_folds, seed):
    """V4 data_cv.make_folds: segment-disjoint, channel/class-stratified, rare-stratum aware."""
    indices = np.asarray(indices, dtype=int)
    if len(indices) != len(set(indices.tolist())):
        raise ValueError("duplicate indices")
    bins = defaultdict(list)
    for ix in indices:
        r = rows[int(ix)]
        bins[(r["channel"], r["y"])].append(int(ix))
    rng = np.random.default_rng(seed)
    val = [[] for _ in range(n_folds)]
    for key, sub in sorted(bins.items()):
        sub = np.asarray(sub, dtype=int)
        rng.shuffle(sub)
        start = int(rng.integers(0, n_folds))
        for k, v in enumerate(sub):
            val[(start + k) % n_folds].append(int(v))
    out, universe = [], set(map(int, indices))
    for v in val:
        v = np.asarray(sorted(v), int)
        train = np.asarray(sorted(universe - set(v.tolist())), int)
        if not len(v) or not len(train):
            raise ValueError("Empty split")
        if len({rows[i]["y"] for i in v}) < 2 or len({rows[i]["y"] for i in train}) < 2:
            raise ValueError("Fold missing positive or negative labels; inspect source strata")
        out.append((train, v))
    return out


def grouped_folds(rows, indices, groups, n_folds, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    indices = np.asarray(indices, int)
    y = np.array([rows[i]["y"] for i in indices])
    g = np.asarray(groups)[indices]
    for retry in range(200):
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed + retry)
        folds = [(np.sort(indices[a]), np.sort(indices[b])) for a, b in cv.split(indices, y, g)]
        if all(len(set(y[np.isin(indices, a)])) == 2 and len(set(y[np.isin(indices, b)])) == 2 for a, b in folds):
            return folds
    raise ValueError("Cannot build class-complete grouped folds (no silent fallback)")


def outer_folds(rows, groups=None, seed=common.CV_SEED):
    idx = np.arange(len(rows))
    if groups is None:
        return stratified_folds(rows, idx, common.N_OUTER, seed)
    return grouped_folds(rows, idx, groups, common.N_OUTER, seed)


def inner_folds(rows, outer_train, fold, groups=None, seed=common.CV_SEED):
    """Three inner folds over the OUTER-TRAINING indices only."""
    s = seed + 1000 * (fold + 1)
    if groups is None:
        return stratified_folds(rows, outer_train, common.N_INNER, s)
    return grouped_folds(rows, outer_train, groups, common.N_INNER, s)


def validate_folds(rows, folds, test_ids=(), groups=None, name="outer"):
    """Raise on any leakage; return a list of per-fold diagnostic dicts."""
    test_ids = set(test_ids)
    all_ids = [r["id"] for r in rows]
    if test_ids & set(all_ids):
        raise ValueError("Official test segment present in CV universe")
    seen = []
    diag = []
    for k, (tr, va) in enumerate(folds):
        tr_ids = {all_ids[i] for i in tr}
        va_ids = {all_ids[i] for i in va}
        if set(map(int, tr)) & set(map(int, va)) or tr_ids & va_ids:
            raise ValueError(f"{name} fold {k}: overlapping train/validation segments")
        ytr = [rows[i]["y"] for i in tr]
        yva = [rows[i]["y"] for i in va]
        if len(set(ytr)) < 2 or len(set(yva)) < 2:
            raise ValueError(f"{name} fold {k}: missing class")
        if groups is not None and set(np.asarray(groups)[tr]) & set(np.asarray(groups)[va]):
            raise ValueError(f"{name} fold {k}: group overlap")
        seen.extend(int(i) for i in va)
        ch_tr = pd.Series([rows[i]["channel"] for i in tr]).value_counts().to_dict()
        ch_va = pd.Series([rows[i]["channel"] for i in va]).value_counts().to_dict()
        diag.append({"fold": k, "n_train": len(tr), "n_val": len(va),
                     "train_pos": int(sum(ytr)), "val_pos": int(sum(yva)),
                     "train_channels": ch_tr, "val_channels": ch_va,
                     "val_channels_missing": sorted(set(r["channel"] for r in rows) - set(ch_va))})
    return diag, seen


def fold_assignment_frame(rows, folds, protocol, groups=None):
    fold_of = {}
    for k, (_, va) in enumerate(folds):
        for i in va:
            fold_of[int(i)] = k
    if len(fold_of) != len(rows):
        raise ValueError("Every training segment must be validated exactly once")
    return pd.DataFrame({
        "row": np.arange(len(rows)),
        "segment_id": [r["id"] for r in rows],
        "channel": [r["channel"] for r in rows],
        "label": [r["y"] for r in rows],
        "outer_fold": [fold_of[i] for i in range(len(rows))],
        "utc_day_group": utc_day_groups(rows),
        "grouping_used": "none" if groups is None else "yes",
        "protocol": protocol,
    })
