"""Split membership, test exclusion, feature order, fold-local calibration, leakage guards."""
import copy

import numpy as np
import pytest

import common
import cv_design
import dataset_adapter
import feature_pipeline as fp
from nested_thresholds import apply_threshold, select_threshold
from sota_recovery.features import CHANNELS, ORIG_FEATURES


def test_official_test_excluded_and_never_parsed(synth_rows):
    paths, rows, names = synth_rows
    test_ids = dataset_adapter.official_test_ids(paths)
    assert len(test_ids) == 27 and len(rows) == 126
    assert not ({r["id"] for r in rows} & set(test_ids))
    # synthetic test rows carry unparseable labels/values/timestamps; loading succeeded => never parsed
    assert all(r["y"] in (0, 1) for r in rows)


def test_npz_split_audit(synth_rows):
    paths, rows, names = synth_rows
    a = dataset_adapter.audit_prepared_npz(paths, rows, names)
    assert a["official_test_code"] == "test" and a["xtab_train"].shape == (126, 110)


def test_feature_order_exact(synth_rows):
    paths, rows, names = synth_rows
    assert names[:18] == ORIG_FEATURES and names[101:] == ["channel_" + c for c in CHANNELS]
    cal = fp.fit_channel_calibration(rows, range(len(rows)))
    x = fp.make_features(rows, [0, 50], cal, names)
    assert x.shape == (2, 110)
    np.testing.assert_array_equal(x[:, :18], np.stack([rows[0]["official"], rows[50]["official"]]))
    assert x[0, 101 + CHANNELS.index(rows[0]["channel"])] == 1 and x[:, 101:].sum() == 2
    bad = list(names)
    bad[20], bad[21] = bad[21], bad[20]
    with pytest.raises(ValueError, match="ORDER MISMATCH"):
        fp.make_features(rows, [0], cal, bad)
    assert fp.spectral_indices(names) == [95, 96, 97, 98]


def test_fold_local_calibration_different_distributions(synth_rows):
    paths, rows, names = synth_rows
    rows2 = copy.deepcopy(rows)
    ch = CHANNELS[0]
    ch_nom = [i for i, r in enumerate(rows2) if r["channel"] == ch and r["y"] == 0]
    a, b = ch_nom[: len(ch_nom) // 2], ch_nom[len(ch_nom) // 2:]
    for i in b:
        rows2[i]["v"] = rows2[i]["v"] * 25 + 3      # fold B sees a shifted/rescaled distribution
    others = [i for i, r in enumerate(rows2) if r["channel"] != ch]
    cal_a = fp.fit_channel_calibration(rows2, a + others)
    cal_b = fp.fit_channel_calibration(rows2, b + others)
    assert not np.allclose(cal_a[ch][:2], cal_b[ch][:2])
    # calibration A is unaffected by rows outside its fitting subset
    assert np.allclose(cal_a[ch], fp.fit_channel_calibration(rows, a + others)[ch])
    # features of the same validation segment differ because calibration is refit per fold
    val = [i for i, r in enumerate(rows2) if r["channel"] == ch and r["y"] == 1][:1]
    xa = fp.make_features(rows2, val, cal_a, names)
    xb = fp.make_features(rows2, val, cal_b, names)
    assert not np.allclose(xa[:, 18:101], xb[:, 18:101])
    np.testing.assert_array_equal(xa[:, :18], xb[:, :18])


def test_calibration_uses_only_nominal(synth_rows):
    paths, rows, names = synth_rows
    idx = list(range(len(rows)))
    rows2 = copy.deepcopy(rows)
    for r in rows2:
        if r["y"] == 1:
            r["v"] = r["v"] * 1e3 - 50
    c1, c2 = fp.fit_channel_calibration(rows, idx), fp.fit_channel_calibration(rows2, idx)
    assert all(np.allclose(c1[k], c2[k]) for k in c1)


def test_validation_label_swap_cannot_affect_fitting(synth_rows, tmp_path):
    import torch
    import models
    import train_cv
    paths, rows, names = synth_rows
    folds = cv_design.stratified_folds(rows, np.arange(len(rows)), 5, 42)
    fit, val = folds[0]
    hashes = {"segments.csv": "x", "dataset.csv": "y", "features.py": "z"}
    xf1, xv1, rec1 = fp.build_context(rows, names, fit, val, tmp_path / "a.npz", hashes)
    rows_sw = copy.deepcopy(rows)
    for i in val:
        rows_sw[i]["y"] = 1 - rows_sw[i]["y"]
    xf2, xv2, rec2 = fp.build_context(rows_sw, names, fit, val, tmp_path / "b.npz", hashes)
    np.testing.assert_array_equal(xf1, xf2)
    np.testing.assert_array_equal(xv1, xv2)
    assert rec1 == rec2
    cfg = {c["name"]: c for c in models.make_configs(names)}["OPS_110"]
    preds = []
    for rr, xf, xv in ((rows, xf1, xv1), (rows_sw, xf2, xv2)):
        sc = fp.TabularScaler(cfg["cols"]).fit(xf)
        y = np.array([rr[i]["y"] for i in fit], np.float32)
        m, *_ = train_cv.train_network(cfg, sc.transform(xf), fp.raw_waveforms(rr, fit), fp.sensor_types(rr, fit),
                                       y, 42, 1, torch.device("cpu"))
        preds.append(train_cv.predict_proba(m, sc.transform(xv), fp.raw_waveforms(rr, val), fp.sensor_types(rr, val),
                                            torch.device("cpu")))
    np.testing.assert_array_equal(preds[0], preds[1])


def test_overlap_prevention(synth_rows, tmp_path):
    paths, rows, names = synth_rows
    hashes = {"segments.csv": "x", "dataset.csv": "y", "features.py": "z"}
    with pytest.raises(ValueError, match="leakage"):
        fp.build_context(rows, names, [0, 1, 2, 3], [3, 4], tmp_path / "c.npz", hashes)
    folds = cv_design.stratified_folds(rows, np.arange(len(rows)), 5, 42)
    diag, seen = cv_design.validate_folds(rows, folds)
    assert sorted(seen) == list(range(len(rows)))
    tr, va = folds[0]
    with pytest.raises(ValueError, match="overlapping"):
        cv_design.validate_folds(rows, [(np.r_[tr, va[:1]], va)])
    with pytest.raises(ValueError, match="test"):
        cv_design.validate_folds(rows, folds, test_ids=[rows[0]["id"]])


def test_inner_folds_partition_outer_train(synth_rows):
    paths, rows, names = synth_rows
    outer = cv_design.outer_folds(rows)
    for k, (tr, va) in enumerate(outer):
        inner = cv_design.inner_folds(rows, tr, k)
        assert len(inner) == common.N_INNER
        cover = np.sort(np.concatenate([v for _, v in inner]))
        np.testing.assert_array_equal(cover, np.sort(tr))
        assert not (set(cover.tolist()) & set(va.tolist()))


def test_grouping_feasibility_reports_decision(synth_rows):
    paths, rows, names = synth_rows
    rep, groups, name = cv_design.grouping_feasibility(rows)
    assert rep["decision"] in ("GROUPED_CV_FEASIBLE", "GROUPED_CV_INFEASIBLE")
    assert set(rep["candidates"]) == {"utc_day_connected", "session_gap_10min", "session_gap_1h", "session_gap_6h"}


def test_grouping_infeasible_when_one_group_dominates(synth_rows):
    paths, rows, names = synth_rows
    rows2 = copy.deepcopy(rows)
    for i, r in enumerate(rows2):                 # put 60% of segments on one UTC day
        if i % 5 < 3:
            r["t_start"] = r["t_end"] = 1_700_000_000.0
    rep, groups, name = cv_design.grouping_feasibility(rows2)
    assert rep["decision"] == "GROUPED_CV_INFEASIBLE" and groups is None
    assert "SECONDARY" in rep["protocol"] and "temporal" in rep["limitation"]


def test_nested_threshold_uses_inner_only():
    rng = np.random.default_rng(0)
    iy = np.r_[np.zeros(80), np.ones(20)].astype(int)
    ip = np.r_[rng.uniform(0, .28, 80), rng.uniform(.32, .6, 20)]   # inner optimum near 0.3
    oy = np.r_[np.zeros(40), np.ones(10)].astype(int)
    op = np.r_[rng.uniform(0, .68, 40), rng.uniform(.72, 1, 10)]    # outer optimum near 0.7
    theta, prov = select_threshold(iy, ip)
    assert 0.28 <= theta <= 0.32 and prov["source"] == "inner_oof_only"
    best_outer = max(common.THRESHOLD_GRID, key=lambda t: apply_threshold(oy, op, t)["f1"])
    assert abs(best_outer - theta) > 0.2      # selection did not peek at outer data
    m = apply_threshold(oy, op, theta)
    assert m["threshold"] == theta
    import inspect
    assert list(inspect.signature(select_threshold).parameters) == ["inner_y", "inner_p", "grid", "criterion"]


def test_metrics_values():
    from metrics import classification_metrics
    m = classification_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], 0.5)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 1)
    assert m["f1"] == 0.5 and m["specificity"] == 0.5 and m["fpr"] == 0.5
    assert 0 <= m["pr_auc"] <= 1
    with pytest.raises(ValueError):
        classification_metrics([0, 1], [0.1, np.nan])
