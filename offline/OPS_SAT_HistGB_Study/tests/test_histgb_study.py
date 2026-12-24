"""Unit tests (no OPS-SAT data). The real-data mechanics are exercised by run_ubuntu.sh --quick."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
import hs_core as hc  # noqa: E402

ROOT = PKG.parent


def test_grid_is_predeclared():
    g = hc.hgb_grid()
    assert len(g) == 144 and len({c["name"] for c in g}) == 144
    assert hc.DEFAULT_NAME in {c["name"] for c in g}
    assert hc.DEFAULT_NAME == "HGB_F110_lr0.035_it450_L15_m14_none"
    assert len(hc.all_cv_configs()) == 144 + 1 + 4
    assert hc.protocol_sha() == hc.protocol_sha()


def test_default_matches_v4_histgb():
    ec = hc.attach(ROOT)
    m = hc.make_hgb(hc.DEFAULT, 42).get_params()
    for k, v in ec.HIST_CFG.items():
        assert m[k] == v
    assert m["max_iter"] == 450 and m["class_weight"] is None


def test_fast_select_equals_v4_rule():
    V = hc.attach(ROOT).attach_v4()
    rng = np.random.default_rng(3)
    for _ in range(20):
        y = rng.integers(0, 2, 80)
        p = np.clip(rng.random(80) * 0.6 + y * 0.3, 0, 1)
        a = hc.fast_select(y, p, V["common"].THRESHOLD_GRID)[0]
        b = V["nested"].select_threshold(y, p)[0]
        assert a == b


def test_sota_import_is_the_original_package():
    hc.attach(ROOT).attach_v4()  # V4 puts a different sota_recovery copy on sys.path
    stn, _ = hc.sota(ROOT)
    assert Path(stn.__file__).resolve().parent == (ROOT / hc.SOTA_PKG / "sota_recovery").resolve()
    assert stn.create_tabular("extratrees", 1, "cpu").get_params()["n_estimators"] == 650


def test_lock_rule_tie_break():
    import hs_cv
    names = [c["name"] for c in hc.hgb_grid()]
    small = "HGB_F110_lr0.07_it300_L7_m5_none"
    rows = [{"model": n, "rule": "nested_theta", "fold": k, "f1": 0.90} for n in names for k in range(5)]
    fm = pd.DataFrame(rows)
    assert hs_cv.rank_for_lock(fm).iloc[0].model == hc.DEFAULT_NAME  # all tied -> default
    fm.loc[fm.model == hc.DEFAULT_NAME, "f1"] = 0.89
    assert hs_cv.rank_for_lock(fm).iloc[0].model == small  # tied, default worse -> smallest model
    fm.loc[fm.model == names[0], "f1"] = 0.95
    assert hs_cv.rank_for_lock(fm).iloc[0].model == names[0]  # clear best wins


def test_metrics_and_bootstrap_identity():
    import hs_test
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 60)
    P = rng.random((2, 60))
    m = hc.metrics(y, P[0], 0.5)
    from sklearn.metrics import f1_score, matthews_corrcoef
    assert abs(m["f1"] - f1_score(y, P[0] >= 0.5)) < 1e-12
    assert abs(m["mcc"] - matthews_corrcoef(y, P[0] >= 0.5)) < 1e-12
    part = hs_test.Part("histgb", ROOT, smoke=True, n_boot=30)
    d = part.boot(y, P, [0.5, 0.5], P, [0.5, 0.5], "f1")
    assert np.allclose(d, 0)


def test_seal_tamper_and_second_evaluation(tmp_path):
    import hs_test
    p = hs_test.Part("sota", ROOT, out=tmp_path, smoke=False)
    (p.out / "models").mkdir(parents=True)
    (p.out / "models" / "a.joblib").write_bytes(b"model")
    p.seal({"a": {"files": ["a.joblib"], "theta": [0.5]}}, {})
    assert p.verify_seal()[1] == []
    (p.out / "models" / "a.joblib").write_bytes(b"changed")
    assert any("a.joblib" in x for x in p.verify_seal()[1])
    (p.out / "models" / "a.joblib").write_bytes(b"model")
    (p.out / "EVALUATIONS.jsonl").write_text("{}\n")
    with pytest.raises(FileExistsError):
        p.evaluate()
