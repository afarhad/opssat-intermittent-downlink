"""Tests on a synthetic locked run. They import the real sota_recovery code; no OPS-SAT data is read."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
import rep_core as rc  # noqa: E402
from rep_evaluate import Phase2, verify  # noqa: E402
from rep_train import Phase1  # noqa: E402

ROOT = PKG.parent  # real project root: only the OPS_SAT_SOTA_RECOVERY code is used from it


def make_locked(base):
    from joblib import dump
    from sklearn.preprocessing import RobustScaler
    rng = np.random.default_rng(0)
    parts = [("train", 300, 100), ("val", 60, 20), ("test", 75, 25)]
    X, y, split = [], [], []
    for name, n0, n1 in parts:
        for lab, n in ((0, n0), (1, n1)):
            X.append(rng.normal(lab * 1.2, 1, (n, 110)))
            y += [lab] * n
            split += [name] * n
    X = np.vstack(X).astype("float32")
    n = len(y)
    data = base / "data"
    data.mkdir(parents=True)
    (data / "dataset.csv").write_text("synthetic\n")
    prep = base / "locked" / "prepared"
    prep.mkdir(parents=True)
    np.savez(prep / "prepared_supervised.npz", Xtab=X, Xwave=rng.normal(0, 1, (n, 4, 128)).astype("float32"),
             y=np.array(y), channel_idx=rng.integers(0, 9, n), split=np.array(split),
             segment_ids=np.array([f"SYN::{i}" for i in range(n)]))
    (prep / "feature_spec.json").write_text(json.dumps({"seed": 42, "feature_names": [f"f{i}" for i in range(110)],
                                                        "source_sha256": {"dataset.csv": rc.sha256_file(data / "dataset.csv")}}))
    tr = np.array(split) == "train"
    dump(RobustScaler(quantile_range=(10, 90)).fit(X[tr]), base / "locked" / "tab_scaler.joblib")
    (base / "locked" / "locked_selection.json").write_text(json.dumps({"models": ["mlp", "histgb"],
                                                                        "threshold": rc.LOCKED_THETA}))
    return base / "locked", data


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    base = tmp_path_factory.mktemp("rep")
    locked, data = make_locked(base)
    return {"base": base, "locked": locked, "data": data, "out": base / "out"}


def p1(s, **kw):
    return Phase1(ROOT, s["out"], s["locked"], s["data"], smoke=True, **kw)


def test_protocol_declares_primary_contrast():
    doc = rc.protocol_document()
    assert doc["primary_rule"] == "dev_val_theta" and doc["seeds"] == [42, 1, 7, 123, 2024]
    prim = [c for c in rc.CONTRASTS if c["primary"]]
    assert len(prim) == 1 and prim[0]["baseline"] == "OPS_raw" and prim[0]["metric"] == "f1"
    assert rc.protocol_sha() == rc.protocol_sha()


def test_uses_unchanged_sota_code():
    stn, sev = rc.attach_sota(ROOT)
    assert stn.create_tabular("histgb", 1, "cpu").get_params()["max_iter"] == 450
    net = stn.create_net("mlp", 110)
    assert [m.out_features for m in net.modules() if m.__class__.__name__ == "Linear"] == [512, 256, 96, 1]
    assert set(rc.sota_fingerprint(ROOT)) == {"train.py", "models.py", "evaluate.py", "features.py"}


def test_preflight_and_test_labels_discarded(synth):
    ph = p1(synth)
    problems, counts, _ = ph.preflight()
    assert problems == [] and counts == {"train": 400, "val": 80, "test": 100}
    D = ph.load()
    assert (D["y"][D["split"] == "test"] == -1).all()
    assert len(D["tr"]) == 192 and not np.isin(D["tr"], np.flatnonzero(D["split"] != "train")).any()


def test_end_to_end_smoke(synth):
    seal = p1(synth).run()
    assert seal["smoke"] and list(seal["models"]) == ["42"]
    # resume: completed seed is skipped, seal rebuilt identically for the models
    seal2 = p1(synth).run()
    assert seal2["models"] == seal["models"]
    log = (synth["out"] / "_smoke_test" / "training.log").read_text()
    assert "SKIP (verified complete) seed 42" in log
    summ, con = Phase2(ROOT, synth["out"], synth["locked"], synth["data"], smoke=True, n_boot=50).run()
    assert {"ENSEMBLE", "MLP_part", "HistGB_part"} <= set(summ.model)
    assert set(summ[summ.model == "ENSEMBLE"].threshold_rule) == set(rc.RULES)
    assert len(con) == 3 and con.is_primary.sum() == 1  # F1 at both rules + PR-AUC
    assert verify(ROOT, synth["out"], smoke=True, locked_dir=synth["locked"], data_dir=synth["data"])


def test_tamper_detected(synth, tmp_path):
    out = tmp_path / "copy"
    shutil.copytree(synth["out"], out)
    f = out / "_smoke_test" / "models" / "seed42" / "histgb.joblib"
    f.write_bytes(f.read_bytes() + b"x")
    _, problems = Phase2(ROOT, out, synth["locked"], synth["data"], smoke=True).verify_seal()
    assert any("histgb" in p for p in problems)


def test_settings_change_refused(synth):
    with pytest.raises(RuntimeError, match="different settings"):
        p1(synth, epochs=3).run()


def test_second_official_evaluation_refused(synth, tmp_path):
    class Guarded(Phase2):
        def verify_seal(self):
            return {"seal_sha256": "x" * 64}, []
    out = tmp_path / "full"
    (out).mkdir()
    (out / "EVALUATIONS.jsonl").write_text('{"evaluation_number": 1}\n')
    ph = Guarded(ROOT, out, synth["locked"], synth["data"], smoke=False)
    with pytest.raises(FileExistsError, match="already evaluated"):
        ph.run()


def test_bootstrap_identity_matches_f1():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 60)
    P = rng.random((3, 60))
    IDX = np.arange(60)[None, :]
    Wc = np.ones((1, 60), np.int64)
    got = Phase2.boot_metric(y, P, [0.4, 0.5, 0.6], "f1", IDX, Wc)[0]
    want = np.mean([f1_score(y, P[i] >= t) for i, t in enumerate([0.4, 0.5, 0.6])])
    assert abs(got - want) < 1e-12
