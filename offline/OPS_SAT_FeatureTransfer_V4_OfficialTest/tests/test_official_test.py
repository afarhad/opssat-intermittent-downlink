"""Official-test package: protocol, sealing, one-shot evaluation, tamper refusal, resumability."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ot_core as oc
import ot_evaluate
import ot_train

MODELS = ["FCNN_18", "OPS_110", "HistGB_18", "HistGB_110"]
REAL_V4 = oc.PROJECT_ROOT_DEFAULT / oc.V4_RESULTS_REL


def trainer(root, out, **kw):
    args = dict(epochs=2, seeds=[42, 1], model_names=MODELS, allow_cpu=True, test_inputs=True)
    args.update(kw)
    return ot_train.Trainer(root, out, **args)


def evaluator(root, out, **kw):
    return ot_evaluate.Evaluator(root, out, allow_cpu=True, test_inputs=True, n_boot=200, **kw)


def test_protocol_models_exist_in_v4():
    V = oc.attach_v4()
    from sota_recovery.features import CHANNELS, ORIG_FEATURES
    import synthetic_ot  # noqa: F401  (puts the V4 test helpers on sys.path)
    import synthetic as v4s
    feat = ORIG_FEATURES + v4s.engineered_names() + ["channel_" + c for c in CHANNELS]
    cfgs = {c["name"] for c in V["models"].make_configs(feat)}
    assert {m["name"] for m in oc.MODELS} <= cfgs
    for c in oc.CONTRASTS:
        assert c["candidate"] in {m["name"] for m in oc.MODELS} and c["baseline"] in {m["name"] for m in oc.MODELS}
    assert oc.protocol_sha() == oc.protocol_sha()


@pytest.mark.skipif(not (REAL_V4 / "RUN_MANIFEST.json").exists(), reason="real V4 results not present")
def test_v4_code_identical_to_completed_campaign():
    V = oc.attach_v4()
    man = json.loads((REAL_V4 / "RUN_MANIFEST.json").read_text())
    assert V["common"].code_fingerprint() == man["code_fingerprint"]


def test_unlabelled_test_loader_never_parses_labels(synth_root, tmp_path):
    V = oc.attach_v4()
    paths = V["dataset_adapter"].discover_inputs(synth_root)
    meta = pd.read_csv(paths["dataset_csv"], dtype={"anomaly": str})
    meta.loc[meta.train == 0, "anomaly"] = "NOT_A_LABEL"
    alt = dict(paths, dataset_csv=tmp_path / "dataset.csv")
    meta.to_csv(alt["dataset_csv"], index=False)
    rows = oc.load_official_test(alt, with_labels=False, expect_counts=False)
    assert rows and all(r["y"] == -1 for r in rows)
    with pytest.raises(ValueError):
        oc.load_official_test(alt, with_labels=True, expect_counts=False)


def test_preflight_passes_on_synthetic(synth_root):
    assert ot_train.preflight(synth_root, test_inputs=True, allow_cpu=True) == 0


@pytest.fixture(scope="module")
def sealed(synth_root, tmp_path_factory):
    out = tmp_path_factory.mktemp("ot_out")
    r1 = trainer(synth_root, out, max_tasks=2).run()
    assert r1["completed"] == 2 and r1["seal_id"] is None          # interrupted: no seal yet
    assert not (out / "SEAL.json").exists()
    junk = out / "runs" / "OPS_110" / "seed1.partial"
    junk.mkdir(parents=True)
    (junk / "model.pt").write_bytes(b"corrupt")
    r2 = trainer(synth_root, out).run()
    assert r2["completed"] == len(MODELS) * 2 and r2["seal_id"] and not r2["failures"]
    log = (out / "training.log").read_text()
    assert log.count("SKIP (verified complete)") == 2
    return synth_root, out


def test_seal_contents(sealed):
    _, out = sealed
    seal = json.loads((out / "SEAL.json").read_text())
    assert seal["official_test_labels_read_before_seal"] is False
    assert len(seal["runs"]) == len(MODELS) * 2
    for r in seal["runs"].values():
        assert 0.05 <= r["cv_oof_theta"] <= 0.95 and r["reload_max_abs_diff"] <= 1e-5


def test_evaluate_outputs_and_verify(sealed):
    root, out = sealed
    summ, con = evaluator(root, out).run()
    res = out / "test_results"
    for f in ("TEST_SUMMARY.md", "test_summary.csv", "test_paired_contrasts.csv", "test_per_channel.csv",
              "test_metrics_per_seed.csv", "test_predictions.csv", "cv_vs_test.csv", "table_test_results.tex",
              "table_test_contrasts.tex"):
        assert (res / f).exists(), f
    assert set(summ.model) == set(MODELS)
    assert summ.f1_mean.between(0, 1).all() and summ.pr_auc_mean.between(0, 1).all()
    c = con[(con.candidate == "HistGB_110") & (con.baseline == "HistGB_18") & (con.metric == "pr_auc")]
    assert len(c) == 1 and c.boot_ci95_low.iloc[0] <= c.boot_ci95_high.iloc[0]
    # bootstrap point check: seed-mean difference equals per-seed metric difference
    ps = pd.read_csv(res / "test_metrics_per_seed.csv")
    ps = ps[(ps.seed != "ensemble") & (ps.threshold_rule == "fixed_0.5")]
    d = ps[ps.model == "HistGB_110"].pr_auc.mean() - ps[ps.model == "HistGB_18"].pr_auc.mean()
    assert np.isclose(d, c.mean_diff.iloc[0])
    assert ot_evaluate.verify(root, out, test_inputs=True) == 0
    # repeat evaluation of the same seal is allowed and logged as repeat
    evaluator(root, out).run()
    log = [json.loads(x) for x in (out / "EVALUATIONS.jsonl").read_text().splitlines()]
    assert len(log) == 2 and log[1]["repeat"] is True


def test_retraining_after_evaluation_refused(sealed):
    root, out = sealed
    if not (out / "EVALUATIONS.jsonl").exists():
        evaluator(root, out).run()
    with pytest.raises(RuntimeError, match="already been evaluated"):
        trainer(root, out).run()


def test_tampered_model_refused(sealed, tmp_path):
    root, out = sealed
    cp = tmp_path / "copy"
    shutil.copytree(out, cp)
    (cp / "EVALUATIONS.jsonl").unlink(missing_ok=True)
    p = cp / "runs" / "FCNN_18" / "seed42" / "model.pt"
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(RuntimeError, match="altered"):
        evaluator(root, cp).run()


def test_different_seal_refused(sealed, tmp_path):
    root, out = sealed
    cp = tmp_path / "copy2"
    shutil.copytree(out, cp)
    log = cp / "EVALUATIONS.jsonl"
    log.write_text(json.dumps({"seal_id": "0" * 64}) + "\n")
    with pytest.raises(RuntimeError, match="DIFFERENT seal"):
        evaluator(root, cp).run()


def test_edited_seal_refused(sealed, tmp_path):
    root, out = sealed
    cp = tmp_path / "copy3"
    shutil.copytree(out, cp)
    (cp / "EVALUATIONS.jsonl").unlink(missing_ok=True)
    s = json.loads((cp / "SEAL.json").read_text())
    k = next(iter(s["runs"]))
    s["runs"][k]["cv_oof_theta"] = 0.11
    (cp / "SEAL.json").write_text(json.dumps(s))
    with pytest.raises(RuntimeError, match="seal_id"):
        evaluator(root, cp).run()
