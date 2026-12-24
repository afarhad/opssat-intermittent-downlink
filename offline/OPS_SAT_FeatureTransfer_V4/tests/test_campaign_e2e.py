"""End-to-end campaign on synthetic data: training, nested thresholds, checkpoint
reload parity, resumability, stale-checkpoint refusal, summary and verification."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import summarize
import train_cv
import verify_campaign

PKG = Path(__file__).resolve().parents[1]
CFGS = ["FCNN_18", "OPS_110", "HistGB_18"]


def make(root, out, **kw):
    args = dict(epochs=2, seeds=[42], config_names=CFGS, folds=[0], nested_scope="all", device="cpu",
                allow_cpu=True, test_inputs=True)
    args.update(kw)
    return train_cv.Campaign(root, out, **args)


@pytest.fixture(scope="module")
def campaign_out(synth_root, tmp_path_factory):
    out = tmp_path_factory.mktemp("campaign")
    # 1) simulated interruption after the first task
    r1 = make(synth_root, out, max_tasks=1).run()
    assert r1["completed"] == 1 and not r1["failures"]
    # 2) leftover partial directory from a crash must be discarded, not reused
    junk = out / "runs" / "OPS_110" / "fold0" / "seed42.partial"
    junk.mkdir(parents=True)
    (junk / "model.pt").write_bytes(b"corrupt")
    r2 = make(synth_root, out).run()
    assert r2["completed"] == 3 and not r2["failures"]
    log = (out / "training.log").read_text()
    assert log.count("SKIP (verified complete) FCNN_18 fold0 seed42") == 1
    return synth_root, out


def test_records_metrics_and_parity(campaign_out):
    root, out = campaign_out
    for cfg in CFGS:
        d = out / "runs" / cfg / "fold0" / "seed42"
        rec = json.loads((d / "record.json").read_text())
        assert rec["reload_max_abs_diff"] <= rec["reload_tolerance"]
        assert rec["official_test_evaluated"] is False
        for k in ("f1", "precision", "recall", "mcc", "pr_auc", "roc_auc", "specificity", "fpr"):
            assert np.isfinite(rec["fixed"][k])
        assert rec["nested"] is not None and 0.05 <= rec["nested"]["theta"] <= 0.95
        with np.load(d / "outer_pred.npz") as z, np.load(d / "inner_oof.npz") as zi:
            assert not (set(z["rows"].tolist()) & set(zi["rows"].tolist()))
            assert len(zi["rows"]) == rec["n_train"]           # inner OOF covers outer-train exactly once
        if cfg != "HistGB_18":
            tl = (d / "train_log.csv").read_text().strip().splitlines()
            assert len(tl) == 3                                # header + 2 epochs
    assert (out / "fold_calibration" / "fold0_outer.json").exists()
    assert (out / "fold_calibration" / "fold0_inner2.json").exists()


def test_stale_checkpoint_is_quarantined_and_retrained(campaign_out):
    root, out = campaign_out
    pred = out / "runs" / "FCNN_18" / "fold0" / "seed42" / "outer_pred.npz"
    pred.write_bytes(pred.read_bytes()[:-10] + b"0123456789")    # silent corruption
    r = make(root, out).run()
    assert not r["failures"]
    assert any(p.name.startswith("FCNN_18_fold0_seed42_") for p in (out / "stale").iterdir())
    c = _setup(root, out)
    assert c.is_complete(next(x for x in c.configs if x["name"] == "FCNN_18"), 0, 42)[0]


def _setup(root, out, **kw):
    c = make(root, out, **kw)
    c.setup()
    return c


def test_altered_architecture_not_reused(campaign_out):
    root, out = campaign_out
    c = _setup(root, out)
    cfg = dict(next(x for x in c.configs if x["name"] == "OPS_110"))
    assert c.is_complete(cfg, 0, 42)[0]
    cfg["attention"] = False                                    # altered architecture, same name
    ok, why = c.is_complete(cfg, 0, 42)
    assert not ok and "fingerprint" in why


def test_manifest_refuses_mixing(campaign_out):
    root, out = campaign_out
    with pytest.raises(RuntimeError, match="Refusing to mix"):
        _setup(root, out, epochs=1)


def test_summary_and_verification(campaign_out):
    root, out = campaign_out
    assert summarize.main(["--project-root", str(root), "--out", str(out)]) == 0
    for f in ("per_fold_seed_metrics.csv", "fixed_threshold_summary.csv", "nested_threshold_results.csv",
              "per_channel_results.csv", "model_complexity.csv", "feature_ablation_summary.csv",
              "EXPERIMENT_SUMMARY.md", "latex_tables/table_cv_summary.tex", "figures/primary_f1.png"):
        assert (out / f).exists(), f
    import pandas as pd
    m = pd.read_csv(out / "per_fold_seed_metrics.csv")
    assert len(m) == 3 and m.f1.between(0, 1).all() and m.pr_auc.between(0, 1).all()
    assert verify_campaign.main(["--project-root", str(root), "--out", str(out)]) == 0


def test_launcher_exit_codes():
    sh = PKG / "run_ubuntu.sh"
    r = subprocess.run(["bash", str(sh), "--bogus"], capture_output=True)
    assert r.returncode == 2
    env = dict(os.environ, PYTHON="/nonexistent/python")
    r = subprocess.run(["bash", str(sh), "--quick"], capture_output=True, env=env)
    assert r.returncode != 0
