"""Source fidelity, threshold rule, and an end-to-end synthetic campaign (resume, summary, verify)."""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ens_core as ec
import ens_summarize as es
import ens_train as et

ROOT = ec.PROJECT_ROOT_DEFAULT
V5 = ROOT / "OPS_SAT_Offline_V5"
CFGS = ["MLP_F110_D3", "MLP_F18_D3", "MLP_F110_D1", "HGB_F110_H450", "HGB_F18_H450", "HGB_F110_H100"]


def _fn_src(path, name, rename=None):
    tree = ast.parse(Path(path).read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            node.name = rename or name
            node.body = [b for b in node.body if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))]
            return ast.dump(node)
    raise KeyError(name)


@pytest.mark.skipif(not V5.exists(), reason="V5 source not present")
@pytest.mark.parametrize("src,name,mine", [("v3_reference_core.py", "preprocessing", "preprocessing"),
                                          ("v3_reference_core.py", "make_mlp", "make_mlp"),
                                          ("v3_reference_core.py", "fix_seed", "fix_seed"),
                                          ("learn_cv.py", "_fit_nn", "fit_nn"),
                                          ("learn_cv.py", "_predict_nn", "predict_nn")])
def test_copied_code_identical_to_v5(src, name, mine):
    assert _fn_src(V5 / src, name, rename=mine) == _fn_src(ec.PACKAGE_DIR / "ens_core.py", mine)


@pytest.mark.skipif(not V5.exists(), reason="V5 source not present")
def test_d3_matches_original_tabular_mlp():
    import importlib.util
    import torch
    spec = importlib.util.spec_from_file_location("orig_models", V5 / "original_source/sota_recovery/models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    orig = mod.TabularMLP(110).net
    mine = ec.make_mlp(110, ec.WIDTHS["D3"])
    assert [type(m).__name__ for m in orig] == [type(m).__name__ for m in mine]
    assert [tuple(p.shape) for p in orig.parameters()] == [tuple(p.shape) for p in mine.parameters()]
    torch.manual_seed(0)


def test_hist_cfg_matches_original_and_v4():
    V = ec.attach_v4()
    assert ec.HIST_CFG == V["models"].HISTGB_PARAMS


def test_fast_select_equals_v4_rule():
    V = ec.attach_v4()
    rng = np.random.default_rng(1)
    for _ in range(40):
        y = rng.integers(0, 2, 300)
        p = np.clip(0.3 * y + rng.random(300) * 0.7, 0, 1)
        p = np.round(p, 2)                        # create ties
        t1, _ = V["nested"].select_threshold(y, p)
        t2, _ = es.fast_select(y, p, V["common"].THRESHOLD_GRID)
        assert t1 == pytest.approx(t2)


@pytest.fixture(scope="module")
def campaign(synth_root, tmp_path_factory):
    out = tmp_path_factory.mktemp("ens_out")
    kw = dict(epochs=2, seeds=[42], config_names=CFGS, folds=[0, 1], allow_cpu=True, test_inputs=True)
    r1 = et.Campaign(synth_root, out, **kw, max_tasks=2).run()
    assert r1["completed"] == 2 and not r1["failures"]
    (out / "runs" / "HGB_F18_H450" / "fold0" / "seed42.partial").mkdir(parents=True)
    r2 = et.Campaign(synth_root, out, **kw).run()
    assert r2["completed"] == len(CFGS) * 2 and not r2["failures"], r2
    assert (out / "training.log").read_text().count("SKIP (verified complete)") == 2
    return synth_root, out


def test_records_and_nested_structure(campaign):
    _, out = campaign
    for cfg in CFGS:
        d = out / "runs" / cfg / "fold0" / "seed42"
        rec = json.loads((d / "record.json").read_text())
        assert rec["reload_max_abs_diff"] <= 1e-5 and rec["official_test_evaluated"] is False
        with np.load(d / "outer_pred.npz") as o, np.load(d / "inner_oof.npz") as i:
            assert not set(o["rows"].tolist()) & set(i["rows"].tolist())
            assert len(i["rows"]) == rec["n_train"]
        if cfg.startswith("MLP"):
            assert 1 <= rec["outer_info"]["best_epoch"] <= 2
            assert all(1 <= x["best_epoch"] <= 2 for x in rec["inner_info"])


def test_summary_and_verify(campaign):
    root, out = campaign
    assert es.Summary(root, out).run() == 0
    pr = pd.read_csv(out / "per_run_metrics.csv")
    prop = pr[(pr.model == ec.PROPOSED_NAME) & (pr.rule == "fixed_0.5")]
    assert len(prop) == 2 and prop.f1.between(0, 1).all()
    assert set(pr.rule) >= {"fixed_0.5", "original_theta", "nested_theta", "nested_alpha_theta"}
    assert {"ENS_SELECTED", "ENS_SELECTED_F110"} <= set(pr.model)
    # ensemble = mean of component probabilities
    with np.load(out / "runs/MLP_F110_D3/fold1/seed42/outer_pred.npz") as a, \
            np.load(out / "runs/HGB_F110_H450/fold1/seed42/outer_pred.npz") as b:
        V = ec.attach_v4()
        m = V["metrics"].classification_metrics(a["labels"], 0.5 * a["probs"] + 0.5 * b["probs"], 0.5)
    got = prop[prop.fold == 1].iloc[0]
    assert got.f1 == pytest.approx(m["f1"]) and got.pr_auc == pytest.approx(m["pr_auc"])
    for f in ("summary.csv", "paired_contrasts.csv", "ensemble_grid.csv", "theta_sweep_oof.csv",
              "nested_selection_choices.csv", "EXPERIMENT_SUMMARY.md", "component_training.csv"):
        assert (out / f).exists(), f
    con = pd.read_csv(out / "paired_contrasts.csv")
    assert {"B. proposed vs its own components", "C. feature ablation (ensemble)"} <= set(con.group)
    assert es.verify(root, out, expect_complete=False) == 0


def test_mixing_epochs_refused(campaign):
    root, out = campaign
    with pytest.raises(RuntimeError, match="Refusing to mix"):
        et.Campaign(root, out, epochs=1, seeds=[42], config_names=CFGS, folds=[0], allow_cpu=True,
                    test_inputs=True).setup()
