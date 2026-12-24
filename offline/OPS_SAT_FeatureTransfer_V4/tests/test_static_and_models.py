"""Static checks, source provenance, architecture forward/backward/optimizer tests."""
import ast
import py_compile
from pathlib import Path

import numpy as np
import pytest
import torch

import common
import models

PKG = Path(__file__).resolve().parents[1]
V3 = PKG.parent / "OPS_SAT_FeatureTransfer_V3" / "campaign.py"


def test_py_compile_all():
    for p in sorted(PKG.rglob("*.py")):
        py_compile.compile(str(p), doraise=True)


def test_original_feature_extractor_hash():
    assert common.sha256_file(common.FEATURES_SOURCE) == common.EXPECTED_SHA256["features.py"]


@pytest.mark.skipif(not V3.exists(), reason="V3 campaign.py not present")
def test_model_classes_identical_to_v3():
    def classes(path):
        tree = ast.parse(Path(path).read_text())
        return {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.ClassDef)}
    v3, v4 = classes(V3), classes(PKG / "models.py")
    for name in ("FCNN", "DilatedBlock", "OpsSatNet"):
        assert v3[name] == v4[name], f"{name} differs from V3 reconstruction"


def _names():
    import synthetic
    from sota_recovery.features import CHANNELS, ORIG_FEATURES
    return ORIG_FEATURES + synthetic.engineered_names() + ["channel_" + c for c in CHANNELS]


def test_config_registry_and_feature_indices():
    cfgs = {c["name"]: c for c in models.make_configs(_names())}
    expected = {"FCNN_18", "FCNN_27", "FCNN_101", "FCNN_110", "FCNN_110_depth4", "OPS_raw", "OPS_101", "OPS_110",
                "OPS_18", "OPS_110_drop_spectral", "OPS_110_shuffled", "OPS_110_noFiLM", "OPS_110_noAttention",
                "OPS_110_noBoth", "HistGB_18", "HistGB_101", "HistGB_110"}
    assert expected <= set(cfgs)
    assert cfgs["FCNN_27"]["cols"] == list(range(18)) + list(range(101, 110))
    assert cfgs["OPS_110_drop_spectral"]["cols"] == [i for i in range(110) if i not in (95, 96, 97, 98)]
    assert cfgs["OPS_raw"]["cols"] == []
    # raw-waveform branch identical across OpsSatNet feature-transfer configs
    raw_keys = [k for k in models.make_model(cfgs["OPS_raw"]).state_dict() if k.startswith(("blocks", "attention"))]
    for n in ("OPS_101", "OPS_110", "OPS_18"):
        sd = models.make_model(cfgs[n]).state_dict()
        assert all(sd[k].shape == models.make_model(cfgs["OPS_raw"]).state_dict()[k].shape for k in raw_keys)


@pytest.mark.parametrize("name", ["FCNN_18", "FCNN_27", "FCNN_101", "FCNN_110", "FCNN_110_depth4", "OPS_raw",
                                  "OPS_18", "OPS_101", "OPS_110", "OPS_110_drop_spectral", "OPS_110_noFiLM",
                                  "OPS_110_noAttention", "OPS_110_noBoth"])
def test_forward_backward_optimizer(name):
    cfg = {c["name"]: c for c in models.make_configs(_names())}[name]
    torch.manual_seed(0)
    m = models.make_model(cfg)
    f = torch.randn(8, models.model_input_dim(cfg))
    w = torch.randn(8, 256)
    s = torch.tensor([0, 1] * 4)
    y = torch.tensor([0., 1.] * 4)
    out = m(f, w, s)
    assert out.shape == (8,) and torch.isfinite(out).all()
    before = [p.detach().clone() for p in m.parameters()]
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0))(out, y)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    opt.step()
    changed = sum(not torch.equal(a, b.detach()) for a, b in zip(before, m.parameters()))
    assert changed > 0
    m.eval()
    with torch.no_grad():
        assert m(f[:1], w[:1], s[:1]).shape == (1,)


def test_complexity_counts():
    cfgs = {c["name"]: c for c in models.make_configs(_names())}
    c18 = models.complexity(cfgs["FCNN_18"], models.make_model(cfgs["FCNN_18"]))
    assert c18["dense_macs"] == 18 * 128 + 128 * 64 + 64 and c18["conv_macs"] == 0
    assert c18["trainable_parameters"] == (18 * 128 + 128) + 2 * 128 + (128 * 64 + 64) + 2 * 64 + 65
    co = models.complexity(cfgs["OPS_raw"], models.make_model(cfgs["OPS_raw"]))
    assert co["conv_macs"] > 0 and co["flops_lower_bound"] == 2 * co["total_macs"]
