"""Model definitions and the predeclared V4 configuration registry.

FCNN, DilatedBlock and OpsSatNet are copied UNCHANGED from
OPS_SAT_FeatureTransfer_V3/campaign.py (sha256 c8a8e320...). They are
reconstructions of published designs, not verified copies of the original
authors' unreleased code.
"""
from __future__ import annotations

import io
import time

import numpy as np
import torch
from torch import nn

F18 = list(range(18))
F27 = F18 + list(range(101, 110))
F101 = list(range(101))
F110 = list(range(110))

HISTGB_PARAMS = dict(learning_rate=0.035, max_leaf_nodes=15, min_samples_leaf=14,
                     l2_regularization=5.0, early_stopping=False)


class FCNN(nn.Module):
    """Controlled FCNN reconstruction with BN and dropout."""

    def __init__(self, input_dim, depth=2):
        super().__init__()
        widths = {1: [128], 2: [128, 64], 3: [256, 128, 64], 4: [256, 128, 64, 32]}[depth]
        layers = []
        previous = input_dim
        for width in widths:
            layers += [nn.Linear(previous, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(0.2)]
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, features, waveform, sensor):
        return self.net(features).flatten()


class DilatedBlock(nn.Module):
    """Same-length residual convolution with optional FiLM."""

    def __init__(self, cin, cout, dilation, film=True):
        super().__init__()
        padding = 3 * dilation
        self.conv1 = nn.Conv1d(cin, cout, kernel_size=7, dilation=dilation, padding=padding)
        self.bn1 = nn.BatchNorm1d(cout)
        self.conv2 = nn.Conv1d(cout, cout, kernel_size=7, dilation=dilation, padding=padding)
        self.bn2 = nn.BatchNorm1d(cout)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        self.film = nn.Embedding(2, 2 * cout) if film else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)

    def forward(self, x, sensor):
        h = torch.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        if self.film is not None:
            gamma, beta = self.film(sensor).chunk(2, dim=1)
            h = (1 + gamma.unsqueeze(-1)) * h + beta.unsqueeze(-1)
        return torch.relu(h + self.skip(x))


class OpsSatNet(nn.Module):
    """Published-design OpsSatNet reconstruction + feature fusion."""

    def __init__(self, feature_dim, film=True, attention=True):
        super().__init__()
        self.blocks = nn.ModuleList([
            DilatedBlock(1, 16, 1, film),
            DilatedBlock(16, 32, 2, film),
            DilatedBlock(32, 64, 4, film),
            DilatedBlock(64, 128, 8, film),
        ])
        self.attention = (nn.Sequential(nn.Conv1d(128, 64, 1), nn.Tanh(), nn.Conv1d(64, 1, 1))
                          if attention else None)
        self.project = (nn.Sequential(nn.Linear(feature_dim, 64), nn.ReLU(), nn.LayerNorm(64))
                        if feature_dim > 0 else None)
        head_dim = 192 if feature_dim else 128
        self.head = nn.Sequential(nn.Linear(head_dim, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, features, waveform, sensor):
        h = waveform.unsqueeze(1)
        for block in self.blocks:
            h = block(h, sensor)
        if self.attention is not None:
            weights = torch.softmax(self.attention(h), dim=-1)
            pooled = (weights * h).sum(dim=-1)
        else:
            pooled = h.mean(dim=-1)
        if self.project is not None:
            projected = self.project(features)
            pooled = torch.cat([pooled, projected], dim=1)
        return self.head(pooled).flatten()


def _cfg(name, kind, cols, role, family, shuffled=False, film=True, attention=True, depth=2,
         max_iter=None, contrast_note=""):
    return {"name": name, "kind": kind, "cols": list(cols), "role": role, "family": family,
            "shuffled": shuffled, "film": film, "attention": attention, "depth": depth,
            "max_iter": max_iter, "note": contrast_note}


def make_configs(names):
    """Predeclared V4 configurations. Spectral removal uses the exact power_* indices."""
    spectral = [i for i, n in enumerate(names) if n.startswith("power_")]
    if spectral != [95, 96, 97, 98]:
        raise ValueError(f"Spectral indices differ from original contract: {spectral}")
    no_spec = [i for i in F110 if i not in set(spectral)]
    return [
        _cfg("FCNN_18", "fcnn", F18, "primary", "fcnn"),
        _cfg("FCNN_27", "fcnn", F27, "primary", "fcnn"),
        _cfg("FCNN_101", "fcnn", F101, "primary", "fcnn"),
        _cfg("FCNN_110", "fcnn", F110, "primary", "fcnn"),
        _cfg("FCNN_110_depth4", "fcnn", F110, "supplementary", "fcnn", depth=4),
        _cfg("OPS_raw", "ops", [], "primary", "ops"),
        _cfg("OPS_101", "ops", F101, "primary", "ops"),
        _cfg("OPS_110", "ops", F110, "primary", "ops"),
        _cfg("OPS_18", "ops", F18, "supplementary", "ops"),
        _cfg("OPS_110_drop_spectral", "ops", no_spec, "supplementary", "ops"),
        _cfg("OPS_110_shuffled", "ops", F110, "supplementary", "ops", shuffled=True),
        _cfg("OPS_110_noFiLM", "ops", F110, "supplementary", "ops", film=False),
        _cfg("OPS_110_noAttention", "ops", F110, "supplementary", "ops", attention=False),
        _cfg("OPS_110_noBoth", "ops", F110, "supplementary", "ops", film=False, attention=False),
        _cfg("HistGB_18", "histgb", F18, "control", "histgb", max_iter=450),
        _cfg("HistGB_101", "histgb", F101, "control", "histgb", max_iter=450),
        _cfg("HistGB_110", "histgb", F110, "control", "histgb", max_iter=450),
        _cfg("HistGB_110_it650", "histgb", F110, "supplementary", "histgb", max_iter=650,
             contrast_note="V3 exploratory 650-iteration candidate"),
    ]


def make_model(cfg):
    if cfg["kind"] == "fcnn":
        return FCNN(len(cfg["cols"]), cfg["depth"])
    if cfg["kind"] == "ops":
        return OpsSatNet(len(cfg["cols"]), film=cfg["film"], attention=cfg["attention"])
    raise ValueError(f"Not a neural configuration: {cfg['kind']}")


def model_input_dim(cfg):
    return max(1, len(cfg["cols"]))


def count_macs(model, feature_dim, wave_len=256):
    """Batch-one MACs split into dense (Linear) and convolutional (Conv1d) parts."""
    dense, conv, hooks = [0], [0], []

    def hook(module, inputs, output):
        if isinstance(module, nn.Linear):
            dense[0] += output.numel() * module.in_features
        elif isinstance(module, nn.Conv1d):
            conv[0] += output.numel() * (module.in_channels // module.groups) * module.kernel_size[0]

    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv1d)):
            hooks.append(m.register_forward_hook(hook))
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, max(1, feature_dim), device=device), torch.zeros(1, wave_len, device=device),
              torch.zeros(1, dtype=torch.long, device=device))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return int(dense[0]), int(conv[0])


def complexity(cfg, model):
    dense, conv = count_macs(model, len(cfg["cols"]))
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return {
        "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "dense_macs": dense, "conv_macs": conv, "total_macs": dense + conv,
        "flops_lower_bound": 2 * (dense + conv),
        "state_dict_bytes": len(buf.getvalue()),
        "flop_convention": ("FLOPs = 2 x (Linear + Conv1d MACs), batch 1; excludes BatchNorm, LayerNorm, "
                            "activations, softmax/attention weighting, FiLM affine, embeddings and "
                            "feature extraction -> LOWER BOUND"),
    }


def latency(model, feature_dim, device, repeats=200, warmup=20, wave_len=256):
    """Warm batch-one forward latency (ms) on the given device. Not MCU latency."""
    model = model.to(device).eval()
    f = torch.zeros(1, max(1, feature_dim), device=device)
    w = torch.zeros(1, wave_len, device=device)
    s = torch.zeros(1, dtype=torch.long, device=device)
    sync = (lambda: torch.cuda.synchronize()) if device.type == "cuda" else (lambda: None)
    arr = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(f, w, s)
        sync()
        for _ in range(repeats):
            t0 = time.perf_counter_ns()
            model(f, w, s)
            sync()
            arr.append((time.perf_counter_ns() - t0) / 1e6)
    return float(np.median(arr)), float(np.percentile(arr, 95))
