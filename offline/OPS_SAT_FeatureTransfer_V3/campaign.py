
#!/usr/bin/env python3
"""OPS-SAT feature-transfer study, version 3.

Uses the original 110-feature supervised NPZ and original raw CSV.
FCNN and OpsSatNet are architectural reconstructions, not exact
copies of the original authors' unreleased implementations.

The official 529-segment test set is not used for model evaluation.
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    matthews_corrcoef, average_precision_score,
    roc_auc_score, confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/OPSSAT-AD-v2/original"
PREP_DIR = ROOT / "opssat_study/results/sota_supervised_v1/prepared"
PREP = PREP_DIR / "prepared_supervised.npz"
SPEC = PREP_DIR / "feature_spec.json"

OUT = (
    ROOT
    / "opssat_study/results/offline_campaigns"
    / "feature_transfer_fc_ops_v3"
)

SEEDS = [42, 1, 7, 123, 2024]
THRESHOLDS = [
    0.20, 0.30, 0.38876103526787764,
    0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80,
]

CHANNELS = [
    "CADC0872", "CADC0873", "CADC0874",
    "CADC0884", "CADC0886", "CADC0888",
    "CADC0890", "CADC0892", "CADC0894",
]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()


def load_inputs():
    """Audit NPZ encoding and original row alignment."""

    for path in (
        DATA / "dataset.csv",
        DATA / "segments.csv",
        PREP,
        SPEC,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    meta = pd.read_csv(DATA / "dataset.csv")
    spec = json.loads(SPEC.read_text())
    names = spec["feature_names"]

    if len(meta) != 2123 or len(names) != 110:
        raise ValueError("Unexpected benchmark or feature count")

    with np.load(PREP, allow_pickle=False) as z:
        required = {
            "Xtab", "y", "split",
            "channel_idx", "segment_ids",
        }
        missing = required - set(z.files)
        if missing:
            raise ValueError(f"Missing NPZ arrays: {missing}")

        x = z["Xtab"].astype(np.float32)
        y = z["y"].astype(np.int64).reshape(-1)
        raw_split = np.asarray(z["split"]).reshape(-1)
        channel_idx = z["channel_idx"].astype(
            np.int64
        ).reshape(-1)
        segment_ids = np.asarray(z["segment_ids"])

    if x.shape != (2123, 110):
        raise ValueError(f"Incorrect Xtab shape: {x.shape}")

    if len(y) != 2123 or len(raw_split) != 2123:
        raise ValueError("Incorrect NPZ array lengths")

    # Do not assume the old integer split encoding.
    # Identify the three partitions by their verified sizes.
    distinct, counts = np.unique(
        raw_split, return_counts=True
    )

    print("NPZ split values:")
    for value, count in zip(distinct, counts):
        print(" ", repr(value), int(count))

    if sorted(counts.tolist()) != [319, 529, 1275]:
        raise ValueError(
            "Unexpected NPZ partition counts. "
            "Expected fit=1275, dev=319, test=529."
        )

    by_size = {int(n): value for value, n in zip(
        distinct, counts
    )}

    split = np.full(2123, -1, dtype=np.int8)
    split[raw_split == by_size[1275]] = 0
    split[raw_split == by_size[319]] = 1
    split[raw_split == by_size[529]] = 2

    if np.any(split < 0):
        raise ValueError("Unresolved split values")

    # Verify original metadata alignment.
    if not np.array_equal(
        y, meta["anomaly"].to_numpy(dtype=np.int64)
    ):
        raise ValueError(
            "Labels disagree with dataset.csv row order"
        )

    official_test = (
        meta["train"].to_numpy(dtype=np.int64) == 0
    )
    if not np.array_equal(split == 2, official_test):
        raise ValueError("Official test partition mismatch")

    # The first 18 features must match the published columns.
    official = names[:18]
    if not all(c in meta.columns for c in official):
        raise ValueError("Missing official feature columns")

    reference = meta[official].to_numpy(
        dtype=np.float32
    )
    reference = np.nan_to_num(
        reference, nan=0, posinf=1e7, neginf=-1e7
    )

    observed = np.nan_to_num(
        x[:, :18], nan=0, posinf=1e7, neginf=-1e7
    )

    if not np.allclose(
        observed, reference, rtol=1e-4, atol=1e-6
    ):
        raise ValueError(
            "Feature rows do not match the original "
            "dataset.csv. Training stopped."
        )

    expected_codes = [
        "channel_" + ch for ch in CHANNELS
    ]
    if names[101:110] != expected_codes:
        raise ValueError(
            "Channel feature order differs from source contract"
        )

    actual_channel = meta["channel"].to_numpy()
    expected_index = np.array([
        CHANNELS.index(ch) for ch in actual_channel
    ])

    code = x[:, 101:110]
    if not np.allclose(code.sum(axis=1), 1):
        raise ValueError("Invalid one-hot channel indicators")

    if not np.array_equal(
        np.argmax(code, axis=1), expected_index
    ):
        raise ValueError(
            "Channel indicators and metadata are not aligned"
        )

    if not np.array_equal(
        channel_idx, expected_index
    ):
        raise ValueError(
            "channel_idx is inconsistent with dataset.csv"
        )

    # Where segment_ids are numeric, verify identity directly.
    if segment_ids.ndim == 1 and len(segment_ids) == 2123:
        try:
            ids_numeric = np.asarray(
                segment_ids, dtype=np.int64
            )
            expected_ids = meta["segment"].to_numpy(
                dtype=np.int64
            )
            if not np.array_equal(ids_numeric, expected_ids):
                raise ValueError(
                    "NPZ segment_ids differ from original IDs"
                )
            print("Numeric segment ID alignment: PASS")
        except (TypeError, ValueError) as exc:
            if "differ from original" in str(exc):
                raise
            print(
                "Segment ID format is nonnumeric; alignment "
                "checked using labels, channels and features."
            )

    print("Feature specification: 18 + 83 + 9 = 110")
    print("Fit: 1275 | Development: 319 | Test: 529")
    print("Original feature matrix audit: PASS")

    x = np.nan_to_num(
        x, nan=0, posinf=1e7, neginf=-1e7
    )
    x = np.clip(x, -1e7, 1e7)

    return meta, x, y, split, names


def load_waveforms(meta):
    """Reconstruct OpsSatNet's sample-index resampling."""

    raw = pd.read_csv(
        DATA / "segments.csv",
        usecols=[
            "channel", "segment", "timestamp", "value"
        ],
    )

    if len(raw) != 303493:
        raise ValueError(
            f"Expected 303493 raw rows; found {len(raw)}"
        )

    raw["timestamp"] = pd.to_datetime(
        raw["timestamp"], utc=True, format="mixed"
    )

    source = {}
    for key, g in raw.groupby(
        ["channel", "segment"], sort=False
    ):
        g = g.sort_values(
            "timestamp", kind="mergesort"
        )
        source[(str(key[0]), int(key[1]))] = (
            g["value"].to_numpy(dtype=np.float64)
        )

    if len(source) != 2123:
        raise ValueError("Unexpected number of raw segments")

    waves = np.zeros(
        (len(meta), 256), dtype=np.float32
    )
    types = np.zeros(len(meta), dtype=np.int64)

    for i, row in enumerate(meta.itertuples()):
        key = (str(row.channel), int(row.segment))
        if key not in source:
            raise ValueError(f"Missing raw segment {key}")

        values = source[key]
        if len(values) < 2 or not np.isfinite(values).all():
            raise ValueError(f"Invalid waveform {key}")

        original_grid = np.linspace(
            0, 1, len(values)
        )
        target_grid = np.linspace(0, 1, 256)

        wave = np.interp(
            target_grid, original_grid, values
        )
        wave = (
            wave - wave.mean()
        ) / (wave.std() + 1e-8)

        waves[i] = wave.astype(np.float32)
        types[i] = (
            0 if row.channel in CHANNELS[:3] else 1
        )

    print("Raw waveform preprocessing: PASS")
    return waves, types


def make_configs(names):
    """Complete feature-transfer and architecture ablations."""

    f18 = list(range(18))
    f27 = f18 + list(range(101, 110))
    f101 = list(range(101))
    f110 = list(range(110))

    def config(name, kind, cols, shuffled=False,
               film=True, attention=True, depth=2):
        return {
            "name": name,
            "kind": kind,
            "cols": list(cols),
            "shuffled": shuffled,
            "film": film,
            "attention": attention,
            "depth": depth,
        }

    configs = [
        config("FCNN_18", "fcnn", f18),
        config("FCNN_27", "fcnn", f27),
        config("FCNN_101", "fcnn", f101),
        config("FCNN_110", "fcnn", f110),

        config("OPS_raw", "ops", []),
        config("OPS_18", "ops", f18),
        config("OPS_27", "ops", f27),
        config("OPS_101", "ops", f101),
        config("OPS_110", "ops", f110),

        config(
            "OPS_shuffled110", "ops",
            f110, shuffled=True
        ),
        config(
            "OPS_110_noFiLM", "ops",
            f110, film=False
        ),
        config(
            "OPS_110_noAttention", "ops",
            f110, attention=False
        ),
        config(
            "OPS_110_noBoth", "ops",
            f110, film=False, attention=False
        ),

        config(
            "FCNN_110_depth1", "fcnn",
            f110, depth=1
        ),
        config(
            "FCNN_110_depth3", "fcnn",
            f110, depth=3
        ),
        config(
            "FCNN_110_depth4", "fcnn",
            f110, depth=4
        ),
    ]

    families = {
        "spectral": [
            i for i, n in enumerate(names)
            if n.startswith("power_")
        ],
        "local": [
            i for i, n in enumerate(names)
            if n.startswith(("first_", "last_"))
        ],
        "peaks": [
            i for i, n in enumerate(names)
            if "peak" in n or "spike" in n
        ],
        "temporal": [
            i for i, n in enumerate(names)
            if n.startswith((
                "slope_", "gaplog_", "gap_gt_"
            ))
            or n in {
                "duration", "duration_s",
                "gaps_squared", "len_weighted"
            }
        ],
    }

    for family, removed in families.items():
        if not removed:
            raise ValueError(
                f"Feature family {family} is empty"
            )

        retained = [
            i for i in range(110)
            if i not in set(removed)
        ]

        configs.append(config(
            f"FCNN_drop_{family}",
            "fcnn", retained
        ))
        configs.append(config(
            f"OPS_drop_{family}",
            "ops", retained
        ))

    return configs


class FCNN(nn.Module):
    """Controlled FCNN reconstruction with BN and dropout."""

    def __init__(self, input_dim, depth=2):
        super().__init__()

        widths = {
            1: [128],
            2: [128, 64],
            3: [256, 128, 64],
            4: [256, 128, 64, 32],
        }[depth]

        layers = []
        previous = input_dim

        for width in widths:
            layers += [
                nn.Linear(previous, width),
                nn.BatchNorm1d(width),
                nn.ReLU(),
                nn.Dropout(0.2),
            ]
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

        self.conv1 = nn.Conv1d(
            cin, cout, kernel_size=7,
            dilation=dilation, padding=padding
        )
        self.bn1 = nn.BatchNorm1d(cout)

        self.conv2 = nn.Conv1d(
            cout, cout, kernel_size=7,
            dilation=dilation, padding=padding
        )
        self.bn2 = nn.BatchNorm1d(cout)

        self.skip = (
            nn.Conv1d(cin, cout, 1)
            if cin != cout else nn.Identity()
        )

        self.film = (
            nn.Embedding(2, 2 * cout)
            if film else None
        )

        if self.film is not None:
            nn.init.zeros_(self.film.weight)

    def forward(self, x, sensor):
        h = torch.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))

        if self.film is not None:
            gamma, beta = self.film(sensor).chunk(
                2, dim=1
            )
            h = (
                (1 + gamma.unsqueeze(-1)) * h
                + beta.unsqueeze(-1)
            )

        return torch.relu(h + self.skip(x))


class OpsSatNet(nn.Module):
    """Published-design OpsSatNet reconstruction + feature fusion."""

    def __init__(self, feature_dim, film=True,
                 attention=True):
        super().__init__()

        self.blocks = nn.ModuleList([
            DilatedBlock(1, 16, 1, film),
            DilatedBlock(16, 32, 2, film),
            DilatedBlock(32, 64, 4, film),
            DilatedBlock(64, 128, 8, film),
        ])

        self.attention = (
            nn.Sequential(
                nn.Conv1d(128, 64, 1),
                nn.Tanh(),
                nn.Conv1d(64, 1, 1),
            )
            if attention else None
        )

        self.project = (
            nn.Sequential(
                nn.Linear(feature_dim, 64),
                nn.ReLU(),
                nn.LayerNorm(64),
            )
            if feature_dim > 0 else None
        )

        head_dim = 192 if feature_dim else 128

        self.head = nn.Sequential(
            nn.Linear(head_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, features, waveform, sensor):
        h = waveform.unsqueeze(1)

        for block in self.blocks:
            h = block(h, sensor)

        if self.attention is not None:
            weights = torch.softmax(
                self.attention(h), dim=-1
            )
            pooled = (weights * h).sum(dim=-1)
        else:
            pooled = h.mean(dim=-1)

        if self.project is not None:
            projected = self.project(features)
            pooled = torch.cat(
                [pooled, projected], dim=1
            )

        return self.head(pooled).flatten()


def make_model(cfg):
    if cfg["kind"] == "fcnn":
        return FCNN(
            len(cfg["cols"]),
            cfg["depth"]
        )

    return OpsSatNet(
        len(cfg["cols"]),
        film=cfg["film"],
        attention=cfg["attention"],
    )


def feature_transform(x, fit_ids, ids, cfg, seed):
    cols = cfg["cols"]

    if not cols:
        empty = np.zeros(
            (len(ids), 1), dtype=np.float32
        )
        return empty, None

    scaler = RobustScaler(
        quantile_range=(10, 90)
    )
    scaler.fit(x[np.ix_(fit_ids, cols)])

    result = scaler.transform(
        x[np.ix_(ids, cols)]
    )
    result = np.nan_to_num(
        result, nan=0, posinf=15, neginf=-15
    )
    result = np.clip(
        result, -15, 15
    ).astype(np.float32)

    if cfg["shuffled"]:
        rng = np.random.default_rng(
            seed + 50000 + len(ids)
        )
        result = result[
            rng.permutation(len(result))
        ]

    scaler_info = {
        "indices": cols,
        "center": scaler.center_.tolist(),
        "scale": scaler.scale_.tolist(),
        "clip": [-15, 15],
    }

    return result, scaler_info


def loader(features, waves, sensor, labels,
           batch, shuffle, seed):
    ds = TensorDataset(
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(waves, dtype=torch.float32),
        torch.tensor(sensor, dtype=torch.long),
        torch.tensor(labels, dtype=torch.float32),
    )

    return DataLoader(
        ds, batch_size=batch, shuffle=shuffle,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )


def probabilities(model, data, device):
    model.eval()
    pieces = []

    with torch.no_grad():
        for features, waves, sensor, _ in data:
            logits = model(
                features.to(device),
                waves.to(device),
                sensor.to(device),
            )
            pieces.append(
                torch.sigmoid(logits).cpu().numpy()
            )

    return np.concatenate(pieces)


def metrics(y, scores, threshold=0.5):
    pred = (scores >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "precision": float(precision_score(
            y, pred, zero_division=0
        )),
        "recall": float(recall_score(
            y, pred, zero_division=0
        )),
        "f1": float(f1_score(
            y, pred, zero_division=0
        )),
        "mcc": float(matthews_corrcoef(y, pred)),
        "pr_auc": float(
            average_precision_score(y, scores)
        ) if len(np.unique(y)) == 2 else np.nan,
        "roc_auc": float(
            roc_auc_score(y, scores)
        ) if len(np.unique(y)) == 2 else np.nan,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def estimate_macs(model, feature_dim):
    """Dense/conv MAC lower bound, batch size 1."""
    total = [0]
    hooks = []

    def hook(module, inputs, output):
        if isinstance(module, nn.Linear):
            total[0] += (
                output.numel() * module.in_features
            )
        elif isinstance(module, nn.Conv1d):
            total[0] += (
                output.numel()
                * (module.in_channels // module.groups)
                * module.kernel_size[0]
            )

    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            hooks.append(
                module.register_forward_hook(hook)
            )

    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():
        model(
            torch.zeros(
                1, max(1, feature_dim), device=device
            ),
            torch.zeros(1, 256, device=device),
            torch.zeros(
                1, dtype=torch.long, device=device
            ),
        )

    for handle in hooks:
        handle.remove()

    return int(total[0])


def train_one(cfg, seed, x, waves, sensor, y,
              train_ids, val_ids, device, epochs,
              checkpoint):
    seed_all(seed)

    checkpoint.parent.mkdir(
        parents=True, exist_ok=True
    )

    train_x, scaler_info = feature_transform(
        x, train_ids, train_ids, cfg, seed
    )

    training = loader(
        train_x,
        waves[train_ids],
        sensor[train_ids],
        y[train_ids],
        64, True, seed,
    )

    validation = None
    val_x = None

    if val_ids is not None:
        val_x, _ = feature_transform(
            x, train_ids, val_ids, cfg, seed
        )
        validation = loader(
            val_x,
            waves[val_ids],
            sensor[val_ids],
            y[val_ids],
            128, False, seed,
        )

    model = make_model(cfg).to(device)
    parameters = sum(
        p.numel() for p in model.parameters()
    )
    macs = estimate_macs(
        model, len(cfg["cols"])
    )

    positives = max(
        1, int(y[train_ids].sum())
    )
    negatives = len(train_ids) - positives

    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            negatives / positives,
            dtype=torch.float32,
            device=device,
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )

    started = time.perf_counter()

    for epoch in range(epochs):
        model.train()

        for features, wave, typ, target in training:
            optimizer.zero_grad(set_to_none=True)

            logits = model(
                features.to(device),
                wave.to(device),
                typ.to(device),
            )
            loss = loss_fn(
                logits, target.to(device)
            )
            loss.backward()
            optimizer.step()

        scheduler.step()

    seconds = time.perf_counter() - started

    record = {
        "config": cfg["name"],
        "seed": seed,
        "epochs": epochs,
        "n_train": len(train_ids),
        "parameters": parameters,
        "dense_conv_macs_lower": macs,
        "dense_conv_flops_lower": 2 * macs,
        "training_seconds": seconds,
        "training_device": str(device),
        "n_features": len(cfg["cols"]),
    }

    if validation is not None:
        scores = probabilities(
            model, validation, device
        )

        record.update(
            metrics(y[val_ids], scores)
        )

        pred_path = checkpoint.with_suffix(
            ".pred.npz"
        )
        np.savez_compressed(
            pred_path,
            scores=scores,
            indices=val_ids,
            labels=y[val_ids],
        )

    # Preserve the actual transformation for future inference.
    payload = {
        "state_dict": model.cpu().state_dict(),
        "configuration": cfg,
        "scaler": scaler_info,
        "seed": seed,
        "epochs": epochs,
        "official_test_evaluated": False,
    }

    temporary = checkpoint.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(checkpoint)

    return record


def save_table(path, rows):
    pd.DataFrame(rows).to_csv(
        path, index=False
    )


def summarize(rows, configs, y, meta, dev_ids, out):
    table = pd.DataFrame(rows)

    summary = table.groupby("config").agg(
        f1_mean=("f1", "mean"),
        f1_sd=("f1", "std"),
        precision_mean=("precision", "mean"),
        recall_mean=("recall", "mean"),
        pr_auc_mean=("pr_auc", "mean"),
        roc_auc_mean=("roc_auc", "mean"),
        mcc_mean=("mcc", "mean"),
        parameters=("parameters", "mean"),
        macs_lower=("dense_conv_macs_lower", "mean"),
        training_seconds_mean=("training_seconds", "mean"),
        runs=("f1", "size"),
    ).reset_index()

    summary.to_csv(
        out / "ablation_summary.csv", index=False
    )

    indexed = table.set_index(
        ["config", "seed"]
    )

    comparisons = [
        ("FCNN_101", "FCNN_18"),
        ("FCNN_110", "FCNN_18"),
        ("FCNN_110", "FCNN_101"),
        ("OPS_101", "OPS_raw"),
        ("OPS_110", "OPS_raw"),
        ("OPS_110", "OPS_18"),
        ("OPS_110", "OPS_101"),
        ("OPS_110", "OPS_shuffled110"),
    ]

    paired_rows = []

    for candidate, baseline in comparisons:
        differences = []

        for seed in SEEDS:
            a = (candidate, seed)
            b = (baseline, seed)

            if a in indexed.index and b in indexed.index:
                differences.append(
                    float(indexed.loc[a, "f1"])
                    - float(indexed.loc[b, "f1"])
                )

        if len(differences) == 5:
            d = np.asarray(differences)
            se = d.std(ddof=1) / np.sqrt(5)

            paired_rows.append({
                "candidate": candidate,
                "baseline": baseline,
                "mean_f1_gain": float(d.mean()),
                "sd_gain": float(d.std(ddof=1)),
                "ci95_low": float(d.mean() - 2.776 * se),
                "ci95_high": float(d.mean() + 2.776 * se),
                "differences": json.dumps(d.tolist()),
            })

    save_table(
        out / "paired_f1_improvements.csv",
        paired_rows,
    )

    threshold_rows = []
    channel_rows = []

    for row in rows:
        cfg_name = row["config"]
        seed = int(row["seed"])

        path = (
            out / "checkpoints"
            / cfg_name / f"seed_{seed}.pred.npz"
        )
        with np.load(path) as z:
            scores = z["scores"]
            indices = z["indices"]

        yy = y[indices]

        for theta in THRESHOLDS:
            threshold_rows.append({
                "config": cfg_name,
                "seed": seed,
                "threshold": theta,
                **metrics(yy, scores, theta),
            })

        for channel in CHANNELS:
            use = (
                meta.iloc[indices].channel.to_numpy()
                == channel
            )
            if not use.any():
                continue

            channel_rows.append({
                "config": cfg_name,
                "seed": seed,
                "channel": channel,
                "n_segments": int(use.sum()),
                **metrics(
                    yy[use], scores[use], 0.5
                ),
            })

    save_table(
        out / "threshold_ablation.csv",
        threshold_rows,
    )
    save_table(
        out / "per_channel_results.csv",
        channel_rows,
    )


def run_histgb(x, y, fit_ids, dev_ids, out):
    experiments = [
        ("H18_450", list(range(18)), 450),
        (
            "H27_450",
            list(range(18)) + list(range(101, 110)),
            450,
        ),
        ("H101_450", list(range(101)), 450),
        ("H110_100", list(range(110)), 100),
        ("H110_250", list(range(110)), 250),
        ("H110_450", list(range(110)), 450),
        ("H110_650", list(range(110)), 650),
    ]

    rows = []

    for name, cols, trees in experiments:
        classifier = HistGradientBoostingClassifier(
            learning_rate=0.035,
            max_iter=trees,
            max_leaf_nodes=15,
            min_samples_leaf=14,
            l2_regularization=5,
            early_stopping=False,
            random_state=42,
        )

        tic = time.perf_counter()
        classifier.fit(
            x[np.ix_(fit_ids, cols)],
            y[fit_ids],
        )
        seconds = time.perf_counter() - tic

        scores = classifier.predict_proba(
            x[np.ix_(dev_ids, cols)]
        )[:, 1]

        rows.append({
            "config": name,
            "features": len(cols),
            "max_iter": trees,
            "training_seconds": seconds,
            **metrics(y[dev_ids], scores),
        })

    save_table(
        out / "histgb_ablation.csv", rows
    )


def campaign(args):
    OUT.mkdir(parents=True, exist_ok=True)

    meta, x, y, split, names = load_inputs()
    waves, sensor = load_waveforms(meta)

    fit_ids = np.flatnonzero(split == 0)
    dev_ids = np.flatnonzero(split == 1)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError(
            "CUDA is unavailable. No drivers or packages "
            "were changed. Use --allow-cpu only intentionally."
        )

    configs = make_configs(names)

    manifest = {
        "version": "feature_transfer_v3",
        "seeds": SEEDS,
        "epochs": args.epochs,
        "fit_segments": 1275,
        "development_segments": 319,
        "official_test_segments": 529,
        "official_test_model_evaluations": 0,
        "prepared_sha256": sha256(PREP),
        "metadata_sha256": sha256(DATA / "dataset.csv"),
        "raw_sha256": sha256(DATA / "segments.csv"),
        "feature_spec_sha256": sha256(SPEC),
    }

    manifest_path = OUT / "RUN_MANIFEST.json"
    if manifest_path.exists():
        previous = json.loads(
            manifest_path.read_text()
        )
        if previous != manifest:
            raise RuntimeError(
                "Previous run uses different input files or "
                "parameters. Refusing to mix results."
            )
    else:
        manifest_path.write_text(
            json.dumps(manifest, indent=2)
        )

    (OUT / "CONFIGURATIONS.json").write_text(
        json.dumps(configs, indent=2)
    )

    results_path = OUT / "per_seed_metrics.csv"
    records = {}

    if results_path.exists():
        previous = pd.read_csv(results_path)
        for row in previous.to_dict("records"):
            records[
                (row["config"], int(row["seed"]))
            ] = row

    for cfg in configs:
        for seed in SEEDS:
            name = cfg["name"]
            checkpoint = (
                OUT / "checkpoints"
                / name / f"seed_{seed}.pt"
            )
            prediction = checkpoint.with_suffix(
                ".pred.npz"
            )
            key = (name, seed)

            if (
                key in records
                and checkpoint.exists()
                and prediction.exists()
            ):
                print(
                    "RESUME SKIP:", name, seed,
                    flush=True
                )
                continue

            print(
                "TRAIN:", name, "seed", seed,
                flush=True
            )

            result = train_one(
                cfg, seed,
                x, waves, sensor, y,
                fit_ids, dev_ids, device,
                args.epochs, checkpoint,
            )

            records[key] = result

            save_table(
                results_path,
                list(records.values()),
            )

            print(
                "F1:", round(result["f1"], 6),
                flush=True
            )

    rows = list(records.values())

    summarize(
        rows, configs, y, meta, dev_ids, OUT
    )
    run_histgb(
        x, y, fit_ids, dev_ids, OUT
    )

    if args.full_refit:
        all_train = np.flatnonzero(split != 2)

        selected = {
            "FCNN_18",
            "FCNN_101",
            "FCNN_110",
            "OPS_raw",
            "OPS_101",
            "OPS_110",
        }

        for cfg in configs:
            if cfg["name"] not in selected:
                continue

            for seed in SEEDS:
                checkpoint = (
                    OUT / "full_refit"
                    / cfg["name"] / f"seed_{seed}.pt"
                )

                if checkpoint.exists():
                    print(
                        "REFIT SKIP:",
                        cfg["name"], seed,
                        flush=True
                    )
                    continue

                print(
                    "FULL REFIT:",
                    cfg["name"], seed,
                    flush=True
                )

                train_one(
                    cfg, seed,
                    x, waves, sensor, y,
                    all_train, None,
                    device, args.epochs,
                    checkpoint,
                )

    print("\nCAMPAIGN COMPLETE")
    print("Results:", OUT)
    print("Official test scores computed: 0")


def smoke_test():
    cases = [
        {
            "name": "FCNN18",
            "kind": "fcnn",
            "cols": list(range(18)),
            "depth": 2,
        },
        {
            "name": "FCNN110",
            "kind": "fcnn",
            "cols": list(range(110)),
            "depth": 2,
        },
        {
            "name": "OPSraw",
            "kind": "ops",
            "cols": [],
            "film": True,
            "attention": True,
        },
        {
            "name": "OPS110",
            "kind": "ops",
            "cols": list(range(110)),
            "film": True,
            "attention": True,
        },
    ]

    for cfg in cases:
        model = make_model(cfg)

        features = torch.randn(
            4, max(1, len(cfg["cols"]))
        )
        waves = torch.randn(4, 256)
        sensor = torch.tensor([0, 1, 0, 1])

        prediction = model(
            features, waves, sensor
        )
        assert prediction.shape == (4,)
        prediction.square().mean().backward()

        print("PASS:", cfg["name"])

    print("Architecture smoke checks passed")


def quick_test(args):
    meta, x, y, split, names = load_inputs()
    waves, sensor = load_waveforms(meta)

    fit = np.flatnonzero(split == 0)
    dev = np.flatnonzero(split == 1)

    # Include both classes in small end-to-end training.
    fit_small = np.concatenate([
        fit[y[fit] == 0][:64],
        fit[y[fit] == 1][:32],
    ])
    dev_small = np.concatenate([
        dev[y[dev] == 0][:24],
        dev[y[dev] == 1][:12],
    ])

    configs = make_configs(names)
    selected = [
        next(c for c in configs if c["name"] == name)
        for name in ("FCNN_18", "OPS_110")
    ]

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    quick_out = OUT / "_quick_test"

    for cfg in selected:
        result = train_one(
            cfg, 42,
            x, waves, sensor, y,
            fit_small, dev_small,
            device, 1,
            quick_out / f"{cfg['name']}.pt",
        )
        print(
            "QUICK TEST PASS:",
            cfg["name"],
            "F1:", result["f1"],
        )

    print(
        "End-to-end data, training, inference "
        "and checkpoint smoke tests passed"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke", action="store_true"
    )
    parser.add_argument(
        "--preflight", action="store_true"
    )
    parser.add_argument(
        "--quick", action="store_true"
    )
    parser.add_argument(
        "--run", action="store_true"
    )
    parser.add_argument(
        "--epochs", type=int, default=60
    )
    parser.add_argument(
        "--full-refit", action="store_true"
    )
    parser.add_argument(
        "--allow-cpu", action="store_true"
    )

    args = parser.parse_args()

    if args.smoke:
        smoke_test()

    if args.preflight:
        load_inputs()
        print("DATA PREFLIGHT PASS")

    if args.quick:
        quick_test(args)

    if args.run:
        campaign(args)


if __name__ == "__main__":
    main()