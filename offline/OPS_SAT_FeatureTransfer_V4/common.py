"""Shared constants, hashing and atomic I/O for OPS_SAT_FeatureTransfer_V4_NestedCV.

Nothing in this module reads data. All writes are atomic (temporary file +
os.replace) so an interrupted process can never leave a half-written result
that later looks complete.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT_DEFAULT = PACKAGE_DIR.parent
ORIGINAL_SOURCE_DIR = PACKAGE_DIR / "original_source"
FEATURES_SOURCE = ORIGINAL_SOURCE_DIR / "sota_recovery" / "features.py"

if str(ORIGINAL_SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(ORIGINAL_SOURCE_DIR))

CAMPAIGN_NAME = "OPS_SAT_FeatureTransfer_V4_NestedCV"
RESULTS_REL = Path("opssat_study/results/offline_campaigns/feature_transfer_fc_ops_v4_nested_cv")

# Expected input hashes (from the campaign specification; verified in preflight).
EXPECTED_SHA256 = {
    "dataset.csv": "b524177da6f516d5c9f63c7acbc385341f0ad42046ef20c1bed2d25e51b98f02",
    "segments.csv": "d5201e9e751eb2a53a0ff7c11567dc4239f594ea4b479b2aa66fe67ddcbcb9ba",
    "prepared_supervised.npz": "5fd1317e0536dc9180e1990d868e8b791e3c4941125d407b17471fe434544151",
    "feature_spec.json": "44e757155b06cd202dce375f3a7954b494337f7e53557174ec9565c1c0332a1f",
    "features.py": "216e1c54e7b9201113cc5f5bfa43b29315d65cf5935e312b5fa01d6a0d5bc05e",
}

N_OFFICIAL_TRAIN = 1594
N_OFFICIAL_TEST = 529
N_TOTAL_SEGMENTS = 2123
N_RAW_SAMPLES = 303493

SEEDS = [42, 1, 7, 123, 2024]
N_OUTER = 5
N_INNER = 3
CV_SEED = 42           # fold-assignment seed; identical folds for every architecture
EPOCHS = 60
BATCH = 64
EVAL_BATCH = 256
LR = 1e-3
WEIGHT_DECAY = 1e-4
WAVE_LEN = 256
FIXED_THRESHOLD = 0.5
THRESHOLD_GRID = [round(float(x), 2) for x in np.arange(0.05, 0.951, 0.01)]
RELOAD_TOLERANCE = 1e-5  # max |p_original - p_reloaded| allowed

# Package modules whose content defines a task (part of every task fingerprint).
FINGERPRINT_MODULES = [
    "common.py", "dataset_adapter.py", "feature_pipeline.py", "cv_design.py",
    "models.py", "metrics.py", "nested_thresholds.py", "train_cv.py",
    "original_source/sota_recovery/features.py",
]


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def index_hash(indices) -> str:
    a = np.asarray(sorted(int(i) for i in indices), dtype=np.int64)
    return hashlib.sha256(a.tobytes()).hexdigest()[:24]


def source_hashes() -> dict:
    return {m: sha256_file(PACKAGE_DIR / m) for m in FINGERPRINT_MODULES}


def code_fingerprint() -> str:
    return sha256_text(json.dumps(source_hashes(), sort_keys=True))


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"Not JSON serialisable: {type(x)}")


def dumps(obj) -> str:
    return json.dumps(obj, indent=2, sort_keys=False, default=_json_default)


def atomic_write_text(path, text: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_json(path, obj):
    atomic_write_text(path, dumps(obj))


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def atomic_torch_save(obj, path):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def seed_all(seed: int):
    """Same RNG fixation as the V3 campaign (random, numpy, torch, cuda)."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def env_summary() -> dict:
    import platform
    import sklearn
    import scipy
    import pandas
    import torch
    cuda = torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(cuda),
        "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
    }
