import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory):
    import synthetic
    return synthetic.make_project(tmp_path_factory.mktemp("synthetic_project"))


@pytest.fixture(scope="session")
def synth_rows(synth_root):
    import dataset_adapter
    paths = dataset_adapter.discover_inputs(synth_root)
    rows = dataset_adapter.load_training_only(paths, expect_counts=False)
    names = dataset_adapter.load_feature_names(paths)
    return paths, rows, names
