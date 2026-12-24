import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(scope="module")
def synth_root(tmp_path_factory):
    import synthetic_ot
    return synthetic_ot.make_project(tmp_path_factory.mktemp("ot_project"))
