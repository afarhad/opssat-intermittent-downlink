import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
import ens_core  # noqa: E402

V = ens_core.attach_v4()
sys.path.insert(0, str(V["dir"] / "tests"))


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory):
    import synthetic  # V4 synthetic project (official-test rows are unparseable on purpose)
    return synthetic.make_project(tmp_path_factory.mktemp("ens_project"), n_nom=16, n_anom=6)
