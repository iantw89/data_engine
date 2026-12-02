import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from de2.state import State  # noqa: E402
from synthetic import make_workspace  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_state(monkeypatch, tmp_path):
    """No registered checks leak between tests; every State opened in a test is closed after it; nothing defaults
    to the real data root."""
    monkeypatch.setattr(State, "checks", [])
    monkeypatch.setattr(State, "warnings", [])
    monkeypatch.setenv("DE2_DATA_ROOT", str(tmp_path / "_next"))
    monkeypatch.setenv("DE2_PUBLISH_FORBID_REAL", "1")  # no test ever opens data_management's real label store
    yield
    for st in list(State._instances.values()):
        st.close()


@pytest.fixture
def scene(tmp_path):
    """(Workspace, State, Truth) of the default synthetic scene."""
    return make_workspace(tmp_path)
