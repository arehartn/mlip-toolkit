import matplotlib

matplotlib.use("Agg")

import pytest
from ase.calculators.emt import EMT


@pytest.fixture
def emt(monkeypatch, tmp_path):
    """Run jobs with ASE's EMT potential in a scratch folder: fast, no GPU or model download."""
    from md_sim import md_tools

    monkeypatch.setattr(md_tools, "make_calculator", lambda *a, **k: EMT())
    monkeypatch.chdir(tmp_path)
    return tmp_path
