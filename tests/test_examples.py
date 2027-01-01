"""Every example config must be valid JSON and name a job that exists."""
import json
from pathlib import Path

import pytest

from md_sim.run_all import JOBS

EXAMPLES = sorted((Path(__file__).parents[1] / "examples").rglob("*.json"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_example_config(path):
    assert json.loads(path.read_text())["job"] in {*JOBS, "validation"}
