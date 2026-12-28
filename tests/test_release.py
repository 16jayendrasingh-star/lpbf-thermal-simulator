"""Require complete and internally consistent V3 evidence in the checkout."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from lpbf.depth import benchmark


def test_study_integrity():
    baseline = Path("docs/v3.json").read_bytes()
    alpha = json.loads(baseline)
    surfaces = json.loads(Path("docs/curvature.json").read_text())
    assert sha256(baseline).hexdigest() == surfaces["baseline_sha256"]
    assert (
        sha256(Path("src/lpbf/meltflow.py").read_bytes()).hexdigest()
        == surfaces["solver_sha256"]
    )
    optical = json.loads(Path("docs/moving.json").read_text())
    sections = json.loads(Path("docs/sections.json").read_text())["rows"]
    pd.testing.assert_frame_equal(benchmark(sections), pd.read_csv("docs/depth.csv"))
    assert (
        len(optical) == 10
        and len(surfaces["results"]) == 27
        and len(alpha["results"]) == 16
    )
    assert [r["case"] for r in optical[:7]] == list(alpha["observations"])
    for r in optical:
        observation = alpha["observations"][r["case"]]
        assert observation["inputs"] == r["inputs"]
        assert observation["measured"] == r["measured"]
    for r in [
        *alpha["results"].values(),
        *surfaces["results"].values(),
        *optical,
        *sections,
    ]:
        assert "error" not in r
        assert abs(r["thermal_residual"]) < 1e-8
        assert abs(r["optical_residual"]) < 1e-8
        assert 0 <= r["coupling"] <= 1
        assert np.isclose(
            r["coupling"] + r["escape"] + r["unresolved"], 1, rtol=0, atol=1e-8
        )
