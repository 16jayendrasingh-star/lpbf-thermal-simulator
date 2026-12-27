import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from lpbf.experiment import base, fingerprint
from lpbf.research import evaluate, span
from lpbf.solver import solve
from lpbf.validation import folds


def test_compiled_surface_matches_enthalpy_reference():
    c = replace(base(), cooldown_s=0, dx_m=15e-6, dt_s=3e-6)
    summary, fields = solve(c)
    row, final, section = evaluate(c)
    np.testing.assert_allclose(final, fields["final_K"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(section, fields["section_max_K"], atol=1e-8, rtol=0)
    assert row["width_um"] == pytest.approx(summary["width_m"] * 1e6)
    assert row["depth_um"] == pytest.approx(summary["depth_m"] * 1e6)


def test_depth_distribution_energy_and_symmetry():
    c = replace(base(), cooldown_s=0, dx_m=15e-6, dt_s=3e-6)
    r, _, section = evaluate(c, 16)
    assert abs(r["residual"]) < 1e-9
    assert np.all(np.diff(section, axis=0) <= 1e-8)
    assert np.all(np.diff(section, axis=1) <= 1e-8)
    with pytest.raises(ValueError, match="truncation"):
        evaluate(replace(c, depth_m=40e-6), 16)


def test_profile_crossings():
    assert span(np.array([0.0, 2.0, 3.0, 1.0, 0.0]), 1.5, 2) == pytest.approx(
        (1.5, 5.5)
    )
    for line in ([2, 1, 0], [0, 2, 0, 2, 0], [0, 0, 0]):
        assert span(np.array(line), 1.5, 2) is None


def test_independent_folds_and_artifact_versions():
    raw = Path("docs/transfer.json").read_bytes()
    study = json.loads(raw)
    cv = json.loads(Path("docs/folds.json").read_text())
    assert study["solver"] == fingerprint()
    assert cv["transfer_sha256"] == sha256(raw).hexdigest()
    for name, digest in study["source"].items():
        assert sha256((Path("src/lpbf") / name).read_bytes()).hexdigest() == digest
    grid = study["grid"] + cv["additional"]
    assert len({(r["a"], r["sigma_um"], r["case"]) for r in grid}) == 189
    assert folds(grid) == cv["folds"]
    for r in grid:
        if r["case"] == "A":
            r["width_um"] = 0
    for before, after in zip(cv["folds"], folds(grid)):
        if before["held"] == "A":
            assert before["fit_score"] == after["fit_score"]
            for name in ("a", "sigma_um"):
                assert before["prediction"][name] == after["prediction"][name]
