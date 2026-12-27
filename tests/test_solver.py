import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lpbf.solver import Case, extent, fractions, solve
from lpbf.study import probe_error

base = Case(**json.loads(Path("configs/ammt-b.json").read_text()))
coarse = replace(base, dx_m=20e-6)


@pytest.mark.parametrize(
    "changes",
    [
        {"dt_s": 1e-4},
        {"power_W": -1},
        {"speed_m_s": 0},
        {"radius_m": 1e-6},
        {"k_W_mK": float("nan")},
        {"cp_J_kgK": float("inf")},
        {"padding_m": 1e-5},
        {"solidus_K": 1700},
        {"absorptivity": 1.1},
    ],
)
def test_invalid(changes):
    with pytest.raises(ValueError):
        replace(base, **changes)


def test_equilibrium():
    s, f = solve(replace(coarse, power_W=0))
    assert np.all(f["final_K"] == base.initial_K)
    assert s["width_m"] == s["depth_m"] == s["stored_J"] == 0
    assert s["relative_energy_residual"] is None


def test_gaussian_moments():
    edges = np.linspace(-0.001, 0.001, 2001)
    x = (edges[1:] + edges[:-1]) / 2
    offset = 0.0001234
    weights = fractions(edges, offset, base.radius_m)
    assert weights.sum() == pytest.approx(1)
    assert weights @ x == pytest.approx(offset)
    assert np.sqrt(weights @ (x - offset) ** 2) == pytest.approx(
        base.radius_m / 2, rel=1e-4
    )


def test_refinement_and_motion():
    errors = []
    for c in (coarse, base):
        s, f = solve(c)
        assert abs(s["relative_energy_residual"]) < 1e-9
        assert s["max_missing_power_fraction"] < 1e-9
        assert "high_temperature" in s["warnings"]
        assert s["peak_cell_K"] > c.warning_K
        assert 0.0005 < f["time_s"][f["probe_K"].argmax()] < 0.00065
        errors.append(abs(probe_error(c, f)))
    assert errors[1] < errors[0]
    assert errors[1] < 0.01


def test_interpolation_and_clipping():
    assert extent(np.array([1800, 1600, 1200]), 1500, 1) == 1.75
    with pytest.raises(ValueError):
        extent(np.array([1800, 1600]), 1500, 1)
