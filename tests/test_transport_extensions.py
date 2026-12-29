import numpy as np
import pytest

from lpbf.coupled import gas
from lpbf.coupled.diagnostics import translate
from lpbf.coupled.material import T0
from lpbf.coupled.solver import Settings, simulate


@pytest.mark.parametrize("limit", [0, 1.0, 0.5, 0.25])
def test_gas_translation_impulse(limit):
    vapor = np.zeros((4, 9, 9))
    src = np.zeros((3, 9, 9))
    src[:, 4, 4] = [0.001, 1.0e4, 5.0e6]
    z = np.indices((9, 9))[1].astype(float)
    out, distance, peak, n, impulse, total = gas.advance(
        vapor, src, z, 2.0e-7, 2.3, 10.0e-6, 300.0e-6, limit
    )
    assert peak > 0
    assert n > 1 if limit else n == 1
    assert distance <= limit + 1.0e-10 if limit else distance > 1
    np.testing.assert_allclose(out + vapor.sum(axis=(1, 2)), [0.001, 1.0e4, 1, 0])
    np.testing.assert_allclose(total, impulse)


def test_window_ledger():
    m = np.ones((4, 4, 6))
    m[0] = 0
    m[1, 1, 0] = 0.3
    e = m * 5
    v = np.ones((3, *m.shape))
    vapor = np.ones((4, 4, 6))
    skin = np.ones((4, 6))
    before = m.sum(), e.sum(), vapor.sum(axis=(1, 2))
    dm, de, out = translate(m, e, v, vapor, skin, 1, 2)
    assert m.sum() + dm == pytest.approx(before[0])
    assert e.sum() + de == pytest.approx(before[1])
    np.testing.assert_allclose(vapor.sum(axis=(1, 2)) + out, before[2])
    assert np.all(v[:, :, :, -2:] == 0)
    assert np.all(skin[:, -2:] == T0)


@pytest.mark.parametrize(
    "bad",
    [
        {"gas_limit": -1},
        {"gas_limit": 1.2},
        {"window_um": 90, "tracks": 2},
        {"window_um": 80, "adaptive": True},
        {"viscosity_scale": np.nan},
        {"capture_slope": 1},
    ],
)
def test_invalid_extensions(bad):
    with pytest.raises(ValueError):
        Settings(**bad)


def test_window_preserves_fixed_thermal_probe():
    opts = {"span_um": 160.0, "cool_us": 0.0, "sections": True, "pad_um": 0.0}
    fixed = simulate(80.0, 1.6, 67.0, **opts)
    moving = simulate(80.0, 1.6, 67.0, window_um=80.0, **opts)
    assert moving["window_shifts"] == 8
    for name in ("width_um", "depth_um"):
        assert moving["sections"][2][name] == moving["interpolated"][name]
        assert moving["interpolated"][name] == pytest.approx(
            fixed["interpolated"][name], abs=1.0e-5
        )


def test_pass_overlap_and_gas_ledger():
    r = simulate(
        285.0,
        0.96,
        67.0,
        span_um=60.0,
        tracks=2,
        hatch_um=20.0,
        dwell_us=0.0,
        cool_us=2.0,
        sections=True,
    )
    assert r["gas_steps"] > r["steps"]
    assert r["max_gas_travel_cells"] <= 0.5 + 1e-10
    assert abs(r["gas_impulse_residual"]) < 1.0e-9
    a, b = r["passes"]
    assert a["section"]["remelt_area_um2"] == 0
    assert 0 < b["section"]["remelt_area_um2"] <= b["section"]["hot_area_um2"]
    assert 0 < r["hot_skin_absorbed_fraction"] < 1
