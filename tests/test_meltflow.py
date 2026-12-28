import json
from pathlib import Path

import numpy as np
import pytest

from lpbf.meltflow import advect, deform, simulate, stream, trace


def test_analytic_v_groove():
    # 45 degree walls: two perpendicular bounces before vertical escape.
    rays = np.array([1.0, 2.0])
    captured, escaped, bound = trace(np.array([0.0, 1.0, 0.0]), rays, 1.0, 0.3, 4)
    np.testing.assert_allclose(captured, [0.3 + 0.42, 0.6 + 0.21])
    assert escaped == pytest.approx(3 * 0.7**2)
    assert bound == 0
    first, escaped, bound = trace(np.array([0.0, 1.0, 0.0]), rays, 1.0, 0.3, 1)
    assert escaped == 0 and bound == pytest.approx(2.1)
    assert first.sum() == pytest.approx(0.9)


def test_circulation_is_closed_and_transports_heat():
    T = np.full((6, 10), 1800.0)
    T[-2:] = 1200.0
    skin = 1900.0 - 10 * np.arange(10)
    psi = stream(T, skin, 5e-6)
    assert psi[1, 4] > 0
    assert not psi[4:].any()
    uniform = np.ones_like(T)
    delta = np.zeros_like(T)
    advect(uniform, psi, 5e-6, 2e-8, delta)
    np.testing.assert_allclose(delta, 0, atol=1e-15)
    advect(T + np.arange(10), psi, 5e-6, 2e-8, delta)
    assert np.max(abs(delta)) > 0
    assert delta.sum() == pytest.approx(0, abs=1e-12)
    assert not delta[4:].any()


def test_pressure_pushes_centre_down_conserving_area():
    h = np.zeros(9)
    v = h.copy()
    t = np.array([300.0, 1800.0, 1900.0, 3200.0, 3200.0, 1900.0, 1800.0, 300.0])
    deform(h, v, t, 5e-6, 4e-8, 30e-6)
    assert h[4] > 0 and h[2] < 0
    assert h.sum() == pytest.approx(0, abs=1e-20)
    np.testing.assert_allclose(h, h[::-1], atol=1e-18)


def test_flat_control_and_budget():
    row, f = simulate(40, 1.2, 100, h_um=10, step_us=0.1, margin_um=200, motion=False)
    assert row["coupling"] == pytest.approx(0.3)
    assert row["input_J_m"] == pytest.approx(40 / 1.2)
    assert not f["height_m"].any()
    assert abs(row["thermal_residual"]) < 1e-9
    with pytest.raises(ValueError):
        simulate(285, 0.96, 76, h_um=20)


def test_bundled_optics():
    data = json.loads(Path("docs/v3.json").read_text())
    assert (
        len({name for case in data["observations"].values() for name in case["tracks"]})
        == 21
    )
    for key in data["observations"]:
        r = data["results"][key]
        assert r["coupling"] + r["unresolved"] + r["escape"] == pytest.approx(1)
        assert abs(r["thermal_residual"]) < 1e-8
        assert r["volume_drift_m2"] < 1e-16


def test_held_out_measurement_cannot_change_own_estimates():
    from lpbf.v3_view import comparison

    data = json.loads(Path("docs/v3.json").read_text())
    df = comparison(data).set_index("Case")
    assert np.isnan(df.loc["0", "V3 + case 0 offset (%)"])
    data["observations"]["1.1"]["measured"] = 0.1
    changed = comparison(data).set_index("Case")
    for col in (
        "Case 0 only (%)",
        "V3 + case 0 offset (%)",
        "Other six mean (%)",
        "V3 + other six offset (%)",
    ):
        assert df.loc["1.1", col] == pytest.approx(changed.loc["1.1", col])


def test_installation_and_resource_guards(tmp_path, monkeypatch):
    from lpbf.meltflow import material

    monkeypatch.chdir(tmp_path)
    material.cache_clear()
    assert material()["rho"] == 8190
    for kwargs in (
        {"budget": True},
        {"budget": 257},
        {"step_us": 1e-18},
        {"h_um": 1e-16},
    ):
        with pytest.raises(ValueError):
            simulate(285, 0.96, 110, **kwargs)
