import json
import sys
from dataclasses import replace

import numpy as np
import pytest

from lpbf.__main__ import main
from lpbf.experiment import base
from lpbf.material import tables
from lpbf.search import loss, replay
from lpbf.solver import cooling, solve


def test_latent_heat_and_inversion():
    c = base()
    H, T, phi = tables(c)
    assert np.all(np.diff(H) > 0) and np.all(np.diff(phi) > 0)
    lo, hi = np.interp([c.solidus_K, c.liquidus_K], T, H)
    assert hi - lo == pytest.approx(290000 + 60 * 670)
    assert np.interp((lo + hi) / 2, H, T) == pytest.approx(1593.15)
    with pytest.raises(ValueError, match="enthalpy stability"):
        tables(replace(c, dt_s=3.9e-6))


def test_cooling():
    ts = np.arange(5) * 1e-6
    assert cooling(ts, np.array([300, 1800, 1500, 1700, 1400]), 1600) == pytest.approx(
        3e8
    )
    assert cooling(ts, np.array([300, 1800, 1500, 1700, 1800]), 1600) is None


def test_phase_balance_and_cooldown():
    c = replace(base(), dx_m=20e-6, dt_s=4e-6, convection_W_m2K=100)
    s, f = solve(c)
    assert s["boundary_loss_J"] > 0
    assert abs(s["relative_energy_residual"]) < 1e-9
    assert s["absorbed_J"] == pytest.approx(0.06272)
    assert f["probe_K"].max() > c.liquidus_K > c.solidus_K > f["probe_K"][-1]
    assert s["cooling_K_s"] > 0
    np.testing.assert_equal(f["surface_K"][-1], f["final_K"][0])
    with pytest.raises(ValueError, match="budget"):
        solve(replace(c, track_m=1))


@pytest.mark.parametrize("valid", [True, False])
def test_manifest(tmp_path, monkeypatch, valid):
    cfg = tmp_path / "input.json"
    cfg.write_text(
        json.dumps(dict(vars(base()), dx_m=2e-5, power_W=0 if valid else -1))
    )
    monkeypatch.setattr(sys, "argv", ["lpbf", str(cfg), "--output", str(tmp_path)])
    if valid:
        main()
    else:
        with pytest.raises(ValueError):
            main()
    (report,) = tmp_path.glob("*/manifest.json")
    m = json.loads(report.read_text())
    assert m["status"] == ("completed" if valid else "failed")
    assert m["run_id"] == report.parent.name
    if valid:
        assert m["outputs"]["peak_cell_K"] == m["inputs"]["initial_K"]
        assert report.with_name("section.png").exists()
    else:
        assert "power_W" in m["error"]


def test_failed_search_points_and_budget():
    data = {
        f"map_{p}_{v}": {"inputs": {"power_W": p, "speed_m_s": v}, "status": "failed"}
        for p in (90, 115, 140, 165, 190)
        for v in (0.4, 0.6, 0.8, 1.0, 1.2)
    }
    assert loss(next(iter(data.values()))) == 100
    for method in ("grid", "random", "GP"):
        t = replay(data, method, 3)
        assert len(set(t["sequence"])) == 9
        assert t["best"] == [100] * 9


def test_neumann_cosine_decay():
    # An insulated slab has exponentially decaying cosine modes.
    from scipy.ndimage import laplace

    n = 40
    mode = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    initial = np.broadcast_to(mode, (3, 4, n)).copy()
    field = initial.copy()
    for _ in range(200):
        field += 0.1 * laplace(field, mode="nearest")
    np.testing.assert_allclose(
        field, initial * np.exp(-20 * (np.pi / n) ** 2), rtol=4e-5
    )
