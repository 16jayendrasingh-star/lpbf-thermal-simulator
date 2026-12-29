import numpy as np
import pytest

from lpbf.flow3d import Grid


def test_projection_and_volume():
    grid = Grid((8, 9, 11), 1.0)
    v = grid.project(list(np.random.default_rng(1).normal(size=(3, *grid.shape))))
    assert np.max(abs(grid.divergence(v))) < 1e-13
    a = np.zeros(grid.shape)
    a[3:] = 1
    (b, e, one), _ = grid.transport([a, 3 * a, np.ones_like(a)], v, 0.05)
    assert b.min() >= -1e-14 and b.max() <= 1 + 1e-14
    assert b.sum() == pytest.approx(a.sum(), abs=1e-12)
    np.testing.assert_allclose(one, 1.0, atol=1e-14)
    np.testing.assert_allclose(e, 3 * b, atol=1e-14)
    with pytest.raises(ArithmeticError):
        grid.transport([a], v, 5.0)


def test_shear_decay():
    grid = Grid((8, 8, 16), 1.0)
    a = np.zeros(grid.shape)
    u = a + np.sin(np.arange(16) * np.pi / 8)
    v = grid.momentum([a, u, a], [a] * 3, 0.1, 0.2, [a] * 3)
    np.testing.assert_allclose(
        v[1], u * (1 - 0.08 * np.sin(np.pi / 16) ** 2), atol=1e-14
    )


def test_refinement_preserves_volume_and_divergence():
    from lpbf.flow3d import split_cells, split_faces

    coarse = Grid((4, 5, 6), 1.0)
    fine = Grid((8, 10, 12), 0.5)
    rng = np.random.default_rng(35)
    a = rng.random(coarse.shape)
    v = coarse.project(list(rng.normal(size=(3, *coarse.shape))))
    assert split_cells(a).sum() / 8 == pytest.approx(a.sum())
    assert np.max(abs(fine.divergence(split_faces(coarse, v)))) < 1e-13


def test_properties_mass_and_recoil():
    from lpbf.track3d import evaporation, properties

    enthalpy, t, k = properties()
    assert np.all(np.diff(enthalpy) > 0)
    assert np.all(np.diff(t) > 0)
    assert k.min() > 0
    assert k[-1] == pytest.approx(0.5603 + 0.0294 * 2100 - 7e-6 * 2100**2)
    rate, recoil = evaporation(np.array([3000.0, 3200.0]), 1.0, 1e-7, 1e-5)
    assert recoil[0] == pytest.approx(0.54 * 101325)
    assert rate[1] > rate[0] > 0


def test_heated_3d_balance():
    from lpbf.track3d import solve

    row = solve(
        285,
        0.96,
        67,
        h_um=16.0,
        span_um=16.0,
        cool_us=1.0,
        adaptive=True,
        reflections=True,
    )
    assert row["refined_at_us"] > 0 and row["h_um"] == 8
    assert row["mass_loss_kg"] > 0
    assert row["absorbed_J"] == pytest.approx(row["coupling"] * 285 * 16e-6 / 0.96)
    assert abs(row["mass_residual"]) < 1e-11 and abs(row["thermal_residual"]) < 1e-11
    assert row["div_dt"] < 1e-10
    with pytest.raises(ValueError):
        solve(285, 0.96, 67, h_um=3.0)


def test_paired_transfer_and_isolation():
    from lpbf.paired import compare, corrected

    df = compare()
    assert len(df) == 8
    target = df.iloc[-1].copy()
    assert target.year == 2024
    baseline = corrected(df.iloc[:-1], target)
    target["depth"] = target["width"] = 1e9
    assert corrected(df.iloc[:-1], target) == baseline
    assert baseline["corrected_depth"] == pytest.approx(df.corrected_depth.iloc[-1])


def test_archived_3d_checks():
    import json
    from pathlib import Path

    cases = json.loads(Path("docs/track3d.json").read_text())
    grids = json.loads(Path("docs/grid-checks.json").read_text())
    assert len(cases) == 17
    for r in cases + [item["result"] for item in grids]:
        assert abs(r["mass_residual"]) < 1e-10 and abs(r["thermal_residual"]) < 1e-8
        assert 0 <= r["cfl"] <= 0.95 and r["div_dt"] < 1e-8
    assert grids[0]["result"]["refined_at_us"] > 0
    assert "boundary_heating" not in grids[1]["result"]["warnings"]
    with np.load("docs/v4-snapshot.npz") as f:
        assert f["metal"].shape == (len(f["z"]), len(f["y"]), len(f["x"]))
        assert f["metal"].min() >= -1e-8 and f["metal"].max() <= 1 + 1e-8
        assert np.isfinite(f["temperature"]).all()


def test_flat_ray_bundle():
    from lpbf.reflections import bundles

    rays = np.full((10, 3), 1 / 30)
    absorbed, escape, trapped = bundles(np.zeros_like(rays), rays, 0.3)
    np.testing.assert_allclose(absorbed, 0.3 * rays)
    assert escape == pytest.approx(0.7) and trapped == 0


def test_ray_checkpoints(tmp_path):
    import json

    from lpbf.ray_study import save

    file = tmp_path / "case.json"
    save(file, {"value": 42})
    with pytest.raises(ValueError):
        save(file, {"value": np.nan})
    assert json.loads(file.read_text()) == {"value": 42}


def test_bundled_ray_settings():
    import json
    from pathlib import Path

    from lpbf.ray_results import comparison

    records = json.loads(Path("docs/rays10.json").read_text())
    table = comparison()
    assert table.groupby("metric").size().tolist() == [7, 7, 7]
    for r in records:
        if "error" not in r:
            assert r["h_um"] == 10
            assert r["coupling"] + r["escaped"] + r["unresolved"] == pytest.approx(
                1.0, abs=1e-8
            )
            assert abs(r["thermal_residual"]) < 1e-8 and abs(r["mass_residual"]) < 1e-10
