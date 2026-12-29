import numpy as np
import pytest

from lpbf.confined import LiquidGrid, compact


def test_liquid_only_projection():
    g = LiquidGrid((7, 9, 10), 1.0)
    a = np.zeros(g.shape)
    a[2:] = 1
    t = np.zeros_like(a)
    t[2:4, 1:6, 1:6] = 2
    t[5, 3:5, 3:5] = 2
    g.project_state(a, t, 1.0)
    faces = g.project(list(np.random.default_rng(1).normal(size=(3, *g.shape))))
    solid = (a > 0) & (t < 1)
    for i, v in enumerate(faces):
        assert not np.any(v[solid | g.shift(solid, i, -1)])
    assert np.max(abs(g.divergence(faces)[a > 0])) < 1e-10
    assert np.any(faces[0])
    (metal, energy), _ = g.transport([a, a * 3], faces, 0.05)
    np.testing.assert_allclose(energy, 3 * metal, atol=1e-12)
    assert metal.sum() == pytest.approx(a.sum(), abs=1e-10)


def test_column_reconstruction():
    a = np.array([0.2, 0.0, 0.9, 0.3, 1.0])[:, None, None]
    e = a * np.array([5.0, 0.0, 1.0, 3.0, 7.0])[:, None, None]
    compact(a, e)
    np.testing.assert_allclose(a.ravel(), [0, 0, 0.4, 1, 1])
    np.testing.assert_allclose(e.ravel(), [0, 0, 1.2, 1.6, 7])
    before = e.copy()
    compact(a, e)
    np.testing.assert_array_equal(e, before)


def test_random_remap_conserves_each_column():
    rng = np.random.default_rng(123)
    a = rng.random((60, 8, 9))
    e = a * rng.uniform(1, 2, size=a.shape)
    before = a.sum(axis=0), e.sum(axis=0)
    compact(a, e)
    assert a.min() >= 0 and a.max() <= 1.0
    assert np.max(((a > 0) & (a < 1)).sum(axis=0)) <= 1
    assert np.all(np.diff(a, axis=0) >= 0)
    np.testing.assert_allclose(a.sum(axis=0), before[0], rtol=1e-13)
    np.testing.assert_allclose(e.sum(axis=0), before[1], rtol=1e-13)


def test_implicit_heating_and_evaporation():
    from lpbf.confined import heat_step
    from lpbf.track3d import LV, RHO, properties

    m = np.ones((5, 5, 5))
    m[0] = 0.0
    e = np.zeros_like(m)
    h, t, k = properties()
    source = np.full((5, 5), np.interp(3800.0, t, h))
    final, p, incident, vapor, radiation, removed = heat_step(
        m, e, h, t, k, 1e-7, 1e-5, RHO, LV, source
    )
    assert 0 < removed < 1
    assert final[1].max() < 3800 and p[1].min() > 0
    assert m.sum() + removed == pytest.approx(100.0, abs=1e-12)
    assert e.sum() + vapor + radiation == pytest.approx(incident, rel=1e-12)


def test_short_run():
    from lpbf.sharp import simulate

    with pytest.raises(ValueError):
        simulate(285, 0.96, 67, h_um=20)
    fields = {}
    r = simulate(285, 0.96, 67, h_um=12.0, span_um=20.0, cool_us=1.0, capture=fields)
    assert abs(r["optical_residual"]) < 1e-9
    assert abs(r["mass_residual"]) < 1e-10
    assert abs(r["thermal_residual"]) < 1e-9
    solid = (fields["metal"] > 0) & (fields["temperature"] <= 1533.15)
    assert all(not np.any(fields[key][solid]) for key in ("vx", "vy", "vz"))
