import numpy as np
import pytest

from lpbf.plic import GeometricGrid, cavities, fraction, swept


def test_plane_fractions():
    for n in ([1.0, 1.0, 1.0], [1.0, -2.0, 0.0], [0.0, 0.0, -1.0]):
        assert fraction(np.array(n), sum(n) / 2) == pytest.approx(0.5)
    assert fraction(np.ones(3), 1.0) == pytest.approx(1 / 6)
    assert fraction(np.array([1.0, 1.0, 0.0]), 0.5) == pytest.approx(0.125)
    assert swept(np.array([1.0, 0.0, 0.0]), 0.3, 0.2, True) == 0
    assert swept(np.array([1.0, 0.0, 0.0]), 0.3, 0.2, False) == pytest.approx(0.2)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_translated_slab(axis):
    g = GeometricGrid((12, 12, 12), 1.0)
    a = np.zeros(g.shape)
    np.moveaxis(a, axis, 0)[3:7] = 1
    v = np.zeros((3, *a.shape))
    if axis == 0:
        with pytest.raises(ArithmeticError):
            g.transport([a, a], v + 1.0, 0.2)
        return
    v[axis] = -0.25
    m, e = a.copy(), a * 4
    for _ in range(4):
        (m, e), _ = g.transport([m, e], v, 1.0)
    np.testing.assert_allclose(m, np.roll(a, -1, axis), atol=1.0e-11)
    np.testing.assert_allclose(e, 4 * m, atol=1.0e-11)


def test_projected_mixing():
    g = GeometricGrid((8, 10, 12), 1.0)
    rng = np.random.default_rng(11)
    a = rng.uniform(size=g.shape)
    u = a * rng.uniform(size=g.shape)
    v = g.project(rng.normal(size=(3, *g.shape)))
    (m, e), _ = g.transport([a, u], v, 0.08)
    assert m.min() >= 0 and m.max() <= 1
    assert m.sum() == pytest.approx(a.sum(), abs=1.0e-10)
    assert e.sum() == pytest.approx(u.sum(), abs=1.0e-10)
    with pytest.raises(ArithmeticError):
        g.transport([a, u], v, 10.0)


def test_enclosed_gas_and_static_pressure():
    g = GeometricGrid((12, 12, 12), 1.0)
    a = np.ones(g.shape)
    a[3:8, 4:7, 4:7] = 0.0
    assert cavities(a) == [45.0]
    projected = g.project(g.capillary(a, 1.0, 1.0, curvature=0.5))
    assert np.max(np.abs(projected)) < 1.0e-12
    a[:3, 5, 5] = 0
    assert not cavities(a)
