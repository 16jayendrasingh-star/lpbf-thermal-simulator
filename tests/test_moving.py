import numpy as np
import pytest

from lpbf.moving import remap, thickness


def test_swept_area_and_energy():
    # Two columns lose and gain 1/4 of a unit each.
    z = np.array([0.0, 0.5, 0.0, -0.5, 0.0])
    u = np.array([[2.0, 4.0, 6.0, 8.0]])
    remap(u, z * 0, z, 1.0)
    np.testing.assert_allclose(u * thickness(z, 1.0, 1), [[1.5, 2.5, 6.5, 9.5]])
    rng = np.random.default_rng(9)
    u = rng.random((10, 4))
    initial = u.sum()
    old = z * 0
    for new in (z, z * 0, -z, z * 0):
        remap(u, old, new, 1.0)
        assert (u * thickness(new, 1.0, 10)).sum() == pytest.approx(initial, rel=1e-14)
        assert 0 <= u.min() <= u.max() <= 1
        old = new


def test_prescribed_motion():
    errors = []
    for n in (16, 32, 64):
        h = 1 / n
        shape = 0.04 * np.sin(2 * np.pi * np.arange(n + 1) / n)
        depth = (np.arange(n) + 0.5)[:, None] * h
        u = np.tile(1 + np.maximum(depth - 0.25, 0) ** 2, (1, n))
        const = np.full_like(u, 7.0)
        for i in range(n):
            for field in (u, const):
                remap(field, shape * i / n, shape * (i + 1) / n, h)
        np.testing.assert_allclose(const, 7.0, atol=1e-12, rtol=0)
        actual_z = 1 - (1 - depth) * thickness(shape, h, n) / h
        exact = 1 + np.maximum(actual_z - 0.25, 0) ** 2
        errors.append(np.mean(abs(u - exact)))
    assert errors[0] > 1.7 * errors[1] > 1.7**2 * errors[2]


def test_motion_guards():
    for z in ([0.0, 1.0, 0.0, 0.0], [0.0, 3.0, -3.0, 0.0], [0.0, 10.0, -10.0, 0.0]):
        with pytest.raises(ArithmeticError):
            remap(np.ones((3, 3)), np.zeros(4), np.array(z), 1.0)


def test_physical_face_overlap():
    from lpbf.moving import diffuse, move

    p = np.array([[2.0, 1.0], [2.0, 1.0]])
    d = np.zeros_like(p)
    diffuse(p, np.array([1.0, 0.5]), 1.0, 1.0, d)
    np.testing.assert_allclose(d, [[0.0, 0.5], [-1.0, 0.5]])
    z = np.array([0.0, 2.0, -2.0, 0.0])
    u = np.full((6, 3), 4.0)
    assert move(u, z * 0, z, 1.0) > 1
    np.testing.assert_allclose(u, 4.0)


def test_heated_motion():
    from lpbf.meltflow import simulate

    args = (285, 0.96, 110)
    with pytest.raises(ValueError):
        simulate(*args, moving=True)
    row, data = simulate(*args, geometric=True, constrained=True, moving=True)
    assert abs(row["thermal_residual"]) < 1e-10
    assert row["volume_drift_m2"] < 1e-17
    assert row["max_displacement_um"] > 0
    assert "relative_depth_um" not in row
    assert np.ptp(data["height_m"]) > 0
