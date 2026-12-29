import numpy as np
import pytest

from lpbf.optics3d import bundle, corners, intersect


def test_flat_and_groove_both_directions():
    beam = np.array([[1.0, 2.0]])
    for z, b in [
        (np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]), beam),
        (np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]]), beam.T),
    ]:
        captured, out, rest = bundle(z, b, 0.3, 32, 3)
        np.testing.assert_allclose(captured.ravel(), [0.72, 0.81])
        assert out == pytest.approx(3 * 0.7**2)
        assert rest == 0
        assert bundle(z, b, 0.3, 1)[2] == pytest.approx(2.1)
        np.testing.assert_allclose(bundle(z * 0, b, 0.3)[0], 0.3 * b)


def test_diagonal_symmetry_and_entry_root():
    assert intersect(2.0, -3.0, 1.0, 0.0, 3.0) == pytest.approx(2)
    z = corners(np.random.default_rng(5).normal(size=(6, 7)))
    beam = np.ones((6, 7))
    a, out, rest = bundle(z, beam, 0.3, 32, 2)
    b = bundle(z.T, beam.T, 0.3, 32, 2)[0]
    np.testing.assert_allclose(a, b.T, atol=1e-12)
    assert a.sum() + out + rest == pytest.approx(42.0)
