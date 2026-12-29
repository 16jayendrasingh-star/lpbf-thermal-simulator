import numpy as np
import pytest

from lpbf.confined import constrain, predictor, transfer
from lpbf.track3d import RHO, TL, TS


@pytest.mark.parametrize(
    "amplitude", [-0.35, 0.0, 0.35], ids=["crest", "flat", "depression"]
)
def test_capillary_relaxation(amplitude):
    # The surface datum and the graph both use downward-positive z.
    z, y, x = np.mgrid[:12, :24, :24]
    depth = 4.5 + amplitude * np.exp(-((x[0] - 11.5) ** 2 + (y[0] - 11.5) ** 2) / 12)
    a = np.clip(z + 1 - depth, 0, 1)
    liquid = (a > 0) & (z < 10) & (x > 0) & (x < 23) & (y > 0) & (y < 23)
    temp = np.where(liquid, 1800.0, 298.0)
    p = predictor(
        a,
        temp,
        np.zeros_like(temp),
        depth,
        np.zeros((3, *a.shape)),
        TS,
        TL,
        1e-5,
        1e-7,
        RHO,
    )
    assert constrain(p, a, temp, TS) < 1e-9
    b, e, _, _ = transfer(a, a.copy(), p, 0.01)
    after = 12 - b.sum(axis=0)
    assert b.sum() == pytest.approx(a.sum(), abs=1e-10)
    np.testing.assert_allclose(b, e, atol=1e-14)
    if amplitude:
        assert p[0, 3, 11, 11] * amplitude < 0
        assert np.std(after) < np.std(depth)
    else:
        assert not np.any(p)
        np.testing.assert_array_equal(after, depth)
