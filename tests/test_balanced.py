"""Independent analytical and numerical checks of the reduced source."""

import numpy as np
import pytest
from scipy.integrate import quad

from lpbf.analytical import eagar_tsai
from lpbf.balanced import HeatKernel, ReducedSettings, solve
from lpbf.flow.settings import Scan


def gaussian(lag, y, z):
    return eagar_tsai(
        -lag,
        y,
        z,
        power_W=100.0,
        speed_m_s=0.96,
        radius_m=33.5e-6,
        absorptivity=1.0,
        k_W_mK=25.0,
        rho_kg_m3=1.0e4,
        cp_J_kgK=500.0,
        initial_K=0.0,
    )


@pytest.mark.parametrize("y,z", [(0.0, 0.0), (20.0e-6, 30.0e-6)])
def test_zero_length_limit_matches_independent_quadrature(y, z):
    lag = np.array([0.0, 35.0, 250.0, 600.0]) * 1.0e-6
    actual = (
        HeatKernel(lag, 0.96, 33.5e-6, 5.0e-6, 48).response(y, z, 0.0, 1.0)
        * 100
        / 5.0e6
    )
    expected = [gaussian(x, y, z) for x in lag]
    np.testing.assert_allclose(actual, expected, atol=2.0e-4, rtol=1.0e-10)


def test_uniform_segment_matches_image_source_integral():
    lag, y, z, length = 65.0e-6, 23.0e-6, 35.0e-6, 80.0e-6
    # Average pairs of equal-weight images at +s and -s.
    reference = quad(
        lambda f: (
            0.5
            * (gaussian(lag, y, abs(z - f * length)) + gaussian(lag, y, z + f * length))
        ),
        0.0,
        1.0,
        points=[z / length],
        epsabs=1.0e-5,
    )[0]
    value = (
        HeatKernel(lag, 0.96, 33.5e-6, 5.0e-6, 96).response(y, z, length, 0.0)[0]
        * 100
        / 5.0e6
    )
    assert value == pytest.approx(reference, abs=1.0e-5)


@pytest.mark.parametrize(
    "scan",
    [
        Scan(285.0, 0.96, 49.0),
        Scan(285.0, 0.96, 67.0),
        Scan(179.2, 0.8, 170.0, "IN625"),
        Scan(200.0, 0.8, 95.0, "Ti64"),
    ],
)
def test_dimensions_stable_with_double_gauss_order_and_stations(scan):
    coarse = solve(scan)
    fine = solve(scan, ReducedSettings(order=96, stations=321))
    for key in ("depth_um", "width_um"):
        assert coarse[key] == pytest.approx(fine[key], abs=0.5)
    assert 0 < coarse["coupling"] <= 1
    assert coarse["absorbed_W"] == pytest.approx(scan.power_W * coarse["coupling"])


def test_no_fusion_and_invalid_parameters():
    cold = solve(Scan(1.0, 1.0, 100.0))
    assert "no_melt" in cold["warnings"]
    assert cold["width_um"] == cold["depth_um"] == 0.0
    for changes in (
        {"order": -3},
        {"conductivity": 0.0},
        {"depth_fraction": np.nan},
        {"capture": 1.2},
    ):
        with pytest.raises(ValueError):
            ReducedSettings(**changes)
