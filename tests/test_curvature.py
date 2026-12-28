"""Check the surface force independently of the time integrator."""

import numpy as np
import pytest

from lpbf.meltflow import deform, graph_curvature


def test_variation_of_surface_energy():
    # Finite-difference the total arc length instead of evaluating slope ratios.
    h = 4e-6
    z = 1e-6 * np.array([0.0, -40.0, 20.0, 60.0, 5.0, 0.0])
    for j in range(1, len(z) - 1):
        step = np.zeros_like(z)
        step[j] = h * 1e-5
        lengths = [np.hypot(h, np.diff(z + sign * step)).sum() for sign in (1, -1)]
        force = -(lengths[0] - lengths[1]) / (2 * step[j] * h)
        assert graph_curvature(*z[j - 1 : j + 2], h) == pytest.approx(
            force, rel=2e-6, abs=1e-3
        )


def test_circular_arc_and_steep_limit():
    radius = 50e-6
    errors = []
    for h in (10e-6, 5e-6, 2.5e-6):
        z = np.sqrt(radius**2 - np.array([15e-6 - h, 15e-6, 15e-6 + h]) ** 2)
        errors.append(abs(graph_curvature(*z, h) + 1 / radius))
        assert abs(graph_curvature(0.0, 100 * h, 0.0, h)) <= 2 / h
    assert errors[0] > 3 * errors[1] > 9 * errors[2]
    assert graph_curvature(1.0, 2.0, 3.0, 0.1) == 0


def test_symmetric_cavity_relaxes_without_area_loss():
    height = np.array([0.0, 0.0, 1.0, 4.0, 1.0, 0.0, 0.0]) * 1e-6
    before = height.copy()
    velocity = np.zeros_like(height)
    deform(height, velocity, np.full(6, 1700.0), 5e-6, 4e-8, 30e-6, True)
    assert height[3] < before[3]
    assert height.sum() == pytest.approx(before.sum(), abs=1e-18)
    np.testing.assert_allclose(height, height[::-1], atol=1e-18)


def test_liquid_limit_matches_independent_constrained_minimum():
    from scipy.optimize import minimize

    from lpbf.meltflow import project_pool

    trial = np.array([0.0, 1.0, 4.0, -5.0, 2.0, 0.0])
    velocity = trial.copy()
    height = np.zeros_like(trial)
    floor = np.array([0.0, 0.2, 0.5, 0.8, 0.9, 0.0])
    contacts = project_pool(height, velocity, 1, 5, floor, 1.0)
    ref = minimize(
        lambda u: np.sum((u - trial[1:-1]) ** 2),
        np.zeros(4),
        bounds=[(None, x) for x in floor[1:-1]],
        constraints={"type": "eq", "fun": np.sum},
        method="SLSQP",
    )
    assert ref.success and contacts > 0
    np.testing.assert_allclose(velocity[1:-1], ref.x, atol=1e-6)
    assert height.sum() == pytest.approx(0.0)
    assert np.all(height <= floor)


def test_pinned_divider_prevents_mass_transfer():
    skin = np.array([1800.0, 3200.0, 1800.0, 300.0, 300.0, 1700.0, 1700.0, 1700.0])
    z = np.zeros(9)
    deform(z, np.zeros(9), skin, 5e-6, 4e-8, 30e-6, True, np.full_like(z, 1e-6))
    assert z[1:4].sum() == pytest.approx(0, abs=1e-18)
    np.testing.assert_array_equal(z[4:], 0.0)


def test_saved_comparison_keeps_physics_failures_visible():
    from lpbf.curvature_view import compare

    df = compare()
    assert len(df) == 7
    assert df["Finite slope status"].str.contains("displacement_exceeds_domain").all()
    assert df["Melt limit status"].str.contains("melt_limit_active").all()
    assert not df["Melt limit status"].str.contains("displacement_exceeds_domain").any()
