"""Manufactured checks of the opt-in V4 metal, radiation, gas and beam models."""

import numpy as np
import pytest

from lpbf.coupled import gas, light, mesh
from lpbf.coupled import material as mat
from lpbf.coupled.solver import Settings
from lpbf.optics3d import bundle, corners, gaussian_weights


def test_thermal_table_inverse_and_latent_energy():
    table = mat.table()
    h, t, k = table
    assert h[0] == 0
    assert np.all(np.diff(h) > 0) and np.all(np.diff(t) > 0)
    for energy, temp, conduct in zip(*table, strict=True):
        assert mat.state(energy, table) == pytest.approx((temp, conduct))
    solid = np.where(t == mat.TS)[0][0]
    liquid = solid + 1
    sensible = 0.5 * (652 + 778) * (mat.TL - mat.TS)
    assert h[liquid] - h[solid] == pytest.approx(mat.FUSION + sensible)
    assert mat.state((h[solid] + h[liquid]) / 2, table)[0] == pytest.approx(
        (mat.TS + mat.TL) / 2
    )
    assert k[solid] == pytest.approx(5.884 + 0.01654 * mat.TS)
    assert k[liquid] == pytest.approx(4.952 + 0.0136 * mat.TL)
    assert k[-1] == k[-2]


def test_only_liquid_conductivity_changes():
    first = mat.table()
    second = mat.table(1.4)
    np.testing.assert_array_equal(first[:2], second[:2])
    np.testing.assert_allclose(
        second[2], first[2] * np.where(first[1] >= mat.TL, 1.4, 1.0)
    )
    with pytest.raises(ValueError):
        mat.table(np.nan)


@pytest.mark.parametrize("u", [-1.0, np.nan, np.inf, 1.0e9])
def test_invalid_specific_enthalpy(u):
    with pytest.raises(ArithmeticError):
        mat.state(u, mat.table())


def test_saturation_anchor_and_log_pressure_derivative():
    assert mat.saturation(mat.TV) == pytest.approx(101325)
    dt = 0.01
    slope = np.log(mat.saturation(mat.TV + dt) / mat.saturation(mat.TV - dt)) / (2 * dt)
    assert slope == pytest.approx(mat.VAPOR / mat.GAS_R / mat.TV**2, rel=1e-9)


def test_radiation_vanishes_at_room_temperature():
    assert mat.surface_balance(1.0, 0.0, 1.0e-6, 1.0, 0.0, mat.table()) == (
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    table = mat.table()
    energy = table[0][2]
    temp = table[1][2]
    result = mat.surface_balance(1.0, energy, 2.0e-6, 2.0, 0.0, table)
    q = mat.EMISSIVITY * mat.SIGMA * (temp**4 - mat.T0**4) * 4e-6
    assert result == pytest.approx([1.0, energy - q, 0.0, 0.0, 0.0, q])


@pytest.mark.parametrize("mass", [0.003, 0.25, 1.0])
def test_implicit_evaporation_conserves_specific_and_latent_heat(mass):
    props = mat.table()
    e = np.interp(3900.0, props[1], props[0]) * mass
    result = mat.surface_balance(mass, e, 2e-6, mass, 0.0, props)
    after, remaining, p, dm, de, rad = result
    assert after + dm == pytest.approx(mass)
    assert remaining + de + rad == pytest.approx(e)
    assert de == pytest.approx(dm * (mat.VAPOR + remaining / after))
    assert p > 0 and rad > 0 and dm > 0
    temperature = mat.state(remaining / after, props)[0]
    assert p == pytest.approx(0.54 * mat.saturation(temperature), rel=1e-9)
    blocked = mat.surface_balance(mass, e, 2e-6, mass, 1.0e9, props)
    assert blocked[2:5] == (0.0, 0.0, 0.0)
    assert blocked[1] > remaining


def test_unresolvable_surface_load_requests_smaller_step():
    with pytest.raises(ArithmeticError):
        mat.surface_balance(1.0, 1.0e8, 1.0e-7, 1.0, 0.0, mat.table())


def test_gas_injection_follows_outward_normal():
    j, i = np.mgrid[:5, :6]
    g = np.zeros((4, 5, 6))
    source = np.zeros((3, 5, 6))
    source[:, 2, 2] = [0.002, 0.5, 220.0]
    gas.inject(g, source, 2.0 * i - 3.0 * j, 1.0e-4)
    np.testing.assert_allclose(g.sum((1, 2)), [0.002, 0.5, 0.044, -0.066])


@pytest.mark.parametrize("wind", [-9.0, 3.0, 57.0])
def test_gas_translation_exact_first_moment_and_open_side(wind):
    fields = np.zeros((4, 3, 7))
    fields[:, 1, 3] = [0.1, 1.0, 0.0, 0.0]
    original = fields.sum((1, 2))
    # 0.3, -0.9 or +5.7 cell displacements.
    dt, layer = 1.0e-6, 3.0e-4
    vent, travel = gas.advect(fields, wind, dt, 1.0e-5, layer)
    np.testing.assert_allclose(vent + fields.sum((1, 2)), original)
    assert travel == pytest.approx(abs(wind) / 10)
    if wind == 57:
        assert not fields.any()
    else:
        assert fields[0].sum() == pytest.approx(
            0.1 * np.exp(-np.sqrt(mat.GAS_R * mat.TV) * dt / layer)
        )
        assert fields[0, 1] @ np.arange(7) / fields[0].sum() == pytest.approx(
            3 + wind / 10
        )
        np.testing.assert_allclose(fields[1], 10 * fields[0])


def test_converging_gas_parcels_share_impulse_and_energy():
    fields = np.zeros((4, 3, 7))
    layer = 3.0e-4
    inertia = 0.01 + 1.6 * layer
    fields[:, 1, 2] = [0.01, 1, 10 * inertia, 0.0]
    fields[:, 1, 4] = [0.01, 2, -10 * inertia, 0.0]
    before = fields.sum((1, 2))
    vent, _ = gas.advect(fields, 0.0, 1.0e-6, 1.0e-5, layer)
    np.testing.assert_allclose(fields.sum((1, 2)) + vent, before, atol=1.0e-15)
    assert abs(fields[2, 1, 3]) < 1.0e-15
    assert fields[1, 1, 3] == pytest.approx(150 * fields[0, 1, 3])


@pytest.mark.parametrize(
    ("skin", "expected"),
    [(mat.T0, 0.385), ((mat.TL + mat.TS) * 0.5, 0.3625), (3000.0, 0.34)],
)
def test_flat_tilted_beam_phase_and_normalization(skin, expected):
    z = np.full((32, 34), 22.0)
    flux, out, rest, miss = light.illuminate(
        z, np.full_like(z, skin), 1.0e-5, 67.0e-6, (0.0, 0.0), 22, Settings(angle_deg=8)
    )
    assert flux.sum() == pytest.approx(expected, abs=1.0e-11)
    assert flux.sum() + out + rest + miss == pytest.approx(1.0, abs=1.0e-13)
    assert rest == 0.0
    # Along the tilt the footprint broadens.
    assert flux.sum(axis=0).max() < flux.sum(axis=1).max()


def test_mirror_incidence_on_a_symmetric_cavity():
    j, i = np.mgrid[:30, :34]
    z = 22.0 + 7 * np.exp(-((i - 16.5) ** 2 + (j - 14.5) ** 2) / 10.0)

    def run(sign):
        return light.illuminate(
            z,
            np.full_like(z, 1800.0),
            1.0e-5,
            80.0e-6,
            (0.0, sign * 20.0e-6),
            22,
            Settings(angle_deg=sign * 8),
        )

    a, b = run(1), run(-1)
    np.testing.assert_allclose(a[0], b[0][:, ::-1], atol=1.0e-13)
    np.testing.assert_allclose(a[1:], b[1:], atol=1.0e-13)
    assert a[0].sum() > 0.34


@pytest.mark.parametrize("n", [1, 2, 4])
def test_normal_incidence_matches_original_3d_reflections(n):
    j, i = np.mgrid[:18, :22]
    z = 22.0 + 7.0 * np.exp(-((i - 10.5) ** 2 + (j - 8.5) ** 2) / 8.0)
    opts = Settings(samples=n, liquid_absorption=0.3, solid_absorption=0.3)
    flux, out, rest, miss = light.illuminate(
        z, np.full_like(z, 1600.0), 1e-5, 67e-6, (0.0, 0.0), 22, opts
    )
    w = tuple(gaussian_weights(s, 1.0e-5, 0.0, 67e-6, n) for s in z.shape)
    old, escaped, unresolved = bundle(corners(z), None, 0.3, 32, n, w)
    np.testing.assert_allclose(flux, old, atol=1.0e-12)
    assert (out, rest) == pytest.approx((escaped, unresolved), abs=1.0e-12)
    assert (flux.sum() + out + rest + miss) == pytest.approx(1.0, abs=1.0e-12)


def test_refinement_follows_beam_hot_and_displaced_columns():
    a = np.zeros((5, 32, 36))
    a[2:] = 1
    e = np.zeros_like(a)
    a[1, 3, 3] = 0.2
    e[4, 26, 7] = 1.5e5
    level = mesh.mark(a, e, 2, 1.0, 0.0, 8.0, 2.0, 1.2e5)
    for y, x in ((3, 3), (26, 7), (16, 26)):
        assert np.all(level[y - 2 : y + 3, x - 2 : x + 3] == 1)
    assert np.any(level == 2)
    assert np.all(level[::2, ::2].repeat(2, 0).repeat(2, 1) == level)
    with pytest.raises(ValueError):
        mesh.mark(a, e[:, :, :-1], 2, 1.0, 0.0, 0.0, 2.0, 1.0e5)


def test_coarsening_is_conservative_and_preserves_local_average():
    e = np.arange(32, dtype=float).reshape(2, 4, 4)
    before = e.copy()
    level = np.ones((4, 4), np.int8)
    level[:2, 2:] = 2
    mesh.restrict(e, level)
    np.testing.assert_array_equal(e.sum((1, 2)), before.sum((1, 2)))
    np.testing.assert_array_equal(e[:, :, :2], before[:, :, :2])
    assert np.all(e[:, :2, 2:] == np.array([4.5, 20.5])[:, None, None])
    once = e.copy()
    mesh.restrict(e, level)
    np.testing.assert_array_equal(e, once)


def test_shared_flux_across_one_coarse_and_two_fine_faces():
    t = np.full((1, 2, 4), 500.0)
    t[:, :, 2:] = 800.0
    level = np.ones((2, 4), np.int8)
    level[:, 2:] = 2
    e = np.zeros_like(t)
    mesh.conduct(e, np.ones_like(t), t, np.full_like(t, 30.0), level, mat.RHO, 1.0)
    np.testing.assert_allclose(e[0], [[0.0, 6000.0, -6000.0, 0.0]] * 2)
    mesh.restrict(e, level)
    np.testing.assert_allclose(e[0], [[0.0, 6000.0, -3000.0, -3000.0]] * 2)
    assert e.sum() == 0.0
