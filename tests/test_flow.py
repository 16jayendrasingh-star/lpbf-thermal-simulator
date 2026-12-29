"""Checks independent of the NIST measurement outcomes."""

from dataclasses import replace

import numpy as np
import pytest

from lpbf.coupled.material import state
from lpbf.flow.light import deposit, illuminate, oblique
from lpbf.flow.materials import ALLOYS, ROOM, properties
from lpbf.flow.solver import FlowSettings, Scan, solve
from lpbf.flow.thermal import balance, boundary

SHORT = FlowSettings(h_um=10.0, span_um=40.0, cool_us=2.0, pad_um=0.0)
CENTRE = Scan(285.0, 0.96, 67.0)


@pytest.mark.parametrize("name", ALLOYS)
def test_melting_range_recoil_and_temperature_anchor(name):
    a = ALLOYS[name]
    table = properties(name)
    h, t, k = table
    assert t[0] == ROOM and h[0] == 0 and min(k) > 0
    assert np.all(np.diff(h) > 0) and np.all(np.diff(t) > 0)
    assert t[-4] == a.solidus and t[-3] == a.liquidus
    u = np.interp(a.boiling, t, h)
    # Choose the energy necessary to end at exactly the vaporization proxy.
    exposure = 1.0e-7
    dm = exposure * 101325.0 / np.sqrt(2 * np.pi * a.gas_constant * a.boiling)
    qrad = exposure * a.emissivity * 5.670374419e-8 * (a.boiling**4 - ROOM**4)
    q = u + dm * a.vapor_heat + qrad
    p, removed, lost, rad = balance(1.0, q, exposure, 0.0, table, a)
    assert p == pytest.approx(0.54 * 101325.0, rel=1.0e-9)
    assert removed == pytest.approx(dm, rel=1.0e-9)
    assert state((q - lost - rad) / (1.0 - removed), table)[0] == pytest.approx(
        a.boiling, abs=1.0e-7
    )
    assert lost == pytest.approx(dm * (a.vapor_heat + u), rel=1.0e-9)


def test_physical_film_is_independent_of_grid_and_cut_position():
    for h, cut in [(10.0, 1.0), (5.0, 1.0), (4.0, 0.5), (2.0, 0.2)]:
        m = np.ones((12, 1, 1))
        m[:2] = 0.0
        m[2] = cut
        e = np.zeros_like(m)
        depth = 12 - m.sum(axis=0)
        zero = np.zeros((1, 1))
        # 10 µm film receives 1000 J/kg. Zero exposure isolates the source.
        incident = 1000.0 * 10.0 / h
        _, inc, dm, de, rad = boundary(
            m,
            e,
            depth,
            zero,
            zero + incident,
            0.0,
            h * 1e-6,
            10.0 / h,
            properties("IN718"),
            CENTRE.material,
        )
        assert (inc, dm, de, rad) == pytest.approx((incident, 0.0, 0.0, 0.0))
        edges = m[:, 0, 0].cumsum() * h
        np.testing.assert_allclose(
            e[:, 0, 0].cumsum() * h, 1000.0 * np.minimum(edges, 10.0)
        )


def test_hit_weights_preserve_energy_and_first_moments():
    j, i = np.mgrid[:6, :8] + 0.5
    flux = np.zeros_like(i)
    p = deposit(flux, flux + 0.4, 3.8, 1.25, 0.7, 1.0, True)
    assert p == pytest.approx(0.28)
    assert flux.sum() == pytest.approx(p)
    assert ((flux * i).sum() / p, (flux * j).sum() / p) == pytest.approx((3.8, 1.25))
    for a in [0.1, 0.38, 0.82, 0.99, 1.0]:
        assert oblique(a, 1.0 - 1e-10) == pytest.approx(a)
        assert all(0 <= oblique(a, c) <= 1.0 for c in np.linspace(0.0, 1.0, 51))


@pytest.mark.parametrize("angle", [0.0, 8.0])
def test_beam_mirroring_and_total_on_deformed_surface(angle):
    y, x = np.mgrid[:30, :38]
    depth = 22.0 + 7.0 * np.exp(-((x - 18.5) ** 2 + (y - 14.5) ** 2) / 10.0)

    def beam(sign):
        return illuminate(
            depth,
            np.full_like(depth, 2000.0),
            (0.0, sign * 20e-6),
            22,
            CENTRE,
            replace(SHORT, angle_deg=sign * angle),
        )

    a, b = beam(1), beam(-1)
    np.testing.assert_allclose(a[0], b[0][:, ::-1], atol=1.0e-12)
    assert a[0].sum() + sum(a[1:]) == pytest.approx(1.0, abs=1.0e-12)


@pytest.mark.parametrize("name", ALLOYS)
def test_accepted_steps_conserve_alloy_budget(name):
    scan = replace(CENTRE, alloy=name)
    record = []

    def observe(time, dt, track, spot, m, temp, faces, flux, levels):
        assert temp.shape == m.shape == faces.shape[1:]
        assert np.min(m) >= 0 and np.max(m) <= 1.0
        record.append((time, dt, flux.sum() * scan.power_W * dt))

    row = solve(scan, SHORT, observer=observe)
    assert len(record) == row["steps"]
    assert sum(t[2] for t in record) == pytest.approx(row["absorbed_J"], rel=1.0e-12)
    assert sum(t[1] for t in record) == pytest.approx((40.0 / 0.96 + 2) * 1.0e-6)
    assert row["peak_K"] > scan.material.liquidus
    assert row["max_component_m_s"] > 0
    assert row["vapor_J"] > 0
    assert max(abs(x) for k, x in row.items() if k.endswith("_residual")) < 1e-10
    assert row["div_dt"] < 1.0e-9


def test_liquid_box_preserves_solution():
    a = solve(CENTRE, SHORT)
    b = solve(CENTRE, replace(SHORT, local_flow=False))
    assert a["mean_flow_fraction"] < 0.25
    assert a["interpolated"] == pytest.approx(b["interpolated"], abs=1e-6)
    assert a["coupling"] == pytest.approx(b["coupling"], abs=1.0e-8)


@pytest.mark.parametrize(
    "changes",
    [
        {"h_um": False},
        {"step_us": 1.0e-12},
        {"film_um": 0.0},
        {"plume_um": -1.0},
        {"wind_m_s": float("nan")},
        {"angular": 1},
        {"liquid_absorption": True},
    ],
)
def test_invalid_runs_rejected_before_allocation(changes):
    with pytest.raises(ValueError):
        solve(CENTRE, replace(SHORT, **changes))


def test_interface_pressure_restriction_conserves_integral():
    from lpbf.flow.thermal import average_pressure

    p = np.zeros((14, 15))
    p[0:2, 2:6] = 2.0
    p[4, 3] = 100.0
    p[9, 11] = 7.0
    result = average_pressure(p, 2.0)
    assert result.sum() == pytest.approx(p.sum(), abs=1.0e-12)
    assert np.all(result[p == 0.0] == 0.0)
    assert 0.0 < result[4, 3] < 100.0


def test_only_transverse_wetted_liquid_faces_are_enhanced():
    from lpbf.flow.thermal import diffuse

    m = np.ones((3, 3, 3))
    t = np.full_like(m, 2000.0)
    t[1, 1, 1] += 100.0
    m[1, 0, 1] = 0.4
    e = np.zeros_like(m)
    a = CENTRE.material
    diffuse(e, m, t, np.ones_like(m), np.ones((3, 3), np.int8), a.rho, 1.0, a, 3.0)
    assert e.sum() == pytest.approx(0.0, abs=1.0e-12)
    assert e[1, 0, 1] == pytest.approx(120.0)
    assert e[1, 2, 1] == pytest.approx(300.0)
    assert e[2, 1, 1] == e[1, 1, 0] == pytest.approx(100.0)
    assert e[1, 1, 1] == pytest.approx(-820.0)
    t -= 1000.0
    e.fill(0.0)
    diffuse(e, m, t, np.ones_like(m), np.ones((3, 3), np.int8), a.rho, 1.0, a, 3.0)
    assert e[1, 2, 1] == pytest.approx(100.0)
