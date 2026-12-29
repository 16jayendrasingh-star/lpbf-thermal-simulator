"""Experimental V4 carrier flow with recoating, geometric or device transport.

This branch uses single-hit optics and a nominal porous layer. It is separate
from the height-based, multiple-reflection comparison.
"""

import numpy as np

from .flow3d import Grid
from .plic import GeometricGrid, cavities
from .resident import DeviceGrid
from .track3d import LV, RHO, T0, TS, evaporation, forcing, properties


def recoat(metal, top, cells, packing):
    """Cold, zero-reference-enthalpy metal fills a fraction of unoccupied volume."""
    if not (0 < packing <= 1 and 0 < cells < top <= len(metal)):
        raise ValueError("Invalid layer geometry")
    zone = metal[top - cells : top]
    feed = (1 - zone) * packing
    zone += feed
    return feed.sum()


def simulate(
    power,
    speed,
    diameter,
    *,
    h_um=12.0,
    span_um=60.0,
    step_us=0.2,
    layers=1,
    thickness_um=0.0,
    packing=0.58,
    dwell_us=10.0,
    geometric=False,
    xp=np,
):
    if not (
        type(layers) is int
        and 1 <= layers <= 5
        and 0 < power <= 500
        and 0.2 <= speed <= 3
        and 8 <= h_um <= 16
        and 4 * h_um <= diameter <= 150
        and 0 < span_um <= 320
        and 0.01 <= step_us <= 0.5
        and 0 <= dwell_us <= 300
        and 0 <= thickness_um <= 60
        and 0 < packing <= 1
        and (layers == 1 or thickness_um > 0)
    ):
        raise ValueError("Outside layered research limits")
    if geometric and xp is not np:
        raise ValueError("PLIC requires the CPU backend")
    cells = round(thickness_um / h_um)
    if abs(cells * h_um - thickness_um) > 1.0e-8:
        raise ValueError("Resolve the layer with whole cells")
    air = round(100 / h_um) + layers * cells
    shape = (
        air + round(240 / h_um),
        2 * round(180 / h_um),
        2 * round((160 + span_um / 2) / h_um),
    )
    nz, ny, nx = shape
    h = h_um * 1e-6
    ceiling = min(step_us * 1e-6, 0.09 * h * h / 8e-6)
    duration = span_um * 1.0e-6 / speed
    if layers * (duration + dwell_us * 1e-6) / ceiling > 10000:
        raise ValueError("Too many steps")
    backend = DeviceGrid if xp is not np else (GeometricGrid if geometric else Grid)
    grid = backend(shape, h, xp)
    H, T, K = map(xp.asarray, properties())
    m = xp.zeros(shape)
    m[air:] = 1
    initial = m.sum()
    e = xp.zeros_like(m)
    v = [xp.zeros_like(m) for _ in range(3)]
    x = (xp.arange(nx) + 0.5 - nx / 2) * h
    y = (xp.arange(ny) + 0.5 - ny / 2) * h
    scale = RHO * h**3
    added = lost = evap = absorbed = rad = 0.0
    max_cfl = 0.0
    steps = 0
    records = []
    previous = xp.zeros((nz, ny), dtype=bool)
    maximum = boundary = T0
    div = 0.0
    for layer in range(layers):
        top = air - layer * cells
        feed = recoat(m, top, cells, packing) if cells else 0.0
        added = added + feed
        entry = xp.interp(e / xp.maximum(m, 1.0e-14), H, T).max()
        hot = xp.zeros_like(previous)
        time = 0.0
        dt = ceiling
        end = duration + dwell_us * 1.0e-6
        while time < end:
            dt = min(dt, (duration if time < duration else end) - time)
            if steps >= 15000 or dt <= 0:
                raise ArithmeticError("Adaptive step budget exceeded")
            specific = e / xp.maximum(m, 1.0e-14)
            temp = xp.interp(specific, H, T)
            k = xp.interp(specific, H, K)
            if xp is not np:
                update = grid.conduction(m, k, temp)
            else:
                update = 0.0
                for d in range(3):
                    area = xp.minimum(m, grid.shift(m, d, -1))
                    flux = (
                        area
                        * 0.5
                        * (k + grid.shift(k, d, -1))
                        * (grid.shift(temp, d, -1) - temp)
                    )
                    update = update + grid.diff(flux, d)
            e = e + dt / (RHO * h * h) * update
            exposed = xp.minimum(m, xp.maximum(0.0, 1.0 - (xp.cumsum(m, axis=0) - m)))
            if time < duration:
                spot = (time + 0.5 * dt - 0.5 * duration) * speed * (-1) ** layer
                beam = xp.exp(
                    -8
                    * ((x[None, :] - spot) ** 2 + y[:, None] ** 2)
                    / (diameter * 1.0e-6) ** 2
                )
                source = power * 0.30 * dt / scale * exposed * (beam / beam.sum())
                absorbed = absorbed + source.sum()
                e += source
            specific = e / xp.maximum(m, 1.0e-14)
            t = xp.interp(specific, H, T)
            dm, recoil = evaporation(t, exposed, dt, h, xp)
            radiation = exposed * dt * 0.4 * 5.670374419e-8 * (t**4 - T0**4) / (RHO * h)
            sink = dm * (specific + LV)
            e = e - sink - radiation
            # Gather step viability reductions together, keeping the fields resident.
            bad = xp.stack(
                [(specific - H[-1]).max(), (dm - 0.25 * m).max(), -e.min()]
            ).max()
            if not float(bad) <= 1.0e-12:
                raise ArithmeticError("Unresolved thermal or evaporation step")
            m = m - dm
            lost = lost + sink.sum()
            evap = evap + dm.sum()
            rad = rad + radiation.sum()
            hot |= (m[:, :, nx // 2] >= 0.5) & (t[:, :, nx // 2] >= TS)
            maximum = xp.maximum(maximum, t.max())
            for edge in (t[0], t[-1], t[:, 0], t[:, -1], t[:, :, 0], t[:, :, -1]):
                boundary = xp.maximum(boundary, edge.max())
            force, drag = (
                forcing(grid, m, t, recoil) if xp is np else grid.forcing(m, t, recoil)
            )
            v = grid.momentum(v, force, 0.006 / RHO, dt, drag)
            div = xp.maximum(div, xp.abs(grid.divergence(v)).max() * dt)
            (m, e), courant = grid.transport([m, e], v, dt)
            max_cfl = max(max_cfl, courant)
            steps += 1
            time += dt
            if abs(time - duration) < 1.0e-16:
                time = duration
            if end - time < 1.0e-16:
                time = end
            dt = min(ceiling, dt * 0.45 / max(0.1, courant))
        records.append(
            {
                "added_kg": float(feed) * scale,
                "initial_peak_K": float(entry),
                "section_area_um2": float(hot.sum()) * h_um**2,
                "repeat_hot_area_um2": float((hot & previous).sum()) * h_um**2,
                "depth_from_layer_um": float(
                    xp.where(
                        hot, (xp.arange(nz)[:, None] + 1 - top + cells) * h_um, 0
                    ).max()
                ),
            }
        )
        previous |= hot
    residual = float((e.sum() + lost + rad - absorbed) / absorbed)
    mass = float((m.sum() + evap - initial - added) / (initial + added))
    optical = float(absorbed) * scale / (0.3 * power * duration * layers) - 1
    if not (
        max(abs(residual), abs(mass), abs(optical)) < 1.0e-8
        and float(div) < 1.0e-8
        and float(m.min()) >= -1.0e-10
        and float(m.max()) <= 1 + 1.0e-10
    ):
        raise ArithmeticError("Layered solver balance failure")
    flags = ["equal_density_carrier", "single_hit_optics"]
    if cells:
        flags.append("homogenized_feed")
    if float(maximum) > 2100:
        flags.append("properties_extrapolated")
    if float(boundary) - T0 > 0.01 * (float(maximum) - T0):
        flags.append("boundary_heating")
    return {
        "layers": records,
        "thermal_residual": residual,
        "mass_residual": mass,
        "optical_residual": optical,
        "steps": steps,
        "max_cfl": max_cfl,
        "div_dt": float(div),
        "peak_K": float(maximum),
        "absorbed_J": float(absorbed) * scale,
        "evaporated_kg": float(evap) * scale,
        "boundary_K": float(boundary),
        "warnings": flags,
        "transport": "PLIC" if geometric else "donor",
        "enclosed_cells": cavities(m if xp is np else m.get()),
    }
