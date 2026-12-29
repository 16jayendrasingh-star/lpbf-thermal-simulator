"""V4 single-layer IN718 scans with liquid projection and reduced vapor feedback."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from ..confined import constrain, predictor, transfer
from . import gas, mesh
from .diagnostics import Sections, geometry, translate
from .light import illuminate
from .material import LIMIT, RHO, T0, TL, TS, table


@dataclass(frozen=True)
class Settings:
    h_um: float = 10.0
    step_us: float = 0.2
    pad_um: float = 60.0
    span_um: float = 160.0
    cool_us: float = 16.0
    samples: int = 2
    angle_deg: float = 0.0
    solid_absorption: float = 0.385
    liquid_absorption: float = 0.34
    liquid_k: float = 1.0
    vapor_feedback: bool = True
    gas_limit: float = 0.5
    window_um: float = 0.0
    sections: bool = False
    viscosity_scale: float = 1.0
    tension_scale: float = 1.0
    capture_slope: float = 0.0
    gas_layer_um: float = 300.0
    wind_m_s: float = 2.3
    adaptive: bool = False
    local_flow: bool = True
    tracks: int = 1
    hatch_um: float = 90.0
    dwell_us: float = 40.0

    def __post_init__(self):
        if not all(
            type(i) is int and 1 <= i <= 4 for i in (self.samples, self.tracks)
        ) or not all(
            isinstance(i, bool)
            for i in (
                self.vapor_feedback,
                self.adaptive,
                self.local_flow,
                self.sections,
            )
        ):
            raise ValueError("Invalid track, ray or flow selection")
        if not (
            4 <= self.h_um <= 16
            and 0 < self.step_us <= 2
            and 0 <= self.pad_um <= 160
            and 4 * self.h_um <= self.span_um <= 640
            and 0 <= self.cool_us <= 500
            and abs(self.angle_deg) <= 20
            and 0 < self.solid_absorption <= 1
            and 0 < self.liquid_absorption <= 1
            and 0.5 <= self.liquid_k <= 2
            and (self.gas_limit == 0 or 0.1 <= self.gas_limit <= 1.0)
            and (
                self.window_um == 0
                or (
                    self.tracks == 1
                    and not self.adaptive
                    and 80 <= self.window_um < self.span_um
                )
            )
            and 0.5 <= self.viscosity_scale <= 2
            and 0.5 <= self.tension_scale <= 1.5
            and abs(self.capture_slope) <= 0.00005
            and 50 <= self.gas_layer_um <= 1000
            and abs(self.wind_m_s) <= 20
            and 0 < self.hatch_um <= 250
            and 0 <= self.dwell_us <= 500
        ):
            raise ValueError("Invalid V4 settings")

    def geometry(self, power, speed, diameter):
        if not (
            0 < power <= 1000
            and 0.05 <= speed <= 5
            and 4 * self.h_um <= diameter <= 150
        ):
            raise ValueError("Invalid or unresolved laser input")
        air = round(220 / self.h_um)
        shape = (
            air + round((260 + self.pad_um) / self.h_um),
            2
            * round(
                (160 + self.pad_um + 0.5 * (self.tracks - 1) * self.hatch_um)
                / self.h_um
            ),
            2
            * round(
                (120 + self.pad_um + (self.window_um or self.span_um) / 2) / self.h_um
            ),
        )
        end_us = (
            self.span_um / speed * self.tracks
            + self.dwell_us * (self.tracks - 1)
            + self.cool_us
        )
        # Bound the explicit thermal step using the largest table diffusivity.
        limit_us = min(
            self.step_us,
            0.09 * (self.h_um * 1e-6) ** 2 / (8e-6 * max(1.0, self.liquid_k)) * 1e6,
        )
        if np.prod(shape) > 3_000_000 or end_us / limit_us > 20000:
            raise ValueError("Run exceeds resource limits")
        return shape, air, limit_us * 1e-6

    def schedule(self, speed):
        for i in range(self.tracks):
            y = (i - (self.tracks - 1) / 2) * self.hatch_um * 1e-6
            yield i, y, True, self.span_um * 1e-6 / speed
            idle = self.cool_us if i == self.tracks - 1 else self.dwell_us
            if idle > 0:
                yield i, y, False, idle * 1e-6


@njit(cache=True)
def active_box(m, t, air):
    """Include every cut column, every mobile face and a predictor halo."""
    nz, ny, nx = m.shape
    y0, y1, x0, x1 = ny, -1, nx, -1
    for z in range(nz):
        for j in range(ny):
            for i in range(nx):
                if (
                    t[z, j, i] > TS
                    or (z == air and m[z, j, i] != 1.0)
                    or (z == air - 1 and m[z, j, i] > 0.0)
                ):
                    y0, y1 = min(y0, j), max(y1, j)
                    x0, x1 = min(x0, i), max(x1, i)
    if x1 < 0:
        return 0, 0, 0, 0
    return max(0, y0 - 2), min(ny, y1 + 3), max(0, x0 - 2), min(nx, x1 + 3)


def motion(m, e, t, pressure, depth, v, h, dt, air, local, settings):
    """The inactive exterior has no motion. Project on a smaller array when possible."""
    region = np.s_[:, :, :]
    if local:
        lo, hi, left, right = active_box(m, t, air)
        if hi == 0:
            v.fill(0.0)
            return v, 0.0, 0.0, 0.0, 0.0
        region = np.s_[:, lo:hi, left:right]
    a = np.ascontiguousarray(m[region])
    temp = np.ascontiguousarray(t[region])
    extent = region[1:]
    face = (slice(None), *region)
    predicted = predictor(
        a,
        temp,
        np.ascontiguousarray(pressure[region]),
        np.ascontiguousarray(depth[extent]),
        np.ascontiguousarray(v[face]),
        TS,
        TL,
        h,
        dt,
        RHO,
        False,
        1.82,
        -3.7e-4 * settings.tension_scale,
        0.196e-3 * settings.viscosity_scale,
        5848.0,
    )
    residual = constrain(predicted, a, temp, TS)
    a1, e1, cfl, umax = transfer(a, np.ascontiguousarray(e[region]), predicted, dt / h)
    m[region], e[region] = a1, e1
    if local:
        updated = v
        updated.fill(0.0)
        updated[face] = predicted
    else:
        updated = predicted
    return updated, cfl, umax, residual * dt / h, a.size / m.size


def heat(m, e, vapor, depth, flux, h, dt, properties, level, settings):
    t, k = mesh.fields(m, e, properties)
    mesh.conduct(e, m, t, k, level, dt, h)
    result = mesh.boundary(
        m, e, depth, vapor, settings.gas_layer_um * 1e-6, flux, dt, h, properties
    )
    if settings.adaptive:
        mesh.restrict(e, level)
    return result


def simulate(power, speed, diameter, *, observer=None, **options):
    """Return physical diagnostics and projected solidus geometry for one scan plan.

    Observer signature: (time_s, dt_s, track, spot_yx_m or None, metal,
    post_heat_K, projected_faces_m_s, flux_fraction, refinement_level).
    """
    settings = Settings(**options)
    shape, air, ceiling = settings.geometry(power, speed, diameter)
    nz, ny, nx = shape
    h = settings.h_um * 1e-6
    material = table(settings.liquid_k)
    scale = RHO * h**3
    m = np.zeros(shape)
    m[air:] = 1.0
    initial = m.sum()
    e = np.zeros_like(m)
    v = np.zeros((3, *shape))
    vapor = np.zeros((4, ny, nx))
    exhaust = np.zeros(4)
    level = np.ones((ny, nx), dtype=np.int8)
    skin = np.full((ny, nx), T0)
    peak = np.full((nz, ny), T0)
    upstream = peak.copy()
    centre = peak.copy()
    time = removed = lost = radiation = absorbed = escape = unresolved = missed = 0.0
    vmax = div = cfl = lowering = gas_peak = box = refined = above = 0.0
    maximum = wall = T0
    steps = retries = 0
    gas_travel = central = 0.0
    previous_level = None
    regrids = 0
    dt = ceiling
    passes = []
    n_gas = 0
    impulse = np.zeros(2)
    absolute = np.zeros(2)
    discarded = net_out = 0.0
    shift = 0
    start = (
        round((settings.span_um - settings.window_um) / (2 * settings.h_um))
        if settings.window_um
        else 0
    )
    sections = Sections(shape, air, settings) if settings.sections else None
    above_energy = 0.0
    for track, y, on, duration in settings.schedule(speed):
        phase_start = time
        phase_end = phase_start + duration
        before = absorbed
        hot_start = skin.max()
        if on and sections:
            entry = skin[
                round(ny / 2 - 0.5 + y / h),
                round(
                    nx / 2
                    - 0.5
                    + start
                    - shift
                    - (-1) ** track * settings.span_um * 0.5 / settings.h_um
                ),
            ]
        while time < phase_end:
            if steps + retries >= 50000:
                raise ArithmeticError("Too many steps")
            dt = min(dt, phase_end - time)
            if start and on:
                target = min(2 * start, int((time - phase_start) * speed / h))
                if target > shift:
                    dm_out, de_out, vent = translate(
                        m, e, v, vapor, skin, air, target - shift
                    )
                    net_out += dm_out
                    discarded += de_out
                    exhaust += vent
                    shift = target
            index = nx // 2 + start - shift
            depth = nz - m.sum(axis=0)
            if depth.min() < 2 or depth.max() > nz - 3:
                raise ArithmeticError("Surface outside computational domain")
            x = (
                (time - phase_start + 0.5 * dt - 0.5 * duration) * speed * (-1) ** track
                if on
                else 0.0
            )
            x += (start - shift) * h
            spot = (y, x) if on else None
            if settings.adaptive:
                level = mesh.mark(
                    m, e, air, h, y, x, diameter * 1e-6 if on else 0.0, 1.2e5
                )
            if on:
                flux, out, rest, miss = illuminate(
                    depth, skin, h, diameter * 1e-6, spot, air, settings
                )
            else:
                flux = np.zeros_like(depth)
                out = rest = miss = 0.0
            trial = m.copy()
            energy = e.copy()
            if settings.adaptive:
                mesh.restrict(energy, level)
            try:
                recoil, emission, inc, dm, de, rad = heat(
                    trial,
                    energy,
                    vapor,
                    depth,
                    flux * (power * dt / scale),
                    h,
                    dt,
                    material,
                    level,
                    settings,
                )
                temp, _ = mesh.fields(trial, energy, material)
                if settings.adaptive and np.any((level == 2) & (temp.max(axis=0) > TS)):
                    raise ArithmeticError("Melt reached a coarse cell")
                post = (
                    trial.copy()
                    if observer is not None or sections
                    else trial[:, :, max(0, index - 1) : index + 1].copy()
                )
                new, courant, fast, error, share = motion(
                    trial,
                    energy,
                    temp,
                    recoil,
                    depth,
                    v,
                    h,
                    dt,
                    air,
                    settings.local_flow,
                    settings,
                )
            except ArithmeticError:
                if dt <= 1e-10:
                    raise
                dt *= 0.5
                retries += 1
                continue
            if settings.adaptive:
                if previous_level is not None and np.any(level != previous_level):
                    regrids += 1
                previous_level = level
            if settings.vapor_feedback:
                layer = settings.gas_layer_um * 1e-6
                vent, distance, pmax, n, delta, total = gas.advance(
                    vapor,
                    emission,
                    depth,
                    dt,
                    settings.wind_m_s,
                    h,
                    layer,
                    settings.gas_limit,
                )
                impulse += delta
                absolute += total
                gas_peak = max(gas_peak, pmax)
                n_gas += n
                exhaust += vent
                gas_travel = max(gas_travel, distance)
            else:
                exhaust[:2] += emission[:2].sum(axis=(1, 2))
            # Sample the accepted post-heat state at the same operator split
            # as the archived comparisons. Emitted mass is excluded.
            if observer is not None:
                observer(time, dt, track, spot, post, temp, new, flux, level)
            if sections:
                sections.update(post, temp, index)
            if observer is not None or sections:
                post = post[:, :, max(0, index - 1) : index + 1]
            if 0 < index < nx:
                a = np.where(post[:, :, 1] >= 0.5, temp[:, :, index], T0)
                b = np.where(post[:, :, 0] >= 0.5, temp[:, :, index - 1], T0)
                peak = np.maximum(peak, a)
                upstream = np.maximum(upstream, b)
                centre = np.maximum(centre, (a + b) * 0.5)
            above_energy += dt * flux[skin > LIMIT].sum()
            maximum = max(maximum, float(temp.max()))
            wall = max(
                wall,
                *(
                    float(side.max())
                    for side in (
                        temp[0],
                        temp[-1],
                        temp[:, 0],
                        temp[:, -1],
                        temp[:, :, 0] if not start else temp[:, :, -1],
                        temp[:, :, -1],
                    )
                ),
            )
            above += dt * np.count_nonzero(temp > LIMIT)
            m, e, v = trial, energy, new
            skin = mesh.surface(m, e, material)
            box += share
            refined += np.mean(level == 1)
            vmax = max(vmax, fast)
            div = max(div, error)
            cfl = max(cfl, courant)
            lowering = max(lowering, (depth.max() - air) * settings.h_um)
            removed += dm
            lost += de
            radiation += rad
            if on:
                overlap = min(time + dt, phase_start + 0.8 * duration) - max(
                    time, phase_start + 0.2 * duration
                )
                central += inc * max(0.0, overlap) / dt
            absorbed += inc
            escape += out * dt * power
            unresolved += rest * dt * power
            missed += miss * dt * power
            steps += 1
            time += dt
            if phase_end - time < 1e-16:
                time = phase_end
            dt = min(ceiling, dt * min(1.2, 0.45 / max(0.01, courant)))
        if on:
            passes.append(
                {
                    "start_us": phase_start * 1e6,
                    "skin_start_K": float(hot_start),
                    **({"entry_K": float(entry)} if sections else {}),
                    "y_um": y * 1e6,
                    "coupling": (absorbed - before) * scale / (power * duration),
                }
            )
        if sections and (
            not on
            or (settings.cool_us if track == settings.tracks - 1 else settings.dwell_us)
            == 0
        ):
            passes[-1]["section"] = sections.finish()
    laser_J = settings.tracks * power * settings.span_um * 1e-6 / speed
    gas_total = (exhaust + vapor.sum(axis=(1, 2))) * h**2
    residuals = {
        "mass_residual": float((m.sum() + removed + net_out - initial) / initial),
        "thermal_residual": float(
            (e.sum() + discarded + radiation + lost - absorbed) / absorbed
        ),
        "optical_residual": float(
            (absorbed * scale + escape + unresolved + missed) / laser_J - 1
        ),
        "gas_mass_residual": float(
            (gas_total[0] - removed * scale) / (initial * scale)
        ),
        "gas_energy_residual": float((gas_total[1] - lost * scale) / laser_J),
        "gas_impulse_residual": float(
            np.max(
                np.abs(gas_total[2:] - impulse * h**2)
                / np.maximum(absolute * h**2, 1.0e-24)
            )
        ),
        "div_dt": float(div),
    }
    if not all(abs(x) < 1e-8 for x in residuals.values()):
        raise ArithmeticError("Failed volume, heat, gas or optical balance")
    warnings = [
        "single_valued_surface",
        "reduced_vapor" if settings.vapor_feedback else "vapor_escapes",
    ]
    if start:
        warnings.append("open_trailing_boundary")
    if gas_travel > 1 + 1.0e-10:
        warnings.append("unresolved_gas_travel")
    if gas_peak > 101325.0:
        warnings.append("high_vapor_pressure")
    if maximum > LIMIT:
        warnings.append("properties_extrapolated")
    if wall - T0 > 0.01 * (maximum - T0):
        warnings.append("boundary_heating")
    if unresolved / laser_J > 1e-4:
        warnings.append("bounce_limit")
    if missed / laser_J > 1e-4:
        warnings.append("beam_missed")
    return {
        **residuals,
        "steps": steps,
        **(sections.report() if sections else {}),
        "window_shifts": shift,
        "exported_heat_J": float(discarded * scale),
        "gas_steps": n_gas,
        "hot_skin_absorbed_fraction": float(above_energy * power / (absorbed * scale)),
        "rejected": retries,
        "passes": passes,
        "interpolated": geometry(peak, air, settings.h_um),
        "upstream": geometry(upstream, air, settings.h_um),
        "midpoint": geometry(centre, air, settings.h_um),
        "peak_K": maximum,
        "boundary_K": wall,
        "extrapolated_m3_s": float(above * h**3),
        "max_displacement_um": float(lowering),
        "max_component_m_s": vmax,
        "cfl": cfl,
        "gas_peak_Pa": gas_peak,
        "max_gas_travel_cells": float(gas_travel),
        "vapor_in_domain_kg": float(vapor[0].sum() * h**2),
        "mass_loss_kg": removed * scale,
        "vapor_J": lost * scale,
        "radiation_J": radiation * scale,
        "absorbed_J": absorbed * scale,
        "coupling": absorbed * scale / laser_J,
        "central_coupling": central * scale / (0.6 * laser_J),
        "escaped": escape / laser_J,
        "unresolved": unresolved / laser_J,
        "missed": missed / laser_J,
        "mean_flow_fraction": float(box / steps),
        "mean_fine_fraction": float(refined / steps),
        "regrids": regrids,
        "warnings": warnings,
    }
