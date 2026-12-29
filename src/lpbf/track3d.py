"""Experimental IN718 laser pass. SI units internally, positive z down."""

import json
from pathlib import Path

import numpy as np

from .flow3d import Grid, split_cells, split_faces

RHO = 8190.0
TS, TL = 1533.15, 1609.15
LV = 6.465e6
T0 = 298.15


def properties():
    # Retain V3 solid data to 973 K. Blend to the high-temperature model
    # in Materials 16 (2023) 4221, table 2. Limit unsupported extrapolation.
    path = Path(__file__).with_name("in718.json")
    if not path.exists():
        path = Path(__file__).resolve().parents[2] / "configs/in718.json"
    c = json.loads(path.read_text())
    t = np.unique(np.r_[T0:6001:2, TS, TL, 973.15])
    knots = np.array(c["knots_C"]) + 273.15
    cp = np.interp(t, np.r_[knots, TS, TL], c["cp_J_kgK"] + [625, 725])
    k = np.interp(t, knots, c["k_W_mK"])
    blend = np.clip((t - 973.15) / (TS - 973.15), 0, 1)
    limit = np.minimum(t, 2100.0)
    k += blend * (0.5603 + 0.0294 * limit - 7e-6 * limit**2 - k)
    liquid = np.clip((t - TS) / (TL - TS), 0, 1)
    enthalpy = (
        np.r_[0.0, np.cumsum(np.diff(t) * (cp[1:] + cp[:-1]) / 2)] + 209000 * liquid
    )
    return enthalpy, t, k


def evaporation(t, area, dt, h, xp=np):
    """Return evaporated volume fraction and recoil from the same mass flux."""
    pressure = 101325 * xp.exp(LV * 0.0622 / 8.314462618 * (1 / 3000.0 - 1 / t))
    rate = pressure * xp.sqrt(0.0622 / (2 * np.pi * 8.314462618 * t))
    return area * dt * rate / (RHO * h), 0.54 * pressure


def forcing(grid, a, t, recoil):
    xp = grid.xp
    grad = [
        (grid.shift(a, i, -1) - grid.shift(a, i, 1)) / (2 * grid.h) for i in range(3)
    ]
    mag = xp.sqrt(sum(g * g for g in grad))
    normal = [g / xp.maximum(mag, 1.0) for g in grad]
    curvature = -sum(
        (grid.shift(n, i, -1) - grid.shift(n, i, 1)) / (2 * grid.h)
        for i, n in enumerate(normal)
    )
    tg = [(grid.shift(t, i, -1) - grid.shift(t, i, 1)) / (2 * grid.h) for i in range(3)]
    dot = sum(g * n for g, n in zip(tg, normal, strict=True))
    pressure = recoil + 1.8 * curvature
    force = []
    drag = []
    solid = a * xp.clip((TL - t) / (TL - TS), 0, 1)
    for i in range(3):
        traction = -3.7e-4 * (tg[i] - dot * normal[i]) * mag
        face = (
            (pressure + grid.shift(pressure, i, -1))
            * (grid.shift(a, i, -1) - a)
            / grid.h
        )
        force.append((face + traction + grid.shift(traction, i, -1)) / (2 * RHO))
        drag.append(1e8 * xp.maximum(solid, grid.shift(solid, i, -1)))
    return force, drag


def solve(
    power,
    speed,
    diameter,
    *,
    h_um=10.0,
    step_us=0.4,
    xp=np,
    span_um=160.0,
    cool_us=16.0,
    absorption=0.30,
    adaptive=False,
    pad_um=0.0,
    reflections=False,
    capture=None,
):
    """Short scan centred on x=0. Beam diameter in micrometres, speed in m/s."""
    if not all(
        np.isfinite(q) and q > 0
        for q in (power, speed, diameter, h_um, step_us, span_um, absorption)
    ) or not (
        0 <= cool_us <= 200
        and absorption <= 1
        and 4 <= h_um <= 20
        and diameter >= 4 * h_um
        and diameter <= 150
        and span_um <= 320
        and 0 <= pad_um <= 160
        and (not adaptive or h_um >= 8)
    ):
        raise ValueError("Invalid short-track parameters")
    h = h_um * 1e-6
    w = diameter * 0.5e-6
    air = round(60 / h_um)
    shape = (
        air + round(240 / h_um),
        2 * round((160 + pad_um) / h_um),
        2 * round((span_um / 2 + 120 + pad_um) / h_um),
    )
    nz, ny, nx = shape
    duration = span_um * 1e-6 / speed
    dtmax = min(step_us * 1e-6, 0.09 * h * h / 8e-6)
    if (duration + cool_us * 1e-6) / dtmax > 10000:
        raise ValueError("Track exceeds time budget")
    grid = Grid(shape, h, xp)
    H, T, K = map(xp.asarray, properties())
    a = xp.zeros(shape)
    a[air:] = 1.0
    initial = float(a.sum())
    energy = xp.zeros_like(a)
    v = [xp.zeros_like(a) for _ in range(3)]
    x = (xp.arange(nx) + 0.5 - nx / 2) * h
    y = (xp.arange(ny) + 0.5 - ny / 2) * h
    peak = xp.zeros((nz, ny))
    mass = absorbed = lost = radiated = 0.0
    div = cfl = umax = maximum = boundary = recession = 0.0
    if reflections:
        if xp is not np:
            raise ValueError("Reflections require the CPU backend")
        from .reflections import bundles
    escaped = trapped = 0.0
    time = 0.0
    dt = dtmax
    steps = 0
    end = duration + cool_us * 1e-6
    refined_at = None
    while time < end:
        if adaptive and refined_at is None and float(maximum) >= TS:
            refined_at = time * 1e6
            v = split_faces(grid, v)
            a = split_cells(a)
            energy = split_cells(energy)
            peak = split_cells(peak)
            air *= 2
            nz, ny, nx = a.shape
            h_um *= 0.5
            h *= 0.5
            initial *= 8
            mass = mass * 8
            absorbed = absorbed * 8
            lost = lost * 8
            radiated = radiated * 8
            grid = Grid(a.shape, h, xp)
            x = (xp.arange(nx) + 0.5 - nx / 2) * h
            y = (xp.arange(ny) + 0.5 - ny / 2) * h
            dtmax = min(step_us * 1e-6, 0.09 * h * h / 8e-6)
            dt = min(0.5 * dt, dtmax)
        dt = min(dt, end - time)
        if time < duration:
            dt = min(dt, duration - time)
        steps += 1
        if steps > 10000 or dt <= 0:
            raise ArithmeticError("Adaptive step limit")
        # Metal enthalpy per full cell divided by density, J/kg.
        specific = energy / xp.maximum(a, 1e-14)
        t = xp.interp(specific, H, T)
        k = xp.interp(specific, H, K)
        update = 0
        for i in range(3):
            near = xp.minimum(a, grid.shift(a, i, -1))
            f = near * 0.5 * (k + grid.shift(k, i, -1)) * (grid.shift(t, i, -1) - t)
            update = update + grid.diff(f, i)
        previous_energy = energy
        energy = energy + dt / (RHO * h * h) * update
        previous_budget = absorbed, escaped, trapped
        # Project one layer of metal onto the beam, including fractional cells.
        exposed = xp.minimum(a, xp.maximum(0.0, 1.0 - (xp.cumsum(a, axis=0) - a)))
        if time < duration:
            spot = (time + 0.5 * dt - duration / 2) * speed
            beam = xp.exp(-2 * ((x[None, :] - spot) ** 2 + y[:, None] ** 2) / w**2)
            if reflections:
                rays, out, rest = bundles(
                    nz - air - a.sum(axis=0), beam / beam.sum(), absorption
                )
                source = power * dt / (RHO * h**3) * exposed * rays
                escaped += out * dt / duration
                trapped += rest * dt / duration
            else:
                source = (
                    power * absorption * dt / (RHO * h**3) * exposed * beam / beam.sum()
                )
            energy += source
            absorbed = absorbed + source.sum()
        specific = energy / xp.maximum(a, 1e-14)
        t = xp.interp(specific, H, T)
        if reflections and float(specific.max()) > float(H[-1]) and dt > 1e-10:
            energy = previous_energy
            absorbed, escaped, trapped = previous_budget
            dt *= 0.5
            continue
        if float(specific.max()) > float(H[-1]) or float(specific.min()) < -1e-6:
            raise ArithmeticError("Thermal table exceeded")
        removed, recoil = evaporation(t, exposed, dt, h, xp)
        radiation = exposed * dt * 0.4 * 5.670374419e-8 * (t**4 - T0**4) / (RHO * h)
        if (
            reflections
            and dt > 1e-10
            and (
                float(xp.max(removed - 0.2 * a)) > 1e-12
                or float(recoil.max()) * dt**2 / (RHO * h * h) > 0.35
            )
        ):
            energy = previous_energy
            absorbed, escaped, trapped = previous_budget
            dt *= 0.5
            continue
        if float(xp.max(removed - 0.25 * a)) > 1e-12:
            raise ArithmeticError("Evaporation step too large")
        sink = removed * (specific + LV)
        if float((energy - sink - radiation).min()) < -1e-6:
            raise ArithmeticError("Cooling step too large")
        energy -= sink + radiation
        a -= removed
        mass += removed.sum()
        lost += sink.sum()
        radiated += radiation.sum()
        peak = xp.maximum(peak, xp.where(a[:, :, nx // 2] >= 0.5, t[:, :, nx // 2], T0))
        maximum = xp.maximum(maximum, t.max())
        wall = xp.maximum(t[:, 0, :].max(), t[-1].max())
        boundary = xp.maximum(boundary, xp.maximum(wall, t[:, :, 0].max()))
        force, drag = forcing(grid, a, t, recoil)
        v = grid.momentum(v, force, 0.006 / RHO, dt, drag)
        div = xp.maximum(div, xp.abs(grid.divergence(v)).max() * dt)
        if capture is not None and time + dt >= duration / 2 and not capture:
            # Pre-advection cell state at beam passage. Face velocities are
            # averaged for display. Keep the temperature and fraction paired.
            fields = {
                "temperature": t,
                "metal": a,
                "x": x * 1e6,
                "y": y * 1e6,
                "z": (xp.arange(nz) + 0.5 - air) * h_um,
                "time_us": xp.asarray((time + dt) * 1e6),
            }
            for i, key in enumerate(("vz", "vy", "vx")):
                minus = xp.roll(v[i], 1, axis=i)
                if i == 0:
                    minus[0] = 0
                fields[key] = 0.5 * (v[i] + minus)
            capture.update(
                {
                    k: np.asarray(field if xp is np else field.get(), dtype=np.float32)
                    for k, field in fields.items()
                }
            )
        (a, energy), courant = grid.transport([a, energy], v, dt)
        cfl = max(cfl, courant)
        umax = xp.maximum(umax, max(float(xp.abs(u).max()) for u in v))
        recession = xp.maximum(recession, (nz - air - a.sum(axis=0)).max() * h_um)
        time += dt
        if abs(time - duration) < 1e-16:
            time = duration
        dt = min(
            dtmax, dt * 0.55 / max(courant, 0.1), 1.2 * dt if reflections else dtmax
        )
    residual = float((energy.sum() + lost + radiated - absorbed) / absorbed)
    drift = float((a.sum() + mass - initial) / initial)
    if not (
        abs(residual) < 1e-8
        and abs(drift) < 1e-10
        and float(a.min()) >= -1e-9
        and float(a.max()) <= 1 + 1e-9
        and float(div) < 1e-8
    ):
        raise ArithmeticError("Conservation or projection failure")
    melted = peak >= TS
    depth = float(
        xp.max(xp.where(melted, (xp.arange(nz)[:, None] + 1 - air) * h_um, 0))
    )
    warnings = ["single_hit_optics", "diffuse_interface", "equal_density_carrier"]
    extra = {}
    if reflections:
        warnings[0] = "transverse_ray_proxy"
        coupling = float(absorbed) * RHO * h**3 / (power * duration)
        if abs(escaped + trapped + coupling - 1) > 1e-8:
            raise ArithmeticError("Optical balance failure")
        extra = {"coupling": coupling, "escaped": escaped, "unresolved": trapped}
    if float(maximum) > 2100:
        warnings.append("properties_extrapolated")
    if float(boundary) - T0 > 0.01 * (float(maximum) - T0):
        warnings.append("boundary_heating")
    return {
        **extra,
        **({"refined_at_us": refined_at} if adaptive else {}),
        "warnings": warnings,
        "steps": steps,
        "h_um": h_um,
        "depth_um": depth,
        "width_um": float(melted.any(axis=0).sum()) * h_um,
        "peak_K": float(maximum),
        "boundary_K": float(boundary),
        "max_column_deficit_um": float(recession),
        "mass_loss_kg": float(mass) * RHO * h**3,
        "thermal_residual": residual,
        "mass_residual": drift,
        "div_dt": float(div),
        "absorbed_J": float(absorbed) * RHO * h**3,
        "vapor_J": float(lost) * RHO * h**3,
        "radiated_J": float(radiated) * RHO * h**3,
        "max_component_m_s": float(umax),
        "cfl": cfl,
    }
