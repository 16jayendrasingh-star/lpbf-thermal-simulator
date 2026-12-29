"""V4 single-valued interface option with pressure restricted to the melt."""

import numpy as np

from .confined import constrain, heat_step, predictor, transfer
from .optics3d import bundle, corners, gaussian_weights
from .track3d import LV, RHO, T0, TL, TS, properties


def simulate(
    power,
    speed,
    diameter,
    *,
    h_um=10.0,
    step_us=0.2,
    span_um=160.0,
    cool_us=16.0,
    pad_um=0.0,
    samples=1,
    absorption=0.30,
    capture=None,
    section=None,
    integrated_beam=False,
    observer=None,
    ray_solver=bundle,
    historical_curvature=False,
):
    """Simulate one pass. Observers may read accepted steps but must copy retained arrays.

    ray_solver follows optics3d.bundle. The CPU kernel is the reference.
    The historic, destabilizing sign is reserved for archive reproduction.
    """
    if (observer is not None and not callable(observer)) or not callable(ray_solver):
        raise ValueError("Invalid observer or ray solver")
    if not all(
        np.isfinite(x) and x > 0
        for x in (power, speed, diameter, h_um, step_us, span_um)
    ) or not (
        4 <= h_um <= 16
        and 4 * h_um <= diameter <= 150
        and 0 <= pad_um <= 160
        and 0 <= cool_us <= 200
        and 0 < absorption <= 1
        and 0 < span_um <= 320
        and isinstance(historical_curvature, bool)
        and isinstance(integrated_beam, bool)
        and isinstance(samples, int)
        and 1 <= samples <= 4
    ):
        raise ValueError("Invalid sharp-interface settings")
    air = round(220 / h_um)
    nz = air + round((260 + pad_um) / h_um)
    ny = 2 * round((160 + pad_um) / h_um)
    nx = 2 * round((120 + span_um / 2 + pad_um) / h_um)
    h = h_um * 1e-6
    ceiling = min(step_us * 1e-6, 0.09 * h * h / 8e-6)
    duration = span_um * 1e-6 / speed
    end = duration + cool_us * 1e-6
    if end / ceiling > 10000 or nz * ny * nx > 1800000:
        raise ValueError("Run exceeds limits")
    dt = ceiling
    H, T, K = properties()
    a = np.zeros((nz, ny, nx))
    a[air:] = 1.0
    initial = a.sum()
    v = np.zeros((3, nz, ny, nx))
    energy = np.zeros_like(a)
    x = (np.arange(nx) + 0.5 - nx / 2) * h
    y = (np.arange(ny) + 0.5 - ny / 2) * h
    if integrated_beam:
        wy = gaussian_weights(ny, h, 0.0, diameter * 1e-6, samples)
    onset = np.zeros((nz, ny))
    if section is not None:
        upstream = np.zeros_like(onset)
    time = lost = mass = radiation = absorbed = escape = unresolved = 0.0
    fastest = div = cfl = peak = wall = displacement = 0.0
    retries = 0
    steps = 0
    while time < end:
        steps += 1
        if steps > 30000:
            raise ArithmeticError("Too many time steps")
        dt = min(dt, end - time)
        height = nz - a.sum(axis=0)
        if height.min() < 2 or height.max() > nz - 3:
            raise ArithmeticError("Surface outside computational domain")
        if time < duration:
            dt = min(dt, duration - time)
            spot = (time + 0.5 * dt - duration / 2) * speed
            if integrated_beam:
                wx = gaussian_weights(nx, h, spot, diameter * 1e-6, samples)
                flux, out, rest = ray_solver(
                    corners(height), None, absorption, 32, samples, (wy, wx)
                )
                # Power missing the domain escapes without hitting the metal.
                out += max(0.0, 1.0 - wx.sum() * wy.sum())
            else:
                beam = np.exp(
                    -8
                    * ((x[None, :] - spot) ** 2 + y[:, None] ** 2)
                    / (diameter * 1e-6) ** 2
                )
                flux, out, rest = ray_solver(
                    corners(height), beam / beam.sum(), absorption, 32, samples
                )
        else:
            spot = None
            flux = np.zeros_like(height)
            out = rest = 0.0
        b = a.copy()
        e = energy.copy()
        try:
            temp, recoil, inc, sink, rad, dm = heat_step(
                b, e, H, T, K, dt, h, RHO, LV, flux * (power * dt / (RHO * h**3))
            )
            tentative = predictor(
                b, temp, recoil, height, v, TS, TL, h, dt, RHO, historical_curvature
            )
            error = constrain(tentative, b, temp, TS)
            new, after, courant, umax = transfer(b, e, tentative, dt / h)
        except ArithmeticError:
            if dt < 1e-10:
                raise
            retries += 1
            dt *= 0.5
            continue
        if observer is not None:
            observer(time, dt, spot, height, flux, out, rest, b, temp, tentative)
        if capture is not None and not capture and time + dt >= duration / 2:
            capture.update(
                metal=b,
                temperature=temp,
                x=x * 1e6,
                y=y * 1e6,
                z=(np.arange(nz) + 0.5 - air) * h_um,
                time_us=(time + dt) * 1e6,
            )
            for d, key in enumerate(("vz", "vy", "vx")):
                capture[key] = 0.5 * (tentative[d] + np.roll(tentative[d], 1, axis=d))
        a, energy, v = new, after, tentative
        peak = max(peak, temp.max())
        wall = max(
            wall,
            temp[0].max(),
            temp[-1].max(),
            temp[:, 0].max(),
            temp[:, -1].max(),
            temp[:, :, 0].max(),
            temp[:, :, -1].max(),
        )
        onset = np.maximum(
            onset, np.where(b[:, :, nx // 2] >= 0.5, temp[:, :, nx // 2], T0)
        )
        if section is not None:
            i = nx // 2 - 1
            upstream = np.maximum(
                upstream, np.where(b[:, :, i] >= 0.5, temp[:, :, i], T0)
            )
        fastest = max(fastest, umax)
        displacement = max(displacement, (height.max() - air) * h_um)
        div = max(div, error * dt / h)
        cfl = max(cfl, courant)
        lost += sink
        radiation += rad
        mass += dm
        absorbed += inc
        escape += out * dt / duration
        unresolved += rest * dt / duration
        time += dt
        if abs(time - duration) < 1e-16:
            time = duration
        dt = min(ceiling, dt * min(1.2, 0.45 / max(0.01, courant)))
    scale = RHO * h**3
    balance = (energy.sum() + lost + radiation - absorbed) / absorbed
    drift = (a.sum() + mass - initial) / initial
    coupling = absorbed * scale / (power * duration)
    optical = coupling + escape + unresolved - 1
    if not (
        abs(drift) < 1e-9 and abs(balance) < 1e-8 and abs(optical) < 1e-8 and div < 1e-8
    ):
        raise ArithmeticError("Conservation check failed")
    if section is not None:
        # Same accepted post-heating samples and occupancy threshold as the
        # original cell count. Keep both planes that bracket the scan centre.
        section.update(
            peak_K=onset,
            upstream_K=upstream,
            air_cells=air,
            h_um=h_um,
            hot_cells_end=int(
                np.count_nonzero(
                    (b[:, :, nx // 2] >= 0.5) & (temp[:, :, nx // 2] >= TS)
                )
            ),
        )
    melted = onset >= TS
    warnings = ["single_valued_surface"]
    if wall - T0 > 0.01 * (peak - T0):
        warnings.append("boundary_heating")
    if peak > 2100:
        warnings.append("properties_extrapolated")
    if unresolved > 1e-4:
        warnings.append("bounce_limit")
    return {
        "steps": steps,
        "rejected": retries,
        "h_um": h_um,
        "step_us": step_us,
        "depth_um": float(
            np.max(np.where(melted, (np.arange(nz)[:, None] + 1 - air) * h_um, 0))
        ),
        "width_um": float(melted.any(axis=0).sum() * h_um),
        "peak_K": peak,
        "boundary_K": wall,
        "max_displacement_um": displacement,
        "max_component_m_s": fastest,
        "coupling": coupling,
        "unresolved": unresolved,
        "thermal_residual": balance,
        "mass_residual": drift,
        "optical_residual": optical,
        "div_dt": div,
        "cfl": cfl,
        "mass_loss_kg": mass * scale,
        "vapor_J": lost * scale,
        "absorbed_J": absorbed * scale,
        "warnings": warnings,
    }


def historical_simulation(*args, **kwargs):
    """Replay only the archived V4 studies that predate the pressure correction."""
    return simulate(*args, historical_curvature=True, **kwargs)
