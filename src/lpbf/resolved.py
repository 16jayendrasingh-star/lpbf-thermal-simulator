"""Nonuniform finite volumes for the frozen IN625 surface-source experiment."""

import numpy as np
from numba import njit
from scipy.integrate import cumulative_trapezoid
from scipy.special import erf

from .material import CP, KNOTS, K
from .research import span

TS, TL = 1563.15, 1623.15
RHO = 8440.0
DH = 128.0
LIMIT = 12000000


def constitutive(hot):
    t = np.unique(np.r_[np.arange(0.0, 25001.0), KNOTS, 298.15, TS, TL])
    liquid = np.clip((t - TS) / (TL - TS), 0, 1)
    cp = np.interp(t, KNOTS, CP)
    k = np.interp(t, KNOTS, K)
    if hot:
        cp += (500 - 670) * liquid
        k += (23.2 - 25.2) * liquid

    def integrate(v):
        out = cumulative_trapezoid(v, t, initial=0)
        return out - out[np.searchsorted(t, 298.15)]

    H = integrate(cp) + 290000 * liquid
    P = integrate(k)
    u = np.arange(0, LIMIT + DH, DH)
    if H[-1] < u[-1]:
        raise ValueError("Short enthalpy table")
    return t, H, P, np.interp(u, H, P)


def widths(h, core, end):
    widths = [h] * int(np.ceil(core / h))
    while sum(widths) < end:
        widths.append(widths[-1] * 1.18)
    return np.array(widths)


def weights(w):
    v = 2 / (w[1:] + w[:-1])
    return np.r_[0, v] / w, np.r_[v, 0] / w


@njit(cache=True)
def losses(t):
    # Lin et al., Eqs. 16–17 and IN625 property table.
    if t <= 298.15:
        return 0.0, 0.0
    p = 101325 * np.exp((6465000 * 0.0622 / 8.314462618) * (1 / 3000.0 - 1 / t))
    vapor = 6465000 * p * np.sqrt(0.0622 / (2 * np.pi * 8.314462618 * t))
    radiation = 0.4 * 5.670374419e-8 * (t**4 - 298.15**4)
    return vapor, radiation


@njit(cache=True)
def inversion(p, table):
    if p < 0 or p >= 8 * (len(table) - 1):
        raise ArithmeticError("Surface potential outside table")
    j = int(p / 8)
    return table[j] + (p / 8 - j) * (table[j + 1] - table[j])


@njit(cache=True)
def face(p, q, h, table, lossy):
    # Conductivity potential at the boundary equals cell value + net flux * h/2.
    upper = p + q * h / 2
    if not lossy:
        return inversion(upper, table), 0.0, 0.0
    lo = 0.0
    hi = upper
    trial = hi
    for _ in range(10):
        temp = inversion(trial, table)
        vap, rad = losses(temp)
        mismatch = trial + (vap + rad) * h / 2 - upper
        if abs(mismatch) < 1e-8:
            return temp, vap, rad
        if mismatch > 0:
            hi = trial
        else:
            lo = trial
        j = int(trial / 8)
        slope = (table[j + 1] - table[j]) / 8
        derivative = (
            vap * (6465000 * 0.0622 / 8.314462618 / temp**2 - 0.5 / temp)
            + 1.6 * 5.670374419e-8 * temp**3
        )
        trial -= mismatch / (1 + h * 0.5 * slope * derivative)
        if not lo <= trial <= hi:
            break
    for _ in range(42):
        trial = (lo + hi) / 2
        temp = inversion(trial, table)
        vap, rad = losses(temp)
        if trial + (vap + rad) * h / 2 > upper:
            hi = trial
        else:
            lo = trial
    return temp, vap, rad


@njit(cache=True, nogil=True)
def advance(qx, qy, dx, dy, dz, wx, wy, wz, dt, phi_table, temp_table, lossy, samples):
    nz, ny, nx = len(dz), len(dy), len(dx)
    U = np.zeros((nz, ny, nx))
    P = np.zeros_like(U)
    new = np.zeros_like(U)
    section = np.zeros((nz, ny))
    widths = np.zeros(ny)
    lines = np.zeros((len(samples), nx))
    skin = np.zeros((ny, nx))
    evaporated = radiated = peak = edge = 0.0
    scale = dt / RHO
    for n in range(len(qx)):
        for z in range(nz):
            zm, zp = max(0, z - 1), min(nz - 1, z + 1)
            for y in range(ny):
                ym, yp = max(0, y - 1), min(ny - 1, y + 1)
                for x in range(nx):
                    p = P[z, y, x]
                    flux = (
                        wx[0][x] * (P[z, y, max(0, x - 1)] - p)
                        + wx[1][x] * (P[z, y, min(nx - 1, x + 1)] - p)
                        + wy[0][y] * (P[z, ym, x] - p)
                        + wy[1][y] * (P[z, yp, x] - p)
                        + wz[0][z] * (P[zm, y, x] - p)
                        + wz[1][z] * (P[zp, y, x] - p)
                    )
                    if z == 0:
                        q = qx[n, x] * qy[y]
                        temp, vap, rad = face(p, q, dz[0], temp_table, lossy)
                        skin[y, x] = temp
                        flux += (q - vap - rad) / dz[0]
                        evaporated += vap * dx[x] * dy[y]
                        radiated += rad * dx[x] * dy[y]
                    u = U[z, y, x] + scale * flux
                    if not 0 <= u < LIMIT:
                        raise ArithmeticError("Energy outside table")
                    U[z, y, x] = u
                    j = int(u / DH)
                    new[z, y, x] = phi_table[j] + (u / DH - j) * (
                        phi_table[j + 1] - phi_table[j]
                    )
                section[z, y] = max(section[z, y], U[z, y, nx // 2])
                edge = max(edge, U[z, y, 0], U[z, y, -1])
                if y == ny - 1 or z == nz - 1:
                    edge = max(edge, U[z, y].max())
        peak = max(peak, skin.max())
        for y in range(ny):
            widths[y] = max(widths[y], skin[y, nx // 2])
        for i in range(len(samples)):
            if n == samples[i]:
                lines[i] = (9 * skin[0] - skin[1]) / 8
        P, new = new, P
    return U, section, widths, lines, peak, edge, 2 * dt * evaporated, 2 * dt * radiated


def crossing(axis, values):
    ids = np.flatnonzero(values >= TS)
    if not ids.size:
        return 0.0
    i = ids[-1]
    if i + 1 == len(axis):
        raise ValueError("Melt reaches edge")
    return float(
        axis[i]
        + (axis[i + 1] - axis[i]) * (values[i] - TS) / (values[i] - values[i + 1])
    )


def run(
    power,
    speed,
    diameter,
    h_um=5,
    step_us=0.5,
    model="loss",
    margin_um=450,
    *,
    history=False,
):
    if model not in ("control", "liquid", "loss") or not all(
        np.isfinite(x) and x > 0
        for x in (power, speed, diameter, h_um, step_us, margin_um)
    ):
        raise ValueError("Invalid study settings")
    h = h_um * 1e-6
    radius = diameter * 0.5e-6
    margin = margin_um * 1e-6
    t, H, P, table = constitutive(model != "control")
    duration = 0.0008 / speed
    steps = int(np.ceil(duration / (step_us * 1e-6)))
    dt = duration / steps
    if (
        6 * dt * np.max(np.diff(table) / DH) > RHO * h * h
        or speed * dt > h
        or radius < 3 * h
    ):
        raise ValueError("Stability or beam resolution violation")
    side = widths(h, 0.0004 + max(2 * radius, 0.00012), 0.0004 + margin)
    dx = np.r_[side[::-1], h, side]
    dy = widths(h, 0.00012, margin)
    dz = widths(h, 0.000085, margin)
    if len(dx) * len(dy) * len(dz) * steps > 15e9:
        raise ValueError("CPU study size limit")
    xe = np.r_[0, dx.cumsum()] - dx.sum() / 2
    ye = np.r_[0, dy.cumsum()]
    ze = np.r_[0, dz.cumsum()]
    beam = (np.arange(steps) + 0.5) * dt * speed - 0.0004
    qx = 0.5 * np.diff(erf(np.sqrt(2) * (xe[None, :] - beam[:, None]) / radius)) / dx
    qy = 0.5 * np.diff(erf(np.sqrt(2) * ye / radius)) / dy
    if abs(1 - 2 * (qx @ dx) * (qy @ dy)).max() > 1e-8:
        raise ValueError("Clipped source")
    qx *= power * 0.30
    temp_table = np.interp(np.arange(0, P[-1], 8.0), P, t)
    samples = np.round(np.array([0.75, 0.875, 1]) * steps).astype(int) - 1
    if history:
        samples = np.arange(steps)
    U, section, surface, lines, peak, edge, vap, rad = advance(
        qx,
        qy,
        dx,
        dy,
        dz,
        weights(dx),
        weights(dy),
        weights(dz),
        dt,
        table,
        temp_table,
        model == "loss",
        samples,
    )
    stored = 2 * float(((U @ dx) @ dy) @ dz) * RHO
    energy = power * 0.3 * duration
    residual = (stored + vap + rad) / energy - 1
    if abs(residual) > 1e-8:
        raise ArithmeticError("Energy imbalance")
    if history:
        return lines, dt
    yc = (ye[:-1] + ye[1:]) / 2
    zc = (ze[:-1] + ze[1:]) / 2
    section = np.interp(section, H, t)
    rates = []
    lengths = []
    core = abs((xe[1:] + xe[:-1]) / 2) < 0.00051
    for line in lines[:, core]:
        hi = span(line, TS, h)
        low = span(line, TS - 100, h)
        rates.append(float(1e-4 * speed / (hi[0] - low[0])) if hi and low else None)
        lengths.append(float(1e6 * (hi[1] - hi[0])) if hi else None)
    return {
        "power_W": power,
        "speed_m_s": speed,
        "diameter_um": diameter,
        "h_um": h_um,
        "step_us": step_us,
        "actual_dt_s": dt,
        "model": model,
        "margin_um": margin_um,
        "width_um": 2e6 * crossing(yc, surface),
        "depth_um": 1e6 * crossing(zc, (9 * section[:, 0] - section[:, 1]) / 8),
        "cell_width_um": 2e6 * crossing(yc, section[0]),
        "cell_depth_um": 1e6 * crossing(zc, section[:, 0]),
        "peak_face_K": float(peak),
        "edge_K": float(np.interp(edge, H, t)),
        "evap_J": vap,
        "rad_J": rad,
        "stored_J": stored,
        "absorbed_J": energy,
        "residual": residual,
        "cooling_MK_s": rates,
        "length_um": lengths,
        "positions_mm": ((beam[samples] + 0.0004) * 1e3).tolist(),
    }
