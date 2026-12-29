"""Projection over mobile metal only. Free-pressure gas and impermeable solid."""

import numpy as np
from numba import njit

from .flow3d import Grid


@njit(cache=True)
def constrain(v, a, t, solidus):
    """Project staggered velocities on the liquid graph, in units of m/s.

    Gas has zero pressure impulse. Closed liquid components have a singular
    constant mode but their flux RHS sums to zero, as required by CG.
    """
    nz, ny, nx = a.shape
    n = a.size
    a = a.ravel()
    t = t.ravel()
    v = v.reshape(3, n)
    active = np.flatnonzero((a > 0) & (t > solidus))
    idx = np.full(n, -1, np.int64)
    for i, q in enumerate(active):
        idx[q] = i
    strides = (nx * ny, nx, 1)
    count = len(active)
    links = np.full((count, 6), -1, np.int64)
    degree = np.zeros(count)
    rhs = np.zeros(count)
    for d in range(3):
        step = strides[d]
        for q in range(n):
            r = q + step
            # Closed external faces. No pressure correction across solid.
            if (
                (d == 0 and r >= n)
                or (d == 1 and q // nx % ny == ny - 1)
                or (d == 2 and q % nx == nx - 1)
            ):
                v[d, q] = 0.0
                continue
            i, j = idx[q], idx[r]
            if (i < 0 and j < 0) or (i < 0 and a[q] > 0) or (j < 0 and a[r] > 0):
                v[d, q] = 0.0
                continue
            if i >= 0:
                degree[i] += 1
                links[i, 2 * d] = j
                rhs[i] += v[d, q]
            if j >= 0:
                degree[j] += 1
                links[j, 2 * d + 1] = i
                rhs[j] -= v[d, q]
    impulse = np.zeros(count)
    p = rhs.copy()
    ap = np.zeros(count)
    norm = 0.0
    for val in rhs:
        norm += val * val
    for _ in range(400):
        if norm < 1e-22:
            break
        dot = 0.0
        for i in range(count):
            val = degree[i] * p[i]
            for j in links[i]:
                if j >= 0:
                    val -= p[j]
            ap[i] = val
            dot += val * p[i]
        if dot <= 0:
            raise ArithmeticError("Singular pressure iteration")
        alpha = norm / dot
        after = 0.0
        for i in range(count):
            impulse[i] += alpha * p[i]
            rhs[i] -= alpha * ap[i]
            after += rhs[i] * rhs[i]
        for i in range(count):
            p[i] = rhs[i] + (after / norm) * p[i]
        norm = after
    if norm > 1e-18:
        raise ArithmeticError("Liquid projection did not converge")
    for i, q in enumerate(active):
        for d in range(3):
            step = strides[d]
            location = (q // step) % (nz, ny, nx)[d]
            if location + 1 < (nz, ny, nx)[d] and (
                a[q + step] == 0 or idx[q + step] >= 0
            ):
                v[d, q] -= impulse[i]
            if location > 0 and (a[q - step] == 0 or idx[q - step] >= 0):
                v[d, q - step] += impulse[i]
    return np.sqrt(norm)


@njit(cache=True)
def compact(a, energy):
    """Stack material from the base up, carrying donor-specific enthalpy.

    Eliminate dispersed fractions while preserving vertical material ordering.
    Unit-volume donors naturally span at most two destination cells.
    """
    nz, ny, nx = a.shape
    for y in range(ny):
        for x in range(nx):
            dest = nz - 1
            volume = content = 0.0
            for z in range(nz - 1, -1, -1):
                m = a[z, y, x]
                if m == 0:
                    continue
                if m < 0 or m > 1 + 1e-9:
                    raise ArithmeticError("Invalid metal inventory")
                u = energy[z, y, x]
                a[z, y, x] = energy[z, y, x] = 0.0
                # Impulse projection can leave a few ulps above unit fill.
                while volume + m >= 1.0:
                    if dest < z:
                        raise ArithmeticError("Column overflow")
                    take = min(m, 1.0 - volume)
                    share = u * (take / m)
                    a[dest, y, x] = 1.0
                    energy[dest, y, x] = content + share
                    dest -= 1
                    volume = content = 0.0
                    m -= take
                    u -= share
                    if m <= 0.0:
                        break
                volume += max(0.0, m)
                content += u
            if volume > 0:
                if dest < 0:
                    raise ArithmeticError("Column overflow")
                a[dest, y, x] = volume
                energy[dest, y, x] = content


class LiquidGrid(Grid):
    def project(self, v):
        faces = np.stack(v)
        self.error = constrain(faces, self.metal, self.temperature, self.solidus)
        return list(faces)

    def project_state(self, a, t, solidus):
        self.metal = a
        self.temperature = t
        self.solidus = solidus

    def transport(self, fields, v, dt):
        fields, cfl = super().transport(fields, v, dt)
        compact(*fields)
        return fields, cfl


@njit(cache=True)
def heat_step(a, energy, h_table, temp_table, k_table, dt, h, rho, latent, source):
    """Conduct over wetted faces then implicitly solve local vapor cooling."""
    nz, ny, nx = a.shape
    t = np.empty_like(a)
    k = np.empty_like(a)
    recoil = np.zeros_like(a)
    for z in range(nz):
        for j in range(ny):
            for i in range(nx):
                m = a[z, j, i]
                e = energy[z, j, i] / m if m > 0 else 0.0
                if e > h_table[-1] or e < -1e-6:
                    raise ArithmeticError("Invalid enthalpy")
                p = 0 if e <= h_table[1] else np.searchsorted(h_table, e) - 1
                f = (e - h_table[p]) / (h_table[p + 1] - h_table[p])
                t[z, j, i] = temp_table[p] + f * (temp_table[p + 1] - temp_table[p])
                k[z, j, i] = k_table[p] + f * (k_table[p + 1] - k_table[p])
    # Each increment is paired. No thermal wraparound at the outer faces.
    factor = 0.5 * dt / (rho * h * h)
    for z in range(nz):
        for j in range(ny):
            for i in range(nx):
                m = a[z, j, i]
                if m == 0:
                    continue
                for d in range(3):
                    l = z + (d == 0)
                    y = j + (d == 1)
                    x = i + (d == 2)
                    if l >= nz or y >= ny or x >= nx:
                        continue
                    volume = min(m, a[l, y, x])
                    f = (
                        factor
                        * volume
                        * (k[z, j, i] + k[l, y, x])
                        * (t[l, y, x] - t[z, j, i])
                    )
                    energy[z, j, i] += f
                    energy[l, y, x] -= f
    lost = mass = radiated = absorbed = 0.0
    scale = dt / (rho * h)
    for j in range(ny):
        for i in range(nx):
            remaining = 1.0
            for z in range(nz):
                m = a[z, j, i]
                if m == 0:
                    continue
                area = min(remaining, m)
                remaining -= area
                added = source[j, i] * area
                absorbed += added
                e = energy[z, j, i] + added
                if area > 0 and 0.0 < e / m < 120000:
                    p = (
                        0
                        if e <= m * h_table[1]
                        else np.searchsorted(h_table, e / m) - 1
                    )
                    f = (e / m - h_table[p]) / (h_table[p + 1] - h_table[p])
                    temp = temp_table[p] + f * (temp_table[p + 1] - temp_table[p])
                    radiation = (
                        scale * area * 0.4 * 5.670374419e-8 * (temp**4 - 298.15**4)
                    )
                    e -= radiation
                    radiated += radiation
                elif area > 0 and e > 0:
                    # Updated enthalpy per metal mass u solves
                    # m*u + dm(T(u))*Lv + radiation(T(u)) = e.
                    lo = 0.0
                    hi = min(e / m, h_table[-1])
                    for _ in range(38):
                        u = (lo + hi) * 0.5
                        p = max(0, np.searchsorted(h_table, u) - 1)
                        f = (u - h_table[p]) / (h_table[p + 1] - h_table[p])
                        temp = temp_table[p] + f * (temp_table[p + 1] - temp_table[p])
                        pressure = 101325 * np.exp(
                            latent * 0.0622 / 8.314462618 * (1 / 3000.0 - 1 / temp)
                        )
                        dm = (
                            scale
                            * area
                            * pressure
                            * np.sqrt(0.0622 / (2 * np.pi * 8.314462618 * temp))
                        )
                        radiation = (
                            scale * area * 0.4 * 5.670374419e-8 * (temp**4 - 298.15**4)
                        )
                        if m * u + dm * latent + radiation > e:
                            hi = u
                        else:
                            lo = u
                    if dm > 0.25 * m or abs(m * u + dm * latent + radiation - e) > 1e-3:
                        raise ArithmeticError("Evaporation step or temperature limit")
                    sink = dm * (latent + u)
                    m -= dm
                    mass += dm
                    radiated += radiation
                    lost += sink
                    e -= sink + radiation
                    a[z, j, i] = m
                    recoil[z, j, i] = 0.54 * pressure
                energy[z, j, i] = e
                p = 0 if e <= m * h_table[1] else np.searchsorted(h_table, e / m) - 1
                if p >= len(h_table) - 1 or e / m < -1e-6:
                    raise ArithmeticError("Temperature limit")
                f = (e / m - h_table[p]) / (h_table[p + 1] - h_table[p])
                t[z, j, i] = temp_table[p] + f * (temp_table[p + 1] - temp_table[p])
            if remaining > 1e-9:
                raise ArithmeticError("Laser reached base")
    return t, recoil, absorbed, lost, radiated, mass


@njit(cache=True)
def predictor(
    a,
    t,
    recoil,
    height,
    v,
    ts,
    tl,
    h,
    dt,
    rho,
    historical_curvature=False,
    tension=1.8,
    tension_slope=-3.7e-4,
    viscosity=0.006,
    activation_K=0.0,
):
    """Active-face momentum predictor with atmospheric pressure on exposed faces."""
    nz, ny, nx = a.shape
    skin = np.zeros((ny, nx))
    pressure = np.zeros((ny, nx))
    area = np.zeros_like(a)
    for j in range(1, ny - 1):
        for i in range(1, nx - 1):
            remaining = 1.0
            for z in range(nz):
                if a[z, j, i] == 0:
                    continue
                w = min(a[z, j, i], remaining)
                area[z, j, i] = w
                skin[j, i] += t[z, j, i] * w
                pressure[j, i] += recoil[z, j, i] * w
                remaining -= w
                if remaining <= 0:
                    break
            # Positive z points down. At a depression the graph Laplacian
            # is negative, so surface tension must oppose downward recoil.
            gamma = tension
            if activation_K > 0:
                gamma += tension_slope * (min(2100.0, max(tl, skin[j, i])) - tl)
            if historical_curvature:
                gamma = -gamma
            for y, x in ((j - 1, i), (j + 1, i), (j, i - 1), (j, i + 1)):
                slope = height[y, x] - height[j, i]
                pressure[j, i] += gamma / h * slope / np.sqrt(1 + slope * slope)
    out = np.zeros_like(v)
    for z in range(1, nz - 1):
        for j in range(1, ny - 1):
            for i in range(1, nx - 1):
                m = a[z, j, i]
                if m > 0 and t[z, j, i] <= ts:
                    continue
                for d in range(3):
                    zn = z + (d == 0)
                    y = j + (d == 1)
                    x = i + (d == 2)
                    n = a[zn, y, x]
                    if (m == 0 and n == 0) or (n > 0 and t[zn, y, x] <= ts):
                        continue
                    # Free-face pressure impulse uses the liquid-side skin.
                    drive = 0.0
                    if m == 0:
                        drive = pressure[y, x]
                    elif n == 0:
                        drive = -pressure[j, i]
                    elif d > 0:
                        drive = (
                            tension_slope
                            * (skin[y, x] - skin[j, i])
                            * 0.5
                            * (area[z, j, i] + area[zn, y, x])
                            / h
                        )
                    vel = v[d, z, j, i]
                    mu = viscosity
                    if activation_K > 0:
                        # Extend the liquid value across a free face.
                        face_t = (
                            (t[z, j, i] + t[zn, y, x]) * 0.5
                            if m * n > 0
                            else max(t[z, j, i], t[zn, y, x])
                        )
                        mu *= np.exp(activation_K / min(2100.0, max(tl, face_t)))
                    rate = drive / rho
                    for k in range(3):
                        dz = k == 0
                        dy = k == 1
                        dx = k == 2
                        below = v[d, z - dz, j - dy, i - dx]
                        above = v[d, z + dz, j + dy, i + dx]
                        forward = 0.5 * (v[k, z, j, i] + v[k, zn, y, x])
                        backward = 0.5 * (
                            v[k, z - dz, j - dy, i - dx] + v[k, zn - dz, y - dy, x - dx]
                        )
                        rate += mu / (rho * h) * (above + below - 2 * vel)
                        rate += backward * (
                            below if backward > 0 else vel
                        ) - forward * (vel if forward > 0 else above)
                    drag = max(
                        m * max(0.0, tl - t[z, j, i]), n * max(0.0, tl - t[zn, y, x])
                    ) / (tl - ts)
                    out[d, z, j, i] = (vel + dt / h * rate) / (1 + dt * 1e8 * drag)
    return out


@njit(cache=True)
def transfer(a, energy, faces, step):
    """Shared donor flux through each open face, with the same donor for heat."""
    nz, ny, nx = a.shape
    new = a.copy()
    after = energy.copy()
    courant = 0.0
    speed = 0.0
    for z in range(nz):
        for j in range(ny):
            for i in range(nx):
                outgoing = 0.0
                for d in range(3):
                    vel = faces[d, z, j, i]
                    if vel == 0:
                        continue
                    speed = max(speed, abs(vel))
                    q = vel * step
                    l = z + (d == 0)
                    y = j + (d == 1)
                    x = i + (d == 2)
                    da = q * (a[z, j, i] if q > 0 else a[l, y, x])
                    de = q * (energy[z, j, i] if q > 0 else energy[l, y, x])
                    new[z, j, i] -= da
                    new[l, y, x] += da
                    after[z, j, i] -= de
                    after[l, y, x] += de
                    outgoing += max(q, 0.0)
                outgoing -= step * (
                    min(0.0, faces[0, z - 1, j, i])
                    + min(0.0, faces[1, z, j - 1, i])
                    + min(0.0, faces[2, z, j, i - 1])
                )
                courant = max(courant, outgoing)
    if courant > 0.8:
        raise ArithmeticError("Volume CFL exceeded")
    compact(new, after)
    # Small cut cells share specific enthalpy with their supporting cell.
    # Preserve the sum and avoid transporting arbitrarily hot trace films.
    for j in range(ny):
        for i in range(nx):
            for z in range(nz - 1):
                fraction = new[z, j, i]
                if fraction == 0:
                    continue
                if fraction < 0.15:
                    total = after[z, j, i] + after[z + 1, j, i]
                    after[z, j, i] = fraction * total / (fraction + new[z + 1, j, i])
                    after[z + 1, j, i] = total - after[z, j, i]
                break
    return new, after, courant, speed
