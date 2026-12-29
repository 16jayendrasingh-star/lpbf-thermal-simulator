"""Explicit shared face conduction and implicit surface loss on a physical film."""

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter

from ..coupled import mesh
from ..coupled.gas import gradients
from ..coupled.material import SIGMA, state
from .materials import ROOM


@njit(cache=True)
def balance(m, amount, exposure, back_pressure, table, alloy):
    """Evaporated metal carries the final specific enthalpy plus latent heat."""
    lo = 0.0
    hi = min(amount / m, table[0][-1])
    if hi < table[0][-4]:
        t, _ = state(hi, table)
        radiation = exposure * alloy.emissivity * SIGMA * (t**4 - ROOM**4)
        return 0.0, 0.0, 0.0, radiation
    pressure = 0.0
    for _ in range(46):
        u = (lo + hi) * 0.5
        t, _ = state(u, table)
        saturation = 101325.0 * np.exp(
            alloy.vapor_heat / alloy.gas_constant * (1 / alloy.boiling - 1 / t)
        )
        pressure = max(0.0, saturation - back_pressure) if t > alloy.solidus else 0.0
        mass = exposure * pressure / np.sqrt(2 * np.pi * alloy.gas_constant * t)
        radiation = exposure * alloy.emissivity * SIGMA * (t**4 - ROOM**4)
        error = m * u + mass * alloy.vapor_heat + radiation - amount
        if error > 0:
            hi = u
        else:
            lo = u
    if mass > 0.25 * m or abs(error) > 1e-3:
        raise ArithmeticError("Film vaporization requires a smaller step")
    return 0.54 * pressure, mass, mass * (alloy.vapor_heat + u), radiation


@njit(cache=True)
def boundary(m, e, depth, partial, flux, dt, h, film, table, alloy):
    """Uniform deposition per unit mass down to a fixed equivalent metal depth."""
    nz, ny, nx = m.shape
    injection = np.zeros((3, ny, nx))
    lost = removed = rad = absorbed = 0.0
    for j in range(ny):
        for i in range(nx):
            sx, sy = gradients(depth, j, i)
            area = np.sqrt(1.0 + sx * sx + sy * sy)
            left = film
            pressure = 0.0
            start = max(0, int(depth[j, i]) - 1)
            for z in range(start, nz):
                a = m[z, j, i]
                if a == 0.0:
                    continue
                take = min(a, left)
                w = take / film
                increment = flux[j, i] * w
                energy = e[z, j, i] + increment
                p, dm, de, dr = balance(
                    a,
                    energy,
                    dt / (alloy.rho * h) * area * w,
                    partial[j, i],
                    table,
                    alloy,
                )
                e[z, j, i] = energy - de - dr
                m[z, j, i] -= dm
                pressure += p * w
                absorbed += increment
                removed += dm
                lost += de
                rad += dr
                injection[0, j, i] += alloy.rho * h * dm
                injection[1, j, i] += alloy.rho * h * de
                left -= take
                if left <= 1.0e-12:
                    break
            if left > 1.0e-10:
                raise ArithmeticError("Surface film intersects the base")
            injection[2, j, i] = pressure
    return injection, absorbed, removed, lost, rad


@njit(cache=True)
def diffuse(e, m, t, k, level, dt, h, alloy, transverse):
    """Transfer through each shared face once, with optional transverse mixing."""
    nz, ny, nx = m.shape
    scale = 0.5 * dt / (alloy.rho * h * h)
    for z in range(nz):
        for j in range(ny):
            for i in range(nx):
                fill = m[z, j, i]
                if fill == 0.0:
                    continue
                for d in range(3):
                    l, y, x = z + (d == 0), j + (d == 1), i + (d == 2)
                    if l >= nz or y >= ny or x >= nx:
                        continue
                    area = min(fill, m[l, y, x])
                    delta = t[l, y, x] - t[z, j, i]
                    if area == 0.0 or delta == 0.0:
                        continue
                    distance = 1.0 if d == 0 else 0.5 * (level[j, i] + level[y, x])
                    conductivity = k[z, j, i] + k[l, y, x]
                    if d == 1 and transverse != 1.0:
                        # The shared face carries a symmetric contribution from
                        # the local liquid fraction on either side.
                        ts = alloy.solidus
                        interval = alloy.liquidus - ts
                        a = min(1.0, max(0.0, (t[z, j, i] - ts) / interval))
                        b = min(1.0, max(0.0, (t[l, y, x] - ts) / interval))
                        conductivity += (transverse - 1.0) * (
                            k[z, j, i] * a + k[l, y, x] * b
                        )
                    q = scale * area * conductivity * delta / distance
                    e[z, j, i] += q
                    e[l, y, x] -= q


def average_pressure(pressure, sigma):
    """Distribute each positive source only over emitting neighbours."""
    mask = (pressure > 0.0).astype(float)
    norm = gaussian_filter(mask, sigma, mode="reflect")
    weighted = np.divide(pressure, norm, out=np.zeros_like(pressure), where=norm > 0.0)
    return mask * gaussian_filter(weighted, sigma, mode="reflect")


def distribute_source(source, sigma):
    """Apply the same conservative lateral stencil to all vapor source terms.

    A binary emission mask can reassign a finite pressure when a neighbouring
    cell starts emitting an arbitrarily small mass. A fixed linear kernel
    instead preserves each planar integral, including near reflecting edges.
    The first axis holds mass, energy and normal pressure, never spatial data.
    """
    return gaussian_filter(source, (0.0, sigma, sigma), mode="reflect")


def advance(m, e, depth, vapor, flux, dt, h, level, table, alloy, options):
    if options.adaptive:
        mesh.restrict(e, level)
    t, k = mesh.fields(m, e, table)
    diffuse(e, m, t, k, level, dt, h, alloy, options.transverse_k)
    pressure = vapor[0] * (
        alloy.gas_constant * alloy.boiling / (options.gas_layer_um * 1.0e-6)
    )
    if options.plume_um:
        pressure = gaussian_filter(
            pressure, options.plume_um / options.h_um, mode="reflect"
        )
    source, inc, dm, de, rad = boundary(
        m, e, depth, pressure, flux, dt, h, options.film_um / options.h_um, table, alloy
    )
    if options.adaptive:
        mesh.restrict(e, level)
    # Treat recoil as a pressure distributed over a finite interface patch.
    # Use the same pressure to compute the gas impulse and the metal forcing.
    if options.joint_source:
        source = distribute_source(source, options.recoil_um / options.h_um)
    elif options.recoil_um:
        source[2] = average_pressure(source[2], options.recoil_um / options.h_um)
    return np.broadcast_to(source[2], m.shape), source, inc, dm, de, rad


@njit(cache=True)
def temperature(m, e, table, level, solidus):
    """Post-heat temperature, boundary maximum and active bounds in one sweep."""
    nz, ny, nx = m.shape
    t = np.empty_like(m)
    max_t = wall = ROOM
    low, high, left, right, front, back = nz, -1, ny, -1, nx, -1
    for z in range(nz):
        for j in range(ny):
            for i in range(nx):
                a = m[z, j, i]
                u = e[z, j, i]
                value = state(u / a, table)[0] if a and u else ROOM
                t[z, j, i] = value
                max_t = max(value, max_t)
                if z == nz - 1 or z == 0 or j == 0 or j == ny - 1 or i == nx - 1:
                    wall = max(value, wall)
                if value > solidus:
                    if level[j, i] != 1:
                        raise ArithmeticError("Liquid escaped refinement zone")
                    low, high = min(low, z), max(high, z)
                    left, right = min(left, j), max(right, j)
                    front, back = min(front, i), max(back, i)
    return t, max_t, wall, (low, high, left, right, front, back)
