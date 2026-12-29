"""Local lateral 2:1 finite-volume refinement on a common vertical lattice."""

import numpy as np
from numba import njit

from .gas import gradients
from .material import GAS_R, RHO, TV, state, surface_balance


@njit(cache=True)
def mark(metal, energy, air, h, spot_y, spot_x, radius, threshold):
    """Refine hot or displaced columns and the moving footprint with one-block halo."""
    nz, ny, nx = energy.shape
    if ny % 2 or nx % 2:
        raise ValueError("Expected even lateral extents")
    level = np.full((ny, nx), 2, np.int8)
    for j in range(ny):
        for i in range(nx):
            y = (j + 0.5 - ny / 2) * h - spot_y
            x = (i + 0.5 - nx / 2) * h - spot_x
            fine = (
                x * x + y * y < radius**2
                or metal[air - 1, j, i] != 0
                or metal[air, j, i] != 1
            )
            if not fine:
                for z in range(air, nz):
                    if energy[z, j, i] >= threshold:
                        fine = True
                        break
            if fine:
                v, u = j - j % 2, i - i % 2
                level[max(0, v - 2) : v + 4, max(0, u - 2) : u + 4] = 1
    return level


@njit(cache=True)
def restrict(energy, level):
    """Volume-weighted restriction. Coarse columns are full, stationary metal or air."""
    nz, ny, nx = energy.shape
    for j in range(0, ny, 2):
        for i in range(0, nx, 2):
            if level[j, i] == 2:
                for z in range(nz):
                    avg = (
                        energy[z, j, i]
                        + energy[z, j, i + 1]
                        + energy[z, j + 1, i]
                        + energy[z, j + 1, i + 1]
                    ) * 0.25
                    energy[z, j, i] = energy[z, j, i + 1] = energy[
                        z, j + 1, i
                    ] = energy[z, j + 1, i + 1] = avg


@njit(cache=True)
def fields(metal, energy, table):
    nz, ny, nx = metal.shape
    t = np.empty_like(energy)
    k = np.empty_like(energy)
    for z in range(nz):
        for j in range(ny):
            for i in range(nx):
                m = metal[z, j, i]
                if m and energy[z, j, i] != 0:
                    t[z, j, i], k[z, j, i] = state(energy[z, j, i] / m, table)
                else:
                    t[z, j, i], k[z, j, i] = table[1][0], table[2][0]
    return t, k


@njit(cache=True)
def surface(metal, energy, properties):
    """Prior temperature averaged over the first metal-equivalent layer."""
    nz, ny, nx = metal.shape
    result = np.empty((ny, nx))
    for j in range(ny):
        for i in range(nx):
            left = 1.0
            temp = 0.0
            for z in range(nz):
                m = metal[z, j, i]
                if m > 0:
                    w = min(left, m)
                    temp += w * state(energy[z, j, i] / m, properties)[0]
                    left -= w
                    if left <= 0:
                        break
            result[j, i] = temp
    return result


@njit(cache=True)
def conduct(energy, metal, t, k, level, dt, h):
    """Visit each face once. Split coarse faces into fine subfaces with shared flux."""
    nz, ny, nx = energy.shape
    scale = dt / (RHO * h * h)
    for z in range(nz):
        for j in range(ny):
            for i in range(nx):
                m = metal[z, j, i]
                if m == 0:
                    continue
                for d in range(3):
                    l = z + (d == 0)
                    y = j + (d == 1)
                    x = i + (d == 2)
                    if l >= nz or y >= ny or x >= nx:
                        continue
                    area = min(m, metal[l, y, x])
                    diff = t[l, y, x] - t[z, j, i]
                    if area > 0 and diff != 0:
                        length = 1.0 if d == 0 else 0.5 * (level[j, i] + level[y, x])
                        flux = (
                            0.5
                            * scale
                            * area
                            * (k[l, y, x] + k[z, j, i])
                            * diff
                            / length
                        )
                        energy[z, j, i] += flux
                        energy[l, y, x] -= flux


@njit(cache=True)
def boundary(metal, energy, height, gas, layer, flux, dt, h, properties):
    """Pair laser, radiation and evaporation with metal mass and gas sources."""
    nz, ny, nx = metal.shape
    recoil = np.zeros_like(energy)
    src = np.zeros((3, ny, nx))
    removed = lost = radiated = absorbed = 0.0
    for j in range(ny):
        for i in range(nx):
            sx, sy = gradients(height, j, i)
            area = np.sqrt(1 + sx * sx + sy * sy)
            partial = GAS_R * TV * gas[0, j, i] / layer
            left = 1.0
            for z in range(nz):
                m = metal[z, j, i]
                if not m:
                    continue
                w = min(m, left)
                add = flux[j, i] * w
                absorbed += add
                amount = energy[z, j, i] + add
                m, new, p, dm, de, rad = surface_balance(
                    m, amount, dt / (RHO * h), area * w, partial, properties
                )
                metal[z, j, i] = m
                energy[z, j, i] = new
                recoil[z, j, i] = p
                removed += dm
                lost += de
                radiated += rad
                src[0, j, i] += RHO * h * dm
                src[1, j, i] += RHO * h * de
                src[2, j, i] += p * w
                left -= w
                if left <= 0:
                    break
            if left > 1e-8:
                raise ArithmeticError("Surface intersects base")
    return recoil, src, absorbed, removed, lost, radiated
