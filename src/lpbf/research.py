"""Independent compiled implementation of the insulated enthalpy control."""

from math import ceil
from time import perf_counter

import numpy as np
from numba import njit
from scipy.special import erf

from .material import tables
from .solver import extent, fractions


@njit(cache=True, nogil=True)
def integrate(source, transverse, scale, H, P, index):
    steps, nx = source.shape
    nz, ny = transverse.shape
    state = np.zeros((nz, ny, nx))
    phi = np.zeros_like(state)
    dest = np.zeros_like(state)
    section = np.zeros((nz, ny))
    edge = peak = 0.0
    for n in range(steps):
        for z in range(nz):
            for y in range(ny):
                weight = transverse[z, y]
                for x in range(nx):
                    flux = (
                        phi[max(z - 1, 0), y, x]
                        + phi[min(z + 1, nz - 1), y, x]
                        + phi[z, max(y - 1, 0), x]
                        + phi[z, min(y + 1, ny - 1), x]
                        + phi[z, y, max(x - 1, 0)]
                        + phi[z, y, min(x + 1, nx - 1)]
                        - 6 * phi[z, y, x]
                    )
                    val = state[z, y, x] + scale * flux + weight * source[n, x]
                    if not 0 <= val < 256 * len(index):
                        raise ArithmeticError("Enthalpy outside lookup range")
                    state[z, y, x] = val
                    j = index[int(val / 256)]
                    if val >= H[j + 1]:
                        j += 1
                        while val >= H[j + 1]:
                            j += 1
                    dest[z, y, x] = P[j] + (P[j + 1] - P[j]) * (val - H[j]) / (
                        H[j + 1] - H[j]
                    )
                    peak = max(peak, val)
                section[z, y] = max(section[z, y], state[z, y, nx // 2])
                edge = max(edge, state[z, y, 0], state[z, y, -1])
                if y == ny - 1 or z == nz - 1:
                    edge = max(edge, state[z, y].max())
        phi, dest = dest, phi
    return state, section, peak, edge


def span(line, threshold, h):
    hot = np.flatnonzero(line >= threshold)
    if (
        not hot.size
        or hot[0] == 0
        or hot[-1] == len(line) - 1
        or np.any(np.diff(hot) > 1)
    ):
        return None
    i, j = hot[0], hot[-1]
    return (i - 1 + (threshold - line[i - 1]) / (line[i] - line[i - 1])) * h, (
        j + (line[j] - threshold) / (line[j] - line[j + 1])
    ) * h


def evaluate(c, sigma_um=0.0):
    """Sample at shutoff. sigma_um controls effective axial redistribution into depth."""
    start = perf_counter()
    if (
        not c.latent_J_kg
        or c.cooldown_s
        or c.convection_W_m2K
        or not 0 <= sigma_um <= 40
    ):
        raise ValueError(
            "Require insulated phase model, no cooldown and sigma in [0,40] µm"
        )
    H, T, P = tables(c)
    h = c.dx_m
    mid = ceil((c.track_m / 2 + c.padding_m) / h)
    ny, nz = ceil(c.half_width_m / h), ceil(c.depth_m / h)
    duration = c.track_m / c.speed_m_s
    steps = ceil(duration / c.dt_s)
    dt = duration / steps
    if (2 * mid + 1) * ny * nz * steps > 8e9:
        raise ValueError("Research solve exceeds budget")
    x = (np.arange(2 * mid + 2) - mid - 0.5) * h
    centers = (np.arange(steps) + 0.5) * dt * c.speed_m_s - c.track_m / 2
    fx = fractions(x, centers[:, None], c.radius_m)
    fy = fractions(np.arange(ny + 1) * h, 0, c.radius_m)
    fz = np.zeros(nz)
    fz[0] = 1
    if sigma_um:
        fz = np.diff(erf(np.arange(nz + 1) * h / (np.sqrt(2) * sigma_um * 1e-6)))
    if 1 - 2 * fx.sum(axis=1).min() * fy.sum() * fz.sum() > 1e-7:
        raise ValueError("Source truncation exceeds tolerance")
    energy = c.absorptivity * c.power_W * duration
    mass = c.density_kg_m3 * h**3
    index = np.searchsorted(H, np.arange(0, 16_000_000, 256), side="right") - 1
    state, section, peak, edge = integrate(
        fx * (energy / steps / mass),
        np.outer(fz, fy),
        dt / (c.density_kg_m3 * h * h),
        H,
        P,
        index,
    )
    field = np.interp(state, H, T)
    envelope = np.interp(section, H, T)
    line = field[0, 0]
    pool = span(line, c.solidus_K, h)
    low = span(line, c.solidus_K - 100, h)
    peak, edge = np.interp([peak, edge], H, T)
    out = {
        "width_um": 2e6 * extent(envelope[0], c.solidus_K, h),
        "depth_um": 1e6 * extent(envelope[:, 0], c.solidus_K, h),
        "length_um": float(1e6 * (pool[1] - pool[0])) if pool else None,
        "cooling_MK_s": float(1e-4 * c.speed_m_s / (pool[0] - low[0]))
        if pool and low
        else None,
        "peak_K": float(peak),
        "edge_K": float(edge),
        "boiling": bool(peak > c.warning_K),
        "boundary": bool(edge - c.initial_K > 0.01 * (peak - c.initial_K)),
        "extrapolation": bool(peak > 1255.15),
        "residual": float(2 * state.sum() * mass / energy - 1) if energy else None,
        "dt_s": dt,
        "seconds": perf_counter() - start,
    }
    return out, field, envelope
