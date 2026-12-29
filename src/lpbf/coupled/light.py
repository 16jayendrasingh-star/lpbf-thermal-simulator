"""Oblique integrated beam with phase-dependent capture at each surface hit."""

import numpy as np
from numba import njit

from ..optics3d import corners, gaussian_weights, intersect
from .material import TL, TS


@njit(cache=True)
def path(nodes, i, j, px, py, pz, u, v, w):
    """Find the first entering intersection and both derivatives of its patch."""
    ny, nx = nodes.shape[0] - 1, nodes.shape[1] - 1
    lo = 0.0
    while 0 <= i < nx and 0 <= j < ny:
        a = nodes[j, i]
        sx = nodes[j, i + 1] - a
        sy = nodes[j + 1, i] - a
        cross = nodes[j + 1, i + 1] - a - sx - sy
        dx, dy = px - i, py - j
        z = a + sx * dx + sy * dy + cross * dx * dy
        tx = (i + (u > 0) - px) / u if abs(u) > 1e-14 else np.inf
        ty = (j + (v > 0) - py) / v if abs(v) > 1e-14 else np.inf
        hi = min(tx, ty)
        distance = intersect(
            pz - z,
            w - sx * u - sy * v - cross * (u * dy + v * dx),
            -cross * u * v,
            lo,
            hi,
        )
        if distance > 0:
            px += distance * u
            py += distance * v
            pz += distance * w
            return i, j, px, py, pz, sx + cross * (py - j), sy + cross * (px - i)
        if hi == np.inf:
            break
        if tx <= ty:
            i += 1 if u > 0 else -1
        if ty <= tx:
            j += 1 if v > 0 else -1
        lo = hi
    return -1, -1, px, py, pz, 0.0, 0.0


@njit(cache=True)
def trace(nodes, wx, wy, capture, air, angle, budget=32):
    ny, nx = capture.shape
    flux = np.zeros_like(capture)
    n = wx.shape[1]
    # Nominal incident rays pass through z=air at their quadrature centres.
    start = nodes.min() - 1
    offset = (start - air) * np.tan(angle)
    escaped = unresolved = missed = 0.0
    for y in range(ny):
        for x in range(nx):
            for r in range(n * n):
                power = wx[x, r % n] * wy[y, r // n]
                if power == 0:
                    continue
                px = x + (r % n + 0.5) / n + offset
                py = y + (r // n + 0.5) / n
                pz = start
                u, v, w = np.sin(angle), 0.0, np.cos(angle)
                i, j = int(np.floor(px)), y
                for hit in range(budget):
                    i, j, px, py, pz, sx, sy = path(nodes, i, j, px, py, pz, u, v, w)
                    if i < 0:
                        if hit == 0:
                            missed += power
                        else:
                            escaped += power
                        break
                    absorb = capture[j, i] * power
                    power -= absorb
                    flux[j, i] += absorb
                    if power == 0:
                        break
                    dot = 2 * (w - sx * u - sy * v) / (1 + sx * sx + sy * sy)
                    u += dot * sx
                    v += dot * sy
                    w -= dot
                    if abs(u) + abs(v) < 1e-14 and w < 0:
                        escaped += power
                        break
                else:
                    unresolved += power
    return flux, escaped, unresolved, missed


def illuminate(height, skin, h, diameter, spot, air, settings):
    """Diameter in the plane normal to the incident beam, projected along x."""
    y, x = spot
    ny, nx = height.shape
    angle = np.deg2rad(settings.angle_deg)
    wx = gaussian_weights(nx, h, x, diameter / np.cos(angle), settings.samples)
    wy = gaussian_weights(ny, h, y, diameter, settings.samples)
    fraction = np.clip((skin - TS) / (TL - TS), 0, 1)
    capture = (
        settings.solid_absorption
        + (settings.liquid_absorption - settings.solid_absorption) * fraction
    )
    if settings.capture_slope:
        capture = np.clip(
            capture + settings.capture_slope * np.maximum(0.0, skin - TL), 0.01, 1.0
        )
    flux, out, rest, miss = trace(corners(height), wx, wy, capture, air, angle)
    return flux, out, rest, miss + max(0.0, 1 - wx.sum() * wy.sum())
