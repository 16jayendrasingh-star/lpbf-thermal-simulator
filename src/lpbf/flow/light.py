"""Beam quadrature and conservative deposition at continuous hit locations."""

from math import cos, floor, sin, sqrt, tan

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter

from ..coupled.light import path
from ..optics3d import corners, gaussian_weights


@njit(cache=True)
def oblique(normal, cosine):
    """Unpolarized good-conductor approximation anchored at normal incidence."""
    if normal >= 1.0 or cosine >= 1.0:
        return normal
    # Blend continuously to a perfect absorber beyond the metal branch.
    blend = max(0.0, (normal - 0.8) / 0.2)
    normal = min(normal, 0.8)
    # Invert A(1) = 4q/(2 + 2q + q²). The smaller root is the metal branch.
    q = 2 * normal / (2 - normal + sqrt(max(0.0, 4 - 4 * normal - normal * normal)))
    s = 4 * q * cosine / (2 + 2 * q * cosine + (q * cosine) ** 2)
    p = 4 * q * cosine / (2 * cosine * cosine + 2 * q * cosine + q * q)
    return blend + (1.0 - blend) * 0.5 * (s + p)


@njit(cache=True)
def deposit(flux, capture, px, py, energy, cosine, angular):
    """Scatter reflected hits bilinearly, with a matched gather for capture."""
    ny, nx = flux.shape
    x, y = floor(px - 0.5), floor(py - 0.5)
    fx, fy = px - 0.5 - x, py - 0.5 - y
    total = 0.0
    for j in range(2):
        for i in range(2):
            weight = (fx if i else 1 - fx) * (fy if j else 1 - fy)
            a, b = max(0, min(y + j, ny - 1)), max(0, min(x + i, nx - 1))
            normal = capture[a, b]
            part = weight * energy * (oblique(normal, cosine) if angular else normal)
            flux[a, b] += part
            total += part
    return total


@njit(cache=True)
def trace(nodes, wx, wy, capture, air, angle, angular):
    ny, nx = capture.shape
    flux = np.zeros_like(capture)
    n = wx.shape[1]
    start = nodes.min() - 1
    offset = (start - air) * tan(angle)
    out = miss = rest = 0.0
    for y in range(ny):
        for x in range(nx):
            for r in range(n * n):
                energy = wx[x, r % n] * wy[y, r // n]
                if energy < 1e-18:
                    miss += energy
                    continue
                px = x + (r % n + 0.5) / n + offset
                py = y + (r // n + 0.5) / n
                pz = start
                u, v, w = sin(angle), 0.0, cos(angle)
                i, j = floor(px), y
                for hit in range(48):
                    i, j, px, py, pz, sx, sy = path(nodes, i, j, px, py, pz, u, v, w)
                    if i < 0:
                        if hit:
                            out += energy
                        else:
                            miss += energy
                        break
                    dot = w - sx * u - sy * v
                    norm2 = 1 + sx * sx + sy * sy
                    cosine = max(0.0, min(1.0, dot / sqrt(norm2)))
                    if not hit and angle == 0.0:
                        # Keep the exact incident Gaussian integral on vertical rays.
                        a = capture[j, i]
                        part = energy * (oblique(a, cosine) if angular else a)
                        flux[j, i] += part
                    else:
                        part = deposit(flux, capture, px, py, energy, cosine, angular)
                    energy = max(0.0, energy - part)
                    if energy < 1e-18:
                        rest += energy
                        break
                    q = 2 * dot / norm2
                    u, v, w = u + q * sx, v + q * sy, w - q
                    if abs(u) + abs(v) < 1e-14 and w < 0:
                        out += energy
                        break
                else:
                    rest += energy
    return flux, out, rest, miss


def illuminate(depth, skin, spot, air, scan, options):
    alloy = scan.material
    angle = np.deg2rad(options.angle_deg)
    h = options.h_um * 1e-6
    d = scan.beam_um * 1e-6
    wx = gaussian_weights(
        depth.shape[1], h, spot[1], d / np.cos(angle), options.samples
    )
    wy = gaussian_weights(depth.shape[0], h, spot[0], d, options.samples)
    fraction = np.clip(
        (skin - alloy.solidus) / (alloy.liquidus - alloy.solidus), 0.0, 1.0
    )
    solid = options.solid_absorption or alloy.solid_capture
    liquid = options.liquid_absorption or alloy.liquid_capture
    capture = np.clip(
        solid
        + (liquid - solid) * fraction
        + options.capture_slope * np.maximum(0.0, skin - alloy.liquidus),
        0.01,
        1.0,
    )
    flux, out, rest, miss = trace(
        corners(depth), wx, wy, capture, air, angle, options.angular
    )
    if options.spread_um:
        flux = gaussian_filter(flux, options.spread_um / options.h_um, mode="reflect")
    return flux, out, rest, miss + max(0.0, 1.0 - wx.sum() * wy.sum())
