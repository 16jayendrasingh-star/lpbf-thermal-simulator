"""Specular paths on a continuous, bilinear metal surface. Coordinates in cells."""

import numpy as np
from numba import njit
from scipy.special import ndtr


def gaussian_weights(n, h, centre, diameter, samples):
    """Incident fractions on a centred axis, one row per cell. D4σ units match h."""
    edges = (np.arange(n * samples + 1) / samples - n / 2) * h
    z = (edges - centre) * (4 / diameter)
    # Evaluate differences in the nearer tail to avoid cancellation near CDF=1.
    lo, hi = z[:-1], z[1:]
    weights = np.where(lo >= 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))
    return weights.reshape(n, samples)


@njit(cache=True)
def intersect(b, c, d, lo, hi):
    """First entry from gas for b + c*t + d*t² (ray depth minus surface)."""
    if abs(d) < 1e-14:
        if c <= 0:
            return -1.0
        t = -b / c
    else:
        disc = c * c - 4 * d * b
        if disc <= 0:
            return -1.0
        root = np.sqrt(disc)
        # Only the root with positive derivative enters the metal.
        t = -2 * b / (c + root) if c > 0 else (root - c) / (2 * d)
    if t > 1e-8 and lo - 1e-10 <= t <= hi + 1e-10:
        return t
    return -1.0


@njit(cache=True)
def bundle(nodes, beam, absorption, budget=32, samples=1, weights=None):
    """Vertical subcell rays, exact grid traversal and specular reflection."""
    ny, nx = nodes.shape[0] - 1, nodes.shape[1] - 1
    if (
        (beam is not None and beam.shape != (ny, nx))
        or (beam is None) == (weights is None)
        or not 0 < absorption <= 1
        or samples < 1
        or budget < 1
    ):
        raise ValueError("Invalid ray grid or settings")
    if weights is not None and (
        weights[0].shape != (ny, samples) or weights[1].shape != (nx, samples)
    ):
        raise ValueError("Invalid subcell weights")
    captured = np.zeros((ny, nx))
    escaped = unresolved = 0.0
    for y in range(ny):
        for x in range(nx):
            if beam is not None and beam[y, x] == 0:
                continue
            for r in range(samples**2):
                i, j = x, y
                px = x + (r % samples + 0.5) / samples
                py = y + (r // samples + 0.5) / samples
                pz = 0.0
                u, v, w = 0.0, 0.0, 1.0
                energy = 0.0
                if beam is not None:
                    energy = beam[y, x] / samples**2
                elif weights is not None:
                    energy = weights[0][y, r // samples] * weights[1][x, r % samples]
                    if energy == 0:
                        continue
                first = True
                lo = 0.0
                remaining = budget
                while 0 <= i < nx and 0 <= j < ny and remaining > 0:
                    a = nodes[j, i]
                    sx = nodes[j, i + 1] - a
                    sy = nodes[j + 1, i] - a
                    cross = nodes[j + 1, i + 1] - a - sx - sy
                    dx = px - i
                    dy = py - j
                    surface = a + sx * dx + sy * dy + cross * dx * dy
                    tx = (i + (u > 0) - px) / u if abs(u) > 1e-14 else np.inf
                    ty = (j + (v > 0) - py) / v if abs(v) > 1e-14 else np.inf
                    hi = min(tx, ty)
                    if first:
                        pz = surface
                        first = False
                    else:
                        t = intersect(
                            pz - surface,
                            w - sx * u - sy * v - cross * (u * dy + v * dx),
                            -cross * u * v,
                            lo,
                            hi,
                        )
                        if t < 0:
                            if hi == np.inf:
                                break
                            if tx <= ty:
                                i += 1 if u > 0 else -1
                            if ty <= tx:
                                j += 1 if v > 0 else -1
                            lo = hi
                            continue
                        px += t * u
                        py += t * v
                        pz += t * w
                    captured[j, i] += absorption * energy
                    energy *= 1 - absorption
                    remaining -= 1
                    ax = sx + cross * (py - j)
                    ay = sy + cross * (px - i)
                    dot = 2 * (w - ax * u - ay * v) / (1 + ax * ax + ay * ay)
                    u += dot * ax
                    v += dot * ay
                    w -= dot
                    lo = 0.0
                    if abs(u) + abs(v) < 1e-14 or energy == 0.0:
                        remaining = -1
                        break
                if remaining == 0:
                    unresolved += energy
                else:
                    escaped += energy
    return captured, escaped, unresolved


@njit(cache=True)
def corners(height):
    ny, nx = height.shape
    nodes = np.zeros((ny + 1, nx + 1))
    for j in range(ny + 1):
        for i in range(nx + 1):
            for b in (max(0, j - 1), min(j, ny - 1)):
                for a in (max(0, i - 1), min(i, nx - 1)):
                    nodes[j, i] += 0.25 * height[b, a]
    return nodes
