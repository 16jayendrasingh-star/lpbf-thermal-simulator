"""Finite-volume transport on vertically stretched transverse columns."""

import numpy as np
from numba import njit


@njit(cache=True)
def thickness(height, h, nz):
    """Layer thickness at column centres, with bottom fixed at nz*h."""
    dz = h - (height[:-1] + height[1:]) * (0.5 / nz)
    if not np.all(np.isfinite(dz)) or dz.min() <= 0:
        raise ArithmeticError("Collapsed column")
    return dz


@njit(cache=True)
def remap(u, old, new, h):
    """Move the grid in place. Flux units are swept area per unit width (m).

    Lateral displacement travels in the surface layer. Below it the material
    is stationary, so only mesh sweep crosses internal horizontal faces.
    """
    nz, n = u.shape
    if len(old) != n + 1 or len(new) != n + 1 or h <= 0 or nz < 1 or n < 1:
        raise ValueError("Invalid grid")
    a = thickness(old, h, nz)
    b = thickness(new, h, nz)
    change = new - old
    sweep = (change[:-1] + change[1:]) * 0.5
    flux = np.zeros(n + 1)
    for j in range(n):
        flux[j + 1] = flux[j] + sweep[j]
    if abs(flux[n]) > 1e-11 * h * n:
        raise ArithmeticError("Unbalanced surface motion")
    flux[n] = 0.0
    courant = 0.0
    for j in range(n):
        outgoing = (
            max(-flux[j], 0.0)
            + max(flux[j + 1], 0.0)
            + max(-sweep[j], 0.0) * (1 - 1 / nz)
        )
        courant = max(courant, outgoing / a[j], abs(sweep[j]) * (1 - 1 / nz) / a[j])
    if courant > 1:
        raise ArithmeticError("Surface remap CFL exceeded")
    for j in range(1, n):
        flux[j] *= u[0, j - 1] if flux[j] > 0 else u[0, j]
    for j in range(n):
        if sweep[j] == 0 and flux[j] == flux[j + 1]:
            continue
        incoming = flux[j] - flux[j + 1]
        for k in range(nz):
            outgoing = 0.0
            if k + 1 < nz:
                q = -sweep[j] * (1 - (k + 1) / nz)
                outgoing = q * (u[k, j] if q > 0 else u[k + 1, j])
            u[k, j] = (u[k, j] * a[j] + incoming - outgoing) / b[j]
            incoming = outgoing
    return courant


@njit(cache=True)
def diffuse(p, dz, h, scale, delta):
    """Shared conductance through vertical overlaps and horizontal faces.

    Accumulate increments normalized to the reference square area h².
    """
    nz, n = p.shape
    for j in range(n):
        for k in range(1, nz):
            f = scale * h / dz[j] * (p[k, j] - p[k - 1, j])
            delta[k - 1, j] += f
            delta[k, j] -= f
        if j == 0:
            continue
        # March upward from the common base in physical coordinates.
        left = right = 0
        bottom = 0.0
        while left < nz and right < nz:
            a = (left + 1) * dz[j - 1]
            b = (right + 1) * dz[j]
            top = min(a, b)
            f = (
                scale
                * (top - bottom)
                / h
                * (p[nz - 1 - right, j] - p[nz - 1 - left, j - 1])
            )
            delta[nz - 1 - left, j - 1] += f
            delta[nz - 1 - right, j] -= f
            bottom = top
            if a <= b:
                left += 1
            if b <= a:
                right += 1


@njit(cache=True)
def move(u, old, new, h):
    """Subcycle a linear surface trajectory until each transfer is bounded."""
    nz, n = u.shape
    minimum = min(thickness(old, h, nz).min(), thickness(new, h, nz).min())
    change = new - old
    total = largest = 0.0
    for j in range(n):
        s = (change[j] + change[j + 1]) * 0.5
        total += s
        largest = max(largest, abs(total))
    count = max(
        1, int(np.ceil((2 * largest + np.max(np.abs(change))) / (0.9 * minimum)))
    )
    if count > 256:
        raise ArithmeticError("Excessive surface motion")
    prev = old
    for i in range(count):
        target = new if i + 1 == count else old + change * ((i + 1) / count)
        remap(u, prev, target, h)
        prev = target
    return count
