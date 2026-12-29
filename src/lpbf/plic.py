"""Experimental geometric VOF on the V4 carrier grid. Coordinates are z, y, x."""

import numpy as np
from numba import njit
from scipy.ndimage import label

from .flow3d import Grid


@njit(cache=True)
def fraction(n, offset):
    """Exact volume of n dot x <= offset in a unit cube by inclusion-exclusion."""
    s = offset
    a = np.zeros(3)
    k = 0
    denom = 1.0
    for i in range(3):
        if abs(n[i]) > 1.0e-8:
            s -= min(n[i], 0.0)
            a[k] = abs(n[i])
            k += 1
            denom *= k * abs(n[i])
    if s <= 0:
        return 0.0
    if s >= a.sum():
        return 1.0
    reverse = s > a.sum() / 2
    if reverse:
        s = a.sum() - s
    # Integrate the longest dimension analytically to avoid cancellation
    # when the plane is almost parallel to a coordinate face.
    if a[0] > a[1]:
        a[0], a[1] = a[1], a[0]
    if a[1] > a[2]:
        a[1], a[2] = a[2], a[1]
    if a[0] > a[1]:
        a[0], a[1] = a[1], a[0]
    if s <= a[2] and s >= a[0] + a[1]:
        val = (s - 0.5 * (a[0] + a[1])) / a[2]
    else:
        val = 0.0
        for mask in range(1 << k):
            b = s
            sign = 1.0
            for i in range(k):
                if mask & (1 << i):
                    b -= a[2 - i]
                    sign = -sign
            val += sign * max(0.0, b) ** k
        val = min(1.0, max(0.0, val / denom))
    return 1.0 - val if reverse else val


@njit(cache=True)
def swept(n, fill, length, positive):
    """Clip a reconstructed plane to the donor slab on the outgoing face."""
    if length == 0 or fill <= 0:
        return 0.0
    if fill >= 1:
        return length
    if length >= 1:
        return fill
    scale = np.abs(n).sum()
    if scale < 1.0e-12:
        return length * fill
    n = n / scale
    lo = np.minimum(n, 0.0).sum()
    hi = lo + 1
    for _ in range(44):
        mid = (lo + hi) * 0.5
        if fraction(n, mid) < fill:
            lo = mid
        else:
            hi = mid
    offset = (lo + hi) * 0.5
    if positive:
        offset -= n[0] * (1 - length)
    n[0] *= length
    return min(fill, length * fraction(n, offset))


@njit(cache=True)
def fluxes(q, vol, mass, enthalpy, normal):
    f = np.zeros_like(q)
    e = np.zeros_like(q)
    for i, j, k in np.ndindex(q.shape):
        m = mass[i, j, k]
        if m <= 0:
            continue
        v = vol[i, j, k]
        u = enthalpy[i, j, k] / m
        left = max(0.0, -q[i - 1, j, k])
        right = max(0.0, q[i, j, k])
        if not (left or right):
            continue
        # Bound the two disjoint slabs by the remaining phase volumes.
        # Correct roundoff in nearly axis-aligned plane integrations at the
        # common face, never by removing mass from the receiving cells.
        n = normal[:, i, j, k]
        if left:
            take = v * swept(n, m / v, left / v, False)
            take = min(left, m, max(take, m - (v - left), 0.0))
            f[i - 1, j, k] = -take
            e[i - 1, j, k] = -take * u
        else:
            take = 0.0
        if right:
            send = v * swept(n, m / v, right / v, True)
            send = min(right, m - take, max(send, m - take - (v - left - right), 0.0))
            f[i, j, k] = send
            e[i, j, k] = send * u
    return f, e


class GeometricGrid(Grid):
    """Conservative split sweeps with intermediate carrier volumes."""

    def transport(self, fields, v, dt):
        if (
            not np.isfinite(dt)
            or dt <= 0
            or len(fields) != 2
            or len(v) != 3
            or any(
                a.shape != self.shape or not np.isfinite(a).all() for a in (*fields, *v)
            )
        ):
            raise ValueError("Invalid VOF input")
        m, e = fields
        if m.min() < -1.0e-10 or m.max() > 1 + 1.0e-10 or np.any((m == 0) & (e != 0)):
            raise ValueError("Invalid phase or energy")
        if np.any(v[0][-1]) or np.max(abs(self.divergence(v))) * dt > 1.0e-10:
            raise ArithmeticError("Expected impermeable walls and projected velocity")
        q = [u * (dt / self.h) for u in v]
        outgoing = sum(
            np.maximum(u, 0) - np.minimum(np.roll(u, 1, i), 0) for i, u in enumerate(q)
        )
        cfl = float(outgoing.max())
        if cfl > 0.8:
            raise ArithmeticError("Volume CFL exceeded")
        vol = np.ones(self.shape)
        for i, u in enumerate(q):
            if not np.any(u):
                continue
            a = m / vol
            indices = [i, *[d for d in range(3) if d != i]]
            n = np.stack([self.shift(a, d, 1) - self.shift(a, d, -1) for d in indices])
            f, b = fluxes(
                *(np.moveaxis(x, i, 0) for x in (u, vol, m, e)),
                np.moveaxis(n, i + 1, 1),
            )
            vol -= self.diff(u, i)
            m = m - self.diff(np.moveaxis(f, 0, i), i)
            e = e - self.diff(np.moveaxis(b, 0, i), i)
            if np.any(m < -1.0e-10) or np.any(m > vol + 1.0e-10):
                raise ArithmeticError("Invalid swept fraction")
            e = np.where(m <= 0, 0.0, e)
            m = np.clip(m, 0.0, vol)
        return [np.minimum(m, 1.0), e], cfl

    def capillary(self, a, sigma, rho, curvature=None):
        """Use the projection gradient stencil for balanced surface tension."""
        if rho <= 0 or sigma < 0:
            raise ValueError("Invalid fluid properties")
        if curvature is None:

            def derivative(x, i):
                return (self.shift(x, i, -1) - self.shift(x, i, 1)) / (2 * self.h)

            g = [derivative(a, i) for i in range(3)]
            norm = np.sqrt(sum(x * x for x in g) + 1.0e-20)
            curvature = -sum(derivative(x / norm, i) for i, x in enumerate(g))
        k = np.broadcast_to(curvature, self.shape)
        return [
            sigma
            / (rho * self.h)
            * 0.5
            * (k + self.shift(k, i, -1))
            * (self.shift(a, i, -1) - a)
            for i in range(3)
        ]


def cavities(metal):
    """Six-connected enclosed gas components in a finite observation box."""
    if (
        metal.ndim != 3
        or not np.isfinite(metal).all()
        or metal.min() < 0
        or metal.max() > 1
    ):
        raise ValueError("Invalid VOF fractions")
    ids, n = label(metal < 0.5)
    exterior = set()
    for i in range(3):
        exterior.update(np.unique(np.take(ids, [0, -1], axis=i)))
    amounts = np.bincount(ids.ravel(), weights=(1 - metal).ravel())
    return [float(amounts[i]) for i in range(1, n + 1) if i not in exterior]
