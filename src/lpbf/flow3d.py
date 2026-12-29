"""Staggered incompressible momentum and conservative volume transport.

Arrays use (z, y, x). Each velocity lives on its cell's positive face.
Horizontal boundaries are periodic. The vertical boundaries are slip walls.
"""

import numpy as np


class Grid:
    def __init__(self, shape, h, xp=np):
        if len(shape) != 3 or min(shape) < 4 or not np.isfinite(h) or h <= 0:
            raise ValueError("Invalid 3D grid")
        self.shape, self.h, self.xp = shape, h, xp
        nz, ny, nx = shape
        # Even extension gives a cell-centred Neumann solve in z.
        eigen = 0
        for axis, n in enumerate((2 * nz, ny, nx)):
            index = xp.arange(n if axis != 2 else n // 2 + 1)
            dims = [1] * 3
            dims[axis] = -1
            eigen = eigen + 4 * xp.sin(np.pi * index / n).reshape(dims) ** 2
        eigen[0, 0, 0] = 1
        self.inv = 1 / eigen
        self.inv[0, 0, 0] = 0

    def shift(self, a, i, d):
        b = self.xp.roll(a, d, axis=i)
        if i == 0:
            if d == 1:
                b[0] = a[0]
            else:
                b[-1] = a[-1]
        return b

    def diff(self, face, i):
        prev = self.xp.roll(face, 1, axis=i)
        if i == 0:
            prev[0] = 0
        return face - prev

    def divergence(self, v):
        return sum(self.diff(u, i) for i, u in enumerate(v)) / self.h

    def project(self, v):
        """Subtract the face gradient of the pressure impulse per density."""
        xp = self.xp
        v[0][-1] = 0
        rhs = self.divergence(v)
        even = xp.concatenate((rhs, rhs[::-1]))
        p = xp.fft.irfftn(-xp.fft.rfftn(even) * self.inv, s=even.shape, axes=(0, 1, 2))[
            : self.shape[0]
        ]
        for i in range(3):
            v[i] -= self.h * (self.shift(p, i, -1) - p)
        return v

    def momentum(self, v, force, nu, dt, drag):
        """Explicit donor-cell advection, viscosity and implicit local drag."""
        out = []
        for i, u in enumerate(v):
            rhs = force[i]
            for j, w in enumerate(v):
                adv = 0.5 * (w + self.shift(w, i, -1))
                up = self.shift(u, j, -1)
                flux = self.xp.maximum(adv, 0) * u + self.xp.minimum(adv, 0) * up
                if j == 0:
                    flux[-1] = 0
                lap = up + self.shift(u, j, 1) - 2 * u
                if i == j == 0:
                    lap[0] -= u[0]
                rhs = rhs + (nu / self.h * lap - self.diff(flux, j)) / self.h
            out.append((u + dt * rhs) / (1 + dt * drag[i]))
        return self.project(out)

    def transport(self, fields, v, dt):
        """Use identical face weights for metal volume and volumetric enthalpy."""
        xp = self.xp
        outgoing = 0
        updates = [0] * len(fields)
        for i, velocity in enumerate(v):
            q = velocity * (dt / self.h)
            positive = xp.maximum(q, 0)
            negative = xp.minimum(q, 0)
            incoming = xp.roll(negative, 1, axis=i)
            if i == 0:
                incoming[0] = 0
            outgoing = outgoing + positive - incoming
            for k, field in enumerate(fields):
                flux = positive * field + negative * self.shift(field, i, -1)
                updates[k] = updates[k] - self.diff(flux, i)
        cfl = float(xp.max(outgoing))
        if not 0 <= cfl <= 0.95 or float(xp.max(xp.abs(v[0][-1]))) > 1e-12:
            raise ArithmeticError("Invalid wall flux or transport CFL")
        return [a + b for a, b in zip(fields, updates, strict=True)], cfl


def split_cells(a):
    """Prolong a cell average conservatively in all dimensions."""
    for i in range(a.ndim):
        a = a.repeat(2, axis=i)
    return a


def split_faces(grid, v):
    """Duplicate transverse flux density and average opposing faces inside a cell."""
    result = []
    for i, u in enumerate(v):
        previous = grid.xp.roll(u, 1, axis=i)
        if i == 0:
            previous[0] = 0
        refined = split_cells(u)
        index = [slice(None)] * 3
        index[i] = slice(None, None, 2)
        refined[tuple(index)] = split_cells((u + previous) * 0.5)[tuple(index)]
        result.append(refined)
    return result
