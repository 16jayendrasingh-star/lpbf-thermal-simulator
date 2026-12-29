"""Column-integrated vapor over the metal. No compressible plume claim."""

import numpy as np
from numba import njit

from .material import GAS_R, TV


@njit(cache=True)
def gradients(z, j, i):
    """Surface slope, horizontal positions in cells and depth in cells."""
    ny, nx = z.shape
    sx = (z[j, min(i + 1, nx - 1)] - z[j, max(i - 1, 0)]) * 0.5
    sy = (z[min(j + 1, ny - 1), i] - z[max(j - 1, 0), i]) * 0.5
    return sx, sy


@njit(cache=True)
def advect(gas, wind, dt, h, layer):
    """Remap translating gas columns with common mass, energy and impulse weights.

    The four fields are kg/m², J/m² and excess x,y momenta per area. Each
    piecewise uniform parcel moves at its initial velocity over the step.
    Contributions leaving the sides or venting upwards enter the same ledger.
    """
    _, ny, nx = gas.shape
    carrier = 1.6 * layer
    vent = np.exp(-np.sqrt(GAS_R * TV) * dt / layer)
    out = np.zeros(4)
    updated = np.zeros_like(gas)
    travel = 0.0
    for j in range(ny):
        for i in range(nx):
            if gas[0, j, i] == 0:
                continue
            inertia = carrier + gas[0, j, i]
            dx = (wind + gas[2, j, i] / inertia) * dt / h
            dy = gas[3, j, i] / inertia * dt / h
            travel = max(travel, abs(dx), abs(dy))
            x, y = int(np.floor(dx)), int(np.floor(dy))
            fx, fy = dx - x, dy - y
            for b in range(2):
                for a in range(2):
                    weight = (fx if a else 1.0 - fx) * (fy if b else 1.0 - fy)
                    jj, ii = j + y + b, i + x + a
                    for k in range(4):
                        amount = weight * gas[k, j, i]
                        if 0 <= jj < ny and 0 <= ii < nx:
                            updated[k, jj, ii] += vent * amount
                            out[k] += (1 - vent) * amount
                        else:
                            out[k] += amount
    gas[:] = updated
    return out, travel


@njit(cache=True)
def inject(gas, source, height, dt, fraction=1.0):
    """Momentum flux along the outward surface normal. z is positive down."""
    ny, nx = height.shape
    for j in range(ny):
        for i in range(nx):
            sx, sy = gradients(height, j, i)
            gas[0, j, i] += source[0, j, i] * fraction
            gas[1, j, i] += source[1, j, i] * fraction
            gas[2, j, i] += source[2, j, i] * dt * sx
            gas[3, j, i] += source[2, j, i] * dt * sy


@njit(cache=True)
def advance(gas, source, height, dt, wind, h, layer, limit):
    """Integrate the accepted step's sources uniformly over gas transport steps.

    At a fixed position, adding mass and impulse at constant rates gives a
    ratio of affine functions of time with a positive denominator. Bounding
    each velocity by both endpoint values therefore suffices before remap.
    A zero limit requests a single translation for the sensitivity control.
    """
    impulse = np.zeros_like(gas)
    inject(impulse, source, height, dt)
    carrier = 1.6 * layer
    out = np.zeros(4)
    peak = travel = elapsed = 0.0
    steps = 0
    _, ny, nx = gas.shape
    while elapsed < 1.0:
        fraction = 1.0 - elapsed
        if limit:
            speed = abs(wind)
            for j in range(ny):
                for i in range(nx):
                    if gas[0, j, i] == 0 and impulse[0, j, i] == 0:
                        continue
                    for f in (0.0, fraction):
                        mass = carrier + gas[0, j, i] + f * impulse[0, j, i]
                        u = wind + (gas[2, j, i] + f * impulse[2, j, i]) / mass
                        v = (gas[3, j, i] + f * impulse[3, j, i]) / mass
                        speed = max(speed, abs(u), abs(v))
            if speed > 0:
                fraction = min(fraction, limit * h / (speed * dt))
        for k in range(4):
            for j in range(ny):
                for i in range(nx):
                    gas[k, j, i] += fraction * impulse[k, j, i]
        peak = max(peak, gas[0].max() * GAS_R * TV / layer)
        vent, distance = advect(gas, wind, dt * fraction, h, layer)
        out += vent
        travel = max(travel, distance)
        elapsed += fraction
        steps += 1
        if steps > 512 or (limit and travel > limit + 1.0e-10):
            raise ArithmeticError("Unresolved vapor transport")
    return (
        out,
        travel,
        peak,
        steps,
        np.array([impulse[2].sum(), impulse[3].sum()]),
        np.array([np.abs(impulse[2]).sum(), np.abs(impulse[3]).sum()]),
    )
