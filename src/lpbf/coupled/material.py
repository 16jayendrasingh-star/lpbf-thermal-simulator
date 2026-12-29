"""IN718 properties for V4. Units are SI. See docs/v4-physics.md."""

import json
from pathlib import Path

import numpy as np
from numba import njit

T0 = 298.15
TS = 1528.0
TL = 1610.0
TV = 3120.0
LIMIT = 2100.0
RHO = 8190.0  # constant for incompressible transport
FUSION = 227000.0
VAPOR = 7.34e6
GAS_R = 8.314462618 / 0.0586934  # nickel proxy
EMISSIVITY = 0.50
SIGMA = 5.670374419e-8


def table(liquid_k=1.0):
    """Piecewise linear enthalpy. Integrate heat capacity before adding latent heat."""
    if not np.isfinite(liquid_k) or not 0.5 <= liquid_k <= 2:
        raise ValueError("Invalid conductivity multiplier")
    root = Path(__file__).resolve().parents[1]
    source = root / "in718.json"
    if not source.exists():
        source = root.parents[1] / "configs/in718.json"
    data = json.loads(source.read_text())
    celsius = np.asarray(data["knots_C"], float)
    # Smoothly join the low-temperature data and the measured solid fit.
    t = np.r_[T0, celsius[1:] + 273.15, 1000.0, TS, TL, LIMIT, 6500.0]
    cp = np.r_[
        np.interp(t[0] - 273.15, celsius, data["cp_J_kgK"]),
        data["cp_J_kgK"][1:],
        652.0,
        652.0,
        778.0,
        778.0,
        778.0,
    ]
    k = np.r_[
        np.interp(t[0] - 273.15, celsius, data["k_W_mK"]),
        data["k_W_mK"][1:],
        5.884 + 0.01654 * np.array([1000.0, TS]),
        liquid_k * (4.952 + 0.0136 * np.array([TL, LIMIT, LIMIT])),
    ]
    h = np.r_[0.0, np.cumsum(np.diff(t) * (cp[:-1] + cp[1:]) * 0.5)]
    h[t >= TL] += FUSION
    return h, t, k


@njit(cache=True, inline="always")
def state(u, table):
    """Inverse temperature and conductivity, including the mushy enthalpy jump."""
    h, t, k = table
    if u < -1e-6 or u > h[-1] or not np.isfinite(u):
        raise ArithmeticError("Enthalpy outside material table")
    i = 0
    while u > h[i + 1]:
        i += 1
    f = (u - h[i]) / (h[i + 1] - h[i])
    return t[i] + f * (t[i + 1] - t[i]), k[i] + f * (k[i + 1] - k[i])


@njit(cache=True)
def saturation(t):
    """Nickel-equivalent pressure anchored to the IN718 vaporization proxy."""
    return 101325.0 * np.exp((VAPOR / GAS_R) * (1.0 / TV - 1.0 / t))


@njit(cache=True)
def surface_balance(m, energy, dt_over_rho_h, area, partial_pa, properties):
    """Implicit latent loss. Return remaining mass, enthalpy, recoil and budgets.

    The unknown u is specific enthalpy of surviving metal. Sensible energy of
    removed metal cancels from the nonlinear balance, then leaves with vapor.
    """
    exposure = dt_over_rho_h * area
    lo = 0.0
    hi = min(energy / m, properties[0][-1])
    # With no evaporation the radiative term is small over a thermal step.
    if hi < properties[0][-4]:  # solidus
        temp, _ = state(hi, properties)
        radiation = exposure * EMISSIVITY * SIGMA * (temp**4 - T0**4)
        return m, energy - radiation, 0.0, 0.0, 0.0, radiation
    for _ in range(42):
        u = (lo + hi) * 0.5
        temp, _ = state(u, properties)
        pressure = max(0.0, saturation(temp) - partial_pa) if temp > TS else 0.0
        dm = exposure * pressure / np.sqrt(2 * np.pi * GAS_R * temp)
        radiation = exposure * EMISSIVITY * SIGMA * (temp**4 - T0**4)
        discrepancy = m * u + dm * VAPOR + radiation - energy
        if discrepancy > 0:
            hi = u
        else:
            lo = u
    if dm > 0.25 * m or abs(discrepancy) > 1e-3:
        raise ArithmeticError("Vaporization or thermal step too large")
    lost = dm * (VAPOR + u)
    return m - dm, energy - lost - radiation, 0.54 * pressure, dm, lost, radiation
