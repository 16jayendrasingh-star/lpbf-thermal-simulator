"""Constitutive data for the flow solver. Sources and limits in docs/v4-physics.md."""

import json
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..coupled import material as reference
from ..material import CP, KNOTS, K

ROOM = 298.15


class Alloy(NamedTuple):
    """Immutable scalar properties in SI, also readable by Numba kernels."""

    rho: float
    solidus: float
    liquidus: float
    boiling: float
    vapor_heat: float
    gas_constant: float
    emissivity: float
    tension: float
    tension_slope: float
    viscosity: float
    activation: float
    limit: float
    solid_capture: float
    liquid_capture: float


ALLOYS = {
    "IN718": Alloy(
        reference.RHO,
        reference.TS,
        reference.TL,
        reference.TV,
        reference.VAPOR,
        reference.GAS_R,
        reference.EMISSIVITY,
        1.82,
        -3.7e-4,
        0.196e-3,
        5848.0,
        reference.LIMIT,
        0.385,
        0.34,
    ),
    "IN625": Alloy(
        8440.0,
        1563.15,
        1623.15,
        3186.15,
        6.465e6,
        8.314462618 / 0.0622,
        0.4,
        1.8,
        -3.7e-4,
        0.006,
        0.0,
        KNOTS[-1],
        0.30,
        0.30,
    ),
    "Ti64": Alloy(
        4420.0,
        1877.0,
        1923.0,
        3533.0,
        8.89e6,
        8.314462618 / 0.047867,
        0.4,
        1.4,
        -2.6e-4,
        0.005,
        0.0,
        1923.0,
        0.35,
        0.35,
    ),
}


def configuration(name):
    root = Path(__file__).resolve().parents[1]
    source = root / name
    if not source.exists():
        source = root.parents[1] / "configs" / name
    return json.loads(source.read_text())


def _thermal_table(t, cp, k, fusion, alloy, multiplier):
    energy = np.r_[0.0, np.cumsum(np.diff(t) * (cp[1:] + cp[:-1]) * 0.5)]
    energy[t >= alloy.liquidus] += fusion
    k[t >= alloy.liquidus] *= multiplier
    return energy, t, k


def _titanium(alloy, multiplier):
    cfg = configuration("ti64.json")
    beta = cfg["alpha_beta_K"]
    t = np.array(
        [ROOM, beta, beta + 0.001, alloy.solidus, alloy.liquidus, 4500.0, 7200.0]
    )

    def fit(key, unit):
        data = cfg[key + "_piecewise"]
        a, b = data["solid_alpha_beta"]
        c, d = data["solid_beta"]
        return np.where(
            t <= beta,
            a + b * t,
            np.where(t < alloy.liquidus, c + d * t, data["liquid_flat_" + unit]),
        )

    return _thermal_table(
        t, fit("cp", "J_kgK"), fit("k", "W_mK"), cfg["latent_J_kg"], alloy, multiplier
    )


@lru_cache(maxsize=32)
def properties(name, liquid_k=1.0):
    """Return (specific enthalpy, temperature, conductivity) at each knot."""
    if name not in ALLOYS or not 0.5 <= liquid_k <= 2:
        raise ValueError("Invalid alloy or liquid conductivity multiplier")
    alloy = ALLOYS[name]
    if name == "IN718":
        result = reference.table(liquid_k)
    elif name == "Ti64":
        result = _titanium(alloy, liquid_k)
    else:
        t = np.r_[ROOM, KNOTS[1:], alloy.solidus, alloy.liquidus, 2100.0, 6500.0]
        cp = np.where(t < alloy.liquidus, np.interp(t, KNOTS, CP), 500.0)
        k = np.where(t < alloy.liquidus, np.interp(t, KNOTS, K), 23.2)
        result = _thermal_table(t, cp, k, 290000.0, alloy, liquid_k)
    for a in result:
        a.setflags(write=False)
    return result
