"""Quasi-steady Gaussian beam with a finite, uniformly heated vertical segment.

Gan et al. (2021), doi:10.1038/s41467-021-22704-0, motivate a length
scale. Its use for heat deposition and the surface/wall split are hypotheses.
The result measures the solidus envelope, never the vapor depression itself.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import expm1, isfinite, pi, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf, roots_legendre

from .flow.materials import ROOM, properties
from .flow.settings import Scan


@dataclass(frozen=True)
class ReducedSettings:
    order: int = 48
    stations: int = 161
    depth_fraction: float = 2.0 / 3.0
    surface_weight: float = 1.0
    capture: float | None = None
    conductivity: float = 1.0

    def __post_init__(self):
        if (
            type(self.order) is not int
            or not 12 <= self.order <= 192
            or type(self.stations) is not int
            or not 41 <= self.stations <= 1001
        ):
            raise ValueError("Invalid quadrature resolution")
        if any(
            isinstance(a, bool) or not isinstance(a, (int, float)) or not isfinite(a)
            for a in (
                self.depth_fraction,
                self.surface_weight,
                self.conductivity,
                self.capture if self.capture is not None else 0.0,
            )
        ):
            raise ValueError("Expected finite heat-source parameters")
        if not (
            0 <= self.depth_fraction <= 2
            and 0 <= self.surface_weight <= 10
            and 0.25 <= self.conductivity <= 4
            and (self.capture is None or 0 < self.capture <= 1)
        ):
            raise ValueError("Invalid heat-source parameters")


@lru_cache(maxsize=12)
def rule(order):
    x, w = roots_legendre(order)
    return (x + 1.0) * 0.5, w * 0.5


class HeatKernel:
    """Stationary half-space Green function integrated in square root of age."""

    def __init__(self, lag, speed, radius, alpha, order):
        # Each station has its own integration window. At either discarded
        # tail, the beam is at least 12 diffused standard deviations away.
        lag = np.atleast_1d(lag)[:, None]
        centre = np.maximum(lag / speed, 0.0)
        sigma = radius * 0.5
        width = 12 * np.sqrt(sigma**2 + 2 * alpha * centre) / speed
        lo = np.sqrt(np.maximum(0.0, centre - width))
        hi = np.sqrt(centre + width + 288 * alpha / speed**2)
        split = np.sqrt(centre)
        x, w = rule(order)
        u = np.hstack([lo + (split - lo) * x, split + (hi - split) * x])
        du = np.hstack([(split - lo) * w, (hi - split) * w])
        self.diffusion = 2.0 * alpha * u * u
        self.variance = sigma * sigma + self.diffusion
        self.base = (
            du
            * np.exp(-0.5 * ((speed * u * u - lag) ** 2) / self.variance)
            / (pi * self.variance)
        )
        self.u = u
        self.alpha = alpha

    def axial(self, z, length, surface):
        """Neumann image plus the source, integrated along the vertical segment."""
        # Zero-length subintervals have zero weight. Avoid 0/0 at their nodes.
        distance = np.sqrt(np.where(self.diffusion > 0, 2 * self.diffusion, 1.0))
        value = np.exp(-((z / distance) ** 2)) / sqrt(pi * self.alpha)
        if length == 0 or surface == 1:
            return value
        wall = (
            self.u
            * (erf((z + length) / distance) - erf((z - length) / distance))
            / (2 * length)
        )
        return surface * value + (1.0 - surface) * wall

    def response(self, y, z, length, surface):
        """Volumetric energy per absorbed watt (s/m³)."""
        return (
            self.base
            * self.axial(z, length, surface)
            * np.exp(-0.5 * y * y / self.variance)
        ).sum(axis=1)


def source(scan, options):
    alloy = scan.material
    h, _, k = properties(scan.alloy)
    r = scan.beam_um * 0.5e-6
    liquid_energy = alloy.rho * h[-3]
    alpha = options.conductivity * k[-3] * (alloy.liquidus - ROOM) / liquid_energy
    a = options.capture if options.capture is not None else alloy.liquid_capture
    unit = scan.power_W / (pi * liquid_energy * sqrt(alpha * scan.speed_m_s * r**3))
    length = sqrt(alpha / (scan.speed_m_s * r))
    eta = max(a, -0.7 * expm1(-0.6 * a * unit * length))
    number = eta * unit
    scale = 0.4 * max(0.0, number - 1.4) * r
    penetration = options.depth_fraction * scale
    surface = 1 / (1 + options.surface_weight * penetration / r)
    return alpha, eta, number, penetration, surface


def solve(scan: Scan, options: ReducedSettings | None = None):
    options = options or ReducedSettings()
    h, t, _ = properties(scan.alloy)
    alpha, eta, number, length, surface = source(scan, options)
    r = scan.beam_um * 0.5e-6
    threshold = scan.material.rho * h[-4]
    power = scan.power_W * eta
    # A logarithmic wake mesh resolves the beam and the diffusion tail.
    extent = max(60 * r, 8 * power / (pi * alpha * threshold))
    lag = np.r_[0.0, np.geomspace(0.002 * r, extent, options.stations - 1)]
    kernel = HeatKernel(lag, scan.speed_m_s, r, alpha, options.order)
    base = kernel.base
    surface_response = base * kernel.axial(0.0, length, surface)
    line = surface_response.sum(axis=1) * power
    peak = float(line.max())
    if line[-1] >= threshold or not isfinite(peak):
        raise ArithmeticError("Unresolved wake")

    def edge(vertical):
        def residual(distance):
            if vertical:
                a = base * kernel.axial(distance, length, surface)
            else:
                a = surface_response * np.exp(-0.5 * distance**2 / kernel.variance)
            return a.sum(axis=1).max() * power - threshold

        if peak < threshold:
            return 0.0
        return brentq(residual, 0.0, length + 0.01, xtol=1.0e-11)

    warnings = ["steady_state", "effective_source"]
    if peak / scan.material.rho > np.interp(scan.material.limit, t, h):
        warnings.append("properties_extrapolated")
    if peak / scan.material.rho > np.interp(scan.material.boiling, t, h):
        warnings.append("boiling_proxy")
    if peak < threshold:
        warnings.append("no_melt")
    return {
        "width_um": 2e6 * edge(False),
        "depth_um": 1e6 * edge(True),
        "peak_enthalpy_J_kg": peak / scan.material.rho,
        "coupling": eta,
        "keyhole_number": float(number),
        "segment_um": float(length * 1e6),
        "surface_fraction": float(surface),
        "diffusivity_m2_s": float(alpha),
        "absorbed_W": power,
        "warnings": warnings,
    }
