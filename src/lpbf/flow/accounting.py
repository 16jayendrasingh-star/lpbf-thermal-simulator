"""Accepted-step mass, momentum, energy and optical balances."""

from dataclasses import dataclass, field

import numpy as np

from ..coupled import gas
from ..coupled.material import GAS_R, TV
from .materials import ROOM


@dataclass
class Ledger:
    initial: float
    scale: float
    incident: float
    removed: float = 0.0
    loss: float = 0.0
    radiation: float = 0.0
    absorbed: float = 0.0
    central: float = 0.0
    escaped: float = 0.0
    unresolved: float = 0.0
    missed: float = 0.0
    net_out: float = 0.0
    discarded: float = 0.0
    gas_peak: float = 0.0
    gas_travel: float = 0.0
    gas_steps: int = 0
    exhaust: np.ndarray = field(default_factory=lambda: np.zeros(4))
    impulse: np.ndarray = field(default_factory=lambda: np.zeros(2))
    absolute: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def emit(self, vapor, source, depth, dt, h, alloy, options):
        if not options.vapor_feedback:
            self.exhaust[:2] += source[:2].sum(axis=(1, 2))
            return
        vent, travel, peak, n, delta, total = gas.advance(
            vapor,
            source,
            depth,
            dt,
            options.wind_m_s,
            h,
            options.gas_layer_um * 1e-6,
            options.gas_limit,
        )
        self.exhaust += vent
        self.impulse += delta
        self.absolute += total
        self.gas_peak = max(
            self.gas_peak, peak * (alloy.gas_constant * alloy.boiling) / (GAS_R * TV)
        )
        self.gas_steps += n
        self.gas_travel = max(self.gas_travel, travel)

    def report(self, m, e, vapor, h):
        stored = (vapor.sum(axis=(1, 2)) + self.exhaust) * h**2
        if self.absorbed <= 0:
            raise ArithmeticError("No energy absorbed")
        residuals = {
            "mass_residual": float(
                (m.sum() + self.removed + self.net_out - self.initial) / self.initial
            ),
            "thermal_residual": float(
                (e.sum() + self.discarded + self.radiation + self.loss - self.absorbed)
                / self.absorbed
            ),
            "optical_residual": float(
                (
                    self.absorbed * self.scale
                    + self.escaped
                    + self.unresolved
                    + self.missed
                )
                / self.incident
                - 1
            ),
            "gas_mass_residual": float(
                (stored[0] - self.removed * self.scale) / (self.initial * self.scale)
            ),
            "gas_energy_residual": float(
                (stored[1] - self.loss * self.scale) / self.incident
            ),
            "gas_impulse_residual": float(
                np.max(
                    np.abs(stored[2:] - self.impulse * h**2)
                    / np.maximum(self.absolute * h**2, 1e-24)
                )
            ),
        }
        if not all(abs(v) < 1e-8 for v in residuals.values()):
            raise ArithmeticError(f"Unbalanced run {residuals}")
        return {
            **residuals,
            "gas_steps": self.gas_steps,
            "gas_peak_Pa": self.gas_peak,
            "max_gas_travel_cells": self.gas_travel,
            "coupling": self.absorbed * self.scale / self.incident,
            "central_coupling": self.central * self.scale / (0.6 * self.incident),
            "escaped": self.escaped / self.incident,
            "unresolved": self.unresolved / self.incident,
            "missed": self.missed / self.incident,
            "mass_loss_kg": self.removed * self.scale,
            "vapor_J": self.loss * self.scale,
            "absorbed_J": self.absorbed * self.scale,
            "radiation_J": self.radiation * self.scale,
            "exported_heat_J": self.discarded * self.scale,
            "vapor_in_domain_kg": float(vapor[0].sum() * h**2),
        }


def warnings(row, alloy, options):
    result = [
        "single_valued_surface",
        "effective_film",
        "reduced_vapor" if options.vapor_feedback else "vapor_escapes",
    ]
    if options.window_um:
        result.append("open_trailing_boundary")
    for test, flag in (
        (row["max_gas_travel_cells"] > 1 + 1e-10, "unresolved_gas_travel"),
        (row["gas_peak_Pa"] > 101325.0, "high_vapor_pressure"),
        (row["peak_K"] > alloy.limit, "properties_extrapolated"),
        (row["peak_K"] > alloy.boiling, "boiling_proxy"),
        (row["boundary_K"] - ROOM > 0.01 * (row["peak_K"] - ROOM), "boundary_heating"),
        (row["unresolved"] > 1e-4, "bounce_limit"),
        (row["missed"] > 1e-4, "beam_missed"),
    ):
        if test:
            result.append(flag)
    return result
