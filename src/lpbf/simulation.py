"""Public simulation entry point. Choose the physics by passing typed settings."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from math import isfinite
from numbers import Real
from time import perf_counter

import numpy as np

from . import balanced, window
from .alloy import run_alloy, ti64_properties
from .balanced import ReducedSettings
from .flow.materials import ROOM, configuration
from .flow.settings import FlowSettings, Scan
from .flow.solver import Simulation
from .quality import admissible, verify_flow, verify_output
from .section_study import TS, dimensions
from .stage3_study import in625_properties, tabulated_in718_properties

__all__ = ["FlowSettings", "ReducedSettings", "Scan", "ThermalSettings", "run"]


@dataclass(frozen=True)
class ThermalSettings:
    """V2 surface conduction. Default settings match the IN718 comparison."""

    h_um: float = 5.0
    step_us: float = 0.35
    span_um: float = 800.0
    pad_um: float = 400.0
    absorptivity: float | None = None

    def __post_init__(self):
        for name, x in asdict(self).items():
            if name == "absorptivity" and x is None:
                continue
            if (
                isinstance(x, bool)
                or not isinstance(x, Real)
                or not isfinite(x)
                or x <= 0
            ):
                raise ValueError(f"Invalid {name}")
        if not (
            2.5 <= self.h_um <= 30
            and 0.001 <= self.step_us <= 5
            and 40 <= self.span_um <= 3000
            and 150 <= self.pad_um <= 1200
            and (self.absorptivity is None or self.absorptivity <= 1)
        ):
            raise ValueError("Invalid thermal controls")


MODELS = {"thermal": ThermalSettings, "balanced": ReducedSettings, "flow": FlowSettings}


@lru_cache(maxsize=3)
def thermal_properties(alloy):
    if alloy == "IN718":
        return tabulated_in718_properties(configuration("in718.json"))
    if alloy == "Ti64":
        return ti64_properties(configuration("ti64.json"))
    return in625_properties()


def conduction(scan, options):
    props = thermal_properties(scan.alloy)
    if scan.speed_m_s * options.step_us < options.span_um / 50000:
        raise ValueError("Thermal step budget exceeded")
    row = run_alloy(
        props,
        power_W=scan.power_W,
        speed_m_s=scan.speed_m_s,
        d4sigma_um=scan.beam_um,
        absorptivity=options.absorptivity or (0.35 if scan.alloy == "Ti64" else 0.30),
        h_um=options.h_um,
        step_us=options.step_us,
        margin_um=options.pad_um,
        track_um=options.span_um,
    )
    warnings = ["surface_conduction", "fixed_absorption"]
    if row["boiling_proxy"]:
        warnings.append("boiling_proxy")
    if row["extrapolated"]:
        warnings.append("properties_extrapolated")
    if row["edge_K"] - props["t_0"] > 0.01 * (row["peak_face_K"] - props["t_0"]):
        warnings.append("boundary_heating")
    row.update(warnings=warnings, thermal_residual=row["residual"])
    return row


def plate_section(planes):
    """Project only the midpoint rows below the original plate surface.

    Keep one cold row above the datum so the crossing routine can bracket
    the upper edge. The study independently masks the entire air region.
    """
    peak = np.pad(planes.middle[planes.air :], ((1, 0), (0, 0)), constant_values=ROOM)
    return dimensions(peak + (TS - planes.ts), 1, planes.h)


def solve_flow(scan, options):
    sim = Simulation(scan, options, None)
    row = sim.run()
    if options.sections:
        row["substrate"] = plate_section(sim.planes)
    return row


def run(scan: Scan, options: ThermalSettings | ReducedSettings | FlowSettings):
    """Return one JSON-compatible result. Failed runs have no geometry values.

    'ok' means the calculation finished without a numerical warning that
    disqualifies scoring. Model limitations remain in warnings for all runs.
    """
    if not isinstance(scan, Scan) or type(options) not in MODELS.values():
        raise TypeError("Expected a Scan and a supported settings object")
    mode = next(name for name, cls in MODELS.items() if type(options) is cls)
    record = {
        "numerical_convergence": "unchecked",
        "model": mode,
        "scan": asdict(scan),
        "settings": asdict(options),
    }
    start = perf_counter()
    try:
        if mode == "thermal":
            row = conduction(scan, options)
        elif mode == "balanced":
            row = balanced.solve(scan, options)
        elif options.window_um:
            row = window.solve(scan, options)
        else:
            row = solve_flow(scan, options)
        geometry = row.get("interpolated", row)
        if mode == "flow":
            verify_flow(row, gas_limit=options.gas_limit)
            if "substrate" in row:
                verify_output(row["substrate"])
        else:
            verify_output(row)
        record.update(
            status="ok" if admissible(row) else "unresolved",
            warnings=row["warnings"],
            depth_um=geometry["depth_um"],
            width_um=geometry["width_um"],
            coupling_pct=100.0 * row["coupling"] if mode != "thermal" else None,
            diagnostics=row,
        )
    except (ValueError, ArithmeticError) as error:
        record.update(
            status="failed",
            error=str(error),
            warnings=[],
            width_um=None,
            depth_um=None,
            coupling_pct=None,
        )
    record["runtime_s"] = perf_counter() - start
    return record
