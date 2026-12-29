"""Common admissibility rules for live and archived V4 predictions."""

from math import isfinite

BLOCKING = frozenset(
    {"boundary_heating", "bounce_limit", "beam_missed", "unresolved_gas_travel"}
)
DIMENSIONS = ("depth_um", "width_um")


def admissible(row):
    return "error" not in row and BLOCKING.isdisjoint(row["warnings"])


def verify_output(row):
    geometry = row.get("interpolated", row)
    if not all(isfinite(geometry[k]) and geometry[k] >= 0 for k in DIMENSIONS):
        raise ArithmeticError("Invalid predicted geometry")
    if "coupling" in row and not 0 <= row["coupling"] <= 1 + 1e-10:
        raise ArithmeticError("Invalid absorbed fraction")


def verify_flow(row, *, gas_limit=None):
    """Check conservation and the transport limits used during the solve."""
    verify_output(row)
    if gas_limit is None:
        gas_limit = row["settings"].get("gas_limit", 0.5)
    if not 0 <= row["cfl"] <= 0.8:
        raise ArithmeticError("Invalid metal volume CFL")
    if not 0 <= row["max_gas_travel_cells"] <= gas_limit + 1e-10:
        raise ArithmeticError("Invalid gas travel distance")
    for key in (
        "thermal_residual",
        "mass_residual",
        "optical_residual",
        "gas_mass_residual",
        "gas_energy_residual",
        "gas_impulse_residual",
        "div_dt",
    ):
        if not abs(row[key]) < 1e-8:
            raise ArithmeticError(f"Unbalanced record {key}")
