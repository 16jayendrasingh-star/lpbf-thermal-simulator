"""Compare the final probe with a transient Gaussian half-space solution."""

import json
import resource
from dataclasses import replace
from math import exp, pi, sqrt
from pathlib import Path

from scipy.integrate import quad

from .solver import Case, solve


def reference(c, time, x, y, z):
    # Integrate contributions of surface impulses with age u².
    def kernel(u):
        variance = c.radius_m**2 / 4 + 2 * c.alpha * u * u
        offset = x + c.track_m / 2 - c.speed_m_s * (time - u * u)
        return (
            exp(-(offset**2 + y * y) / (2 * variance) - z * z / (4 * c.alpha * u * u))
            / variance
        )

    value, error = quad(kernel, 0, sqrt(time), epsrel=1e-10)
    if error > 1e-8 * abs(value):
        raise ArithmeticError("Quadrature error too large")
    return c.initial_K + c.absorptivity * c.power_W * value / (
        pi * c.density_kg_m3 * c.cp_J_kgK * sqrt(pi * c.alpha)
    )


def probe_error(c, fields):
    # Sample directly beneath the beam at scan end, at cell centres.
    i = abs(fields["x_m"] - c.track_m / 2).argmin()
    coords = fields["x_m"][i], fields["y_m"][0], fields["z_m"][0]
    exact = reference(c, c.track_m / c.speed_m_s, *coords)
    return (fields["final_K"][0, 0, i] - exact) / (exact - c.initial_K)


if __name__ == "__main__":
    base = Case(**json.loads(Path("configs/ammt-b.json").read_text()))
    for label, c in [
        ("coarse", replace(base, dx_m=20e-6)),
        ("base", base),
        ("half_dt", replace(base, dt_s=1e-6)),
        (
            "larger",
            replace(base, padding_m=0.00045, depth_m=0.00045, half_width_m=0.00045),
        ),
        ("fine", replace(base, dx_m=6.25e-6, dt_s=1e-6)),
    ]:
        s, f = solve(c)
        print(
            label,
            s["steps"],
            round(s["runtime_s"], 3),
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            round(100 * probe_error(c, f), 4),
            round(s["width_m"] * 1e6, 2),
            round(s["depth_m"] * 1e6, 2),
            round(s["peak_cell_K"]),
            s["warnings"],
            flush=True,
        )
