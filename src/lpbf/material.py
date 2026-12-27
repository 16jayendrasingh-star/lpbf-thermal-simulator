"""IN625 integrated heat capacity and conductivity. See docs/report.md."""

import numpy as np
from scipy.integrate import cumulative_trapezoid

KNOTS = np.array([21, 93, 204, 316, 427, 538, 649, 760, 871, 982, 1093]) + 273.15
CP = [410, 427, 456, 481, 511, 536, 565, 590, 620, 645, 670]
K = [9.8, 10.8, 12.5, 14.1, 15.7, 17.5, 19, 20.8, 22.8, 25.2, 25.2]


def tables(c):
    # Add exact phase endpoints to the integration grid. Hold end values outside data.
    t = np.unique(
        np.r_[
            np.arange(0.0, 1401.0), KNOTS, c.initial_K, c.solidus_K, c.liquidus_K, 1e6
        ]
    )

    def integral(values, scale):
        v = cumulative_trapezoid(np.interp(t, KNOTS, values) * scale, t, initial=0)
        return v - v[np.searchsorted(t, c.initial_K)]

    H = integral(CP, c.cp_J_kgK / 590)
    H += c.latent_J_kg * np.clip((t - c.solidus_K) / (c.liquidus_K - c.solidus_K), 0, 1)
    phi = integral(K, c.k_W_mK / 20.8)
    if 6 * c.dt_s * np.max(np.diff(phi) / np.diff(H)) > c.density_kg_m3 * c.dx_m**2:
        raise ValueError("Time step exceeds enthalpy stability limit")
    return H, t, phi
