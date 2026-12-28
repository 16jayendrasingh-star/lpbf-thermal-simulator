"""Steady-state constant-property analytical benchmarks for moving laser tracks.

Implements Rosenthal (1946) for a moving point source and Eagar-Tsai (1983)
for a moving Gaussian surface source on a semi-infinite half-space (z >= 0).
All arguments and return values use SI units. The beam travels in +x.
"""

from math import exp, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def rosenthal(
    x_m,
    y_m,
    z_m,
    *,
    power_W,
    speed_m_s,
    absorptivity,
    k_W_mK,
    alpha_m2_s,
    initial_K,
):
    """3D steady Rosenthal point-source temperature in the moving frame.

    Coordinates (x_m, y_m, z_m) are measured relative to the beam center
    (x_m < 0 is the trailing wake behind a laser scanning along +x).
    """
    if speed_m_s <= 0 or k_W_mK <= 0 or alpha_m2_s <= 0 or power_W < 0:
        raise ValueError("Invalid physical parameters for Rosenthal solution")
    r = sqrt(x_m * x_m + y_m * y_m + z_m * z_m)
    if r == 0.0:
        raise ValueError("Rosenthal solution is singular at r = 0")
    exponent = -speed_m_s * (r + x_m) / (2.0 * alpha_m2_s)
    if exponent < -745.0:
        return float(initial_K)
    return float(
        initial_K + (absorptivity * power_W) / (2.0 * pi * k_W_mK * r) * exp(exponent)
    )


def eagar_tsai(
    x_m,
    y_m,
    z_m,
    *,
    power_W,
    speed_m_s,
    radius_m,
    absorptivity,
    k_W_mK,
    rho_kg_m3,
    cp_J_kgK,
    initial_K,
    time_s=None,
    epsrel=1e-9,
):
    """Moving Gaussian surface-source half-space temperature (Eagar & Tsai, 1983).

    Uses the 1/e^2 intensity radius ``radius_m`` (w_0 = 2 * sigma = D4sigma / 2),
    matching ``lpbf.solver`` and ``lpbf.study.reference``. Pass ``time_s=None``
    for the quasi-steady limit (integrated over [0, inf) with substitution
    tau = u^2 to remove the surface singularity), or a finite ``time_s > 0`` for
    a scan that started at (0, 0, 0) at t = 0.
    """
    if (
        speed_m_s <= 0
        or radius_m <= 0
        or k_W_mK <= 0
        or rho_kg_m3 <= 0
        or cp_J_kgK <= 0
        or power_W < 0
        or z_m < 0
    ):
        raise ValueError("Invalid physical parameters for Eagar-Tsai solution")
    if power_W == 0.0:
        return float(initial_K)
    alpha = k_W_mK / (rho_kg_m3 * cp_J_kgK)
    var0 = radius_m * radius_m / 4.0

    def integrand(u):
        tau = u * u
        var = var0 + 2.0 * alpha * tau
        dx = x_m + speed_m_s * tau
        arg = -(dx * dx + y_m * y_m) / (2.0 * var)
        if tau > 0.0 and z_m > 0.0:
            arg -= (z_m * z_m) / (4.0 * alpha * tau)
        elif z_m > 0.0:
            return 0.0
        if arg < -745.0:
            return 0.0
        return exp(arg) / var

    if time_s is None:
        # Characteristic decay scales: advection (radius + |x|)/v and diffusion.
        u_peak = sqrt(max(0.0, -x_m) / speed_m_s)
        u_adv = (abs(x_m) + 10.0 * radius_m) / speed_m_s
        u_diff = (z_m * z_m + y_m * y_m + 25.0 * var0) / (2.0 * alpha)
        u_max = sqrt(max(u_adv, u_diff, 1e-6)) * 4.0
        # Ensure upper cutoff truly decayed; extend if needed.
        while u_max < 10.0 and integrand(u_max) > 1e-14 * max(integrand(u_peak), 1e-30):
            u_max *= 2.0
        pts = [p for p in (u_peak,) if 0.0 < p < u_max]
        val, err = quad(integrand, 0.0, u_max, points=pts, epsrel=epsrel, limit=200)
    else:
        if time_s <= 0.0:
            raise ValueError("time_s must be positive")
        u_max = sqrt(time_s)
        u_peak = min(u_max, sqrt(max(0.0, -x_m) / speed_m_s))
        pts = [p for p in (u_peak,) if 0.0 < p < u_max]
        val, err = quad(integrand, 0.0, u_max, points=pts, epsrel=epsrel, limit=200)

    prefactor = absorptivity * power_W / (pi * rho_kg_m3 * cp_J_kgK * sqrt(pi * alpha))
    if err * prefactor > 1e-3 and val > 0.0 and err > 1e-6 * abs(val):
        raise ArithmeticError(
            f"Eagar-Tsai quadrature error {err * prefactor:.2e} K for rise={val * prefactor:.2e} K"
        )
    return float(initial_K + prefactor * val)


def eagar_tsai_dimensions(
    *,
    power_W,
    speed_m_s,
    radius_m,
    absorptivity,
    k_W_mK,
    rho_kg_m3,
    cp_J_kgK,
    initial_K,
    solidus_K,
    nx=121,
):
    """Estimate steady Eagar-Tsai melt-pool width, depth and length (SI meters).

    Samples the centerline x-axis to locate the peak and solidus crossings,
    then brackets transverse width (z = 0) and depth (y = 0) at x slices near
    the peak.
    """
    params = {
        "power_W": power_W,
        "speed_m_s": speed_m_s,
        "radius_m": radius_m,
        "absorptivity": absorptivity,
        "k_W_mK": k_W_mK,
        "rho_kg_m3": rho_kg_m3,
        "cp_J_kgK": cp_J_kgK,
        "initial_K": initial_K,
        "epsrel": 1e-6,
    }
    alpha = k_W_mK / (rho_kg_m3 * cp_J_kgK)
    span_back = max(
        6.0 * radius_m,
        4.0 * power_W * absorptivity / (pi * k_W_mK * max(solidus_K - initial_K, 1.0)),
    )
    xs = np.linspace(-min(span_back, 0.004), 2.5 * radius_m, nx)
    temps = np.array([eagar_tsai(float(x), 0.0, 0.0, **params) for x in xs])
    peak_idx = int(np.argmax(temps))
    peak_K = float(temps[peak_idx])
    if peak_K < solidus_K:
        return {"width_m": 0.0, "depth_m": 0.0, "length_m": 0.0, "peak_K": peak_K}

    hot = np.flatnonzero(temps >= solidus_K)
    # Bracket leading and trailing centerline crossings.
    x_lead = xs[hot[-1]]
    if hot[-1] + 1 < len(xs):
        x_lead = brentq(
            lambda x: eagar_tsai(x, 0.0, 0.0, **params) - solidus_K,
            float(xs[hot[-1]]),
            float(xs[hot[-1] + 1]),
            xtol=1e-7,
        )
    x_tail = xs[hot[0]]
    if hot[0] > 0:
        x_tail = brentq(
            lambda x: eagar_tsai(x, 0.0, 0.0, **params) - solidus_K,
            float(xs[hot[0] - 1]),
            float(xs[hot[0]]),
            xtol=1e-7,
        )
    else:
        # Extend tail search further behind the beam if still molten at boundary.
        lo = float(xs[0])
        while eagar_tsai(lo, 0.0, 0.0, **params) >= solidus_K and lo > -0.02:
            lo *= 2.0
        if eagar_tsai(lo, 0.0, 0.0, **params) < solidus_K:
            x_tail = brentq(
                lambda x: eagar_tsai(x, 0.0, 0.0, **params) - solidus_K,
                lo,
                float(xs[0]),
                xtol=1e-7,
            )

    # Max half-width and depth occur slightly behind the centerline peak.
    x_probes = np.linspace(max(x_tail, xs[peak_idx] - 3.0 * radius_m), x_lead, 9)
    max_y = 0.0
    max_z = 0.0
    y_hi = max(
        4.0 * radius_m, 4.0 * sqrt(alpha * max(x_lead - x_tail, radius_m) / speed_m_s)
    )
    for xp in x_probes:
        if eagar_tsai(float(xp), 0.0, 0.0, **params) < solidus_K:
            continue
        hi = y_hi
        while eagar_tsai(float(xp), hi, 0.0, **params) >= solidus_K and hi < 0.01:
            hi *= 2.0
        if eagar_tsai(float(xp), hi, 0.0, **params) < solidus_K:
            y_val = brentq(
                lambda y, xp=float(xp): eagar_tsai(xp, y, 0.0, **params) - solidus_K,
                0.0,
                hi,
                xtol=1e-7,
            )
            max_y = max(max_y, y_val)
        hi_z = y_hi
        while eagar_tsai(float(xp), 0.0, hi_z, **params) >= solidus_K and hi_z < 0.01:
            hi_z *= 2.0
        if eagar_tsai(float(xp), 0.0, hi_z, **params) < solidus_K:
            z_val = brentq(
                lambda z, xp=float(xp): eagar_tsai(xp, 0.0, z, **params) - solidus_K,
                0.0,
                hi_z,
                xtol=1e-7,
            )
            max_z = max(max_z, z_val)

    return {
        "width_m": float(2.0 * max_y),
        "depth_m": float(max_z),
        "length_m": float(x_lead - x_tail),
        "peak_K": peak_K,
    }
