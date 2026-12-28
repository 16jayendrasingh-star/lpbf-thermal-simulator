"""Physics-based LPBF printability screening criteria and solidification G-R.

All formulas use SI units internally and keep beam-radius conventions explicit.
These are model-based screening indicators overlaid on conduction solutions,
not defect guarantees or keyhole-depth predictions.

References:
- King et al. (2014), J. Mater. Process. Technol. 214, 2915-2925 (normalized enthalpy).
- Tang, Pistorius & Beuth (2017), Addit. Manuf. 14, 39-48 (lack-of-fusion overlap).
- Rubenchik, King & Wu (2018), J. Mater. Process. Technol. 257, 234-243 (Peclet/enthalpy).
- Gusarov & Yadroitsev (2010), Phys. Rev. E / Yadroitsev et al. (2010) (capillary balling).
"""

from math import isfinite, pi, sqrt

import numpy as np

# Exact ratio relating King sigma (D4sigma/4, sqrt(pi) inside) to w0 (D4sigma/2, pi outside).
KING_TO_HANN_FACTOR = sqrt(pi) * (2.0**1.5)


def melting_enthalpy_volumetric(rho_kg_m3, cp_J_kgK, melt_K, initial_K):
    """Sensible volumetric enthalpy to reach melting h_s = rho * cp * (T_m - T_0) [J/m^3]."""
    if rho_kg_m3 <= 0 or cp_J_kgK <= 0 or melt_K <= initial_K:
        raise ValueError("Invalid material parameters for melting enthalpy")
    return rho_kg_m3 * cp_J_kgK * (melt_K - initial_K)


def normalized_enthalpy(
    *,
    power_W,
    speed_m_s,
    d4sigma_m,
    absorptivity,
    rho_kg_m3,
    cp_J_kgK,
    k_W_mK,
    melt_K,
    initial_K,
    convention="king_sigma",
):
    """Compute dimensionless normalized enthalpy Delta H / h_s.

    Conventions:
    - ``"king_sigma"``: sigma = D4sigma / 4;
      Delta H / h_s = (A * P) / (h_s * sqrt(pi * alpha * v * sigma^3)).
      King et al. (2014) reported keyhole onset near ~30 for 316L stainless steel.
    - ``"hann_w0"``: w_0 = D4sigma / 2 (1/e^2 radius);
      Delta H / h_s = (A * P) / (pi * h_s * sqrt(alpha * v * w_0^3)).
      Equals ``king_sigma / (sqrt(pi) * 2^(3/2))`` (~1 / 5.013), so ~30 maps to ~5.98.
    """
    if (
        power_W < 0
        or speed_m_s <= 0
        or d4sigma_m <= 0
        or not (0 <= absorptivity <= 1)
        or k_W_mK <= 0
    ):
        raise ValueError("Invalid process parameters for normalized enthalpy")
    alpha = k_W_mK / (rho_kg_m3 * cp_J_kgK)
    hs = melting_enthalpy_volumetric(rho_kg_m3, cp_J_kgK, melt_K, initial_K)
    if convention == "king_sigma":
        sigma = d4sigma_m / 4.0
        return (absorptivity * power_W) / (hs * sqrt(pi * alpha * speed_m_s * sigma**3))
    if convention == "hann_w0":
        w0 = d4sigma_m / 2.0
        return (absorptivity * power_W) / (pi * hs * sqrt(alpha * speed_m_s * w0**3))
    raise ValueError(f"Unknown normalized enthalpy convention: {convention}")


def keyhole_threshold_power(
    speed_m_s,
    *,
    d4sigma_m,
    absorptivity,
    rho_kg_m3,
    cp_J_kgK,
    k_W_mK,
    melt_K,
    initial_K,
    threshold=30.0,
    convention="king_sigma",
):
    """Laser power [W] at which normalized enthalpy equals ``threshold`` (P ~ sqrt(v))."""
    if threshold <= 0 or absorptivity <= 0:
        raise ValueError("threshold and absorptivity must be positive")
    unit = normalized_enthalpy(
        power_W=1.0,
        speed_m_s=speed_m_s,
        d4sigma_m=d4sigma_m,
        absorptivity=absorptivity,
        rho_kg_m3=rho_kg_m3,
        cp_J_kgK=cp_J_kgK,
        k_W_mK=k_W_mK,
        melt_K=melt_K,
        initial_K=initial_K,
        convention=convention,
    )
    return threshold / unit


def peclet_number(speed_m_s, radius_m, alpha_m2_s):
    """Thermal Peclet number Pe = v * radius / (2 * alpha) (Rubenchik et al. 2018)."""
    if speed_m_s < 0 or radius_m <= 0 or alpha_m2_s <= 0:
        raise ValueError("Invalid inputs for Peclet number")
    return speed_m_s * radius_m / (2.0 * alpha_m2_s)


def lof_index(width_m, depth_m, hatch_m, layer_m):
    """Tang-Pistorius-Beuth (2017) geometric overlap index (H/W)^2 + (L/D)^2.

    Values <= 1 satisfy the overlap criterion; values > 1 indicate insufficient
    track/layer overlap (lack-of-fusion risk). Returns ``inf`` if W <= 0 or D <= 0.
    """
    if hatch_m <= 0 or layer_m <= 0 or width_m < 0 or depth_m < 0:
        raise ValueError("Invalid dimensions for lack-of-fusion criterion")
    if width_m == 0.0 or depth_m == 0.0:
        return float("inf")
    return (hatch_m / width_m) ** 2 + (layer_m / depth_m) ** 2


def aspect_ratio(depth_m, width_m):
    """Melt-pool depth-to-width ratio D / W (0.0 if unmelted)."""
    if width_m < 0 or depth_m < 0:
        raise ValueError("Dimensions must be non-negative")
    return 0.0 if width_m == 0.0 else depth_m / width_m


def balling_ratio(length_m, width_m):
    """Melt-pool length-to-width ratio L / W (0.0 if unmelted or None if missing)."""
    if length_m is None:
        return None
    if width_m < 0 or length_m < 0:
        raise ValueError("Dimensions must be non-negative")
    return 0.0 if width_m == 0.0 else length_m / width_m


def classify_point(
    *,
    width_m,
    depth_m,
    length_m,
    peak_K,
    dh_hs_king,
    hatch_m,
    layer_m,
    boiling_proxy_K=3186.15,
    keyhole_dh_hs=30.0,
    transition_dw=0.5,
    balling_limit=pi,
):
    """Return structured screening metrics and flags without discarding values."""
    lof = lof_index(width_m, depth_m, hatch_m, layer_m)
    dw = aspect_ratio(depth_m, width_m)
    lw = balling_ratio(length_m, width_m)
    no_melt = width_m == 0.0 or depth_m == 0.0
    flags = {
        "no_melt": no_melt,
        "lack_of_fusion": no_melt or lof > 1.0,
        "balling_pi": (lw is not None and lw > balling_limit),
        "balling_2p3": (lw is not None and lw > 2.3),
        "transition_dw": dw >= transition_dw,
        "keyhole_enthalpy": dh_hs_king >= keyhole_dh_hs,
        "boiling_proxy": peak_K > boiling_proxy_K,
    }
    if no_melt:
        regime = "no_melt"
    elif flags["keyhole_enthalpy"] or flags["transition_dw"]:
        regime = "keyhole_risk"
    elif flags["lack_of_fusion"]:
        regime = "lack_of_fusion"
    elif flags["balling_pi"]:
        regime = "balling_risk"
    else:
        regime = "conduction_window"
    return {
        "regime": regime,
        "lof_index": None if not isfinite(lof) else float(lof),
        "d_over_w": float(dw),
        "l_over_w": None if lw is None else float(lw),
        "dh_hs_king": float(dh_hs_king),
        "dh_hs_hann": float(dh_hs_king / KING_TO_HANN_FACTOR),
        "flags": flags,
    }


def solidification_gr(T_zyx, x_m, y_m, z_m, speed_m_s, solidus_K, *, beam_x_m=None):
    """Extract (G, R, G*R, G/R) along trailing solidus crossings in a 3D field.

    Assumes the laser scans in ``+x`` with symmetry at ``y = 0`` (``y_m >= 0``).
    At each (z, y) column behind the beam center, linearly locates the trailing
    solidus crossing (T rising toward the beam: dT/dx > 0) and interpolates the
    centered 3D temperature gradient ``grad(T)`` to compute:
    - thermal gradient magnitude ``G = |grad(T)|`` [K/m],
    - solidification front speed ``R = v * (dT/dx) / G`` [m/s],
    - cooling rate ``GR = G * R`` [K/s],
    - morphology parameter ``G_over_R = G / R`` [K*s/m^2].
    """
    if speed_m_s <= 0:
        raise ValueError("speed_m_s must be positive")
    T = np.asarray(T_zyx, dtype=float)
    x = np.asarray(x_m, dtype=float)
    y = np.asarray(y_m, dtype=float)
    z = np.asarray(z_m, dtype=float)
    if T.shape != (len(z), len(y), len(x)):
        raise ValueError("Temperature field shape does not match coordinate vectors")
    if beam_x_m is None:
        # Locate peak surface temperature as the effective beam front.
        _, _, ix = np.unravel_index(np.argmax(T[0:1]), T[0:1].shape)
        beam_x_m = float(x[ix])
    dT_dz, dT_dy, dT_dx = np.gradient(T, z, y, x, edge_order=2)
    records = []
    for iz in range(len(z)):
        for iy in range(len(y)):
            line = T[iz, iy]
            if line.max() < solidus_K:
                continue
            # Trailing crossing behind beam: T[i] < solidus <= T[i+1]
            cross = np.flatnonzero(
                (line[:-1] < solidus_K) & (line[1:] >= solidus_K) & (x[:-1] < beam_x_m)
            )
            if not cross.size:
                continue
            i = int(cross[-1])
            frac = (solidus_K - line[i]) / (line[i + 1] - line[i])
            gx = float(
                dT_dx[iz, iy, i] + frac * (dT_dx[iz, iy, i + 1] - dT_dx[iz, iy, i])
            )
            gy = float(
                dT_dy[iz, iy, i] + frac * (dT_dy[iz, iy, i + 1] - dT_dy[iz, iy, i])
            )
            gz = float(
                dT_dz[iz, iy, i] + frac * (dT_dz[iz, iy, i + 1] - dT_dz[iz, iy, i])
            )
            G = sqrt(gx * gx + gy * gy + gz * gz)
            if G <= 0 or gx <= 0:
                continue
            R = speed_m_s * gx / G
            records.append(
                {
                    "x_um": float((x[i] + frac * (x[i + 1] - x[i])) * 1e6),
                    "y_um": float(y[iy] * 1e6),
                    "z_um": float(z[iz] * 1e6),
                    "G_K_m": G,
                    "R_m_s": R,
                    "cooling_K_s": G * R,
                    "G_over_R_K_s_m2": G / R,
                }
            )
    return records
