"""Alloy-generalized nonuniform explicit FVM solver (leaves v1 resolved.py intact).

Supports arbitrary piecewise-linear/tabulated enthalpy H(T) and conductivity
potential Phi(T) with uniform core + 18% geometric expansion, surface
reconstruction, discrete source quadrature, and full energy accounting.
Also exposes a uniform-grid 3D-field mode for trailing-solidus (G, R) extraction.
"""

import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.integrate import cumulative_trapezoid
from scipy.special import erf

from .research import span
from .resolved import weights, widths

DH = 128.0
LIMIT = 15_000_000.0


def load_ti64(path=Path("configs/ti64.json")):
    return json.loads(Path(path).read_text())


def ti64_properties(cfg):
    """Evaluate Mills (2002) Ti-6Al-4V k(T), cp(T), H(T), Phi(T) on SI grid."""
    t_ab = float(cfg["alpha_beta_K"])
    t_s = float(cfg["solidus_K"])
    t_l = float(cfg["liquidus_K"])
    t_0 = float(cfg["initial_K"])
    lat = float(cfg["latent_J_kg"])
    ka0, ka1 = cfg["k_piecewise"]["solid_alpha_beta"]
    kb0, kb1 = cfg["k_piecewise"]["solid_beta"]
    k_liq = float(cfg["k_piecewise"]["liquid_flat_W_mK"])
    ca0, ca1 = cfg["cp_piecewise"]["solid_alpha_beta"]
    cb0, cb1 = cfg["cp_piecewise"]["solid_beta"]
    c_liq = float(cfg["cp_piecewise"]["liquid_flat_J_kgK"])

    t = np.unique(np.r_[np.arange(0.0, 25001.0), t_0, t_ab, t_ab + 1e-3, t_s, t_l])
    k = np.where(t <= t_ab, ka0 + ka1 * t, np.where(t <= t_l, kb0 + kb1 * t, k_liq))
    cp = np.where(t <= t_ab, ca0 + ca1 * t, np.where(t <= t_l, cb0 + cb1 * t, c_liq))
    # Guard strictly positive values near T = 0 K.
    k = np.maximum(k, 1.0)
    cp = np.maximum(cp, 100.0)
    liquid = np.clip((t - t_s) / (t_l - t_s), 0.0, 1.0)

    def _integrate(values):
        out = cumulative_trapezoid(values, t, initial=0.0)
        return out - out[np.searchsorted(t, t_0)]

    H = _integrate(cp) + lat * liquid
    P = _integrate(k)
    u = np.arange(0.0, LIMIT + DH, DH)
    if H[-1] < u[-1]:
        raise ValueError("Enthalpy table shorter than LIMIT")
    phi_table = np.interp(u, H, P)
    p_grid = np.arange(0.0, P[-1], 8.0)
    temp_table = np.interp(p_grid, P, t)
    return {
        "t": t,
        "H": H,
        "P": P,
        "phi_table": phi_table,
        "temp_table": temp_table,
        "rho": float(cfg["density_kg_m3"]),
        "t_0": t_0,
        "t_s": t_s,
        "t_l": t_l,
        "t_v": float(cfg["boiling_proxy_K"]),
    }


def eval_ti64_ref(cfg, temp_K):
    """Evaluate Ti-6Al-4V (k, cp) at a single reference temperature."""
    t_ab = float(cfg["alpha_beta_K"])
    t_l = float(cfg["liquidus_K"])
    if temp_K <= t_ab:
        ka0, ka1 = cfg["k_piecewise"]["solid_alpha_beta"]
        ca0, ca1 = cfg["cp_piecewise"]["solid_alpha_beta"]
        return ka0 + ka1 * temp_K, ca0 + ca1 * temp_K
    if temp_K <= t_l:
        kb0, kb1 = cfg["k_piecewise"]["solid_beta"]
        cb0, cb1 = cfg["cp_piecewise"]["solid_beta"]
        return kb0 + kb1 * temp_K, cb0 + cb1 * temp_K
    return float(cfg["k_piecewise"]["liquid_flat_W_mK"]), float(
        cfg["cp_piecewise"]["liquid_flat_J_kgK"]
    )


@njit(cache=True, nogil=True)
def _advance_insulated(
    qx, qy, dx, dy, dz, wx, wy, wz, dt, rho, phi_table, temp_table, samples
):
    nz, ny, nx = len(dz), len(dy), len(dx)
    U = np.zeros((nz, ny, nx))
    P = np.zeros_like(U)
    new = np.zeros_like(U)
    section = np.zeros((nz, ny))
    width_prof = np.zeros(ny)
    lines = np.zeros((len(samples), nx))
    skin = np.zeros((ny, nx))
    peak = edge = 0.0
    scale = dt / rho
    n_temp = len(temp_table) - 1
    for n in range(len(qx)):
        for z in range(nz):
            zm, zp = max(0, z - 1), min(nz - 1, z + 1)
            for y in range(ny):
                ym, yp = max(0, y - 1), min(ny - 1, y + 1)
                for x in range(nx):
                    p = P[z, y, x]
                    flux = (
                        wx[0][x] * (P[z, y, max(0, x - 1)] - p)
                        + wx[1][x] * (P[z, y, min(nx - 1, x + 1)] - p)
                        + wy[0][y] * (P[z, ym, x] - p)
                        + wy[1][y] * (P[z, yp, x] - p)
                        + wz[0][z] * (P[zm, y, x] - p)
                        + wz[1][z] * (P[zp, y, x] - p)
                    )
                    if z == 0:
                        q = qx[n, x] * qy[y]
                        upper = p + q * dz[0] * 0.5
                        if upper < 0.0 or upper >= 8.0 * n_temp:
                            raise ArithmeticError("Surface potential outside table")
                        j = int(upper / 8.0)
                        skin[y, x] = temp_table[j] + (upper / 8.0 - j) * (
                            temp_table[j + 1] - temp_table[j]
                        )
                        flux += q / dz[0]
                    u = U[z, y, x] + scale * flux
                    if not 0.0 <= u < LIMIT:
                        raise ArithmeticError("Enthalpy outside table")
                    U[z, y, x] = u
                    j = int(u / DH)
                    new[z, y, x] = phi_table[j] + (u / DH - j) * (
                        phi_table[j + 1] - phi_table[j]
                    )
                section[z, y] = max(section[z, y], U[z, y, nx // 2])
                edge = max(edge, U[z, y, 0], U[z, y, -1])
                if y == ny - 1 or z == nz - 1:
                    edge = max(edge, U[z, y].max())
        peak = max(peak, skin.max())
        for y in range(ny):
            width_prof[y] = max(width_prof[y], skin[y, nx // 2])
        for i in range(len(samples)):
            if n == samples[i]:
                lines[i] = (9.0 * skin[0] - skin[1]) / 8.0
        P, new = new, P
    return U, section, width_prof, lines, peak, edge


def _crossing_at(axis, values, threshold):
    ids = np.flatnonzero(values >= threshold)
    if not ids.size:
        return 0.0
    i = ids[-1]
    if i + 1 == len(axis):
        raise ValueError("Melt reaches domain boundary")
    return float(
        axis[i]
        + (axis[i + 1] - axis[i])
        * (values[i] - threshold)
        / (values[i] - values[i + 1])
    )


def run_alloy(
    props,
    *,
    power_W,
    speed_m_s,
    d4sigma_um,
    absorptivity,
    h_um=7.5,
    step_us=0.4,
    margin_um=400.0,
    track_um=800.0,
    return_field=False,
):
    """Run an insulated nonuniform surface-reconstructed enthalpy FVM pass."""
    for name, val in (
        ("power_W", power_W),
        ("speed_m_s", speed_m_s),
        ("d4sigma_um", d4sigma_um),
        ("absorptivity", absorptivity),
        ("h_um", h_um),
        ("step_us", step_us),
        ("margin_um", margin_um),
        ("track_um", track_um),
    ):
        if not np.isfinite(val) or val <= 0:
            raise ValueError(f"Invalid {name}: {val}")
    if absorptivity > 1.0:
        raise ValueError("absorptivity must be <= 1")

    h = h_um * 1e-6
    radius = d4sigma_um * 0.5e-6
    margin = margin_um * 1e-6
    track = track_um * 1e-6
    rho = props["rho"]
    table = props["phi_table"]
    duration = track / speed_m_s
    steps = int(np.ceil(duration / (step_us * 1e-6)))
    dt = duration / steps

    max_diffusivity = float(np.max(np.diff(table) / DH)) / rho
    if 6.0 * dt * max_diffusivity > h * h:
        raise ValueError("Time step exceeds explicit enthalpy stability limit")
    if speed_m_s * dt > h:
        raise ValueError("Laser moves more than one cell per step")
    if radius < 3.0 * h:
        raise ValueError(f"Beam radius {radius * 1e6:.1f} µm < 3 * {h_um:.1f} µm")

    side = widths(h, track / 2.0 + max(2.0 * radius, 120e-6), track / 2.0 + margin)
    dx = np.r_[side[::-1], h, side]
    dy = widths(h, max(120e-6, 2.0 * radius), margin)
    dz = widths(h, max(85e-6, 1.5 * radius), margin)
    if len(dx) * len(dy) * len(dz) * steps > 2.0e10:
        raise ValueError("CPU study size limit exceeded")

    xe = np.r_[0.0, dx.cumsum()] - dx.sum() / 2.0
    ye = np.r_[0.0, dy.cumsum()]
    ze = np.r_[0.0, dz.cumsum()]
    beam = (np.arange(steps) + 0.5) * dt * speed_m_s - track / 2.0
    qx = 0.5 * np.diff(erf(np.sqrt(2.0) * (xe[None, :] - beam[:, None]) / radius)) / dx
    qy = 0.5 * np.diff(erf(np.sqrt(2.0) * ye / radius)) / dy
    if abs(1.0 - 2.0 * (qx @ dx) * (qy @ dy)).max() > 1e-7:
        raise ValueError("Clipped Gaussian source")
    qx *= power_W * absorptivity

    samples = np.array([steps - 1], dtype=np.int64)
    U, section_u, surface, lines, peak, edge_u = _advance_insulated(
        qx,
        qy,
        dx,
        dy,
        dz,
        weights(dx),
        weights(dy),
        weights(dz),
        dt,
        rho,
        table,
        props["temp_table"],
        samples,
    )
    stored = 2.0 * float(((U @ dx) @ dy) @ dz) * rho
    energy = power_W * absorptivity * duration
    residual = stored / energy - 1.0
    if abs(residual) > 1e-8:
        raise ArithmeticError(f"Energy imbalance: {residual:.2e}")

    yc = 0.5 * (ye[:-1] + ye[1:])
    zc = 0.5 * (ze[:-1] + ze[1:])
    xc = 0.5 * (xe[:-1] + xe[1:])
    section = np.interp(section_u, props["H"], props["t"])
    t_s = props["t_s"]
    core = np.abs(xc) < (track / 2.0 + 110e-6)
    line = lines[-1, core]
    hi = span(line, t_s, h)
    low = span(line, t_s - 100.0, h)
    length_um = float(1e6 * (hi[1] - hi[0])) if hi else None
    cooling_mk_s = float(1e-4 * speed_m_s / (hi[0] - low[0])) if (hi and low) else None
    depth_prof = (9.0 * section[:, 0] - section[:, 1]) / 8.0
    out = {
        "power_W": float(power_W),
        "speed_m_s": float(speed_m_s),
        "d4sigma_um": float(d4sigma_um),
        "absorptivity": float(absorptivity),
        "h_um": float(h_um),
        "step_us": float(step_us),
        "actual_dt_s": float(dt),
        "margin_um": float(margin_um),
        "width_um": 2e6 * _crossing_at(yc, surface, t_s),
        "depth_um": 1e6 * _crossing_at(zc, depth_prof, t_s),
        "cell_width_um": 2e6 * _crossing_at(yc, section[0], t_s),
        "cell_depth_um": 1e6 * _crossing_at(zc, section[:, 0], t_s),
        "length_um": length_um,
        "cooling_MK_s": cooling_mk_s,
        "peak_face_K": float(peak),
        "edge_K": float(np.interp(edge_u, props["H"], props["t"])),
        "boiling_proxy": bool(peak > props["t_v"]),
        "extrapolated": bool(peak > props["t_l"] or props["t_0"] < 298.15),
        "stored_J": stored,
        "absorbed_J": energy,
        "residual": float(residual),
    }
    if return_field:
        field_T = np.interp(U, props["H"], props["t"])
        return out, field_T, xc, yc, zc, float(beam[-1])
    return out
