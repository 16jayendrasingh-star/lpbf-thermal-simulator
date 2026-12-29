"""Stage 1 v2 study: dense IN625 printability map, regimes, analytical & G-R.

Leaves all v1.0.0 solver modules and JSON artifacts untouched. Caches solved
grid cells atomically under ``results/v2_stage1/`` and writes the versioned
summary to ``docs/v2_printability_in625.json``.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from math import ceil
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from .analytical import eagar_tsai, eagar_tsai_dimensions, rosenthal
from .experiment import base
from .protocol import OBS
from .regimes import (
    KING_TO_HANN_FACTOR,
    aspect_ratio,
    classify_point,
    normalized_enthalpy,
    peclet_number,
    solidification_gr,
)
from .research import evaluate
from .resolved import run as resolved_run
from .solver import Case, solve

# Representative commercial-LPBF build scenarios for Tang et al. (2017) LoF overlay.
DEFAULT_HATCH_UM = 90.0
DEFAULT_LAYER_UM = 30.0
ALT_HATCH_UM = 110.0
ALT_LAYER_UM = 40.0

# Sweep parameters: 11 x 11 = 121 points spanning LoF, conduction, balling, keyhole onset.
POWERS_W = [60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0, 360.0]
SPEEDS_M_S = [0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 1.1, 1.25, 1.4, 1.7, 2.0]
BEAM_D4SIGMA_UM = 170.0
ABSORPTIVITY = 0.30
MESH_UM = 10.0
STEP_US = 0.5
MARGIN_UM = 450.0

# Baseline constant-property parameters matching docs/baseline.md & configs/in625.json.
RHO = 8440.0
CP_REF = 590.0
K_REF = 20.8
ALPHA_REF = K_REF / (RHO * CP_REF)
INITIAL_K = 298.15
SOLIDUS_K = 1563.15
BOILING_PROXY_K = 3186.15

AMMT_TRACKS = {"A": (137.9, 0.4), "B": (179.2, 0.8), "C": (179.2, 1.2)}


def _digest_sources():
    here = Path(__file__).parent
    files = (
        "analytical.py",
        "regimes.py",
        "printability.py",
        "resolved.py",
        "research.py",
        "material.py",
        "solver.py",
    )
    h = sha256()
    for name in files:
        h.update(name.encode())
        h.update((here / name).read_bytes())
    h.update(Path("uv.lock").read_bytes())
    return h.hexdigest()


def _execute_cell(args):
    power, speed = args
    cache_dir = Path("results/v2_stage1")
    cache_dir.mkdir(parents=True, exist_ok=True)
    spec = (
        power,
        speed,
        BEAM_D4SIGMA_UM,
        MESH_UM,
        STEP_US,
        "control",
        MARGIN_UM,
        ABSORPTIVITY,
    )
    key = sha256(f"{_digest_sources()}:{spec!r}".encode()).hexdigest()
    target = cache_dir / f"{key}.json"
    if target.exists():
        try:
            saved = json.loads(target.read_text())
            if saved.get("key") == key:
                return saved["record"]
        except (ValueError, KeyError, TypeError):
            pass

    start = perf_counter()
    dh_king = normalized_enthalpy(
        power_W=power,
        speed_m_s=speed,
        d4sigma_m=BEAM_D4SIGMA_UM * 1e-6,
        absorptivity=ABSORPTIVITY,
        rho_kg_m3=RHO,
        cp_J_kgK=CP_REF,
        k_W_mK=K_REF,
        melt_K=SOLIDUS_K,
        initial_K=INITIAL_K,
        convention="king_sigma",
    )
    pe_w0 = peclet_number(speed, BEAM_D4SIGMA_UM * 0.5e-6, ALPHA_REF)
    pe_sigma = peclet_number(speed, BEAM_D4SIGMA_UM * 0.25e-6, ALPHA_REF)
    base_rec = {
        "power_W": power,
        "speed_m_s": speed,
        "dh_hs_king": float(dh_king),
        "dh_hs_hann": float(dh_king / KING_TO_HANN_FACTOR),
        "pe_w0": float(pe_w0),
        "pe_sigma": float(pe_sigma),
    }
    try:
        out = resolved_run(
            power, speed, BEAM_D4SIGMA_UM, MESH_UM, STEP_US, "control", MARGIN_UM
        )
        length_um = out["length_um"][-1] if out["length_um"] else None
        cooling_mk_s = out["cooling_MK_s"][-1] if out["cooling_MK_s"] else None
        boundary = (out["edge_K"] - INITIAL_K) > 0.01 * (out["peak_face_K"] - INITIAL_K)
        cls = classify_point(
            width_m=out["width_um"] * 1e-6,
            depth_m=out["depth_um"] * 1e-6,
            length_m=None if length_um is None else length_um * 1e-6,
            peak_K=out["peak_face_K"],
            dh_hs_king=dh_king,
            hatch_m=DEFAULT_HATCH_UM * 1e-6,
            layer_m=DEFAULT_LAYER_UM * 1e-6,
            boiling_proxy_K=BOILING_PROXY_K,
        )
        record = {
            **base_rec,
            "status": "ok",
            "width_um": float(out["width_um"]),
            "depth_um": float(out["depth_um"]),
            "length_um": None if length_um is None else float(length_um),
            "cooling_MK_s": None if cooling_mk_s is None else float(cooling_mk_s),
            "peak_face_K": float(out["peak_face_K"]),
            "edge_K": float(out["edge_K"]),
            "boundary_heating": bool(boundary),
            "residual": float(out["residual"]),
            "runtime_s": float(perf_counter() - start),
            **cls,
        }
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        record = {
            **base_rec,
            "status": "failed",
            "error": str(exc),
            "runtime_s": float(perf_counter() - start),
        }

    tmp = cache_dir / uuid4().hex
    tmp.write_text(json.dumps({"key": key, "record": record}, allow_nan=False))
    tmp.replace(target)
    return record


def _build_analytical_comparison():
    """Compare Rosenthal, Eagar-Tsai (steady & finite-t), and 3D FVM on AMMT B."""
    power, speed = AMMT_TRACKS["B"]
    radius_m = BEAM_D4SIGMA_UM * 0.5e-6
    track_m = 0.0008
    duration = track_m / speed

    # Constant-property FVM control at A=0.30, 10 um, 1 us.
    c_lin = Case(
        power_W=power,
        speed_m_s=speed,
        radius_m=radius_m,
        absorptivity=ABSORPTIVITY,
        initial_K=INITIAL_K,
        density_kg_m3=RHO,
        cp_J_kgK=CP_REF,
        k_W_mK=K_REF,
        solidus_K=SOLIDUS_K,
        liquidus_K=1623.15,
        warning_K=BOILING_PROXY_K,
        dx_m=10e-6,
        dt_s=1e-6,
        track_m=track_m,
        padding_m=0.00045,
        half_width_m=0.00045,
        depth_m=0.00045,
        latent_J_kg=0.0,
    )
    sum_lin, f_lin = solve(c_lin)
    c_ent = replace(
        base(),
        power_W=power,
        speed_m_s=speed,
        absorptivity=ABSORPTIVITY,
        dt_s=1e-6,
        cooldown_s=0.0,
        padding_m=0.00045,
        half_width_m=0.00045,
        depth_m=0.00045,
    )
    sum_ent, f_ent = solve(c_ent)

    # Sample centerline relative to beam center x = +400 um at shutoff.
    x_fvm = f_lin["x_m"] - track_m / 2.0
    mask = (x_fvm >= -0.00045) & (x_fvm <= 0.00018)
    xs = x_fvm[mask]
    y0 = float(f_lin["y_m"][0])
    z0 = float(f_lin["z_m"][0])
    et_steady = [
        eagar_tsai(
            float(x),
            y0,
            z0,
            power_W=power,
            speed_m_s=speed,
            radius_m=radius_m,
            absorptivity=ABSORPTIVITY,
            k_W_mK=K_REF,
            rho_kg_m3=RHO,
            cp_J_kgK=CP_REF,
            initial_K=INITIAL_K,
        )
        for x in xs
    ]
    et_finite = [
        eagar_tsai(
            float(x),
            y0,
            z0,
            power_W=power,
            speed_m_s=speed,
            radius_m=radius_m,
            absorptivity=ABSORPTIVITY,
            k_W_mK=K_REF,
            rho_kg_m3=RHO,
            cp_J_kgK=CP_REF,
            initial_K=INITIAL_K,
            time_s=duration,
        )
        for x in xs
    ]
    ros_vals = []
    for x in xs:
        try:
            val = rosenthal(
                float(x),
                y0,
                z0,
                power_W=power,
                speed_m_s=speed,
                absorptivity=ABSORPTIVITY,
                k_W_mK=K_REF,
                alpha_m2_s=ALPHA_REF,
                initial_K=INITIAL_K,
            )
            ros_vals.append(min(val, 6000.0))
        except ValueError:
            ros_vals.append(None)

    et_dims = eagar_tsai_dimensions(
        power_W=power,
        speed_m_s=speed,
        radius_m=radius_m,
        absorptivity=ABSORPTIVITY,
        k_W_mK=K_REF,
        rho_kg_m3=RHO,
        cp_J_kgK=CP_REF,
        initial_K=INITIAL_K,
        solidus_K=SOLIDUS_K,
    )
    return {
        "case": "B",
        "power_W": power,
        "speed_m_s": speed,
        "d4sigma_um": BEAM_D4SIGMA_UM,
        "absorptivity": ABSORPTIVITY,
        "y_offset_um": y0 * 1e6,
        "z_offset_um": z0 * 1e6,
        "x_rel_um": (xs * 1e6).tolist(),
        "rosenthal_K_capped_6000": ros_vals,
        "eagar_tsai_steady_K": et_steady,
        "eagar_tsai_finite_K": et_finite,
        "fvm_constant_K": f_lin["final_K"][0, 0, mask].tolist(),
        "fvm_enthalpy_K": f_ent["final_K"][0, 0, mask].tolist(),
        "dimensions_um": {
            "eagar_tsai_steady": {
                "width_um": et_dims["width_m"] * 1e6,
                "depth_um": et_dims["depth_m"] * 1e6,
                "length_um": et_dims["length_m"] * 1e6,
                "peak_K": et_dims["peak_K"],
            },
            "fvm_constant": {
                "width_um": sum_lin["width_m"] * 1e6,
                "depth_um": sum_lin["depth_m"] * 1e6,
                "peak_cell_K": sum_lin["peak_cell_K"],
                "residual": sum_lin["relative_energy_residual"],
            },
            "fvm_enthalpy": {
                "width_um": sum_ent["width_m"] * 1e6,
                "depth_um": sum_ent["depth_m"] * 1e6,
                "peak_cell_K": sum_ent["peak_cell_K"],
                "residual": sum_ent["relative_energy_residual"],
            },
            "measured_B": {
                "width_um": OBS["B"][0],
                "width_U_um": OBS["B"][4],
                "depth_um": OBS["B"][1],
                "depth_U_um": OBS["B"][5],
                "length_um": OBS["B"][2],
            },
        },
        "max_abs_fvm_vs_et_finite_K": float(
            np.max(np.abs(np.array(f_lin["final_K"][0, 0, mask]) - np.array(et_finite)))
        ),
        "rms_fvm_vs_et_finite_K": float(
            np.sqrt(
                np.mean(
                    (np.array(f_lin["final_K"][0, 0, mask]) - np.array(et_finite)) ** 2
                )
            )
        ),
    }


def _build_experimental_regime_table():
    """Annotate all 34 measured NIST IN625 tracks (31 mds2-2923 + 3 AMB2018-02)."""
    sup = json.loads(Path("docs/supplement.json").read_text())["rows"]
    res = json.loads(Path("docs/resolution.json").read_text())
    fine = json.loads(Path("docs/fine.json").read_text())
    rows = []

    for key, obs in sorted(
        sup.items(), key=lambda kv: (kv[1]["machine"], kv[1]["diameter_um"])
    ):
        d4s_m = obs["diameter_um"] * 1e-6
        dh_king = normalized_enthalpy(
            power_W=195.0,
            speed_m_s=0.8,
            d4sigma_m=d4s_m,
            absorptivity=ABSORPTIVITY,
            rho_kg_m3=RHO,
            cp_J_kgK=CP_REF,
            k_W_mK=K_REF,
            melt_K=SOLIDUS_K,
            initial_K=INITIAL_K,
            convention="king_sigma",
        )
        ctrl = res[f"row{key}_control"]
        loss = res[f"row{key}_loss"]
        rows.append(
            {
                "source": "mds2-2923",
                "id": f"row{key}",
                "machine": obs["machine"],
                "power_W": 195.0,
                "speed_m_s": 0.8,
                "d4sigma_um": float(obs["diameter_um"]),
                "dh_hs_king": float(dh_king),
                "dh_hs_hann": float(dh_king / KING_TO_HANN_FACTOR),
                "pe_sigma": float(peclet_number(0.8, d4s_m / 4.0, ALPHA_REF)),
                "meas_width_um": float(obs["width_um"]),
                "meas_width_U_um": float(obs["width_U_um"]),
                "meas_depth_um": float(obs["depth_um"]),
                "meas_depth_U_um": float(obs["depth_U_um"]),
                "meas_d_over_w": float(aspect_ratio(obs["depth_um"], obs["width_um"])),
                "pred_control_width_um": float(ctrl["width_um"]),
                "pred_control_depth_um": float(ctrl["depth_um"]),
                "pred_control_d_over_w": float(
                    aspect_ratio(ctrl["depth_um"], ctrl["width_um"])
                ),
                "pred_loss_depth_um": float(loss["depth_um"]),
                "pred_loss_width_um": float(loss["width_um"]),
                "depth_err_control_um": float(ctrl["depth_um"] - obs["depth_um"]),
                "depth_err_loss_um": float(loss["depth_um"] - obs["depth_um"]),
            }
        )

    for case, (power, speed) in AMMT_TRACKS.items():
        w, d, _, _, uw, ud, _ = OBS[case]
        d4s_m = BEAM_D4SIGMA_UM * 1e-6
        dh_king = normalized_enthalpy(
            power_W=power,
            speed_m_s=speed,
            d4sigma_m=d4s_m,
            absorptivity=ABSORPTIVITY,
            rho_kg_m3=RHO,
            cp_J_kgK=CP_REF,
            k_W_mK=K_REF,
            melt_K=SOLIDUS_K,
            initial_K=INITIAL_K,
            convention="king_sigma",
        )
        ctrl = res[f"{case}_control"]
        loss_fine = next(
            r
            for r in fine
            if r["case"] == case and r["h_um"] == 3.5 and "probes" not in r
        )
        rows.append(
            {
                "source": "AMB2018-02",
                "id": f"AMMT-{case}",
                "machine": "AMMT (170 µm)",
                "power_W": power,
                "speed_m_s": speed,
                "d4sigma_um": BEAM_D4SIGMA_UM,
                "dh_hs_king": float(dh_king),
                "dh_hs_hann": float(dh_king / KING_TO_HANN_FACTOR),
                "pe_sigma": float(peclet_number(speed, d4s_m / 4.0, ALPHA_REF)),
                "meas_width_um": float(w),
                "meas_width_U_um": float(uw),
                "meas_depth_um": float(d),
                "meas_depth_U_um": float(ud),
                "meas_d_over_w": float(aspect_ratio(d, w)),
                "pred_control_width_um": float(ctrl["width_um"]),
                "pred_control_depth_um": float(ctrl["depth_um"]),
                "pred_control_d_over_w": float(
                    aspect_ratio(ctrl["depth_um"], ctrl["width_um"])
                ),
                "pred_loss_depth_um": float(loss_fine["depth_um"]),
                "pred_loss_width_um": float(loss_fine["width_um"]),
                "depth_err_control_um": float(ctrl["depth_um"] - d),
                "depth_err_loss_um": float(loss_fine["depth_um"] - d),
            }
        )
    return rows


def _build_solidification_gr():
    """Extract trailing-boundary (G, R) from 3D shutoff fields for AMMT A, B, C."""
    out = {}
    h = 10e-6
    for case, (power, speed) in AMMT_TRACKS.items():
        c = replace(
            base(),
            power_W=power,
            speed_m_s=speed,
            absorptivity=ABSORPTIVITY,
            cooldown_s=0.0,
            dx_m=h,
            dt_s=1e-6,
            padding_m=0.00045,
            half_width_m=0.00045,
            depth_m=0.00045,
        )
        summary, field, _ = evaluate(c, sigma_um=0.0)
        mid = ceil((c.track_m / 2.0 + c.padding_m) / h)
        ny, nz = ceil(c.half_width_m / h), ceil(c.depth_m / h)
        x_m = (np.arange(2 * mid + 1) - mid) * h
        y_m = (np.arange(ny) + 0.5) * h
        z_m = (np.arange(nz) + 0.5) * h
        pts = solidification_gr(
            field, x_m, y_m, z_m, speed, c.solidus_K, beam_x_m=c.track_m / 2.0
        )
        out[case] = {
            "power_W": power,
            "speed_m_s": speed,
            "dx_um": h * 1e6,
            "residual": summary["residual"],
            "n_points": len(pts),
            "G_range_K_m": [
                min(p["G_K_m"] for p in pts),
                max(p["G_K_m"] for p in pts),
            ],
            "R_range_m_s": [
                min(p["R_m_s"] for p in pts),
                max(p["R_m_s"] for p in pts),
            ],
            "cooling_range_K_s": [
                min(p["cooling_K_s"] for p in pts),
                max(p["cooling_K_s"] for p in pts),
            ],
            "points": pts,
        }
    return out


def run_stage1():
    t0 = perf_counter()
    # Warm up Numba kernel before threading.
    resolved_run(179.2, 0.8, BEAM_D4SIGMA_UM, MESH_UM, STEP_US, "control", MARGIN_UM)
    coords = [(p, v) for p in POWERS_W for v in SPEEDS_M_S]
    with ThreadPoolExecutor(min(10, os.cpu_count() or 1)) as pool:
        grid = list(pool.map(_execute_cell, coords))
    analytical = _build_analytical_comparison()
    experimental = _build_experimental_regime_table()
    gr = _build_solidification_gr()
    n_ok = sum(r["status"] == "ok" for r in grid)
    max_res = max(abs(r["residual"]) for r in grid if r["status"] == "ok")
    payload = {
        "schema_version": "v2-stage1",
        "source_digest": _digest_sources(),
        "material": {
            "name": "IN625",
            "rho_kg_m3": RHO,
            "cp_ref_J_kgK": CP_REF,
            "k_ref_W_mK": K_REF,
            "alpha_ref_m2_s": ALPHA_REF,
            "initial_K": INITIAL_K,
            "solidus_K": SOLIDUS_K,
            "liquidus_K": 1623.15,
            "boiling_proxy_K": BOILING_PROXY_K,
            "h_s_J_m3": RHO * CP_REF * (SOLIDUS_K - INITIAL_K),
            "king_to_hann_factor": KING_TO_HANN_FACTOR,
        },
        "sweep": {
            "powers_W": POWERS_W,
            "speeds_m_s": SPEEDS_M_S,
            "d4sigma_um": BEAM_D4SIGMA_UM,
            "absorptivity": ABSORPTIVITY,
            "mesh_um": MESH_UM,
            "step_us": STEP_US,
            "margin_um": MARGIN_UM,
            "model": "control (insulated surface-reconstructed enthalpy FVM)",
            "default_hatch_um": DEFAULT_HATCH_UM,
            "default_layer_um": DEFAULT_LAYER_UM,
            "alt_hatch_um": ALT_HATCH_UM,
            "alt_layer_um": ALT_LAYER_UM,
            "n_total": len(grid),
            "n_ok": n_ok,
            "n_failed": len(grid) - n_ok,
            "max_abs_residual": float(max_res),
        },
        "grid": grid,
        "experimental_regimes": experimental,
        "analytical_comparison": analytical,
        "solidification_gr": gr,
        "total_runtime_s": float(perf_counter() - t0),
    }
    target = Path("docs/v2_printability_in625.json")
    target.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(
        f"Stage 1 done in {payload['total_runtime_s']:.1f}s: "
        f"{n_ok}/{len(grid)} ok, max |res|={max_res:.2e}, "
        f"ET vs FVM RMS={analytical['rms_fvm_vs_et_finite_K']:.2f} K"
    )
    return payload


if __name__ == "__main__":
    run_stage1()
