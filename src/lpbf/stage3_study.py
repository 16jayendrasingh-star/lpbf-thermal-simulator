"""Stage 3 v2 study: IN718 AMB2022-03, global Sobol UQ, Bayesian (A,sigma) & BO.

Leaves all v1.0.0, Stage 1, and Stage 2 solver modules and baselines intact.
Writes results to ``docs/v2_stage3.json`` with atomic caches under
``results/v2_stage3/``.
"""

import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import pi
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy.integrate import cumulative_trapezoid

from .alloy import DH, LIMIT, run_alloy
from .analytical import eagar_tsai_dimensions
from .material import CP, KNOTS, K
from .regimes import (
    KING_TO_HANN_FACTOR,
    aspect_ratio,
    lof_index,
    normalized_enthalpy,
)
from .uq_bo import (
    baseline_search_run,
    bayesian_posterior_ab,
    constrained_bo_run,
    saltelli_design,
    sobol_indices_jansen,
)

IN718_XLSX = Path(
    "data/raw/AMB2022-718-SH1-MeltPool_Cross-Section_Measurement_Results.xlsx"
)
IN718_SHA256 = "2cfaac96aaca3dabb77b7029f842cdcc7e75c5a2cf3577d0734823246364a931"


def tabulated_in718_properties(cfg):
    t_0 = float(cfg["initial_K"])
    t_s = float(cfg["solidus_K"])
    t_l = float(cfg["liquidus_K"])
    knots_K = np.asarray(cfg["knots_C"], dtype=float) + 273.15
    k_vals = np.asarray(cfg["k_W_mK"], dtype=float)
    cp_vals = np.asarray(cfg["cp_J_kgK"], dtype=float)
    t = np.unique(np.r_[np.arange(0.0, 30001.0), knots_K, t_0, t_s, t_l])
    k = np.interp(t, knots_K, k_vals)
    cp = np.interp(t, knots_K, cp_vals)
    liquid = np.clip((t - t_s) / (t_l - t_s), 0.0, 1.0)

    def _integrate(vals):
        out = cumulative_trapezoid(vals, t, initial=0.0)
        return out - out[np.searchsorted(t, t_0)]

    H = _integrate(cp) + float(cfg["latent_J_kg"]) * liquid
    P = _integrate(k)
    u = np.arange(0.0, LIMIT + DH, DH)
    if H[-1] < u[-1]:
        raise ValueError("IN718 enthalpy table too short")
    phi_table = np.interp(u, H, P)
    temp_table = np.interp(np.arange(0.0, P[-1], 8.0), P, t)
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


def in625_properties(*, k_scale=1.0, cp_scale=1.0, t_0=298.15):
    t_s, t_l = 1563.15, 1623.15
    t = np.unique(np.r_[np.arange(0.0, 32001.0), KNOTS, t_0, t_s, t_l])
    k = np.interp(t, KNOTS, K) * k_scale
    cp = np.interp(t, KNOTS, CP) * cp_scale
    liquid = np.clip((t - t_s) / (t_l - t_s), 0.0, 1.0)

    def _integrate(vals):
        out = cumulative_trapezoid(vals, t, initial=0.0)
        return out - out[np.searchsorted(t, t_0)]

    H = _integrate(cp) + 290_000.0 * liquid
    P = _integrate(k)
    u = np.arange(0.0, LIMIT + DH, DH)
    if H[-1] < u[-1]:
        raise ValueError("IN625 enthalpy table too short")
    phi_table = np.interp(u, H, P)
    temp_table = np.interp(np.arange(0.0, P[-1], 8.0), P, t)
    return {
        "t": t,
        "H": H,
        "P": P,
        "phi_table": phi_table,
        "temp_table": temp_table,
        "rho": 8440.0,
        "t_0": float(t_0),
        "t_s": t_s,
        "t_l": t_l,
        "t_v": 3186.15,
    }


def _digest_sources():
    here = Path(__file__).parent
    h = sha256()
    for name in (
        "alloy.py",
        "uq_bo.py",
        "stage3_study.py",
        "material.py",
        "regimes.py",
    ):
        h.update(name.encode())
        h.update((here / name).read_bytes())
    h.update(Path("configs/in718.json").read_bytes())
    h.update(Path("uv.lock").read_bytes())
    return h.hexdigest()


def _run_in718_amb2022():
    if sha256(IN718_XLSX.read_bytes()).hexdigest() != IN718_SHA256:
        raise ValueError("IN718 workbook SHA-256 mismatch")
    cfg = json.loads(Path("configs/in718.json").read_text())
    props = tabulated_in718_properties(cfg)
    a_fixed = float(cfg["absorptivity_conduction"])
    wb = load_workbook(IN718_XLSX, read_only=True, data_only=True)
    raw = list(wb["Sheet1"].values)
    wb.close()
    header = raw[0]
    df = pd.DataFrame(raw[1:], columns=header)
    bp1 = df[df["Sample"] == "AMB2022-718-SH1-BP1"].copy()
    bp1["Velocity (mm/s)"] = pd.to_numeric(bp1["Velocity (mm/s)"])
    bp1["Power (W)"] = pd.to_numeric(bp1["Power (W)"])
    bp1["Beam diameter (gauss, avg) (µm)"] = pd.to_numeric(
        bp1["Beam diameter (gauss, avg) (µm)"]
    )
    bp1["Depth (µm)"] = pd.to_numeric(bp1["Depth (µm)"])
    bp1["Width (µm)"] = pd.to_numeric(bp1["Width (µm)"])

    records = []
    for (v_mms, p_w, d_um), g in bp1.groupby(
        ["Velocity (mm/s)", "Power (W)", "Beam diameter (gauss, avg) (µm)"]
    ):
        v_ms = float(v_mms) * 1e-3
        dh = normalized_enthalpy(
            power_W=float(p_w),
            speed_m_s=v_ms,
            d4sigma_m=float(d_um) * 1e-6,
            absorptivity=a_fixed,
            rho_kg_m3=float(cfg["density_kg_m3"]),
            cp_J_kgK=float(cfg["ref_cp_J_kgK"]),
            k_W_mK=float(cfg["ref_k_W_mK"]),
            melt_K=float(cfg["solidus_K"]),
            initial_K=float(cfg["initial_K"]),
            convention="king_sigma",
        )
        mw = float(g["Width (µm)"].mean())
        mw_sd = float(g["Width (µm)"].std(ddof=1))
        md = float(g["Depth (µm)"].mean())
        md_sd = float(g["Depth (µm)"].std(ddof=1))
        entry = {
            "power_W": float(p_w),
            "speed_m_s": v_ms,
            "d4sigma_um": float(d_um),
            "n_rep": len(g),
            "meas_width_um": mw,
            "meas_width_sd_um": mw_sd,
            "meas_depth_um": md,
            "meas_depth_sd_um": md_sd,
            "meas_d_over_w": float(aspect_ratio(md, mw)),
            "dh_hs_king": float(dh),
            "dh_hs_hann": float(dh / KING_TO_HANN_FACTOR),
        }
        try:
            out = run_alloy(
                props,
                power_W=float(p_w),
                speed_m_s=v_ms,
                d4sigma_um=float(d_um),
                absorptivity=a_fixed,
                h_um=5.0,
                step_us=0.35,
                margin_um=400.0,
            )
            entry.update(
                status="ok",
                pred_width_um=out["width_um"],
                pred_depth_um=out["depth_um"],
                pred_d_over_w=float(aspect_ratio(out["depth_um"], out["width_um"])),
                width_err_um=out["width_um"] - mw,
                depth_err_um=out["depth_um"] - md,
                peak_face_K=out["peak_face_K"],
                residual=out["residual"],
            )
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            entry.update(status="failed", error=str(exc))
        records.append(entry)

    ok = [r for r in records if r["status"] == "ok"]
    return {
        "source": "NIST AMB2022-03 (10.18434/mds2-2718)",
        "sha256": IN718_SHA256,
        "absorptivity": a_fixed,
        "n_conditions": len(records),
        "n_replicates_total": len(bp1),
        "n_ok": len(ok),
        "n_failed": len(records) - len(ok),
        "error_counts": dict(
            Counter(r.get("error", "unknown") for r in records if r["status"] != "ok")
        ),
        "width_mae_um": float(np.mean([abs(r["width_err_um"]) for r in ok]))
        if ok
        else None,
        "depth_mae_um": float(np.mean([abs(r["depth_err_um"]) for r in ok]))
        if ok
        else None,
        "max_abs_residual": float(max(abs(r["residual"]) for r in ok)) if ok else None,
        "conditions": records,
    }


def _run_sobol_uq(digest):
    """Direct 3D FVM Sobol UQ (N=256, 5 inputs = 1792 runs) + Eagar-Tsai check."""
    names = ["absorptivity", "k_scale", "cp_scale", "d4sigma_um", "initial_K"]
    bounds = [
        (0.24, 0.36),  # A ±20% around 0.30
        (0.85, 1.15),  # k(T) ±15%
        (0.85, 1.15),  # cp(T) ±15%
        (153.0, 187.0),  # D4sigma ±10% around 170 um
        (288.15, 348.15),  # substrate preheat / ambient range
    ]
    n_base = 256
    pts, d = saltelli_design(n_base, bounds, seed=2026)
    cache_dir = Path("results/v2_stage3/sobol")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Warm up Numba kernel once.
    p0 = in625_properties()
    run_alloy(
        p0,
        power_W=179.2,
        speed_m_s=0.8,
        d4sigma_um=170.0,
        absorptivity=0.30,
        h_um=10.0,
        step_us=0.8,
        margin_um=400.0,
    )

    def _eval_one(row):
        a, ks, cps, d4s, t0 = [float(v) for v in row]
        key = sha256(
            f"{digest}:sobol:{a:.8f}:{ks:.8f}:{cps:.8f}:{d4s:.8f}:{t0:.8f}".encode()
        ).hexdigest()
        target = cache_dir / f"{key}.json"
        if target.exists():
            try:
                saved = json.loads(target.read_text())
                if saved.get("key") == key:
                    return saved["record"]
            except (ValueError, KeyError, TypeError):
                pass
        props = in625_properties(k_scale=ks, cp_scale=cps, t_0=t0)
        out = run_alloy(
            props,
            power_W=179.2,
            speed_m_s=0.8,
            d4sigma_um=d4s,
            absorptivity=a,
            h_um=10.0,
            step_us=0.8,
            margin_um=400.0,
        )
        rec = {
            "width_um": out["width_um"],
            "depth_um": out["depth_um"],
            "peak_face_K": out["peak_face_K"],
            "cooling_MK_s": out["cooling_MK_s"],
            "residual": out["residual"],
        }
        tmp = cache_dir / uuid4().hex
        tmp.write_text(json.dumps({"key": key, "record": rec}, allow_nan=False))
        tmp.replace(target)
        return rec

    t0 = perf_counter()
    with ThreadPoolExecutor(min(10, os.cpu_count() or 1)) as pool:
        results = list(pool.map(_eval_one, pts))
    fvm_time = perf_counter() - t0

    indices_fvm = {}
    for metric in ("width_um", "depth_um", "peak_face_K", "cooling_MK_s"):
        vals = [r[metric] for r in results]
        if any(v is None for v in vals):
            indices_fvm[metric] = {
                "status": "incomplete",
                "n_missing": sum(v is None for v in vals),
            }
        else:
            indices_fvm[metric] = {
                "status": "ok",
                **sobol_indices_jansen(vals, n_base, d, n_boot=300, seed=42),
            }

    # Cross-check on exact analytical Eagar-Tsai (N=512 -> 3584 evals, constant properties).
    n_et = 512
    pts_et, d_et = saltelli_design(n_et, bounds, seed=2027)

    def _eval_et(row):
        a, ks, cps, d4s, t0_k = [float(v) for v in row]
        dims = eagar_tsai_dimensions(
            power_W=179.2,
            speed_m_s=0.8,
            radius_m=d4s * 0.5e-6,
            absorptivity=a,
            k_W_mK=20.8 * ks,
            rho_kg_m3=8440.0,
            cp_J_kgK=590.0 * cps,
            initial_K=t0_k,
            solidus_K=1563.15,
            nx=81,
        )
        return dims["width_m"] * 1e6, dims["depth_m"] * 1e6, dims["peak_K"]

    with ThreadPoolExecutor(min(10, os.cpu_count() or 1)) as pool:
        et_res = list(pool.map(_eval_et, pts_et))
    et_arr = np.asarray(et_res, dtype=float)
    indices_et = {
        "width_um": sobol_indices_jansen(et_arr[:, 0], n_et, d_et, n_boot=300, seed=43),
        "depth_um": sobol_indices_jansen(et_arr[:, 1], n_et, d_et, n_boot=300, seed=43),
        "peak_K": sobol_indices_jansen(et_arr[:, 2], n_et, d_et, n_boot=300, seed=43),
    }

    return {
        "parameters": names,
        "bounds": [list(b) for b in bounds],
        "center_case": "IN625 AMMT B (179.2 W, 0.8 m/s, 170 um, 10 um FVM, 0.8 us)",
        "n_fvm_evals": len(results),
        "fvm_runtime_s": float(fvm_time),
        "max_abs_residual": float(max(abs(r["residual"]) for r in results)),
        "sobol_fvm": indices_fvm,
        "sobol_eagar_tsai_check": indices_et,
    }


def _run_bayesian_identifiability():
    tr = json.loads(Path("docs/transfer.json").read_text())
    cv = json.loads(Path("docs/folds.json").read_text())
    eval_rows = tr["grid"] + cv["additional"]
    return bayesian_posterior_ab(tr["grid"], tr["observations"]["B"], eval_rows)


def _run_constrained_bo():
    props = in625_properties()
    bounds = [(90.0, 260.0), (0.3, 1.4)]
    target_depth_um = 45.0
    max_width_um = 175.0
    hatch_um = 90.0
    layer_um = 30.0

    def _run_seed(spec):
        method, seed = spec
        local_cache = {}

        def evaluate_pv(x):
            p, v = float(x[0]), float(x[1])
            key = (round(p, 4), round(v, 5))
            if key in local_cache:
                return dict(local_cache[key], runtime_s=0.0, cached=True)
            t0 = perf_counter()
            try:
                out = run_alloy(
                    props,
                    power_W=p,
                    speed_m_s=v,
                    d4sigma_um=170.0,
                    absorptivity=0.30,
                    h_um=10.0,
                    step_us=0.5,
                    margin_um=450.0,
                )
                w, d, length = out["width_um"], out["depth_um"], out["length_um"]
                lof = lof_index(w, d, hatch_um, layer_um)
                lw = (length / w) if (length is not None and w > 0) else None
                feasible = bool(
                    w > 0
                    and d > 0
                    and w <= max_width_um
                    and lof <= 1.0
                    and lw is not None
                    and lw <= pi
                )
                rec = {
                    "status": "ok",
                    "feasible": feasible,
                    "obj": float(abs(d - target_depth_um)),
                    "width_um": float(w),
                    "depth_um": float(d),
                    "length_um": None if length is None else float(length),
                    "lof_index": float(lof) if np.isfinite(lof) else None,
                    "l_over_w": None if lw is None else float(lw),
                    "peak_face_K": float(out["peak_face_K"]),
                    "residual": float(out["residual"]),
                    "runtime_s": float(perf_counter() - t0),
                }
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                rec = {
                    "status": "failed",
                    "feasible": False,
                    "obj": None,
                    "error": str(exc),
                    "runtime_s": float(perf_counter() - t0),
                }
            local_cache[key] = rec
            return rec

        if method == "constrained_bo":
            return constrained_bo_run(
                evaluate_pv, bounds, budget=budget, n_init=5, seed=seed
            )
        return baseline_search_run(
            evaluate_pv, bounds, method=method, budget=budget, seed=seed
        )

    budget = 20
    seeds = list(range(5))
    specs = (
        [("constrained_bo", s) for s in seeds]
        + [("lhs", s) for s in seeds]
        + [("grid", 0)]
    )
    with ThreadPoolExecutor(min(11, os.cpu_count() or 1)) as pool:
        all_runs = list(pool.map(_run_seed, specs))
    bo_runs = all_runs[:5]
    lhs_runs = all_runs[5:10]
    grid_run = all_runs[10]

    # Identify overall best feasible BO point and verify at 5 um mesh & A in {0.27, 0.30, 0.33}.
    best_pt = None
    for run_rec in bo_runs:
        for h in run_rec["history"]:
            if (
                h["feasible"]
                and h["obj"] is not None
                and (best_pt is None or h["obj"] < best_pt["obj"])
            ):
                best_pt = h

    verification = {}
    if best_pt is not None:
        bp, bv = best_pt["x"]
        for a in (0.27, 0.30, 0.33):
            out = run_alloy(
                props,
                power_W=bp,
                speed_m_s=bv,
                d4sigma_um=170.0,
                absorptivity=a,
                h_um=10.0,
                step_us=0.5,
                margin_um=450.0,
            )
            lof = lof_index(out["width_um"], out["depth_um"], hatch_um, layer_um)
            lw = out["length_um"] / out["width_um"] if out["length_um"] else None
            verification[f"A_{a:.2f}_10um"] = {
                "width_um": out["width_um"],
                "depth_um": out["depth_um"],
                "lof_index": float(lof) if np.isfinite(lof) else None,
                "l_over_w": lw,
                "feasible": bool(
                    out["width_um"] <= max_width_um
                    and lof <= 1.0
                    and lw is not None
                    and lw <= pi
                ),
                "obj": abs(out["depth_um"] - target_depth_um),
                "residual": out["residual"],
            }
        fine = run_alloy(
            props,
            power_W=bp,
            speed_m_s=bv,
            d4sigma_um=170.0,
            absorptivity=0.30,
            h_um=5.0,
            step_us=0.35,
            margin_um=450.0,
        )
        lof_f = lof_index(fine["width_um"], fine["depth_um"], hatch_um, layer_um)
        lw_f = fine["length_um"] / fine["width_um"] if fine["length_um"] else None
        verification["A_0.30_5um_fine"] = {
            "width_um": fine["width_um"],
            "depth_um": fine["depth_um"],
            "lof_index": float(lof_f) if np.isfinite(lof_f) else None,
            "l_over_w": lw_f,
            "feasible": bool(
                fine["width_um"] <= max_width_um
                and lof_f <= 1.0
                and lw_f is not None
                and lw_f <= pi
            ),
            "obj": abs(fine["depth_um"] - target_depth_um),
            "residual": fine["residual"],
        }

    def _agg(runs):
        finals = [
            r["final_best_feasible"]
            for r in runs
            if r["final_best_feasible"] is not None
        ]
        return {
            "n_runs": len(runs),
            "n_found_feasible": len(finals),
            "mean_final_best": float(np.mean(finals)) if finals else None,
            "median_final_best": float(np.median(finals)) if finals else None,
            "min_final_best": float(np.min(finals)) if finals else None,
            "max_final_best": float(np.max(finals)) if finals else None,
            "mean_solver_s": float(np.mean([r["solver_s"] for r in runs])),
            "mean_gp_overhead_s": float(np.mean([r["gp_overhead_s"] for r in runs])),
            "mean_feasible_count": float(np.mean([r["n_feasible"] for r in runs])),
            "mean_failed_count": float(np.mean([r["n_failed"] for r in runs])),
        }

    return {
        "problem": {
            "material": "IN625",
            "d4sigma_um": 170.0,
            "absorptivity": 0.30,
            "bounds_P_W": list(bounds[0]),
            "bounds_v_m_s": list(bounds[1]),
            "objective": f"|depth_um - {target_depth_um}|",
            "constraints": f"width_um <= {max_width_um}, LoF(90/30 um) <= 1, L/W <= pi",
            "budget": budget,
            "n_init_bo": 5,
            "seeds": seeds,
            "note": "On a 2D CPU solver a 4x5 grid is affordable; BO is benchmarked for sample efficiency at small budgets with full GP overhead reported.",
        },
        "summary": {
            "constrained_bo": _agg(bo_runs),
            "lhs": _agg(lhs_runs),
            "grid": _agg([grid_run]),
        },
        "best_bo_point": best_pt,
        "best_bo_verification": verification,
        "bo_runs": bo_runs,
        "lhs_runs": lhs_runs,
        "grid_run": grid_run,
    }


def run_stage3():
    t0 = perf_counter()
    digest = _digest_sources()
    print("Stage 3a: IN718 AMB2022-03...", flush=True)
    in718 = _run_in718_amb2022()
    print(
        f"  IN718: {in718['n_ok']}/{in718['n_conditions']} ok, W MAE={in718['width_mae_um']}, D MAE={in718['depth_mae_um']}",
        flush=True,
    )

    print("Stage 3b: Direct 3D FVM Sobol UQ + Bayesian identifiability...", flush=True)
    sobol = _run_sobol_uq(digest)
    bayes = _run_bayesian_identifiability()
    print(
        f"  Sobol: {sobol['n_fvm_evals']} FVM runs in {sobol['fvm_runtime_s']:.1f}s, max|res|={sobol['max_abs_residual']:.2e}",
        flush=True,
    )
    print(
        f"  Bayes ESS={bayes['effective_sample_size']:.2f}, P(A peak > 3186 K)={bayes['predictive']['A']['prob_exceeds_boiling_proxy']:.3f}",
        flush=True,
    )

    print("Stage 3c: Continuous constrained BO (5 seeds x 20 evals)...", flush=True)
    bo = _run_constrained_bo()
    print("  BO summary:", json.dumps(bo["summary"]), flush=True)

    payload = {
        "schema_version": "v2-stage3",
        "source_digest": digest,
        "in718_amb2022": in718,
        "sobol_uq": sobol,
        "bayesian_identifiability": bayes,
        "constrained_bo": bo,
        "total_runtime_s": float(perf_counter() - t0),
    }
    Path("docs/v2_stage3.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    print(f"Stage 3 finished in {payload['total_runtime_s']:.1f}s", flush=True)
    return payload


if __name__ == "__main__":
    run_stage3()
