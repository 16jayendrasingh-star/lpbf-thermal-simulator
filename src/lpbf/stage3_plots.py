"""Publication-style Stage 3 figures: Sobol UQ, Bayes (A,sigma), BO & 3-alloy IN718."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .ti64_study import REG_CSV, REG_SHA256, _check_sha256, _make_enthalpy_fn


def build_figures():
    d3 = json.loads(Path("docs/v2_stage3.json").read_text())
    d2 = json.loads(Path("docs/v2_ti64_stage2.json").read_text())
    d1 = json.loads(Path("docs/v2_printability_in625.json").read_text())

    # ── Figure 1: 4-panel UQ, Identifiability & Continuous Constrained BO ──
    fig = Figure(figsize=(13.6, 9.8), layout="constrained")
    fig.suptitle(
        "Global Sobol UQ, Bayesian Identifiability & Continuous Constrained BO  ·  IN625 (v2 · Stage 3)",
        fontsize=14.5,
        weight="bold",
        color="#123040",
    )
    ax_sob, ax_bay, ax_conv, ax_pts = fig.subplots(2, 2).flat

    # Panel (a): Total-order Sobol indices S_Ti (direct 3D FVM, N=64 -> 448 runs).
    sob = d3["sobol_uq"]
    params = [
        "A\n(absorp.)",
        "k(T)\nscale",
        "cₚ(T)\nscale",
        "D4σ\n(beam)",
        "T₀\n(init.)",
    ]
    x = np.arange(len(params))
    w_bar = 0.25
    metrics = [
        ("width_um", "Width", "#1f5a99"),
        ("depth_um", "Depth", "#0f766e"),
        ("peak_face_K", "Peak T", "#b91c1c"),
    ]
    for idx, (key, lbl, col) in enumerate(metrics):
        st_vals = np.array(sob["sobol_fvm"][key]["ST"])
        ci = np.array(sob["sobol_fvm"][key]["ST_ci95"])
        yerr = np.vstack(
            [np.maximum(0.0, st_vals - ci[:, 0]), np.maximum(0.0, ci[:, 1] - st_vals)]
        )
        ax_sob.bar(
            x + (idx - 1) * w_bar,
            st_vals,
            width=w_bar,
            color=col,
            alpha=0.88,
            yerr=yerr,
            capsize=2.5,
            label=lbl,
        )
    ax_sob.set(
        title=f"(a) Direct 3D FVM Total Sobol Sₜᵢ  ({sob['n_fvm_evals']} Runs, 95% Bootstrap CI)",
        xticks=x,
        xticklabels=params,
        ylabel="Total-order Sobol index Sₜᵢ",
        ylim=(0, 1.08),
    )
    ax_sob.legend(fontsize=8.0, frameon=True, framealpha=0.92)
    ax_sob.grid(axis="y", alpha=0.22)

    # Panel (b): Bayesian posterior p(A, sigma | W_B, D_B).
    bay = d3["bayesian_identifiability"]
    mat = np.array(bay["posterior_matrix"])
    a_vals = np.array(bay["a_values"])
    s_vals = np.array(bay["sigma_um_values"])
    im = ax_bay.pcolormesh(a_vals, s_vals, mat, shading="nearest", cmap="magma_r")
    fig.colorbar(im, ax=ax_bay, label="Posterior probability p(A, σ | B)")
    # Mark MAP pair and show P(peak_A > 3186 K).
    mp = bay["map_pair"]
    ax_bay.scatter(
        [mp["a"]],
        [mp["sigma_um"]],
        s=95,
        marker="*",
        color="#06b6d4",
        edgecolor="#0f172a",
        zorder=6,
        label=f"MAP ({mp['a']:.2f}, {mp['sigma_um']:.0f} µm)",
    )
    p_boil = bay["predictive"]["A"]["prob_exceeds_boiling_proxy"]
    ax_bay.set(
        title=f"(b) Posterior p(A, σ | B)  ·  ESS={bay['effective_sample_size']:.1f}, P(T_A>3186K)={p_boil:.2f}",
        xlabel="Absorptivity A",
        ylabel="Effective depth spread σ (µm)",
    )
    ax_bay.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.92)

    # Panel (c): Continuous constrained BO convergence (5 seeds x 20 evals).
    bo = d3["constrained_bo"]
    steps = np.arange(1, bo["problem"]["budget"] + 1)

    def _trace_stats(runs):
        arr = np.array(
            [
                [np.nan if v is None else v for v in r["best_feasible_trace"]]
                for r in runs
            ],
            dtype=float,
        )
        return np.nanmean(arr, axis=0), np.nanmin(arr, axis=0), np.nanmax(arr, axis=0)

    bo_mean, bo_lo, bo_hi = _trace_stats(bo["bo_runs"])
    lhs_mean, lhs_lo, lhs_hi = _trace_stats(bo["lhs_runs"])
    grid_trace = np.array(
        [np.nan if v is None else v for v in bo["grid_run"]["best_feasible_trace"]],
        dtype=float,
    )
    ax_conv.plot(
        steps,
        bo_mean,
        color="#0f766e",
        lw=2.3,
        label="Constrained GP-BO (mean, 5 seeds)",
    )
    ax_conv.fill_between(steps, bo_lo, bo_hi, color="#0f766e", alpha=0.18)
    ax_conv.plot(
        steps,
        lhs_mean,
        color="#1f5a99",
        lw=2.0,
        ls="--",
        label="LHS random (mean, 5 seeds)",
    )
    ax_conv.fill_between(steps, lhs_lo, lhs_hi, color="#1f5a99", alpha=0.12)
    ax_conv.plot(
        steps, grid_trace, color="#c2410c", lw=1.9, ls="-.", label="Uniform 4×5 grid"
    )
    ax_conv.axvline(bo["problem"]["n_init_bo"] + 0.5, color="#6b7280", ls=":", lw=1.2)
    ax_conv.text(
        bo["problem"]["n_init_bo"] + 0.7,
        ax_conv.get_ylim()[1] * 0.85 if ax_conv.get_ylim()[1] > 0 else 8,
        "GP starts",
        fontsize=7.5,
        color="#475569",
    )
    ax_conv.set(
        title="(c) Continuous Constrained BO Convergence  (Target D = 45 µm)",
        xlabel="Simulator evaluations",
        ylabel="Best feasible |D − 45 µm| (µm)",
        xlim=(1, bo["problem"]["budget"]),
    )
    ax_conv.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.92)
    ax_conv.grid(alpha=0.22)

    # Panel (d): BO evaluated points (all 5 seeds) & best feasible optimum.
    n_init = bo["problem"]["n_init_bo"]
    init_x = [h["x"] for r in bo["bo_runs"] for h in r["history"][:n_init]]
    seq_feas = [
        h["x"] for r in bo["bo_runs"] for h in r["history"][n_init:] if h["feasible"]
    ]
    seq_infeas = [
        h["x"]
        for r in bo["bo_runs"]
        for h in r["history"][n_init:]
        if not h["feasible"]
    ]
    if seq_infeas:
        ax_pts.scatter(
            [x[1] for x in seq_infeas],
            [x[0] for x in seq_infeas],
            s=22,
            marker="x",
            c="#9ca3af",
            alpha=0.75,
            label="BO infeasible",
        )
    if init_x:
        ax_pts.scatter(
            [x[1] for x in init_x],
            [x[0] for x in init_x],
            s=26,
            marker="o",
            c="#64748b",
            alpha=0.75,
            label="LHS init (5/seed)",
        )
    if seq_feas:
        ax_pts.scatter(
            [x[1] for x in seq_feas],
            [x[0] for x in seq_feas],
            s=32,
            marker="o",
            c="#0f766e",
            alpha=0.85,
            label="BO feasible",
        )
    bp = bo["best_bo_point"]
    if bp:
        ax_pts.scatter(
            [bp["x"][1]],
            [bp["x"][0]],
            s=130,
            marker="*",
            c="#f59e0b",
            edgecolor="#0f172a",
            zorder=7,
            label=f"Best ({bp['x'][0]:.0f} W, {bp['x'][1]:.2f} m/s)",
        )
    ax_pts.set(
        title="(d) BO Search Samples  (W ≤ 175 µm, LoF ≤ 1, L/W ≤ π)",
        xlabel="Scan speed v (m/s)",
        ylabel="Laser power P (W)",
        xlim=tuple(bo["problem"]["bounds_v_m_s"]),
        ylim=tuple(bo["problem"]["bounds_P_W"]),
    )
    ax_pts.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)
    ax_pts.grid(alpha=0.22)

    for ax in (ax_sob, ax_bay, ax_conv, ax_pts):
        ax.spines[["top", "right"]].set_visible(False)

    fig.savefig("docs/v2_stage3_uq_bo.png", dpi=180)
    fig.savefig("docs/v2_stage3_uq_bo.pdf")

    # ── Figure 2: IN718 AMB2022-03 + 3-Alloy Collapse (IN625 + Ti-6Al-4V + IN718) ──
    fig2 = Figure(figsize=(11.8, 5.2), layout="constrained")
    a1, a2 = fig2.subplots(1, 2)
    in718 = d3["in718_amb2022"]
    conds = in718["conditions"]
    dhs = [c["dh_hs_king"] for c in conds]
    a1.errorbar(
        dhs,
        [c["meas_depth_um"] for c in conds],
        yerr=[c["meas_depth_sd_um"] for c in conds],
        fmt="o",
        color="#7c3aed",
        capsize=3,
        label="NIST AMB2022-03 depth (n=6)",
    )
    ok_c = [c for c in conds if c["status"] == "ok"]
    a1.plot(
        [c["dh_hs_king"] for c in ok_c],
        [c["pred_depth_um"] for c in ok_c],
        "^",
        color="#0f766e",
        ms=7,
        label="Conduction FVM depth (A=0.30)",
    )
    a1.errorbar(
        dhs,
        [c["meas_width_um"] for c in conds],
        yerr=[c["meas_width_sd_um"] for c in conds],
        fmt="s",
        color="#1f5a99",
        capsize=3,
        alpha=0.85,
        label="NIST AMB2022-03 width (n=6)",
    )
    a1.plot(
        [c["dh_hs_king"] for c in ok_c],
        [c["pred_width_um"] for c in ok_c],
        "d",
        color="#c2410c",
        ms=6,
        label="Conduction FVM width (A=0.30)",
    )
    a1.axvline(30.0, color="#b91c1c", ls=":", lw=1.5, label="King et al. ΔH/hₛ = 30")
    a1.set(
        title="(a) Bare-Plate IN718 (AMB2022-03, Unfitted A=0.30)",
        xlabel="Normalized enthalpy ΔH/hₛ (σ = D4σ/4)",
        ylabel="Melt-pool dimension (µm)",
    )
    a1.legend(fontsize=7.3, frameon=True, framealpha=0.92)
    a1.grid(alpha=0.22)

    exp1 = d1["experimental_regimes"]
    a2.scatter(
        [r["dh_hs_king"] for r in exp1 if r["machine"] != "EOS M270"],
        [r["meas_d_over_w"] for r in exp1 if r["machine"] != "EOS M270"],
        s=44,
        c="#0f766e",
        marker="o",
        label="IN625 AMMT bare (n=10)",
    )
    a2.scatter(
        [r["dh_hs_king"] for r in exp1 if r["machine"] == "EOS M270"],
        [r["meas_d_over_w"] for r in exp1 if r["machine"] == "EOS M270"],
        s=38,
        c="#1f5a99",
        marker="s",
        label="IN625 EOS M270 bare (n=24)",
    )
    a2.scatter(
        dhs,
        [c["meas_d_over_w"] for c in conds],
        s=58,
        c="#7c3aed",
        marker="D",
        label="IN718 AMB2022-03 bare (n=7)",
    )
    _check_sha256(REG_CSV, REG_SHA256)
    reg_df = pd.read_csv(REG_CSV)
    dil = reg_df[(reg_df["Material"] == "Ti-6Al-4V") & (reg_df["paper ID"] == "2")]
    calc_dh, _ = _make_enthalpy_fn(d2["material"])
    dil_dh = [
        calc_dh(
            float(r["Power"]), float(r["Velocity"]) * 1e-3, float(r["beam D"]), rt=False
        )
        for r in dil.to_dict("records")
    ]
    a2.scatter(
        dil_dh,
        dil["depth of meltpool"] / dil["width of melt pool"],
        s=42,
        c="#c2410c",
        marker="^",
        label="Ti-6Al-4V Dilip (2017) powder (n=16)",
    )
    a2.axvline(
        30.0, color="#b91c1c", ls=":", lw=1.6, label="King et al. (316L) ΔH/hₛ = 30"
    )
    a2.axhline(0.5, color="#6b7280", ls="--", lw=1.3, label="D/W = 0.5 marker")
    a2.set(
        title="(b) Three-Alloy Collapse: IN625 + IN718 + Ti-6Al-4V",
        xlabel="Normalized enthalpy ΔH/hₛ  (σ = D4σ/4)\nT_ref/Tₛ: IN625 0.66, IN718 0.64, Ti-6Al-4V 0.58",
        ylabel="Measured aspect ratio (D/W)",
    )
    a2.legend(fontsize=7.3, frameon=True, framealpha=0.92)
    a2.grid(alpha=0.22)
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    fig2.savefig("docs/v2_stage3_in718.png", dpi=170)


if __name__ == "__main__":
    build_figures()
