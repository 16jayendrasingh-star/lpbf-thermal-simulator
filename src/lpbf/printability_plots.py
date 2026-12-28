"""Generate publication-style Stage 1 IN625 printability & verification figures."""

import json
from math import pi
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .regimes import keyhole_threshold_power, lof_index


def _grid_arrays(data):
    powers = np.array(data["sweep"]["powers_W"], dtype=float)
    speeds = np.array(data["sweep"]["speeds_m_s"], dtype=float)
    np_, nv = len(powers), len(speeds)
    width = np.full((np_, nv), np.nan)
    depth = np.full((np_, nv), np.nan)
    length = np.full((np_, nv), np.nan)
    peak = np.full((np_, nv), np.nan)
    dh = np.full((np_, nv), np.nan)
    ok = np.zeros((np_, nv), dtype=bool)
    p_idx = {float(p): i for i, p in enumerate(powers)}
    v_idx = {float(v): j for j, v in enumerate(speeds)}
    for rec in data["grid"]:
        i, j = p_idx[float(rec["power_W"])], v_idx[float(rec["speed_m_s"])]
        dh[i, j] = rec["dh_hs_king"]
        if rec["status"] == "ok":
            ok[i, j] = True
            width[i, j] = rec["width_um"]
            depth[i, j] = rec["depth_um"]
            peak[i, j] = rec["peak_face_K"]
            if rec["length_um"] is not None:
                length[i, j] = rec["length_um"]
    return powers, speeds, width, depth, length, peak, dh, ok


def build_figures(data=None):
    if data is None:
        data = json.loads(Path("docs/v2_printability_in625.json").read_text())
    mat = data["material"]
    sw = data["sweep"]
    powers, speeds, width, depth, length, peak, dh, ok = _grid_arrays(data)
    V, P = np.meshgrid(speeds, powers)

    # Compute LoF index maps for default (90, 30 um) and sensitivity (110, 40 um).
    lof_def = np.full_like(width, np.nan)
    lof_alt = np.full_like(width, np.nan)
    for i in range(len(powers)):
        for j in range(len(speeds)):
            if ok[i, j]:
                lof_def[i, j] = lof_index(
                    width[i, j],
                    depth[i, j],
                    sw["default_hatch_um"],
                    sw["default_layer_um"],
                )
                lof_alt[i, j] = lof_index(
                    width[i, j], depth[i, j], sw["alt_hatch_um"], sw["alt_layer_um"]
                )
    dw = np.divide(depth, width, out=np.zeros_like(depth), where=ok & (width > 0))
    lw = np.divide(
        length,
        width,
        out=np.full_like(length, np.nan),
        where=ok & (width > 0) & np.isfinite(length),
    )

    # Regime integer map for clean subtle shading.
    # 0=no melt, 1=LoF, 2=conduction window, 3=balling risk, 4=keyhole risk, 5=solver fail
    regime = np.full(width.shape, 5, dtype=int)
    for i in range(len(powers)):
        for j in range(len(speeds)):
            if not ok[i, j]:
                regime[i, j] = 5
            elif width[i, j] == 0 or depth[i, j] == 0:
                regime[i, j] = 0
            elif dh[i, j] >= 30.0 or dw[i, j] >= 0.5:
                regime[i, j] = 4
            elif lof_def[i, j] > 1.0:
                regime[i, j] = 1
            elif np.isfinite(lw[i, j]) and lw[i, j] > pi:
                regime[i, j] = 3
            else:
                regime[i, j] = 2

    cmap = ListedColormap(
        ["#e5e7eb", "#dce8f7", "#d3f0e7", "#fdecc8", "#f9d6d0", "#9ca3af"]
    )

    fig = Figure(figsize=(13.2, 9.8), layout="constrained")
    fig.suptitle(
        "IN625 LPBF Printability & Regime Analysis  ·  Stage 1 (3D FVM + Screening Boundaries)",
        fontsize=15,
        weight="bold",
        color="#123040",
    )
    ax_map, ax_kh, ax_an, ax_gr = fig.subplots(2, 2).flat

    # Panel (a): Printability process map (v on x, P on y).
    ax_map.pcolormesh(V, P, regime, cmap=cmap, vmin=-0.5, vmax=5.5, shading="nearest")
    if np.nanmin(lof_def) < 1.0 < np.nanmax(lof_def):
        ax_map.contour(
            V,
            P,
            np.where(np.isfinite(lof_def), lof_def, 10.0),
            levels=[1.0],
            colors=["#1f5a99"],
            linewidths=2.0,
        )
    if np.nanmin(lof_alt) < 1.0 < np.nanmax(lof_alt):
        ax_map.contour(
            V,
            P,
            np.where(np.isfinite(lof_alt), lof_alt, 10.0),
            levels=[1.0],
            colors=["#1f5a99"],
            linewidths=1.3,
            linestyles="--",
        )
    if np.nanmin(lw) < pi < np.nanmax(lw):
        ax_map.contour(
            V,
            P,
            np.where(np.isfinite(lw), lw, 0.0),
            levels=[pi],
            colors=["#b45309"],
            linewidths=1.7,
            linestyles="-.",
        )
    if np.nanmin(peak) < mat["boiling_proxy_K"] < np.nanmax(peak):
        ax_map.contour(
            V,
            P,
            np.where(np.isfinite(peak), peak, 0.0),
            levels=[mat["boiling_proxy_K"]],
            colors=["#6b7280"],
            linewidths=1.4,
            linestyles=":",
        )
    vs_curve = np.linspace(float(speeds.min()), float(speeds.max()), 200)
    p_kh = np.array(
        [
            keyhole_threshold_power(
                float(v),
                d4sigma_m=sw["d4sigma_um"] * 1e-6,
                absorptivity=sw["absorptivity"],
                rho_kg_m3=mat["rho_kg_m3"],
                cp_J_kgK=mat["cp_ref_J_kgK"],
                k_W_mK=mat["k_ref_W_mK"],
                melt_K=mat["solidus_K"],
                initial_K=mat["initial_K"],
                threshold=30.0,
                convention="king_sigma",
            )
            for v in vs_curve
        ]
    )
    ax_map.plot(vs_curve, p_kh, color="#b91c1c", lw=2.1, ls="-")
    for label, (pw, sp) in [
        ("A", (137.9, 0.4)),
        ("B", (179.2, 0.8)),
        ("C", (179.2, 1.2)),
    ]:
        ax_map.scatter([sp], [pw], s=75, color="#0f172a", edgecolor="white", zorder=6)
        ax_map.annotate(
            f"AMMT {label}",
            (sp, pw),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8.5,
            weight="bold",
            color="#0f172a",
        )
    # Mark any failed cells visibly with X.
    for i in range(len(powers)):
        for j in range(len(speeds)):
            if not ok[i, j]:
                ax_map.scatter(
                    [speeds[j]],
                    [powers[i]],
                    marker="x",
                    color="#111827",
                    s=40,
                    zorder=5,
                )
    ax_map.set(
        title="(a) IN625 Printability Map  (D4σ = 170 µm, A = 0.30, 10 µm FVM)",
        xlabel="Scan speed v (m/s)",
        ylabel="Laser power P (W)",
        xlim=(float(speeds.min()), float(speeds.max())),
        ylim=(float(powers.min()), float(powers.max())),
    )
    ax_map.legend(
        handles=[
            Patch(facecolor="#d3f0e7", edgecolor="#7bb8a6", label="Conduction window"),
            Line2D(
                [0],
                [0],
                color="#1f5a99",
                lw=2.0,
                label="LoF: (H/W)²+(L/D)²=1 (90/30 µm)",
            ),
            Line2D(
                [0], [0], color="#1f5a99", lw=1.3, ls="--", label="LoF alt. (110/40 µm)"
            ),
            Line2D(
                [0], [0], color="#b91c1c", lw=2.1, label="Keyhole: ΔH/hₛ=30 (King σ)"
            ),
            Line2D([0], [0], color="#b45309", lw=1.7, ls="-.", label="Balling: L/W=π"),
            Line2D(
                [0],
                [0],
                color="#6b7280",
                lw=1.4,
                ls=":",
                label="Ni boiling proxy (3186 K)",
            ),
        ],
        loc="upper right",
        fontsize=7.2,
        framealpha=0.92,
    )

    # Panel (b): Keyhole collapse across all 34 measured NIST IN625 tracks.
    exp = data["experimental_regimes"]
    groups = [
        ("AMMT", "#b91c1c", "o", "NIST mds2-2923 AMMT (n=7)"),
        ("EOS M270", "#1f5a99", "s", "NIST mds2-2923 EOS M270 (n=24)"),
        ("AMMT (170 µm)", "#0f766e", "D", "NIST AMB2018-02 A–C (n=3)"),
    ]
    for mach, color, mark, lbl in groups:
        sub = [r for r in exp if r["machine"] == mach]
        ax_kh.scatter(
            [r["dh_hs_king"] for r in sub],
            [r["meas_d_over_w"] for r in sub],
            c=color,
            marker=mark,
            s=46,
            alpha=0.9,
            label=lbl,
            zorder=5,
        )
    exp_sorted = sorted(exp, key=lambda r: r["dh_hs_king"])
    ax_kh.plot(
        [r["dh_hs_king"] for r in exp_sorted],
        [r["pred_control_d_over_w"] for r in exp_sorted],
        color="#334155",
        lw=1.4,
        ls="--",
        marker="^",
        ms=3.5,
        alpha=0.8,
        label="Conduction FVM (insulated, A=0.30)",
    )
    ax_kh.axvline(
        30.0, color="#b91c1c", ls=":", lw=1.6, label="King et al. (316L) ΔH/hₛ ≈ 30"
    )
    ax_kh.axhline(0.5, color="#6b7280", ls="--", lw=1.3, label="Aspect ratio D/W = 0.5")
    # Annotate the two extreme AMMT spot sizes.
    for r in exp:
        if r["machine"] == "AMMT" and r["d4sigma_um"] in (50.0, 80.0):
            ax_kh.annotate(
                f"D4σ={r['d4sigma_um']:.0f} µm",
                (r["dh_hs_king"], r["meas_d_over_w"]),
                xytext=(-58, -14) if r["d4sigma_um"] == 50.0 else (7, 5),
                textcoords="offset points",
                fontsize=7.8,
                color="#7f1d1d",
                weight="bold",
            )
    ax_kh.set(
        title="(b) Aspect Ratio vs. Normalized Enthalpy  (34 NIST Tracks, Zero Tuning)",
        xlabel="Normalized enthalpy ΔH/hₛ  (σ = D4σ/4, hₛ = ρcₚ(Tₛ−T₀))",
        ylabel="Melt-pool depth / width (D/W)",
        xlim=(0, 70),
        ylim=(0, 1.65),
    )
    ax_kh.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.92)
    ax_kh.grid(alpha=0.22)

    # Panel (c): Analytical vs. 3D FVM centerline profile (AMMT B, A = 0.30).
    an = data["analytical_comparison"]
    xr = np.array(an["x_rel_um"])
    ros = np.array([np.nan if v is None else v for v in an["rosenthal_K_capped_6000"]])
    ax_an.plot(
        xr,
        ros,
        ls=":",
        lw=1.6,
        color="#7c3aed",
        label="Rosenthal (1946), capped 6000 K",
    )
    ax_an.plot(
        xr,
        an["eagar_tsai_steady_K"],
        ls="--",
        lw=1.7,
        color="#0284c7",
        label="Eagar–Tsai (1983) steady",
    )
    ax_an.plot(
        xr,
        an["eagar_tsai_finite_K"],
        lw=2.0,
        color="#0f766e",
        label="Eagar–Tsai finite pass (0.8 mm)",
    )
    ax_an.plot(
        xr,
        an["fvm_constant_K"],
        ls="none",
        marker="o",
        ms=3.5,
        color="#0f172a",
        label="3D FVM constant-prop (10 µm)",
    )
    ax_an.plot(
        xr,
        an["fvm_enthalpy_K"],
        lw=1.8,
        color="#dc2626",
        label="3D FVM enthalpy k(T), cₚ(T), L",
    )
    ax_an.axhline(
        mat["solidus_K"], color="#6b7280", ls=":", lw=1.1, label="Solidus (1563 K)"
    )
    ax_an.set(
        title=f"(c) AMMT B Centerline Benchmark  (RMS const-FVM vs ET = {an['rms_fvm_vs_et_finite_K']:.1f} K)",
        xlabel="Distance relative to beam center x − x_beam (µm)",
        ylabel="Temperature (K)",
        ylim=(250, 5600),
    )
    ax_an.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92)
    ax_an.grid(alpha=0.22)

    # Panel (d): Solidification map G vs R (log-log) for AMMT A, B, C.
    gr_colors = {"A": "#7c3aed", "B": "#0f766e", "C": "#c2410c"}
    r_grid = np.logspace(-2.2, 0.25, 100)
    for cr, tx, ty in (
        (1e5, 1.3e-2, 9.2e6),
        (1e6, 2.5e-2, 4.7e7),
        (1e7, 2.2e-1, 5.2e7),
    ):
        ax_gr.plot(r_grid, cr / r_grid, color="#94a3b8", ls=":", lw=0.9)
        ax_gr.text(
            tx,
            ty,
            f"GR={cr:.0e} K/s",
            fontsize=6.8,
            color="#64748b",
            rotation=-25,
            clip_on=True,
        )
    for ratio, tx, ty in (
        (1e7, 4.5e-1, 5.2e6),
        (1e8, 3.8e-1, 4.6e7),
        (1e9, 1.25e-2, 1.45e7),
    ):
        ax_gr.plot(r_grid, ratio * r_grid, color="#cbd5e1", ls="--", lw=0.8)
        ax_gr.text(
            tx,
            ty,
            f"G/R={ratio:.0e}",
            fontsize=6.4,
            color="#94a3b8",
            rotation=25,
            clip_on=True,
        )
    for case in ("A", "B", "C"):
        pts = data["solidification_gr"][case]["points"]
        ax_gr.scatter(
            [p["R_m_s"] for p in pts],
            [p["G_K_m"] for p in pts],
            s=14,
            alpha=0.65,
            color=gr_colors[case],
            label=f"AMMT {case} ({data['solidification_gr'][case]['power_W']:.0f} W, {data['solidification_gr'][case]['speed_m_s']:.1f} m/s)",
        )
    ax_gr.set_xscale("log")
    ax_gr.set_yscale("log")
    ax_gr.set(
        title="(d) Solidification Map G–R  (Trailing Solidus, Conduction Estimate Only)",
        xlabel="Solidification velocity R = v·(∂T/∂x)/|∇T| (m/s)",
        ylabel="Thermal gradient G = |∇T| (K/m)",
        xlim=(8e-3, 1.5),
        ylim=(5e5, 1.5e8),
    )
    ax_gr.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)
    ax_gr.grid(which="both", alpha=0.16)

    for ax in (ax_map, ax_kh, ax_an, ax_gr):
        ax.spines[["top", "right"]].set_visible(False)

    fig.savefig("docs/v2_printability_in625.png", dpi=180)
    fig.savefig("docs/v2_printability_in625.pdf")

    # Separate focused analytical verification plot.
    fig2 = Figure(figsize=(8.4, 4.6), layout="constrained")
    a1, a2 = fig2.subplots(1, 2)
    a1.plot(
        xr,
        an["eagar_tsai_finite_K"],
        lw=2.0,
        color="#0f766e",
        label="Eagar–Tsai finite",
    )
    a1.plot(
        xr,
        an["fvm_constant_K"],
        ls="none",
        marker="o",
        ms=3.5,
        color="#0f172a",
        label="3D FVM constant",
    )
    a1.plot(
        xr,
        an["eagar_tsai_steady_K"],
        ls="--",
        lw=1.4,
        color="#0284c7",
        label="Eagar–Tsai steady",
    )
    a1.set(
        xlabel="x − x_beam (µm)",
        ylabel="Temperature (K)",
        title="Constant-property centerline",
    )
    a1.legend(fontsize=8)
    a1.grid(alpha=0.22)

    err = np.array(an["fvm_constant_K"]) - np.array(an["eagar_tsai_finite_K"])
    a2.plot(xr, err, color="#b91c1c", lw=1.8)
    a2.axhline(0, color="#6b7280", ls=":")
    a2.set(
        xlabel="x − x_beam (µm)",
        ylabel="FVM − Eagar–Tsai (K)",
        title=f"Residual (RMS {an['rms_fvm_vs_et_finite_K']:.1f} K, 10 µm)",
    )
    a2.grid(alpha=0.22)
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    fig2.savefig("docs/v2_analytical_verify.png", dpi=160)


if __name__ == "__main__":
    build_figures()
