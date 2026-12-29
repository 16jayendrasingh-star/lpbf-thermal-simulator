"""Publication-style Stage 2 Ti-6Al-4V & cross-alloy figures.

Reads local gitignored MeltpoolNet CSVs solely to draw experimental markers
(never redistributes raw CSV rows) alongside saved Stage 1 & Stage 2 outputs.
"""

import json
from math import pi
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .regimes import keyhole_threshold_power, lof_index
from .ti64_study import (
    CLS_CSV,
    CLS_SHA256,
    REG_CSV,
    REG_SHA256,
    _check_sha256,
    _make_enthalpy_fn,
    _normalize_shape,
)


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


def build_figures():
    _check_sha256(REG_CSV, REG_SHA256)
    _check_sha256(CLS_CSV, CLS_SHA256)
    d2 = json.loads(Path("docs/v2_ti64_stage2.json").read_text())
    d1 = json.loads(Path("docs/v2_printability_in625.json").read_text())
    mat = d2["material"]
    sw = d2["sweep"]
    calc_dh, _ = _make_enthalpy_fn(mat)

    powers, speeds, width, depth, length, peak, dh, ok = _grid_arrays(d2)
    V, P = np.meshgrid(speeds, powers)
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

    fig = Figure(figsize=(13.6, 10.0), layout="constrained")
    fig.suptitle(
        "Ti-6Al-4V LPBF Printability & Preregistered Validation  ·  Stage 2 (Mills 2002, A = 0.35 Unfitted)",
        fontsize=14.5,
        weight="bold",
        color="#123040",
    )
    ax_map, ax_cun, ax_cls, ax_gr = fig.subplots(2, 2).flat

    # Panel (a): Ti-6Al-4V printability map (D4sigma = 95 um) + Cunningham 95 um overlay.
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
    p_kh = [
        keyhole_threshold_power(
            float(v),
            d4sigma_m=sw["d4sigma_um"] * 1e-6,
            absorptivity=sw["absorptivity"],
            rho_kg_m3=mat["density_kg_m3"],
            cp_J_kgK=mat["cp_mid_J_kgK"],
            k_W_mK=mat["k_mid_W_mK"],
            melt_K=mat["solidus_K"],
            initial_K=mat["initial_K"],
            threshold=30.0,
            convention="king_sigma",
        )
        for v in vs_curve
    ]
    ax_map.plot(vs_curve, p_kh, color="#b91c1c", lw=2.1)

    reg_df = pd.read_csv(REG_CSV)
    cun = reg_df[
        (reg_df["Material"] == "Ti-6Al-4V") & (reg_df["paper ID"] == "34")
    ].copy()
    cun["label"] = cun["meltpool shape"].map(_normalize_shape)
    cun95 = cun[cun["beam D"] == 95.0]
    lbl_styles = {
        "LOF": ("#1d4ed8", "s", "LOF"),
        "conduction": ("#0f766e", "o", "conduction"),
        "keyhole": ("#991b1b", "^", "keyhole"),
        "unlabeled": ("#334155", "x", "unlabeled"),
    }
    for lbl, (col, mk, name) in lbl_styles.items():
        sub = cun95[cun95["label"] == lbl]
        if len(sub):
            ax_map.scatter(
                sub["Velocity"] * 1e-3,
                sub["Power"],
                s=36,
                c=col,
                marker=mk,
                edgecolor="white" if mk != "x" else None,
                linewidths=0.5,
                zorder=6,
                label=name,
            )
    ax_map.set(
        title="(a) Ti-6Al-4V Printability Map  (D4σ = 95 µm, A = 0.35, 7.5 µm FVM)",
        xlabel="Scan speed v (m/s)",
        ylabel="Laser power P (W)",
        xlim=(float(speeds.min()), float(speeds.max())),
        ylim=(float(powers.min()), float(powers.max())),
    )
    ax_map.legend(
        handles=[
            Patch(facecolor="#d3f0e7", edgecolor="#7bb8a6", label="Conduction window"),
            Patch(
                facecolor="#9ca3af",
                edgecolor="#6b7280",
                label="Solver limit (H > 15 MJ/kg)",
            ),
            Line2D(
                [0], [0], color="#1f5a99", lw=2.0, label="LoF: 90/30 µm (dash 110/40)"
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
                label="Ti boiling proxy (3533 K)",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="#0f766e",
                ms=7,
                label="Cunningham cond. (95 µm)",
            ),
            Line2D(
                [0],
                [0],
                marker="^",
                color="w",
                markerfacecolor="#991b1b",
                ms=7,
                label="Cunningham KH (95 µm)",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                markerfacecolor="#1d4ed8",
                ms=6.5,
                label="Cunningham LOF (95 µm)",
            ),
        ],
        loc="upper right",
        fontsize=6.9,
        framealpha=0.92,
    )

    # Panel (b): Cunningham 2019 depth vs. normalized enthalpy (vapor depression vs conduction).
    cun["dh_mid"] = [
        calc_dh(
            float(r["Power"]), float(r["Velocity"]) * 1e-3, float(r["beam D"]), rt=False
        )
        for r in cun.to_dict("records")
    ]
    for lbl, (col, mk, name) in lbl_styles.items():
        sub = cun[cun["label"] == lbl]
        if len(sub):
            ax_cun.scatter(
                sub["dh_mid"],
                sub["depth of meltpool"],
                s=38,
                c=col,
                marker=mk,
                alpha=0.88,
                label=f"Meas. vapor dep.: {lbl} (n={len(sub)})",
                zorder=5,
            )
    ax_cun.axvline(
        30.0, color="#b91c1c", ls=":", lw=1.7, label="King et al. (316L) ΔH/hₛ = 30"
    )
    ax_cun.set(
        title="(b) Cunningham (2019) Bare-Plate Ti-6Al-4V  (n = 70, 95 & 140 µm)",
        xlabel="Normalized enthalpy ΔH/hₛ  (σ = D4σ/4, T_mid properties)",
        ylabel="Reported X-ray vapor depression depth (µm)",
    )
    ax_cun.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.92)
    ax_cun.grid(alpha=0.22)

    # Panel (c): MeltpoolNet Ti-6Al-4V defect-mode distribution across ΔH/h_s.
    cdf = pd.read_csv(CLS_CSV)
    ti_c = cdf[(cdf["Material"] == "Ti-6Al-4V") & (cdf["Sub-process"] == "SLM")].copy()
    ti_c["label"] = ti_c["meltpool shape"].map(_normalize_shape)
    ti_c = ti_c.dropna(subset=["Power", "Velocity", "beam D"])
    ti_c = ti_c[
        (ti_c["Power"] > 0) & (ti_c["Velocity"] > 0) & (ti_c["beam D"] > 0)
    ].copy()
    ti_c["dh_mid"] = [
        calc_dh(
            float(r["Power"]), float(r["Velocity"]) * 1e-3, float(r["beam D"]), rt=False
        )
        for r in ti_c.to_dict("records")
    ]
    order = [
        lbl
        for lbl in ("LOF", "balling", "conduction", "keyhole")
        if (ti_c["label"] == lbl).any()
    ]
    bp_data = [ti_c.loc[ti_c["label"] == lbl, "dh_mid"].to_numpy() for lbl in order]
    bp = ax_cls.boxplot(
        bp_data,
        tick_labels=[f"{lbl}\n(n={len(x)})" for lbl, x in zip(order, bp_data)],
        patch_artist=True,
    )
    box_colors = {
        "LOF": "#bfdbfe",
        "balling": "#fde68a",
        "conduction": "#a7f3d0",
        "keyhole": "#fecaca",
    }
    for patch, lbl in zip(bp["boxes"], order):
        patch.set_facecolor(box_colors.get(lbl, "#e5e7eb"))
    ax_cls.axhline(
        30.0, color="#b91c1c", ls=":", lw=1.6, label="King et al. (316L) ΔH/hₛ = 30"
    )
    auc = d2["classification_summary"]["keyhole_vs_rest_mid"]["roc_auc"]
    ax_cls.set_yscale("log")
    ax_cls.set(
        title=f"(c) MeltpoolNet Ti-6Al-4V Modes  (KH ROC-AUC = {auc:.3f}, Unfitted)",
        ylabel="Normalized enthalpy ΔH/hₛ (log scale)",
    )
    ax_cls.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)
    ax_cls.grid(axis="y", which="both", alpha=0.2)

    # Panel (d): Ti-6Al-4V G-R solidification map (log-log).
    gr_colors = {"Ti-A": "#7c3aed", "Ti-B": "#0f766e", "Ti-C": "#c2410c"}
    r_grid = np.logspace(-2.2, 0.25, 100)
    for cr, tx, ty in (
        (1e5, 1.4e-2, 8.8e6),
        (1e6, 2.7e-2, 4.4e7),
        (1e7, 2.3e-1, 4.9e7),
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
    for lbl in ("Ti-A", "Ti-B", "Ti-C"):
        g = d2["solidification_gr"][lbl]
        pts = g["points"]
        ax_gr.scatter(
            [pt["R_m_s"] for pt in pts],
            [pt["G_K_m"] for pt in pts],
            s=14,
            alpha=0.65,
            color=gr_colors[lbl],
            label=f"200 W, {g['speed_m_s']:.1f} m/s (n={len(pts)})",
        )
    ax_gr.set_xscale("log")
    ax_gr.set_yscale("log")
    ax_gr.set(
        title="(d) Ti-6Al-4V Solidification Map G–R  (Conduction Estimate Only)",
        xlabel="Solidification velocity R = v·(∂T/∂x)/|∇T| (m/s)",
        ylabel="Thermal gradient G = |∇T| (K/m)",
        xlim=(8e-3, 1.5),
        ylim=(5e5, 2.0e8),
    )
    ax_gr.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)
    ax_gr.grid(which="both", alpha=0.16)

    for ax in (ax_map, ax_cun, ax_cls, ax_gr):
        ax.spines[["top", "right"]].set_visible(False)

    fig.savefig("docs/v2_ti64_printability.png", dpi=180)
    fig.savefig("docs/v2_ti64_printability.pdf")

    # Cross-alloy dimensionless collapse figure (IN625 + Ti-6Al-4V together).
    fig2 = Figure(figsize=(9.5, 5.2), layout="constrained")
    ax = fig2.subplots()
    exp1 = d1["experimental_regimes"]
    ax.scatter(
        [r["dh_hs_king"] for r in exp1 if r["machine"] != "EOS M270"],
        [r["meas_d_over_w"] for r in exp1 if r["machine"] != "EOS M270"],
        s=48,
        c="#0f766e",
        marker="o",
        label="IN625 AMMT (NIST, n=10)",
        alpha=0.9,
    )
    ax.scatter(
        [r["dh_hs_king"] for r in exp1 if r["machine"] == "EOS M270"],
        [r["meas_d_over_w"] for r in exp1 if r["machine"] == "EOS M270"],
        s=42,
        c="#1f5a99",
        marker="s",
        label="IN625 EOS M270 (NIST, n=24)",
        alpha=0.85,
    )
    dil = reg_df[
        (reg_df["Material"] == "Ti-6Al-4V") & (reg_df["paper ID"] == "2")
    ].copy()
    dil_dh = [
        calc_dh(
            float(r["Power"]), float(r["Velocity"]) * 1e-3, float(r["beam D"]), rt=False
        )
        for r in dil.to_dict("records")
    ]
    dil_dw = dil["depth of meltpool"] / dil["width of melt pool"]
    ax.scatter(
        dil_dh,
        dil_dw,
        s=48,
        c="#c2410c",
        marker="^",
        label="Ti-6Al-4V Dilip (2017) powder bed (n=16)",
        alpha=0.9,
    )
    ax.axvline(
        30.0, color="#b91c1c", ls=":", lw=1.7, label="King et al. (316L) ΔH/hₛ = 30"
    )
    ax.axhline(
        0.5, color="#6b7280", ls="--", lw=1.3, label="D/W = 0.5 transition marker"
    )
    ax.set(
        title="Cross-Alloy Normalized Enthalpy Collapse: IN625 (bare) + Ti-6Al-4V (powder bed)",
        xlabel="Normalized enthalpy ΔH/hₛ  (σ = D4σ/4; unfitted A: 0.30/0.35; T_ref/Tₛ: IN625 0.66, Ti-6Al-4V 0.58)",
        ylabel="Measured melt-pool aspect ratio (D/W)",
    )
    ax.legend(fontsize=8.2, frameon=True, framealpha=0.92)
    ax.grid(alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    fig2.savefig("docs/v2_cross_alloy_collapse.png", dpi=170)


if __name__ == "__main__":
    build_figures()
