"""Streamlit view for Stage 1 v2 printability maps, regimes, analytical & G-R."""

import json
from math import pi
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .regimes import KING_TO_HANN_FACTOR, keyhole_threshold_power, lof_index


def render():
    path = Path("docs/v2_printability_in625.json")
    if not path.exists():
        st.error("Stage 1 output not found. Run `python -m lpbf.printability`.")
        return
    data = json.loads(path.read_text())
    sw = data["sweep"]
    mat = data["material"]

    st.subheader("IN625 Printability Process Map & Defect Screening (v2 · Stage 1)")
    st.caption(
        f"{sw['n_ok']}/{sw['n_total']} 3D FVM cells converged · D4σ = {sw['d4sigma_um']:.0f} µm · "
        f"A = {sw['absorptivity']:.2f} · max |energy residual| = {sw['max_abs_residual']:.2e} · "
        "Conduction-model screening indicators only (not defect-free guarantees)"
    )

    c1, c2, c3, c4 = st.columns(4)
    hatch_um = c1.slider(
        "Hatch spacing H (µm)", 40, 160, int(sw["default_hatch_um"]), 5
    )
    layer_um = c2.slider(
        "Layer thickness L (µm)", 15, 80, int(sw["default_layer_um"]), 5
    )
    convention = c3.radio(
        "Enthalpy convention", ["king_sigma", "hann_w0"], horizontal=True
    )
    default_thr = (
        30.0 if convention == "king_sigma" else round(30.0 / KING_TO_HANN_FACTOR, 2)
    )
    thr = c4.number_input("Keyhole ΔH/hₛ threshold", 1.0, 60.0, float(default_thr), 0.5)

    powers = np.array(sw["powers_W"], dtype=float)
    speeds = np.array(sw["speeds_m_s"], dtype=float)
    z_label = np.full((len(powers), len(speeds)), -1, dtype=int)
    text = [["" for _ in speeds] for _ in powers]
    p_idx = {float(p): i for i, p in enumerate(powers)}
    v_idx = {float(v): j for j, v in enumerate(speeds)}
    counts = {
        "no_melt": 0,
        "LoF": 0,
        "window": 0,
        "balling": 0,
        "keyhole": 0,
        "failed": 0,
    }
    for rec in data["grid"]:
        i, j = p_idx[float(rec["power_W"])], v_idx[float(rec["speed_m_s"])]
        if rec["status"] != "ok":
            z_label[i, j] = 5
            text[i][j] = "FAIL"
            counts["failed"] += 1
            continue
        w, d, length = rec["width_um"], rec["depth_um"], rec["length_um"]
        dh = rec["dh_hs_king"] if convention == "king_sigma" else rec["dh_hs_hann"]
        dw = d / w if w > 0 else 0.0
        lw = length / w if (length is not None and w > 0) else None
        lof = lof_index(w, d, hatch_um, layer_um)
        if w == 0 or d == 0:
            z_label[i, j] = 0
            counts["no_melt"] += 1
            tag = "No melt"
        elif dh >= thr or dw >= 0.5:
            z_label[i, j] = 4
            counts["keyhole"] += 1
            tag = "KH risk"
        elif lof > 1.0:
            z_label[i, j] = 1
            counts["LoF"] += 1
            tag = "LoF"
        elif lw is not None and lw > pi:
            z_label[i, j] = 3
            counts["balling"] += 1
            tag = "Balling"
        else:
            z_label[i, j] = 2
            counts["window"] += 1
            tag = "Cond."
        text[i][j] = f"{tag}<br>D={d:.0f} W={w:.0f}"

    mcols = st.columns(5)
    for col, (lbl, key) in zip(
        mcols,
        [
            ("Conduction window", "window"),
            ("Lack of fusion", "LoF"),
            ("Balling (L/W > π)", "balling"),
            ("Keyhole risk", "keyhole"),
            ("Failed / No melt", None),
        ],
    ):
        val = counts[key] if key else counts["failed"] + counts["no_melt"]
        col.metric(lbl, val)

    fig = go.Figure(
        go.Heatmap(
            x=speeds,
            y=powers,
            z=z_label,
            zmin=0,
            zmax=5,
            colorscale=[
                [0.0, "#e5e7eb"],
                [0.2, "#dce8f7"],
                [0.4, "#d3f0e7"],
                [0.6, "#fdecc8"],
                [0.8, "#f9d6d0"],
                [1.0, "#9ca3af"],
            ],
            showscale=False,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 10},
        )
    )
    vs = np.linspace(float(speeds.min()), float(speeds.max()), 100)
    pk = [
        keyhole_threshold_power(
            float(v),
            d4sigma_m=sw["d4sigma_um"] * 1e-6,
            absorptivity=sw["absorptivity"],
            rho_kg_m3=mat["rho_kg_m3"],
            cp_J_kgK=mat["cp_ref_J_kgK"],
            k_W_mK=mat["k_ref_W_mK"],
            melt_K=mat["solidus_K"],
            initial_K=mat["initial_K"],
            threshold=thr,
            convention=convention,
        )
        for v in vs
    ]
    fig.add_scatter(
        x=vs,
        y=pk,
        mode="lines",
        name=f"ΔH/hₛ = {thr:g}",
        line={"color": "#b91c1c", "width": 2.5},
    )
    fig.add_scatter(
        x=[0.4, 0.8, 1.2],
        y=[137.9, 179.2, 179.2],
        mode="markers+text",
        text=["AMMT A", "AMMT B", "AMMT C"],
        textposition="top center",
        marker={"size": 10, "color": "#0f172a"},
        name="AMB2018-02",
    )
    fig.update_layout(
        xaxis_title="Scan speed v (m/s)",
        yaxis_title="Laser power P (W)",
        yaxis_range=[float(powers.min()) - 15, float(powers.max()) + 15],
        height=470,
        legend_orientation="h",
    )
    st.plotly_chart(fig)

    st.subheader("34 NIST IN625 tracks vs. normalized enthalpy")
    exp_df = pd.DataFrame(data["experimental_regimes"])
    x_col = "dh_hs_king" if convention == "king_sigma" else "dh_hs_hann"
    kh_fig = go.Figure()
    for mach, color in (
        ("AMMT", "#b91c1c"),
        ("EOS M270", "#1f5a99"),
        ("AMMT (170 µm)", "#0f766e"),
    ):
        sub = exp_df[exp_df.machine == mach]
        kh_fig.add_scatter(
            x=sub[x_col],
            y=sub["meas_d_over_w"],
            mode="markers",
            name=mach,
            marker={"size": 8, "color": color},
        )
    exp_sorted = exp_df.sort_values(x_col)
    kh_fig.add_scatter(
        x=exp_sorted[x_col],
        y=exp_sorted["pred_control_d_over_w"],
        mode="lines+markers",
        name="Conduction FVM (A=0.30)",
        line={"dash": "dash", "color": "#334155"},
    )
    kh_fig.add_vline(x=thr, line_dash="dot", line_color="#b91c1c")
    kh_fig.add_hline(y=0.5, line_dash="dash", line_color="#6b7280")
    kh_fig.update_layout(
        xaxis_title=f"Normalized enthalpy ΔH/hₛ ({convention})",
        yaxis_title="Aspect ratio D / W",
        height=380,
        legend_orientation="h",
    )
    st.plotly_chart(kh_fig)

    st.subheader("Publication figure, analytical benchmark and solidification G–R")
    st.image("docs/v2_printability_in625.png")
    with st.expander("Analytical verification table & 34-track regime data"):
        st.json(data["analytical_comparison"]["dimensions_um"])
        st.dataframe(exp_df, hide_index=True)
    st.download_button(
        "Download Stage 1 grid (JSON)",
        json.dumps(data["grid"], indent=2),
        "v2_printability_grid.json",
    )
