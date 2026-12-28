"""Streamlit view for Stage 2 v2 Ti-6Al-4V printability & cross-alloy checks."""

import json
from math import pi
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .regimes import KING_TO_HANN_FACTOR, keyhole_threshold_power, lof_index


def render():
    path = Path("docs/v2_ti64_stage2.json")
    if not path.exists():
        st.error("Stage 2 output not found. Run `python -m lpbf.ti64_study`.")
        return
    data = json.loads(path.read_text())
    sw = data["sweep"]
    mat = data["material"]
    cun = data["cunningham_2019_summary"]
    dil = data["dilip_2017_summary"]
    cls = data["classification_summary"]

    st.subheader("Ti-6Al-4V Printability Map & Preregistered Validation (v2 · Stage 2)")
    st.caption(
        f"Mills (2002) properties · A = {sw['absorptivity']:.2f} unfitted · D4σ = {sw['d4sigma_um']:.0f} µm · "
        f"{sw['n_ok']}/{sw['n_total']} grid cells ok · max |residual| = {sw['max_abs_residual']:.2e}"
    )

    c1, c2, c3, c4 = st.columns(4)
    hatch_um = c1.slider(
        "Hatch spacing H (µm)", 40, 160, int(sw["default_hatch_um"]), 5, key="ti_h"
    )
    layer_um = c2.slider(
        "Layer thickness L (µm)", 15, 80, int(sw["default_layer_um"]), 5, key="ti_l"
    )
    convention = c3.radio(
        "Enthalpy convention", ["king_sigma", "hann_w0"], horizontal=True, key="ti_c"
    )
    default_thr = (
        30.0 if convention == "king_sigma" else round(30.0 / KING_TO_HANN_FACTOR, 2)
    )
    thr = c4.number_input(
        "Keyhole ΔH/hₛ threshold", 1.0, 60.0, float(default_thr), 0.5, key="ti_t"
    )

    powers = np.array(sw["powers_W"], dtype=float)
    speeds = np.array(sw["speeds_m_s"], dtype=float)
    z_label = np.full((len(powers), len(speeds)), -1, dtype=int)
    text = [["" for _ in speeds] for _ in powers]
    p_idx = {float(p): i for i, p in enumerate(powers)}
    v_idx = {float(v): j for j, v in enumerate(speeds)}
    for rec in data["grid"]:
        i, j = p_idx[float(rec["power_W"])], v_idx[float(rec["speed_m_s"])]
        if rec["status"] != "ok":
            z_label[i, j] = 5
            text[i][j] = "FAIL"
            continue
        w, d, length = rec["width_um"], rec["depth_um"], rec["length_um"]
        dh = rec["dh_hs_king"] if convention == "king_sigma" else rec["dh_hs_hann"]
        dw = d / w if w > 0 else 0.0
        lw = length / w if (length is not None and w > 0) else None
        lof = lof_index(w, d, hatch_um, layer_um)
        if w == 0 or d == 0:
            z_label[i, j], tag = 0, "No melt"
        elif dh >= thr or dw >= 0.5:
            z_label[i, j], tag = 4, "KH risk"
        elif lof > 1.0:
            z_label[i, j], tag = 1, "LoF"
        elif lw is not None and lw > pi:
            z_label[i, j], tag = 3, "Balling"
        else:
            z_label[i, j], tag = 2, "Cond."
        text[i][j] = f"{tag}<br>D={d:.0f} W={w:.0f}"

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
            rho_kg_m3=mat["density_kg_m3"],
            cp_J_kgK=mat["cp_mid_J_kgK"],
            k_W_mK=mat["k_mid_W_mK"],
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
    fig.update_layout(
        xaxis_title="Scan speed v (m/s)",
        yaxis_title="Laser power P (W)",
        yaxis_range=[float(powers.min()) - 20, float(powers.max()) + 20],
        height=470,
        legend_orientation="h",
    )
    st.plotly_chart(fig)

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Cunningham (2019) bare plate",
        f"{cun['n_ok']}/{cun['n_total']} solved",
        f"MAE {cun['all_depth_mae_um']:.1f} µm (vapor dep.)",
    )
    m2.metric(
        "Dilip (2017) powder bed",
        f"{dil['n_ok']}/{dil['n_total']} solved",
        f"W MAE {dil['width_mae_um']:.1f} / D MAE {dil['depth_mae_um']:.1f} µm",
    )
    auc = cls["keyhole_vs_rest_mid"]["roc_auc"]
    m3.metric(
        "MeltpoolNet KH ROC-AUC",
        f"{auc:.3f}" if auc is not None else "N/A",
        f"n={cls['n_binary_eval']} labeled Ti-6Al-4V tracks",
    )

    st.image("docs/v2_ti64_printability.png")
    st.image("docs/v2_cross_alloy_collapse.png")
    with st.expander("Preregistered aggregate validation tables"):
        st.write("**Cunningham et al. (2019) by label (vapor-depression depth)**")
        st.dataframe(pd.DataFrame(cun["by_label"]).T)
        st.write("**MeltpoolNet Ti-6Al-4V classification by label (ΔH/hₛ)**")
        st.dataframe(pd.DataFrame(cls["by_label"]).T)
        st.write("**Binary keyhole metrics (unfitted ΔH/hₛ ≥ 30)**")
        st.json(
            {
                "T_mid": cls["keyhole_vs_rest_mid"],
                "RT_tabulated": cls["keyhole_vs_rest_rt"],
            }
        )
