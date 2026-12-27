"""Explore the fixed calibration grid without refitting on evaluation cases."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def render():
    raw = Path("docs/transfer.json").read_bytes()
    study = json.loads(raw)
    cv = json.loads(Path("docs/folds.json").read_text())
    if hashlib.sha256(raw).hexdigest() != cv["transfer_sha256"]:
        st.error("Calibration versions differ. Regenerate the validation study.")
        return
    st.subheader("Does a better fit transfer to other tracks?")
    st.write(
        "Case B supplied two calibration targets. A and C test how well the same parameters transfer. The original simulation and process map remain the fixed 35% surface baseline."
    )
    options = {
        "Original surface": "original",
        "Fitted surface": "surface",
        "Fitted depth spread": "distributed",
        "Explore the grid": None,
    }
    label = st.radio("Source model", list(options), index=1, horizontal=True)
    name = options[label]
    if name:
        a, s = study["models"][name]
    else:
        left, right = st.columns(2)
        a = (
            left.select_slider("Absorptivity (%)", list(range(24, 41, 2)), value=32)
            / 100
        )
        s = right.select_slider("Depth spread (µm)", list(range(0, 25, 4)), value=16)
    st.caption(
        f"Absorptivity {a:.0%} · Effective depth spread {s} µm · 10 µm cells · At laser shutoff"
    )
    rows = study["results"] if name else study["grid"] + cv["additional"]
    by_case = {
        r["case"]: r
        for r in rows
        if r["variant"] == "standard" and r["a"] == a and r["sigma_um"] == s
    }
    obs = study["observations"]
    fields = {
        "Width (µm)": "width_um",
        "Depth (µm)": "depth_um",
        "Length (µm)": "length_um",
        "Cooling (MK/s)": "cooling_MK_s",
    }
    original = {
        r["case"]: r
        for r in study["results"]
        if r["variant"] == "standard"
        and [r["a"], r["sigma_um"]] == study["models"]["original"]
    }
    st.caption("Mean absolute error on A and C")
    for j, (col, (label, key)) in enumerate(zip(st.columns(3), fields.items())):

        def mae(records, j=j, key=key):
            return sum(abs(records[k][key] - obs[k][j]) for k in "AC") / 2

        if any(by_case[k][key] is None for k in "AC"):
            col.metric(label, "Incomplete")
        else:
            value = mae(by_case)
            col.metric(
                label,
                f"{value:.2f}",
                f"{value - mae(original):+.2f} vs original",
                delta_color="inverse",
            )
    metric = st.selectbox("Compare", list(fields))
    j = list(fields).index(metric)
    fig = go.Figure()
    x = ["A · transfer", "B · calibration", "C · transfer"]
    fig.add_scatter(
        x=x,
        y=[obs[k][j] for k in "ABC"],
        mode="markers",
        marker={"color": "#00877b", "size": 12},
        name="Measured",
        error_y={"type": "data", "array": [obs[k][j + 4] for k in "ABC"]}
        if j < 3
        else None,
    )
    fig.add_scatter(
        x=x,
        y=[by_case[k][fields[metric]] for k in "ABC"],
        mode="markers",
        marker={"symbol": "diamond", "size": 12, "color": "#de6b35"},
        name="Model",
    )
    fig.update_layout(yaxis_title=metric, height=330, margin={"t": 20, "b": 25})
    st.plotly_chart(fig)
    st.caption(
        "Bars show expanded measurement uncertainty (k = 2) for geometry. Cooling uses a spatial 100 K interval for comparison only. All cases extrapolate thermal properties."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Case": k,
                    "Peak cell (K)": r["peak_K"],
                    "Boiling proxy exceeded": r["boiling"],
                    "Boundary heating": r["boundary"],
                    "Energy residual": r["residual"],
                }
                for k, r in sorted(by_case.items())
            ]
        ),
        hide_index=True,
    )
    st.info(
        "Five grid points match both B microscopy intervals. Their A peaks span 3049–3277 K, crossing the nickel boiling proxy. Geometry alone cannot identify the thermal regime."
    )
    with st.expander("Numerical verification and calibration grid"):
        st.image("docs/evidence.png")
        st.write(
            "The fixed-probe test checks constant-property conduction. In the phase model, case C cooling changes from 5.87 to 7.48 MK/s (+27.4% from 10 to 7.5 µm at 1 µs)."
        )
    st.download_button(
        "Download comparison", json.dumps(by_case, indent=2), "transfer.json"
    )
