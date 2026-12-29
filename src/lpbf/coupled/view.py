"""Offline V4 experiment explorer. All comparisons use checked study records."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from .audit import records
from .material import TS
from .study import signature

DOCS = Path("docs")
NAMES = {
    "coupled": "Original coupled",
    "bounded": "Gas substeps · 160 µm",
    "long": "Gas substeps · 320 µm",
    "effective": "Effective properties · 320 µm",
    "scaling": "Fitted scaling",
    "energy": "Historical calibration",
    "capillary": "Corrected capillarity",
    "raw30": "Historical 30%",
}
UNITS = {
    "depth_um": "Depth (µm)",
    "width_um": "Width (µm)",
    "coupling_pct": "Optical coupling (%)",
}


def load_frames():
    path = DOCS / "v4-bounded.npz"
    metadata = json.loads(path.with_suffix(".playback.json").read_text())
    if (
        metadata["solver"] != signature()
        or metadata["sha256"] != sha256(path.read_bytes()).hexdigest()
    ):
        raise ValueError("Playback source or data has changed")
    with np.load(path) as f:
        data = dict(f)
    if len(data["time_us"]) != 81 or np.any(np.diff(data["time_us"]) <= 0):
        raise ValueError("Invalid playback times")
    return data, metadata


def frame(data, i, mode):
    x, y, z = (data[k + "_um"] for k in "xyz")
    top = data["surface_um"][i]
    flux = data["power_fraction"][i] * 285 / 100
    color, limit, unit, scale = (
        (data["surface_K"][i], 4400, "K", "Inferno")
        if mode == "Temperature"
        else (flux, 0.17, "W/µm²", "Viridis")
    )
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "surface"}, {"type": "xy"}]],
        column_widths=[0.52, 0.48],
        horizontal_spacing=0.07,
        subplot_titles=("Metal surface", "Longitudinal temperature · K"),
    )
    fig.add_trace(
        go.Surface(
            x=x,
            y=y,
            z=top,
            surfacecolor=color,
            customdata=color,
            cmin=298 if mode == "Temperature" else 0,
            cmax=limit,
            colorscale=scale,
            colorbar={"title": unit, "x": 0.46, "len": 0.64, "thickness": 10},
            hovertemplate="x %{x} µm · y %{y} µm<br>Height %{z:.1f} µm<br>%{customdata:.3g} "
            + unit
            + "<extra></extra>",
        ),
        1,
        1,
    )
    field = data["along_K"][i]
    fig.add_trace(
        go.Heatmap(
            x=x,
            y=z,
            z=field,
            zmin=298,
            zmax=4400,
            colorscale="Inferno",
            colorbar={"len": 0.64, "thickness": 10, "title": "K"},
            hovertemplate="x %{x} µm · depth %{y} µm<br>%{z:.0f} K<extra></extra>",
        ),
        1,
        2,
    )
    fig.add_trace(
        go.Contour(
            x=x,
            y=z,
            z=field,
            contours={"start": TS, "end": TS, "size": 1, "coloring": "none"},
            line={"width": 1.3, "color": "#68e5ef"},
            connectgaps=False,
            showscale=False,
            hoverinfo="skip",
        ),
        1,
        2,
    )
    beam = float(data["beam_um"][i])
    if np.isfinite(beam):
        fig.add_vline(
            x=beam, line_width=1, line_dash="dot", line_color="#60d9ff", row=1, col=2
        )
    fig.update_layout(
        height=430,
        margin={"l": 0, "r": 12, "b": 18, "t": 52},
        uirevision="v4-camera",
        scene={
            "aspectmode": "data",
            "xaxis_title": "Scan (µm)",
            "yaxis_title": "Across (µm)",
            "zaxis_title": "Height (µm)",
            "zaxis": {"range": [-140, 60]},
            "camera": {"eye": {"x": 0.8, "y": -1.5, "z": 0.95}},
        },
    )
    fig.update_xaxes(title_text="Scan position (µm)", row=1, col=2)
    fig.update_yaxes(title_text="Depth (µm)", range=[230, -90], row=1, col=2)
    return fig


def playback():
    f, meta = load_frames()
    st.caption(
        "IN718 · 285 W · 0.96 m/s · 67 µm beam · 320 µm scan · 10 µm mesh. Rotating the surface preserves the camera across frames."
    )
    left, right = st.columns([3, 2])
    index = left.slider("Accepted snapshot", 1, len(f["time_us"]), 42) - 1
    mode = right.radio(
        "Surface colour", ["Temperature", "Absorbed flux"], horizontal=True
    )
    a, b, c, d = st.columns(4)
    a.metric("Elapsed", f"{f['time_us'][index]:.1f} µs")
    b.metric("Peak skin", f"{f['surface_K'][index].max():,.0f} K")
    c.metric("Deepest surface", f"{-f['surface_um'][index].min():.1f} µm")
    d.metric("Absorbed power", f"{285 * f['power_fraction'][index].sum():.1f} W")
    st.plotly_chart(frame(f, index, mode), width="stretch")
    st.caption(
        "Cyan traces the solidus. The dotted line follows the beam. Surface height is measured from the original plate. Flux is incident-step capture per projected area. Temperature and shape are sampled after heating and before transport."
    )
    r = meta["result"]
    with st.expander("Five fixed sections and conservation"):
        st.dataframe(pd.DataFrame(r["sections"]).round(2), hide_index=True)
        st.json(
            {
                k: v
                for k, v in r.items()
                if "residual" in k
                or k in ("gas_steps", "steps", "max_gas_travel_cells", "warnings")
            }
        )
        st.download_button(
            "Download playback arrays",
            (DOCS / "v4-bounded.npz").read_bytes(),
            "v4-bounded.npz",
        )


def convergence():
    rows = []
    for group in ("refine", "fine"):
        for r in records(group):
            s = r["settings"]
            if (
                s["step_us"] == 0.1
                and not s.get("adaptive")
                and "error" not in r
                and "boundary_heating" not in r["warnings"]
            ):
                rows.append(
                    {
                        "Beam": f"{r['inputs'][2]:g} µm",
                        "Mesh": s["h_um"],
                        **r["interpolated"],
                    }
                )
    df = pd.DataFrame(rows).drop_duplicates().sort_values("Mesh", ascending=False)
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=("Fusion depth (µm)", "Fusion width (µm)")
    )
    for (name, part), color in zip(
        df.groupby("Beam"), ["#087f8c", "#dc7049"], strict=False
    ):
        for i, k in enumerate(("depth_um", "width_um"), 1):
            fig.add_trace(
                go.Scatter(
                    x=part.Mesh,
                    y=part[k],
                    name=name,
                    legendgroup=name,
                    showlegend=i == 1,
                    mode="lines+markers",
                    line={"color": color},
                    marker={"size": 9},
                ),
                1,
                i,
            )
    fig.update_xaxes(autorange="reversed", title_text="Cell spacing (µm)")
    fig.update_layout(
        height=335, margin={"t": 40, "b": 30}, legend={"orientation": "h", "y": -0.3}
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Uniform grids at a 0.1 µs ceiling. Refinement proceeds to the right. Failures stay in the table below. A local threshold crossing does not prove asymptotic convergence."
    )
    gates = pd.read_csv(DOCS / "v4-gates.csv")
    st.dataframe(gates.round(2), hide_index=True)
    st.caption(
        "Changes are absolute. Limits apply to both geometric dimensions. Coupling is shown separately in percentage points."
    )
    st.download_button(
        "Download all numerical checks", gates.to_csv(index=False), "v4-gates.csv"
    )


def scores():
    table = pd.read_csv(
        DOCS / "v4-predictions.csv", dtype={"campaign": str, "setting": str}
    )
    campaign = st.selectbox("Measurement campaign", ["2022", "Supplement", "2024"])
    model = st.selectbox("Prediction", list(NAMES), format_func=NAMES.get, index=2)
    sub = table[table.campaign == campaign]
    metrics = list(sub.metric.unique())
    for k, col in zip(metrics, st.columns(len(metrics)), strict=True):
        block = sub[sub.metric == k]
        error = (block[model] - block.measured).abs()
        unit = "pp" if k == "coupling_pct" else "µm"
        col.metric(
            UNITS[k].split(" (")[0] + " MAE",
            f"{error.mean():.2f} {unit}" if error.count() else "Unavailable",
            help=f"{error.count()} of {len(error)} settings matched",
        )
    st.info(
        "The scaling and historical energy estimates were developed after viewing the original campaign. Optical settings use different beams. Whole-pass surface capture excludes light lost to the plume."
    )
    columns = ["setting", "metric", "measured", "repeat_sd", model]
    if model == "scaling":
        columns += ["scaling_low", "scaling_high", "outside_training_box"]
        st.caption(
            "Model-based 95% prediction intervals assume normal training ratios. Repeat SD describes measurement scatter only."
        )
    if model in ("bounded", "long", "effective"):
        columns += [model + "_half", model + "_central", model + "_status"]
        st.caption(
            "Half denotes a halved step ceiling. Central denotes the middle 60% of the optical pass. Blank cells indicate unavailable comparisons."
        )
    st.dataframe(sub[columns].round(2), hide_index=True)
    st.download_button(
        "Download all matched predictions",
        table.to_csv(index=False),
        "v4-predictions.csv",
    )


def render():
    st.warning(
        "Research model. Mesh, temperature extrapolation and reduced vapor physics still limit quantitative predictions."
    )
    tab = st.radio(
        "Coupled study",
        [
            "Playback",
            "Convergence",
            "Measurements",
            "Material sensitivity",
            "Tracks and layers",
        ],
        horizontal=True,
    )
    if tab == "Playback":
        playback()
    elif tab == "Convergence":
        convergence()
    elif tab == "Measurements":
        scores()
    elif tab == "Material sensitivity":
        effects = pd.read_csv(DOCS / "v4-effects.csv", dtype={"case": str})
        case = st.selectbox("Case", ["section2", "section3", "0"])
        st.caption(
            "One change per run. The last fraction is the share of absorbed energy landing on a prior surface above 2100 K. These perturbations are scenarios, not confidence intervals."
        )
        st.dataframe(effects[effects.case == case], hide_index=True)
    else:
        st.write("Serpentine tracks · gas substeps")
        rows = []
        for r in records("layers"):
            for i, p in enumerate(r.get("passes", [])):
                rows.append(
                    {
                        **r["settings"],
                        "pass": i + 1,
                        **p["section"],
                        "entry_K": p["entry_K"],
                        "capture_pct": 100 * p["coupling"],
                        "boundary": "boundary_heating" in r["warnings"],
                    }
                )
        st.dataframe(pd.DataFrame(rows).round(2), hide_index=True)
        st.write("Cold layer addition · separate carrier solver")
        st.caption(
            "Same plate and heat history between layers. Added material is a homogenized fraction. Repeated hot area counts grid locations and cannot identify individual grains or pores."
        )
        tests = json.loads((DOCS / "v4-recoat.json").read_text())["attempts"]
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "method": r["transport"],
                        "layers": len(r["layers"]),
                        **r["layers"][-1],
                        "energy_residual": r["thermal_residual"],
                    }
                    for r in tests
                    if "error" not in r
                ]
            ),
            hide_index=True,
        )
