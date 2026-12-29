import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lpbf.experiment import base, fingerprint
from lpbf.search import loss
from lpbf.solver import solve

st.set_page_config(page_title="LPBF · Thermal lab", layout="wide")
st.caption("LASER POWDER BED FUSION   /   SINGLE TRACK   /   MULTI-ALLOY")
st.title("Thermal lab")
data = json.loads(Path("docs/runs.json").read_text())
study = json.loads(Path("docs/search.json").read_text())
mode = st.segmented_control(
    "Explore",
    [
        "Simulation",
        "Process map",
        "Search",
        "Experiment",
        "Transfer study",
        "Replication",
        "Printability (v2)",
        "Ti-6Al-4V (v2)",
        "UQ & BO (v2)",
        "Melt flow (v3)",
        "3D flow (v4)",
    ],
    default="Simulation",
    selection_mode="single",
    required=True,
)


def details(row):
    with st.expander("Run settings and results"):
        st.json(row)
        st.download_button(
            "Save inputs", json.dumps(row["inputs"], indent=2), "inputs.json"
        )
        st.download_button("Save results", json.dumps(row, indent=2), "run.json")


if mode == "3D flow (v4)":
    from lpbf.v4_view import render

    render()
elif mode == "Melt flow (v3)":
    from lpbf.v3_view import render

    render()
elif mode == "UQ & BO (v2)":
    from lpbf.stage3_ui import render

    render()
elif mode == "Ti-6Al-4V (v2)":
    from lpbf.ti64_ui import render

    render()
elif mode == "Printability (v2)":
    from lpbf.printability_ui import render

    render()
elif mode == "Replication":
    from lpbf.replication_ui import render

    render()
elif mode == "Transfer study":
    from lpbf.transfer_ui import render

    render()
elif mode == "Simulation":
    with st.sidebar:
        st.header("Single pass")
        st.caption("Local CPU · 10 µm mesh · 0.8 mm track")
        with st.form("laser"):
            p = st.number_input("Power (W)", 90.0, 190.0, 179.2)
            v = st.number_input("Speed (m/s)", 0.4, 1.2, 0.8)
            a = st.slider("Absorptivity", 0.25, 0.45, 0.35, 0.005)
            r = st.number_input("Beam radius (µm)", 70, 100, 85)
            if st.form_submit_button("Run simulation", type="primary"):
                try:
                    c = replace(
                        base(),
                        power_W=p,
                        speed_m_s=v,
                        absorptivity=a,
                        radius_m=r * 1e-6,
                    )
                    with st.spinner("Solving heat conduction…"):
                        o, f = solve(c)
                    st.session_state.live = (
                        {
                            "inputs": asdict(c),
                            "outputs": o,
                            "status": "completed",
                            "solver_sha256": fingerprint(),
                        },
                        f,
                    )
                except (ValueError, ArithmeticError) as exc:
                    st.error(str(exc))
                    st.stop()
        if st.button("Restore case B"):
            st.session_state.pop("live", None)
    if "live" in st.session_state:
        row, f = st.session_state.live
    else:
        row = data["B"]
        with np.load("docs/demo.npz") as demo:
            f = dict(demo)
        if str(f["solver_sha256"]) != row["solver_sha256"]:
            st.error("Playback and run versions differ. Regenerate the demo.")
            st.stop()
    i = row["inputs"]
    o = row["outputs"]
    st.subheader(
        f"{i['power_W']:g} W  ·  {i['speed_m_s']:g} m/s  ·  {i['absorptivity']:.1%} absorption"
    )
    st.caption(
        "Solidus envelope at 1563.15 K · Cooling slope at the last downward crossing near the surface"
    )
    cols = st.columns(4)
    for col, label, value in zip(
        cols,
        ["Width", "Depth", "Peak cell", "Cooling"],
        [
            f"{o['width_m'] * 1e6:.1f} µm",
            f"{o['depth_m'] * 1e6:.1f} µm",
            f"{o['peak_cell_K']:.0f} K",
            f"{o['cooling_K_s'] / 1e6:.2f} MK/s" if o["cooling_K_s"] else "No crossing",
        ],
    ):
        col.metric(label, value)
    messages = {
        "high_temperature": "Peak exceeds the nickel boiling proxy. Evaporation is omitted.",
        "properties_extrapolated": "Properties extend beyond the measured range.",
        "outer_boundary_heating": "Outer faces warmed appreciably.",
        "section_still_hot": "Cooling incomplete.",
    }
    if o["warnings"]:
        st.warning(" ".join(messages[w] for w in o["warnings"]))
    idx = st.slider("Time frame", 0, len(f["frame_s"]) - 1, 10)
    t = f["frame_s"][idx]
    st.caption(
        f"{t * 1000:.3f} ms · Energy residual {o['relative_energy_residual']:.2e} · {o['runtime_s']:.2f} s solver time"
    )
    left, right = st.columns(2)
    y = np.r_[-f["y_m"][::-1], f["y_m"]] * 1e6

    def heat(z, x, y, title, xlabel, ylabel):
        fig = go.Figure(
            go.Heatmap(
                z=z,
                x=x,
                y=y,
                zmin=i["initial_K"],
                zmax=o["peak_cell_K"],
                colorscale="Inferno",
                colorbar_title="K",
            )
        )
        fig.update_layout(
            title=title,
            xaxis_title=xlabel,
            yaxis_title=ylabel,
            height=350,
            margin={"t": 45, "b": 30, "l": 20, "r": 20},
        )
        return fig

    frame = f["surface_K"][idx]
    fig = heat(
        np.vstack((frame[::-1], frame)),
        f["x_m"] * 1e6,
        y,
        "Top layer",
        "Scan axis (µm)",
        "Transverse (µm)",
    )
    fig.add_scatter(
        x=[-400, 400],
        y=[0, 0],
        mode="lines",
        line={"color": "white", "dash": "dot"},
        showlegend=False,
    )
    left.plotly_chart(fig)
    section = f["section_max_K"]
    fig = heat(
        np.hstack((section[:, ::-1], section)),
        y,
        f["z_m"] * 1e6,
        "Maximum over the pass",
        "Transverse (µm)",
        "Depth (µm)",
    )
    fig.update_yaxes(autorange="reversed")
    right.plotly_chart(fig)
    fig = go.Figure(go.Scatter(x=f["time_s"] * 1000, y=f["probe_K"]))
    fig.add_vline(x=t * 1000)
    fig.add_hline(y=i["solidus_K"], line_dash="dot")
    fig.update_layout(
        height=280, xaxis_title="Time (ms)", yaxis_title="Mid-track temperature (K)"
    )
    st.plotly_chart(fig)
    details(row)
elif mode == "Process map":
    options = {
        "Depth (µm)": ("depth_m", 1e6),
        "Width (µm)": ("width_m", 1e6),
        "Peak (K)": ("peak_cell_K", 1),
        "Cooling (MK/s)": ("cooling_K_s", 1e-6),
    }
    label = st.selectbox("Metric", options)
    field, scale = options[label]
    powers = [90, 115, 140, 165, 190]
    speeds = [0.4, 0.6, 0.8, 1.0, 1.2]

    def cell(p, v):
        row = data.get(f"map_{p}_{v}", {})
        if row.get("status") != "completed":
            return None, row.get("status", "missing")
        o = row["outputs"]
        flags = (" H" if "high_temperature" in o["warnings"] else "") + (
            " B" if "outer_boundary_heating" in o["warnings"] else ""
        )
        return (
            (o[field] * scale, f"{o[field] * scale:.1f}" + flags)
            if o[field] is not None
            else (None, "missing" + flags)
        )

    cells = [[cell(p, v) for v in speeds] for p in powers]
    st.caption(
        "H = above boiling proxy · B = boundary heating · All cells use extrapolated properties"
    )
    fig = go.Figure(
        go.Heatmap(
            x=speeds,
            y=powers,
            z=[[a for a, b in line] for line in cells],
            text=[[b for a, b in line] for line in cells],
            texttemplate="%{text}",
            colorscale="Viridis",
        )
    )
    fig.update_layout(xaxis_title="Speed (m/s)", yaxis_title="Power (W)", title=label)
    st.plotly_chart(fig)
    key = st.selectbox("Inspect saved cell", [k for k in data if k.startswith("map_")])
    details(data[key])
elif mode == "Search":
    st.subheader("Nine evaluations per search")
    st.write(
        "Target 36 µm depth. Each µm of width above 123 µm adds two points. Thermal or boundary alarms and failures score 100. Lower is better."
    )
    seed = st.slider("Random seed", 0, 9, 0)
    selected = [
        t for t in study["traces"] if t["method"] == "grid" or t["seed"] == seed
    ]
    st.line_chart(
        pd.DataFrame({t["method"]: t["best"] for t in selected}, index=range(1, 10)),
        x_label="Evaluations",
        y_label="Lowest score",
    )
    st.caption(
        "Discrete replay of saved runs. Solver time is the sum of the original runtimes."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    k: t[k]
                    for k in ("method", "sequence", "scores", "solver_s", "overhead_s")
                }
                for t in selected
            ]
        )
    )
    st.subheader("Summary across all seeds")
    summary_rows = []
    for method in ("GP", "random", "grid"):
        runs_m = [t for t in study["traces"] if t["method"] == method]
        summary_rows.append(
            {
                "Method": method,
                "Runs": len(runs_m),
                "Mean best score": sum(t["best"][-1] for t in runs_m) / len(runs_m),
                "Mean solver s": sum(t["solver_s"] for t in runs_m) / len(runs_m),
                "Mean overhead ms": 1e3
                * sum(t["overhead_s"] for t in runs_m)
                / len(runs_m),
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), hide_index=True)
    st.subheader("Winner robustness checks (halved step, absorptivity ±10%)")
    check_rows = []
    for key, row in sorted(study["checks"].items()):
        i = row["inputs"]
        o = row.get("outputs", {})
        check_rows.append(
            {
                "Check": key,
                "Absorptivity": i["absorptivity"],
                "Status": row["status"],
                "Score": loss(row),
                "Width (µm)": o["width_m"] * 1e6 if "width_m" in o else None,
                "Depth (µm)": o["depth_m"] * 1e6 if "depth_m" in o else None,
                "Warnings": ", ".join(o.get("warnings", [])),
            }
        )
    st.dataframe(pd.DataFrame(check_rows), hide_index=True)
else:
    st.subheader("NIST AMMT · Bare alloy 625")
    st.write(
        "Microscopy means with expanded uncertainty (k = 2). Case B guided development. A and C were reserved for evaluation. No parameters were fitted."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Case": k,
                    "Measured width (µm)": w,
                    "Model width (µm)": data[k]["outputs"]["width_m"] * 1e6,
                    "Measured depth (µm)": d,
                    "Model depth (µm)": data[k]["outputs"]["depth_m"] * 1e6,
                }
                for k, w, d in [
                    ("A", "148 ± 6.42", "42 ± 4.49"),
                    ("B", "123 ± 6.30", "36 ± 3.97"),
                    ("C", "106 ± 4.48", "30 ± 3.26"),
                ]
            ]
        )
    )
    st.warning(
        "All three runs exceed the nickel boiling proxy. The model omits melt flow, evaporation and surface deformation. The shortened pass and assumed absorption limit interpretation."
    )
    st.markdown(
        "[Lane et al. · Tables 4, 6 and 7](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=927485) · Model card: `docs/model-card.md`"
    )
    st.subheader("Sensitivity around B")
    st.bar_chart(
        pd.DataFrame(
            {
                k: {m: r["outputs"][m + "_m"] * 1e6 for m in ["width", "depth"]}
                for k, r in data.items()
                if k not in ("A", "C") and not k.startswith("map_")
            }
        ).T,
        stack=False,
        y_label="µm",
    )
