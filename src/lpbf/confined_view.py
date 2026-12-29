"""V4 flow diagnostics and cross-campaign comparison."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .sharp_scores import errors, load, results


def surface(f):
    import plotly.graph_objects as go

    z = f["z"]
    h = float(z[1] - z[0])
    a = f["metal"]
    # Integrate from the fixed bottom to reconstruct the graph.
    surface_z = z[-1] + 0.5 * h - a.sum(axis=0) * h
    w = np.minimum(a, np.maximum(0.0, 1 - (np.cumsum(a, axis=0) - a)))
    temp = (f["temperature"] * w).sum(axis=0)
    fig = go.Figure(
        go.Surface(
            x=f["x"],
            y=f["y"],
            z=-surface_z,
            surfacecolor=temp,
            colorscale="Inferno",
            colorbar={"title": "K", "len": 0.7},
            cmin=298,
            cmax=4200,
            hovertemplate="Scan %{x:.0f} µm<br>Across %{y:.0f} µm<br>Height %{z:.1f} µm<br>Top layer %{surfacecolor:.0f} K<extra></extra>",
            contours={
                "z": {
                    "show": True,
                    "start": 0,
                    "end": 0,
                    "size": 10,
                    "color": "#80eada",
                }
            },
        )
    )
    fig.update_layout(
        scene={
            "xaxis_title": "Scan (µm)",
            "yaxis_title": "Across (µm)",
            "zaxis_title": "Height (µm)",
            "aspectmode": "data",
            "camera": {"eye": {"x": 1.1, "y": -1.4, "z": 1.45}},
        },
        height=495,
        margin={"t": 5, "r": 5, "b": 5, "l": 5},
    )
    return fig


def diagnostic(f):
    metal = f["metal"]
    temp = f["temperature"]
    speed = np.sqrt(sum(f[k] ** 2 for k in ("vx", "vy", "vz")))
    return {
        "Max. speed in cold metal (m/s)": float(
            speed[(metal > 0.99) & (temp < 1500)].max()
        ),
        "Max. mixed cells per column": int(
            ((metal > 0.001) & (metal < 0.999)).sum(axis=0).max()
        ),
        "Cells above solidus at 1% metal": int(
            ((metal >= 0.01) & (temp >= 1533.15)).sum()
        ),
        "Cells above solidus at 50% metal": int(
            ((metal >= 0.5) & (temp >= 1533.15)).sum()
        ),
    }


def summary(df):
    fig = Figure(figsize=(12, 4.6), layout="constrained")
    for ax, (metric, label) in zip(
        fig.subplots(1, 3),
        [
            ("depth_um", "Fusion depth (µm)"),
            ("width_um", "Fusion width (µm)"),
            ("coupling_pct", "Optical coupling (%)"),
        ],
        strict=True,
    ):
        part = df[(df.campaign == "2022") & (df.metric == metric)].sort_values(
            "measured"
        )
        low = min(part[["confined", "hybrid", "measured", "reflected"]].min()) * 0.85
        high = max(part[["confined", "hybrid", "measured", "reflected"]].max()) * 1.05
        ax.plot([low, high], [low, high], ls="--", color="#7a8b9e", lw=1)
        for name, color, key, m in [
            ("Original V4 rays", "#68758d", "reflected", "s"),
            ("Liquid-only projection", "#007d77", "confined", "o"),
            ("Fitted correction", "#c05124", "hybrid", "^"),
        ]:
            ax.scatter(
                part.measured,
                part[key],
                s=52,
                color=color,
                label=name,
                edgecolor="white",
                marker=m,
                linewidth=0.6,
            )
        ax.set(
            xlabel="Measured",
            ylabel="Predicted",
            title=label,
            xlim=(low, high),
            ylim=(low, high),
            aspect="equal",
        )
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=0.15)
    fig.axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    return fig


def render():
    import streamlit as st

    from .section_view import render_sections
    from .target_view import render_targets
    from .v4_view import slice_plot

    frame, validation, numerics, sections, targets = st.tabs(
        [
            "Surface and velocity",
            "Prediction errors",
            "Numerical checks",
            "Fusion sections",
            "V4 targets",
        ]
    )
    with frame:
        st.caption("IN718 · 285 W · 0.96 m/s · 67 µm beam · 10 µm cells")
        with np.load("docs/confined.npz") as f:
            mode = st.selectbox(
                "Display", ["Free surface", "Longitudinal", "Transverse"]
            )
            if mode == "Free surface":
                st.plotly_chart(surface(f), width="stretch")
                st.caption(
                    "Rotate the computed surface. Colour shows the average temperature in the top cell-equivalent of metal. Positive height is above the original plate."
                )
            else:
                offsets = f["x" if mode == "Transverse" else "y"]
                offset = st.select_slider(
                    "Offset (µm)",
                    options=offsets.tolist(),
                    value=float(offsets[len(offsets) // 2]),
                )
                st.pyplot(slice_plot(f, mode, int(np.argmin(abs(offsets - offset)))))
                st.caption(
                    "Teal follows the 50% metal contour. White outlines the molten region. Arrows show in-plane velocities."
                )
            st.info(
                f"Snapshot at {float(f['time_us']):.2f} µs. The surface model allows one connected metal column per position and cannot represent trapped gas or detached droplets."
            )
    with validation:
        df = results()
        campaign = st.selectbox("Measurement set", ["2022", "Supplement", "2024"])
        part = df[df.campaign == campaign]
        stat = errors(part).loc[campaign].dropna(axis=1, how="all")
        st.write("Mean absolute error per setting. Lower is better.")
        st.dataframe(
            stat.rename(
                index={
                    "depth_um": "Depth (µm)",
                    "width_um": "Width (µm)",
                    "coupling_pct": "Coupling (pp)",
                },
                columns={
                    "v3": "V3 moving",
                    "reflected": "V4 rays",
                    "confined": "New raw",
                    "mean": "Mean",
                    "area": "Area",
                    "empirical": "Empirical",
                    "hybrid": "Corrected",
                },
            ).round(2)
        )
        st.caption(
            "The fitted models use the other six settings for each 2022 prediction and all seven 2022 settings for the additional measurements. The supplemental and 2024 data come from NIST."
        )
        st.warning(
            "The new physics reduces width and optical error versus the original V4 reflected model, but increases depth error on the seven original settings. No direct cavity measurements are available."
        )
        st.dataframe(
            part.drop(columns=["campaign", "fixed"]).dropna(axis=1, how="all").round(3),
            hide_index=True,
        )
        st.download_button(
            "Download all settings", df.to_csv(index=False), "confined-scores.csv"
        )
    with targets:
        render_targets()
    with sections:
        render_sections()
    with numerics:
        checks = {}
        for key, path in [
            ("Earlier 8 µm", "docs/v4-snapshot.npz"),
            ("New 10 µm", "docs/confined.npz"),
        ]:
            with np.load(path) as f:
                checks[key] = diagnostic(f)
        st.dataframe(pd.DataFrame(checks))
        st.caption(
            "Different grids and numerical models. Cold metal has over 99% metal fraction and temperature below 1500 K. Mixed cells contain 0.1–99.9% metal."
        )
        study = load("confined.json")["runs"]
        controls = pd.DataFrame(
            [
                r
                for r in study
                if r["case"]
                in {
                    "section3",
                    "narrow",
                    "wide",
                    "fine",
                    "coarse",
                    "half_dt",
                    "four_rays",
                }
            ]
        )
        st.dataframe(
            controls[
                [
                    "case",
                    "h_um",
                    "step_us",
                    "depth_um",
                    "width_um",
                    "boundary_K",
                    "coupling",
                ]
            ].round(4),
            hide_index=True,
        )
        checks = load("clearance.json")
        st.write(
            f"{sum(r['passed'] for r in checks.values())} of {len(checks)} primary settings passed the edge check after domain expansion. Scores above preserve the original settings."
        )
        st.caption(
            "The 0.1 µs time step changes depth by 10 µm. Mesh independence remains open. High-temperature material data are extrapolated."
        )
        st.download_button(
            "Download domain checks",
            Path("docs/clearance.json").read_bytes(),
            "clearance.json",
        )


if __name__ == "__main__":
    summary(results()).savefig("docs/confined.png", dpi=150)
