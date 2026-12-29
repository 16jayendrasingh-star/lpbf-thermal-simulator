"""Interactive section explorer and error comparison for the three-dimensional model."""

import numpy as np
from matplotlib.figure import Figure

from .paired import compare, metrics
from .track3d import TS


def slice_plot(fields, plane, index):
    across = plane == "Transverse"
    axis = 2 if across else 1
    z = fields["z"]
    x = fields["y" if across else "x"]

    def cut(name):
        return np.take(fields[name], index, axis=axis)

    t = cut("temperature")
    a = cut("metal")
    fig = Figure(figsize=(8, 4.7), layout="constrained")
    ax = fig.subplots()
    im = ax.pcolormesh(
        x,
        z,
        np.ma.masked_where(a < 0.5, t),
        shading="nearest",
        cmap="inferno",
        vmin=298,
        vmax=4000,
    )
    fig.colorbar(im, ax=ax, label="Cell temperature (K)", extend="max")
    ax.contour(x, z, a, levels=[0.5], colors="#03d9b8", linewidths=1.5)
    molten = (t >= TS) & (a >= 0.5)
    if molten.any():
        ax.contour(
            x, z, molten.astype(float), levels=[0.5], colors="white", linewidths=0.9
        )
        u = np.where(molten, cut("vy" if across else "vx"), np.nan)
        w = np.where(molten, cut("vz"), np.nan)
        arrows = ax.quiver(
            x,
            z,
            u,
            w,
            angles="xy",
            scale_units="xy",
            scale=0.25,
            width=0.003,
            color="#8edbff",
        )
        ax.quiverkey(arrows, 0.86, 0.92, 5, "5 m/s", labelcolor="white")
    ax.axhline(0, color="#6b899b", ls=":", lw=0.8)
    ax.set(
        aspect="equal",
        xlim=(-190, 190),
        ylim=(180, -60),
        facecolor="#142a3b",
        xlabel=("Transverse" if across else "Scan") + " position (µm)",
        ylabel="Depth (µm)",
    )
    return fig


def render():
    import streamlit as st

    st.subheader("3D melt flow and fusion geometry")

    view = st.radio(
        "Study",
        [
            "Section explorer",
            "Before and after",
            "Ray feedback",
            "Liquid-only flow",
            "Coupled flow",
        ],
        horizontal=True,
    )
    if view == "Coupled flow":
        from .coupled.view import render as render_coupled

        render_coupled()
        return
    if view == "Liquid-only flow":
        from .confined_view import render as new_view

        new_view()
        return
    if view == "Ray feedback":
        from .ray_results import comparison

        st.caption(
            "Follow-up experiment · 10 µm cells · Seven settings per measurement type"
        )
        st.warning(
            "All 14 simulations reported boundary heating. Treat the depth result as provisional. Optical measurements used different beam sizes from microscopy."
        )
        df = comparison()
        choices = {
            "Depth (µm)": "depth_um",
            "Width (µm)": "width_um",
            "Coupling (%)": "coupling_pct",
        }
        label = st.radio("Measurement", list(choices), horizontal=True)
        data = df[df.metric == choices[label]]
        if data.reflected.isna().any():
            st.error("Incomplete study. Inspect failed simulations.")
        else:
            unit = "pp" if choices[label] == "coupling_pct" else "µm"
            st.write("Mean absolute error")
            for column, (key, name) in zip(
                st.columns(3),
                [
                    ("v3", "V3 moving grid"),
                    ("fixed", "3D single hit"),
                    ("reflected", "3D transverse rays"),
                ],
                strict=True,
            ):
                column.metric(
                    name, f"{(data[key] - data.measured).abs().mean():.2f} {unit}"
                )
        st.dataframe(data.drop(columns=["metric", "status"]).round(2), hide_index=True)
        st.download_button(
            "Download ray comparisons", df.to_csv(index=False), "ray-comparison.csv"
        )
        return
    if view == "Section explorer":
        st.caption("IN718 · Experimental · 285 W, 0.96 m/s, 67 µm beam · 8 µm cells")
        with np.load("docs/v4-snapshot.npz") as f:
            plane = st.radio(
                "Cut plane", ["Longitudinal", "Transverse"], horizontal=True
            )
            offsets = f["x" if plane == "Transverse" else "y"]
            index = st.select_slider(
                "Section offset (µm)",
                options=offsets.tolist(),
                value=float(offsets[len(offsets) // 2]),
            )
            st.pyplot(slice_plot(f, plane, int(np.argmin(abs(offsets - index)))))
            st.caption(
                f"At {float(f['time_us']):.2f} µs after scan start. Teal marks 50% metal fraction. White outlines cells at or above solidus. Arrows show in-plane velocity there. The dotted line marks the initial surface."
            )
        st.info(
            "This is one instant in a short simulation with extra boundary clearance. The comparison uses peak fusion extent over the entire pass."
        )
        return
    st.caption("Frozen comparison · 8 µm grid · Single-hit absorption")
    df = compare()
    year = st.radio("NIST campaign", [2022, 2024], horizontal=True)
    data = df[df.year == year]
    errors = metrics(data)
    st.caption(
        "Mean absolute errors over seven settings (µm)"
        if year == 2022
        else "Absolute errors at a single additional setting (µm)"
    )
    st.dataframe(
        errors.rename(
            index={
                "v3": "V3 moving grid",
                "v4": "3D raw",
                "energy": "Energy per area",
                "corrected": "3D corrected",
            }
        ).round(2)
    )
    st.image("docs/paired.png")
    st.warning(
        "Raw depth improved while width worsened. The corrections use 2022 training settings only. The simple energy model still predicts depth better. No live cavity-depth measurement is available."
    )
    st.download_button("Download all predictions", df.to_csv(index=False), "paired.csv")
