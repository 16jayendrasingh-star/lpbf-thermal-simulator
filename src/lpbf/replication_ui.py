"""Display supplemental validation separately from original simulation runs."""

import plotly.graph_objects as go
import streamlit as st

from .replication import comparisons, read


def _mean_rate(frames, blur):
    values = [
        f["cooling_MK_s"]
        for f in frames
        if f["blur_um"] == blur and f["cooling_MK_s"] is not None
    ]
    return sum(values) / len(values) if values else None


def render():
    st.subheader("Can one absorption setting predict 31 new conditions?")
    st.write(
        "Frozen absorption of 30% · IN625 · 195 W · 800 mm/s · 5 µm core grid. Each point represents one supplemental NIST setting."
    )
    df = comparisons()
    machine = st.radio("Machine", ["AMMT", "EOS M270"], horizontal=True)
    dim = st.radio("Measurement", ["Depth", "Width"], horizontal=True).lower()
    sub = df[df.machine == machine]
    fig = go.Figure()
    for col, m, title, color in zip(
        st.columns(2),
        ("control", "loss"),
        ("Insulated", "Liquid properties + losses"),
        ("#43689b", "#c35f2c"),
    ):
        s = sub[sub.model == m]
        if m == "control":
            fig.add_scatter(
                x=s.diameter_um,
                y=s[dim + "_um"],
                error_y={"type": "data", "array": s[dim + "_U_um"]},
                name="Microscopy (k = 2)",
                mode="markers",
                marker_color="#00796b",
            )
        fig.add_scatter(
            x=s.diameter_um,
            y=s["pred_" + dim + "_um"],
            name=title,
            mode="markers",
            marker_color=color,
        )
        col.metric(
            title + " · mean absolute error",
            f"{s['error_' + dim + '_um'].abs().mean():.2f} µm",
        )
        col.caption(
            f"{s['inside_' + dim].sum()} of {len(s)} within experimental intervals · {(s.status != 'ok').sum()} failed"
        )
    fig.update_layout(
        xaxis_title="D4σ spot diameter (µm)",
        yaxis_title=dim.title() + " (µm)",
        legend_orientation="h",
    )
    st.plotly_chart(fig)
    st.warning(
        "Surface losses lower the peak yet worsen the depth error on both machines. Fixed geometry excludes vapor cavities, surface motion and melt flow."
    )
    st.download_button("Download all residuals", df.to_csv(index=False), "errors.csv")
    with st.expander("Per-setting residual table"):
        st.dataframe(sub, hide_index=True)
    st.markdown(
        "[Weaver et al. · Supplemental microscopy and uncertainties](https://doi.org/10.18434/mds2-2923)"
    )
    with st.expander("Mesh refinement and cooling"):
        st.image("docs/resolution.png")
        st.caption(
            "The original A–C cases use 170 µm beams. Surface histories and spatial snapshots both use 1563.15 to 1463.15 K. The 3.5 µm run uses a shorter time step."
        )
        key = st.selectbox("Original track", list("ABC"))
        st.json(read("resolution")[key + "_mesh5"])

    st.subheader("How much does the camera change the cooling estimate?")
    st.caption(
        "Simulated centreline response · 850 nm · 20 µs exposure · 3.28 µm pixels · 3.5 µm mesh"
    )
    from .protocol import OBS

    frames = [r for r in read("camera") if r["mesh_um"] == 3.5]
    chart = go.Figure()
    missing = 0
    for blur, label in ((0, "Exposure and pixels"), (2.9, "With assumed optical blur")):
        ys = []
        for r in frames:
            matching = [f for f in r["frames"] if f["blur_um"] == blur]
            missing += sum(f["cooling_MK_s"] is None for f in matching)
            ys.append(_mean_rate(matching, blur))
        chart.add_bar(name=label, x=[r["case"] for r in frames], y=ys)
    chart.add_bar(name="Reported mean", x=list("ABC"), y=[OBS[k][3] for k in "ABC"])
    chart.update_layout(
        yaxis_title="Cooling rate (MK/s)",
        xaxis_title="Original AMMT case",
        legend_orientation="h",
    )
    st.plotly_chart(chart)
    if missing:
        st.info(f"{missing} simulated camera frames lacked a trailing 100 K crossing.")
    st.caption(
        "The simulated camera reduces the estimates. They still exceed the reported means. The optical response is approximate and no raw AMMT frames were fitted."
    )
