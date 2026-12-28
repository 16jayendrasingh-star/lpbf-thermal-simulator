"""Offline exploration of the IN718 optical study."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure


def comparison(data):
    rows = []
    obs = data["observations"]
    for key, record in obs.items():
        p, v, d = record["inputs"]
        other = [r["measured"] for k, r in obs.items() if k != key]
        pred = data["results"][key]
        rows.append(
            {
                "Case": key,
                "Power (W)": p,
                "Speed (m/s)": v,
                "Beam (µm)": d,
                "Measured (%)": 100 * record["measured"],
                "SD (pp)": 100 * record["sd"],
                "V3 (%)": 100 * pred.get("coupling", np.nan),
                "Other six mean (%)": 100 * np.mean(other),
                "Status": pred.get(
                    "error", "; ".join(pred["warnings"]) if "warnings" in pred else "ok"
                ),
            }
        )
    df = pd.DataFrame(rows)
    # Corrections apply to the comparison only, never to optical/thermal energy.
    ref = df["Case"] == "0"
    bias = df["Measured (%)"] - df["V3 (%)"]
    df["Case 0 only (%)"] = float(df.loc[ref, "Measured (%)"].iloc[0])
    df["V3 + case 0 offset (%)"] = df["V3 (%)"] + float(bias[ref].iloc[0])
    df.loc[ref, ["Case 0 only (%)", "V3 + case 0 offset (%)"]] = np.nan
    df["V3 + other six offset (%)"] = df["V3 (%)"] + [
        (bias.drop(i)).mean() for i in df.index
    ]
    return df


def metrics(df):
    a = df["Measured (%)"]
    if not np.isfinite(df["V3 (%)"]).all():
        raise ValueError(
            "Incomplete study. Inspect failed simulations before computing errors."
        )
    return [(abs(a - y)).mean() for y in (30, df["V3 (%)"], df["Other six mean (%)"])]


def section(ax, f, i):
    x = f["edges_m"] * 1e6
    h = x[1] - x[0]
    z = np.arange(f["T_K"].shape[1] + 1) * h
    height = f["height_m"][i] * 1e6
    Z = height[None, :] + z[:, None]
    X = np.broadcast_to(x, Z.shape)
    m = ax.pcolormesh(
        X, Z, f["T_K"][i], cmap="inferno", vmin=298.15, vmax=4000, rasterized=True
    )
    ax.plot(x, height, color="#45eee1", lw=1.6)
    ax.axhline(0, ls=":", color="#779295", lw=1)
    ax.set(
        xlim=(-165, 165),
        ylim=(215, -105),
        xlabel="Transverse position (µm)",
        ylabel="Depth (µm)",
    )
    ax.set_aspect("equal")
    ax.set_facecolor("#0d1f31")
    return m


def render():
    import plotly.graph_objects as go
    import streamlit as st

    view = st.radio(
        "Surface model",
        ["Alpha playback", "Curvature study", "Moving grid"],
        horizontal=True,
    )
    if view == "Moving grid":
        from .depth import render as render_depth

        render_depth()
        return
    if view == "Curvature study":
        from .curvature_view import render as render_curvature

        render_curvature()
        return
    data = json.loads(Path("docs/v3.json").read_text())
    df = comparison(data)
    st.subheader("How much laser power escapes the cavity?")
    st.caption(
        "IN718 · Reduced transverse model · NIST AM-Bench 2022 · 21 measured tracks"
    )
    st.write("Mean absolute coupling error across seven settings. Lower is better.")
    for col, label, val in zip(
        st.columns(3),
        ["Fixed 30%", "Moving surface + rays", "Mean of other six settings"],
        metrics(df),
    ):
        col.metric(label, f"{val:.2f} pp")
    st.warning(
        "All seven simulations exceed the boiling proxy and produce steep walls. Cavity shapes are exploratory. The model overpredicts coupling at every setting."
    )
    with np.load("docs/v3-demo.npz") as f:
        frames = f["frames"]
        st.markdown("#### Case 0 · 285 W · 0.96 m/s · 110 µm beam")
        i = st.slider("Frame", 0, len(frames) - 1, 30)
        times = f["time_s"] * 1e6
        ends = times + 0.5 * (times[1] - times[0])
        st.caption(
            f"{ends[frames[i]]:+.1f} µs from beam centre passing the section. The cyan line follows the calculated surface. The dotted line shows the original plane."
        )
        a, b = st.columns(2)
        fig = Figure(figsize=(5, 4), layout="constrained")
        ax = fig.subplots()
        fig.colorbar(
            section(ax, f, i), ax=ax, label="Cell temperature (K)", extend="max"
        )
        a.pyplot(fig)
        hist = f["history"]
        line = go.Figure()
        line.add_scatter(
            x=ends[::8],
            y=hist[::8, 0] * 1e6,
            name="Depression (µm)",
            line_color="#14796F",
        )
        line.add_scatter(
            x=times[::8],
            y=100 * hist[::8, 2] / hist[::8, 3],
            name="Capture (%)",
            line_color="#dc7138",
            yaxis="y2",
        )
        line.add_vline(x=ends[frames[i]], line_dash="dot")
        line.update_layout(
            xaxis_title="Time (µs)",
            yaxis_title="Depression (µm)",
            yaxis2={
                "overlaying": "y",
                "side": "right",
                "range": [0, 105],
                "title": "Capture (%)",
            },
            height=375,
            legend_orientation="h",
            margin={"t": 10},
        )
        b.plotly_chart(line)
        st.caption(
            "Surface-following display of a fixed-column thermal solve. Surface displacement is not melt depth. The optical model assumes normal incidence and specular reflection."
        )
    st.markdown("#### Measurements and model estimates")
    st.write(
        "The offset analysis was added after viewing the errors. It changes reported coupling estimates only. It does not alter the simulated energy budget."
    )
    anchor = df.loc[df["Case"] != "0"]
    left, right = st.columns(2)
    for col, model in zip((left, right), ("Case 0 only (%)", "V3 + case 0 offset (%)")):
        mae = (anchor[model] - anchor["Measured (%)"]).abs().mean()
        col.metric(model.replace(" (%)", "") + " · six test settings", f"{mae:.2f} pp")
    st.dataframe(df.round(3), hide_index=True)
    st.download_button("Download comparison", df.to_csv(index=False), "coupling.csv")
    with st.expander("Switches and numerical checks"):
        st.dataframe(
            pd.DataFrame(data["results"]).T[
                [
                    "coupling",
                    "max_displacement_um",
                    "speed_max_m_s",
                    "max_slope",
                    "thermal_residual",
                    "optical_residual",
                    "unresolved",
                ]
            ]
        )
    st.markdown("[NIST optical data and methods](https://doi.org/10.18434/mds2-3842)")


if __name__ == "__main__":
    data = json.loads(Path("docs/v3.json").read_text())
    df = comparison(data)
    print(metrics(df))
    df.to_csv("docs/v3-coupling.csv", index=False)
    fig = Figure(figsize=(12, 7.6), layout="constrained")
    fig.suptitle(
        "IN718   /   Surface motion and repeated reflection",
        size=19,
        weight="bold",
        color="#173749",
    )
    grid = fig.add_gridspec(2, 3)
    with np.load("docs/v3-demo.npz") as f:
        for col, i in enumerate([24, 30, 36]):
            ax = fig.add_subplot(grid[0, col])
            im = section(ax, f, i)
            ax.set_title(f"{f['time_s'][f['frames'][i]] * 1e6:+.1f} µs")
        fig.colorbar(im, ax=fig.axes[-3:], label="Cell temperature (K)", extend="max")
    a = fig.add_subplot(grid[1, :2])
    a.errorbar(
        df.Case,
        df["Measured (%)"],
        yerr=df["SD (pp)"],
        label="NIST ± 1 SD",
        fmt="o",
        color="#007970",
        capsize=4,
    )
    a.scatter(df.Case, df["V3 (%)"], marker="D", color="#c35f2c", label="V3 model")
    a.axhline(30, ls="--", label="Fixed 30%", color="#465579")
    a.set(
        ylabel="Coupling (%)",
        xlabel="NIST case",
        ylim=(20, 108),
        title="Energy capture across seven settings",
    )
    a.legend(ncols=3, loc="upper center", fontsize=9, frameon=False)
    b = fig.add_subplot(grid[1, 2])
    err = metrics(df)
    bars = b.barh(
        ["Constant", "V3", "Other six"], err, color=["#465579", "#c35f2c", "#007970"]
    )
    b.bar_label(bars, fmt="%.2f", padding=3)
    b.set(xlim=(0, 41), title="Mean absolute error", xlabel="Percentage points")
    for ax in (a, b):
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig("docs/v3.png", dpi=150)
    fig.savefig("docs/v3.pdf")
    fig = Figure(figsize=(10, 4.4), layout="constrained")
    ax, b = fig.subplots(1, 2)
    test = df[df["Case"] != "0"]
    ax.errorbar(
        test.Case,
        test["Measured (%)"],
        yerr=test["SD (pp)"],
        fmt="o",
        color="#007970",
        label="Measured ± 1 SD",
        capsize=3,
    )
    ax.scatter(
        test.Case,
        test["V3 + case 0 offset (%)"],
        marker="x",
        color="#cc562e",
        s=70,
        label="V3 + case 0 offset",
    )
    ax.axhline(
        test["Case 0 only (%)"].iloc[0], ls="--", label="Case 0 only", color="#50668b"
    )
    ax.set(
        title="One reference setting",
        xlabel="Evaluation case",
        ylabel="Coupling (%)",
        ylim=(51, 82),
    )
    ax.legend(ncols=2, fontsize=8, frameon=False)
    for j, (part, cols) in enumerate(
        [
            (test, ("Case 0 only (%)", "V3 + case 0 offset (%)")),
            (df, ("Other six mean (%)", "V3 + other six offset (%)")),
        ]
    ):
        for n, col in enumerate(cols):
            val = (part["Measured (%)"] - part[col]).abs().mean()
            bar = b.bar(
                j + (n - 0.5) * 0.35,
                val,
                width=0.32,
                color=["#50668b", "#cc562e"][n],
                label=["Constant", "V3 + offset"][n] if j == 0 else None,
            )
            b.bar_label(bar, fmt="%.2f")
    b.set(
        xticks=[0, 1],
        xticklabels=["Case 0 reference", "Leave one out"],
        ylim=(0, 6.5),
        title="Matched-data comparisons",
        ylabel="Mean absolute error (pp)",
    )
    b.legend(ncols=2, frameon=False, fontsize=9)
    for panel in (ax, b):
        panel.spines[["top", "right"]].set_visible(False)
    fig.savefig("docs/v3-offset.png", dpi=150)
