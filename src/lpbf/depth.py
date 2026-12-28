"""Retrospective leave-one-setting-out checks for IN718 fusion depth."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def benchmark(rows):
    inputs = np.array([r["inputs"] for r in rows], float)
    if (
        inputs.shape != (7, 3)
        or len(np.unique(inputs, axis=0)) != 7
        or not np.all(np.isfinite(inputs) & (inputs > 0))
    ):
        raise ValueError("Expected seven unique positive microscopy settings")
    p, v, d = inputs.T
    observed = np.array([r["meas_depth_um"] for r in rows], float)
    simulated = np.array([r.get("fusion_depth_um", np.nan) for r in rows], float)
    if not (np.isfinite(observed).all() and np.isfinite(simulated).all()) or any(
        "error" in r or r["n"] != 6 for r in rows
    ):
        raise ValueError("Incomplete fusion comparison")
    # Nominal incident energy per swept area in J/mm². Use a zero-intercept
    # regression fit exclusively to the six training condition means.
    x = p / (v * d)
    estimates = []
    for i in range(len(rows)):
        train = np.arange(len(rows)) != i
        scale = x[train] @ observed[train] / (x[train] @ x[train])
        estimates.append((observed[train].mean(), x[i] * scale))
    mean, linear = np.array(estimates).T
    return pd.DataFrame(
        {
            "Power (W)": p,
            "Speed (m/s)": v,
            "Beam (µm)": d,
            "Measured": observed,
            "Moving grid": simulated,
            "Other six mean": mean,
            "Energy per area": linear,
        }
    )


def scores(df):
    return (
        df[["Moving grid", "Other six mean", "Energy per area"]]
        .sub(df["Measured"], axis=0)
        .abs()
        .mean()
    )


def render():
    import streamlit as st

    df = benchmark(json.loads(Path("docs/sections.json").read_text())["rows"])
    st.subheader("How well does the moving grid predict fusion depth?")
    st.caption("IN718 · 42 NIST cross sections · Seven settings · Mean absolute error")
    for col, (name, value) in zip(st.columns(3), scores(df).items(), strict=True):
        col.metric(name, f"{value:.2f} µm")
    st.warning(
        "The moving grid underpredicts fusion depth at all seven settings. Live cavity depth remains unverified. These results are unsuitable for selecting machine settings."
    )
    st.image(
        "docs/moving.png",
        caption="The diagonal marks agreement. Optical and microscopy experiments used different beam sizes.",
    )
    st.markdown("#### Fusion depth by setting (µm)")
    st.write(
        "Each measured depth averages six sections. Each statistical estimate uses the other six settings only. The energy model fits a line through the origin using power divided by speed and beam diameter. These retrospective comparisons do not change the simulation."
    )
    st.dataframe(df.round(2), hide_index=True)
    st.download_button(
        "Download depth comparison", df.to_csv(index=False), "fusion-depth.csv"
    )
    st.markdown(
        "[NIST microscopy](https://doi.org/10.18434/mds2-2718) · [Optical data](https://doi.org/10.18434/mds2-3842)"
    )


if __name__ == "__main__":
    df = benchmark(json.loads(Path("docs/sections.json").read_text())["rows"])
    df.to_csv("docs/depth.csv", index=False)
    print(scores(df))
