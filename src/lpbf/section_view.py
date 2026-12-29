"""Compare section diagnostics against the seven original microscopy settings."""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from .sharp_scores import load


def comparison(runs):
    measured = pd.read_csv("docs/confined-scores.csv")
    measured = measured[measured.campaign == "2022"]
    records = []
    for i in range(7):
        name = f"section{i}"
        raw = runs[name]
        integrated = runs["integrated_" + name]
        for key in ("width_um", "depth_um"):
            obs = measured[(measured.setting == name) & (measured.metric == key)].iloc[
                0
            ]
            for row in (raw, integrated):
                if row["inputs"] != [obs.power_W, obs.speed_m_s, obs.beam_um]:
                    raise ValueError(f"Microscopy input mismatch for {name}")
            records.append(
                {
                    "Setting": name,
                    "Dimension": key.split("_")[0].title(),
                    "Measured": obs.measured,
                    "Cell count": raw[key],
                    "Interpolated": raw["interpolated"][key],
                    "Integrated beam": integrated["interpolated"][key],
                }
            )
    return pd.DataFrame(records)


def figure(table):
    fig = Figure(figsize=(10, 3.8), layout="constrained")
    for ax, metric in zip(fig.subplots(1, 2), ("Width", "Depth"), strict=True):
        part = table[table.Dimension == metric]
        for key, color, marker in [
            ("Measured", "#192939", "o"),
            ("Cell count", "#a0a8b5", "s"),
            ("Interpolated", "#007977", "^"),
            ("Integrated beam", "#bd4a16", "x"),
        ]:
            ax.plot(range(7), part[key], marker, color=color, label=key, ms=7)
        ax.set(title=metric + " (µm)", xlabel="NIST 2022 setting", xticks=range(7))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    return fig


def render_sections():
    import streamlit as st

    study = load("section-study.json")
    runs = {r["case"]: r for r in study["runs"]}
    st.subheader("Does cell counting explain the width error?")
    failures = [f"{name} — {r['error']}" for name, r in runs.items() if "error" in r]
    if failures:
        st.error("Incomplete study. " + " | ".join(failures))
        return
    table = comparison(runs)
    st.pyplot(figure(table))
    st.caption(
        "Both interpolated series use the downstream plane. The integrated beam also replaces centre sampling with the Gaussian power in each ray footprint. All seven settings were previously studied."
    )
    errors = (
        table[["Cell count", "Interpolated", "Integrated beam"]]
        .sub(table.Measured, axis=0)
        .abs()
    )
    st.write("Mean absolute error across seven settings (µm)")
    st.dataframe(errors.groupby(table.Dimension).mean().round(2))
    st.download_button(
        "Download section comparison (µm)", table.to_csv(index=False), "sections-um.csv"
    )
    st.subheader("Numerical sensitivity at 285 W and 0.96 m/s")
    reference = runs["integrated_section2"]["interpolated"]["width_um"]
    half = runs["integrated_narrow_half_dt"]["interpolated"]["width_um"]
    st.warning(
        f"For the 49 µm beam, halving the time-step ceiling changes integrated-beam "
        f"width from {reference:.2f} to {half:.2f} µm. The average depth score hides this sensitivity."
    )
    rows = []
    for name, r in runs.items():
        if r["inputs"] not in (runs["section3"]["inputs"], runs["section2"]["inputs"]):
            continue
        opts = r["settings"]
        rows.append(
            {
                "Case": name,
                "Diameter (µm)": r["inputs"][2],
                "Beam": "Integrated" if opts.get("integrated_beam") else "Centre",
                "Grid (µm)": r["h_um"],
                "Step ceiling (µs)": r["step_us"],
                "Rays/cell": opts["samples"] ** 2,
                "Scan (µm)": opts.get("span_um", 160),
                "Cooldown (µs)": opts.get("cool_us", 16),
                "Width (µm)": r["interpolated"]["width_um"],
                "Depth (µm)": r["interpolated"]["depth_um"],
                "Upstream width (µm)": r["upstream"]["width_um"],
                "Upstream depth (µm)": r["upstream"]["depth_um"],
                "Coupling (%)": r["coupling"] * 100,
                "Warnings": ", ".join(r["warnings"]),
            }
        )
    st.dataframe(pd.DataFrame(rows).round(2), hide_index=True)
    st.caption(
        "The two planes are half a cell either side of the scan midpoint. A longer cooldown leaves the central width nearly unchanged. Time step and scan length still matter. These are experimental V4 calculations."
    )
    st.download_button(
        "Download all section diagnostics",
        Path("docs/section-study.json").read_bytes(),
        "section-study.json",
    )


if __name__ == "__main__":
    figure(
        comparison({r["case"]: r for r in load("section-study.json")["runs"]})
    ).savefig("docs/section-study.png", dpi=140)
