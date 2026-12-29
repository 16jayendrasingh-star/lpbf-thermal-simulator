"""V4 target dashboard. Distinguish calibrated predictions and raw solver fields."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .target_models import LIMITS
from .target_scores import scorecard

NAMES = {
    "raw30": "3D · 30%",
    "raw45": "3D · 45%",
    "energy": "Calibrated V4",
    "scaling": "Scaling only",
}
LABELS = {
    "depth_um": "Depth (µm)",
    "width_um": "Width (µm)",
    "coupling_pct": "Coupling (pp)",
    "change_49_um": "49 µm beam · ΔW (µm)",
}
TARGETS = {**LIMITS, "change_49_um": 5.0}


def figure(stats):
    fig = Figure(figsize=(11, 3.2), layout="constrained")
    axes = fig.subplots(1, 4)
    for i, (ax, (key, goal)) in enumerate(zip(axes, TARGETS.items(), strict=True)):
        vals = stats.loc[list(NAMES), key]
        ax.barh(
            range(4),
            vals,
            height=0.55,
            color=["#677a8a", "#a3b4bd", "#037867", "#7654ab"],
        )
        ax.axvline(goal, color="#c05224", ls="--", lw=1.6)
        ax.set_title(LABELS[key], fontsize=11, loc="left", pad=14)
        ax.set_yticks(range(4), list(NAMES.values()) if i == 0 else [""] * 4)
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals.max(), goal) * 1.4)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xticks([])
        for j, val in enumerate(vals):
            ax.annotate(
                f"{val:.2f}" if np.isfinite(val) else "No time step",
                (val if np.isfinite(val) else 0, j),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
            )
        ax.set_xlabel(f"Target < {goal:g}", color="#a34019")
    return fig


def render_targets():
    import streamlit as st

    source = Path("docs/v4-targets.csv")
    table = pd.read_csv(source)
    stats = scorecard(table)
    st.subheader("V4 performance targets")
    st.caption(
        "Seven original settings per output. The first three columns show mean absolute error. The last shows the width change from 0.2 to 0.1 µs at 285 W, 0.96 m/s and a 49 µm beam."
    )
    st.pyplot(figure(stats))
    st.info(
        "The calibrated V4 estimates use simulated energy and optical absorption. Their smaller errors do not establish convergence of the 3D fields. Each fit excludes the target setting. The equation forms were selected after inspecting the original data."
    )
    st.write("Largest absolute changes across all seven microscopy settings (µm)")
    changes = []
    for key in ["raw30", "raw45", "energy"]:
        for a, b, label in [
            ("", "_half", "0.2 → 0.1"),
            ("_half", "_quarter", "0.1 → 0.05"),
        ]:
            if key + b not in table:
                continue
            entry = {"Method": NAMES[key], "Step ceiling (µs)": label}
            for metric in ("width_um", "depth_um"):
                rows = table[(table.campaign == "2022") & (table.metric == metric)]
                entry[LABELS[metric]] = (rows[key + a] - rows[key + b]).abs().max()
            changes.append(entry)
    st.dataframe(pd.DataFrame(changes).round(2), hide_index=True)
    st.write("Additional geometry checks · mean absolute errors (µm)")
    other = table[table.campaign != "2022"]
    errors = other[["raw30", "energy", "scaling"]].sub(other.measured, axis=0).abs()
    st.dataframe(
        errors.groupby([other.campaign, other.metric])
        .mean()
        .rename(columns=NAMES)
        .round(2)
    )
    st.caption(
        "Six supplemental settings and one 2024 setting from the NIST program. The two fitted models use only the seven original settings. No separate optical campaign was evaluated."
    )
    st.download_button(
        "Download predictions and fold coefficients", source.read_bytes(), source.name
    )


if __name__ == "__main__":
    figure(scorecard(pd.read_csv("docs/v4-targets.csv"))).savefig(
        "docs/v4-targets.png", dpi=140
    )
