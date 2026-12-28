"""Compare the original optical model and the two capillarity experiments."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure


def compare():
    source = Path("docs/v3.json").read_bytes()
    study = json.loads(Path("docs/curvature.json").read_text())
    if sha256(source).hexdigest() != study["baseline_sha256"]:
        raise ValueError("Baseline changed. Regenerate the curvature study.")
    baseline = json.loads(source)
    rows = study["results"]
    records = []
    for k, r in baseline["observations"].items():
        record = {
            "Case": k,
            "Measured": 100 * r["measured"],
            "Alpha": 100 * baseline["results"][k]["coupling"],
        }
        for label, suffix in [("Finite slope", ""), ("Melt limit", "_limited")]:
            result = rows[k + suffix]
            record[label] = 100 * result.get("coupling", np.nan)
            record[label + " (µm)"] = result.get("max_displacement_um", np.nan)
            record[label + " status"] = result.get(
                "error", ", ".join(result.get("warnings", []))
            )
        records.append(record)
    return pd.DataFrame(records)


def chart(df):
    fig = Figure(figsize=(11, 4.4), layout="constrained")
    a, b = fig.subplots(1, 2)
    for name, color, marker in [
        ("Measured", "#162a40", "o"),
        ("Alpha", "#287d70", "D"),
        ("Finite slope", "#bb542d", "^"),
        ("Melt limit", "#7562ac", "s"),
    ]:
        a.scatter(df.Case, df[name], label=name, color=color, marker=marker)
        if name in ("Finite slope", "Melt limit"):
            b.scatter(
                df.Case, df[name + " (µm)"], label=name, color=color, marker=marker
            )
    a.set(ylabel="Coupling (%)", ylim=(25, 105), title="Optical comparison")
    a.legend(ncols=2, fontsize=9, frameon=False)
    b.axhline(300, ls="--", color="#444", lw=1)
    b.text(0, 318, "Domain depth", fontsize=9)
    b.set(ylabel="Maximum displacement (µm)", title="Surface motion diagnostic")
    for ax in (a, b):
        ax.set_xlabel("NIST case")
        ax.spines[["right", "top"]].set_visible(False)
    return fig


def render():
    import streamlit as st

    from .v3_view import section

    df = compare()
    st.subheader("How sensitive is capture to the surface model?")
    st.caption(
        "Uncorrected mean absolute error against seven NIST settings. Lower is better."
    )
    for col, key in zip(st.columns(3), ("Alpha", "Finite slope", "Melt limit")):
        error = (df[key] - df["Measured"]).abs()
        col.metric(
            key, f"{error.mean():.2f} pp" if error.notna().all() else "Incomplete"
        )
    st.pyplot(chart(df))
    st.warning(
        "The finite-slope variant exceeds the domain depth in all seven runs. Restricting displacement to the melted layer keeps it inside the domain but underestimates capture. Neither variant is validated."
    )
    st.dataframe(df.round(2), hide_index=True)
    st.download_button(
        "Save surface comparison", df.to_csv(index=False), "surface-comparison.csv"
    )
    with st.expander("Compare case 0 at the same time"):
        i = st.slider("Comparison frame", 0, 60, 30)
        fig = Figure(figsize=(10, 4.5), layout="constrained")
        for ax, title, path in zip(
            fig.subplots(1, 2), ("Alpha", "Melt limit"), ("v3-demo", "curvature-demo")
        ):
            with np.load(f"docs/{path}.npz") as fields:
                im = section(ax, fields, i)
                ax.set_title(title)
        fig.colorbar(im, ax=fig.axes[:2], label="Temperature (K)", extend="max")
        st.pyplot(fig)
        st.caption(
            "Both panels display temperatures in vertically translated columns. The cyan line is surface motion, not melt penetration."
        )


if __name__ == "__main__":
    df = compare()
    chart(df).savefig("docs/curvature.png", dpi=160)
    df.to_csv("docs/curvature.csv", index=False)
