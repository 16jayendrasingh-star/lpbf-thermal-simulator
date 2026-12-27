"""Recompute all comparisons from the frozen measurements and model output."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .protocol import OBS


def read(name):
    return json.loads(Path(f"docs/{name}.json").read_text())


def comparisons():
    rows = read("resolution")
    records = []
    for i, obs in read("supplement")["rows"].items():
        for m in ("control", "loss"):
            pred = rows[f"row{i}_{m}"]
            row = dict(sheet_row=i, model=m, **obs, status=pred.get("error", "ok"))
            for dim in ("width", "depth"):
                key = dim + "_um"
                if "error" not in pred:
                    row["pred_" + key] = pred[key]
                    row["error_" + key] = pred[key] - obs[key]
                    row["inside_" + dim] = (
                        abs(row["error_" + key]) <= obs[dim + "_U_um"]
                    )
            if "error" not in pred:
                row["face_K"] = pred["peak_face_K"]
                row["above_proxy"] = row["face_K"] > 3186.15
                row["evap_pct"] = 100 * pred["evap_J"] / pred["absorbed_J"]
            records.append(row)
    return pd.DataFrame(records)


def plots():
    df = comparisons()
    df.to_csv("docs/errors.csv", index=False)
    fig = Figure(figsize=(12, 9), layout="constrained")
    axes = fig.subplots(2, 2)
    fig.suptitle(
        "IN625   /   Independent spot-size comparison",
        size=19,
        weight="bold",
        color="#173749",
    )
    for i, machine in enumerate(("AMMT", "EOS M270")):
        for j, dim in enumerate(("width", "depth")):
            ax = axes[i, j]
            for m, color, mark, title in [
                ("control", "#43689b", "^", "Insulated"),
                ("loss", "#c35f2c", "s", "Liquid properties + losses"),
            ]:
                selected = df[(df.machine == machine) & (df.model == m)]
                x = selected.diameter_um
                if m == "control":
                    ax.errorbar(
                        x,
                        selected[dim + "_um"],
                        yerr=selected[dim + "_U_um"],
                        fmt="o",
                        ms=4,
                        capsize=3,
                        color="#137569",
                        label="Measured (k = 2)",
                    )
                ax.plot(
                    x,
                    selected["pred_" + dim + "_um"],
                    marker=mark,
                    ls="none",
                    ms=5,
                    color=color,
                    label=title,
                )
            ax.set(
                title=f"{machine}  ·  {dim.capitalize()}  /  {len(selected)} settings",
                xlabel="D4σ diameter (µm)",
                ylabel=f"{dim.capitalize()} (µm)",
            )
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
            ax.legend(frameon=False, fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig("docs/replication." + ext, dpi=150)

    rows = read("resolution")
    fine = read("fine")
    histories = read("cooling") + [r for r in fine if "probes" in r]
    fig = Figure(figsize=(12, 7.5), layout="constrained")
    a, b, c, d = fig.subplots(2, 2).flat
    fig.suptitle(
        "Surface reconstruction and energy loss   /   AMMT", size=18, weight="bold"
    )
    for k, color in zip("ABC", ["#7d4996", "#007970", "#bd4e26"]):
        mesh = [rows[f"{k}_mesh{h}"] for h in (10, 7.5, 5, 4.2)] + [
            r for r in fine if r["case"] == k and r["h_um"] == 3.5 and "probes" not in r
        ]
        x = [r["h_um"] for r in mesh]
        a.plot(x, [r["width_um"] for r in mesh], "o-", color=color, label=k)
        a.plot(x, [r["cell_width_um"] for r in mesh], ":", color=color)
        b.plot(x, [r["depth_um"] for r in mesh], "o-", color=color, label=k)
        points = [
            r
            for r in histories
            if r["case"] == k and (r["step_us"] == 0.5 or r["h_um"] == 3.5)
        ]
        c.plot(
            x,
            [np.mean([p["rate_MK_s"] for p in r["probes"]]) for r in points],
            "o-",
            color=color,
            label=k,
        )
        c.axhline(OBS[k][3], ls=":", color=color)
        d.plot(
            ["Insulated", "Liquid properties", "With losses"],
            [rows[k + "_" + m]["peak_face_K"] for m in ("control", "liquid", "mesh5")],
            "o-",
            color=color,
            label=k,
        )
    for ax, label in zip(
        (a, b, c, d),
        (
            "Width (µm) · dotted = first cell",
            "Depth (µm)",
            "Cooling (MK/s) · dotted = experimental mean",
            "Peak face temperature (K)",
        ),
    ):
        ax.set_title(label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        if ax != d:
            ax.set_xlabel("Core spacing (µm)")
            ax.invert_xaxis()
    a.legend(frameon=False, ncols=3)
    d.axhline(3186.15, color="gray", ls="--", label="Nickel proxy")
    d.legend(frameon=False, ncols=2)
    fig.savefig("docs/resolution.png", dpi=150)


if __name__ == "__main__":
    plots()
