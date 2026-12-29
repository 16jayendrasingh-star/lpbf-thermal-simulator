"""Group holdout and separate NIST 2024 transfer. All dimensions in µm."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def corrected(train, target):
    """Fit one coefficient per output. Never read the target measurements."""
    x = train["energy"].to_numpy()
    residual = (train["depth"] - train["v4_depth"]).to_numpy()
    baseline = x @ train["depth"].to_numpy() / (x @ x)
    slope = x @ residual / (x @ x)
    return {
        "energy_depth": target["energy"] * baseline,
        "corrected_depth": target["v4_depth"] + target["energy"] * slope,
        "corrected_width": target["v4_width"]
        + (train["width"] - train["v4_width"]).mean(),
    }


def compare():
    obs = json.loads(Path("docs/sections.json").read_text())["rows"]
    sims = json.loads(Path("docs/track3d.json").read_text())
    transfer = json.loads(Path("docs/v4-transfer.json").read_text())
    rows = [r for r in sims if r["h_um"] == 8 and r["step_us"] == 0.4]
    if len(rows) != 7 or len({tuple(r["inputs"]) for r in rows}) != 7:
        raise ValueError("Missing or duplicate settings")
    data = []
    for r in [*rows, transfer]:
        p, v, d = r["inputs"]
        separate = r is transfer
        if separate:
            if (p, v, d) != (285, 0.96, 72):
                raise ValueError("Unexpected transfer case")
            base = r["v3"]
            # Hand measurements in NIST AMB2024-06/07 description, table 5
            depth, width = 125.1, 137.8
        else:
            matches = [s for s in obs if s["inputs"] == r["inputs"]]
            if len(matches) != 1:
                raise ValueError("Unmatched setting")
            base = matches[0]
            depth, width = base["meas_depth_um"], base["meas_width_um"]
        data.append(
            {
                "year": 2024 if separate else 2022,
                "power_W": p,
                "speed_m_s": v,
                "diameter_um": d,
                "energy": p / (v * d),
                "depth": depth,
                "width": width,
                "v3_depth": base["fusion_depth_um"],
                "v3_width": base["fusion_width_um"],
                "v4_depth": r["depth_um"],
                "v4_width": r["width_um"],
            }
        )
    df = pd.DataFrame(data)
    if not np.isfinite(df).all().all():
        raise ValueError("Nonfinite comparison")
    for i, row in df.iterrows():
        training = df[(df.year == 2022) & (df.index != i)]
        for key, value in corrected(training, row).items():
            df.loc[i, key] = value
    return df


def metrics(df):
    return pd.DataFrame(
        {
            axis: {
                method: float(abs(df[method + "_" + axis] - df[axis]).mean())
                for method in ("v3", "v4", "energy", "corrected")
                if method + "_" + axis in df
            }
            for axis in ("depth", "width")
        }
    )


def chart(df):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 5), layout="constrained")
    for ax, axis in zip(fig.subplots(1, 2), ("depth", "width"), strict=True):
        low, high = (20, 245) if axis == "depth" else (50, 175)
        ax.plot([low, high], [low, high], "--", color="#8294a5")
        for method, color, name in [
            ("v3", "#6f7c93", "V3"),
            ("v4", "#017969", "V4"),
            ("corrected", "#c95926", "V4 corrected"),
        ]:
            for year, marker, size in [(2022, "o", 34), (2024, "*", 170)]:
                s = df[df.year == year]
                ax.scatter(
                    s[axis],
                    s[method + "_" + axis],
                    color=color,
                    label=name if year == 2022 else None,
                    s=size,
                    marker=marker,
                    edgecolors="white",
                    linewidths=0.6,
                    zorder=3,
                )
        ax.set(
            title=f"Fusion {axis} (µm)",
            xlim=(low, high),
            ylim=(low, high),
            xlabel="NIST measurement",
            ylabel="Prediction",
            aspect="equal",
        )
        ax.grid(alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper left")
    fig.suptitle(
        "IN718   /   Circles show 2022 settings · Stars show the separate 2024 campaign"
    )
    return fig


if __name__ == "__main__":
    df = compare()
    df.to_csv("docs/paired.csv", index=False)
    for year, part in df.groupby("year"):
        print(year, metrics(part))
    chart(df).savefig("docs/paired.png", dpi=145)
