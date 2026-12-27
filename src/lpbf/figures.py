"""Render a static review figure from the bundled run records."""

import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def main():
    runs = json.loads(Path("docs/runs.json").read_text())
    search = json.loads(Path("docs/search.json").read_text())
    fig = Figure(figsize=(12, 8), layout="constrained")
    a, b, c, d = fig.subplots(2, 2).flat
    for ax, key, actual, err in [
        (a, "width_m", [148, 123, 106], [6.42, 6.30, 4.48]),
        (b, "depth_m", [42, 36, 30], [4.49, 3.97, 3.26]),
    ]:
        ax.errorbar(
            list("ABC"),
            actual,
            yerr=err,
            fmt="o",
            capsize=4,
            color="#145365",
            label="Microscopy (k = 2)",
        )
        ax.scatter(
            list("ABC"),
            [runs[k]["outputs"][key] * 1e6 for k in "ABC"],
            color="#c25420",
            marker="D",
            label="Model",
        )
        ax.set(title=key.split("_")[0].capitalize() + " (µm)", xlabel="AMMT case")
        ax.legend(frameon=False)
    powers = [90, 115, 140, 165, 190]
    speeds = [0.4, 0.6, 0.8, 1.0, 1.2]
    grid = np.full((5, 5), np.nan)
    for i, p in enumerate(powers):
        for j, v in enumerate(speeds):
            o = runs.get(f"map_{p}_{v}", {}).get("outputs")
            if o:
                grid[i, j] = o["depth_m"] * 1e6
                flags = o["warnings"]
                mark = ("H" if "high_temperature" in flags else "") + (
                    "B" if "outer_boundary_heating" in flags else ""
                )
                c.text(
                    j,
                    i,
                    f"{grid[i, j]:.1f} {mark}",
                    ha="center",
                    va="center",
                    color="black" if grid[i, j] > 35 else "white",
                )
    c.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
    c.set(
        xticks=range(5),
        xticklabels=speeds,
        yticks=range(5),
        yticklabels=powers,
        title="Depth (µm) · H high temperature · B boundary",
        xlabel="Speed (m/s)",
        ylabel="Power (W)",
    )
    for m in ("GP", "random", "grid"):
        group = [t for t in search["traces"] if t["method"] == m]
        d.plot(
            range(1, 10),
            np.mean([t["best"] for t in group], axis=0),
            marker=".",
            label=m,
        )
        print(
            m,
            np.mean(
                [[t["best"][-1], t["overhead_s"], t["solver_s"]] for t in group], axis=0
            ),
        )
    d.set(
        title="Mean best score · lower is better", xlabel="Evaluations", ylabel="Score"
    )
    d.legend(frameon=False)
    fig.savefig("docs/comparison.png", dpi=150)


if __name__ == "__main__":
    main()
