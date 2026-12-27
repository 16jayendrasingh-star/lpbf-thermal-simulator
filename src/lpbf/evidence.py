"""Generate the research figure directly from recorded predictions."""

import json
from pathlib import Path

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

from .protocol import objective


def compatible(row, obs):
    return (
        abs(row["width_um"] - obs[0]) <= obs[4]
        and abs(row["depth_um"] - obs[1]) <= obs[5]
    )


def main():
    data = json.loads(Path("docs/transfer.json").read_text())
    aligned = json.loads(Path("docs/aligned.json").read_text())
    obs = data["observations"]
    fig = Figure(figsize=(12, 8.5), layout="constrained")
    a, b, c, d = fig.subplots(2, 2).flat
    fig.suptitle(
        "IN625    /    Can one fitted track predict two others?",
        fontsize=19,
        weight="bold",
        color="#153453",
    )
    for ax in (a, b, c, d):
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(colors="#344960")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.16)
    x = np.array([r["dx_m"] * 1e6 for r in aligned])
    y = np.array([r["rms_K"] for r in aligned])
    a.loglog(x, y, "o-", color="#007971", lw=2.5, label="15 fixed probes")
    a.loglog(x, y[0] * (x / x[0]) ** 2, "--", color="#b75d2a", label="Second order")
    a.set(
        xlabel="Cell size (µm)",
        ylabel="RMS temperature error (K)",
        title="A    Constant-property verification",
    )
    a.minorticks_off()
    a.set_xticks(x, [f"{v:.1f}" for v in x])
    a.set_yticks([2, 5, 10, 20], ["2", "5", "10", "20"])
    a.legend(frameon=False)
    grid = data["grid"]
    im = b.imshow(
        np.array([objective(r) for r in grid]).reshape(7, 9),
        norm=LogNorm(),
        origin="lower",
        extent=(23, 41, -2, 26),
        aspect="auto",
        cmap="viridis_r",
    )
    for r in grid:
        if compatible(r, obs["B"]):
            b.scatter(
                r["a"] * 100,
                r["sigma_um"],
                facecolors="none",
                edgecolors="white",
                s=160,
                lw=2,
            )
    b.set(
        xticks=range(24, 41, 2),
        yticks=range(0, 25, 4),
        xlabel="Absorptivity (%)",
        ylabel="Depth spread σ (µm)",
        title="B    Five fits inside both case B intervals",
    )
    fig.colorbar(im, ax=b, label="Weighted squared error")
    for ax, key, j, title in [
        (c, "width_um", 0, "C    Track width"),
        (d, "depth_um", 1, "D    Melt depth"),
    ]:
        locations = np.arange(3)
        ax.errorbar(
            locations,
            [obs[k][j] for k in "ABC"],
            yerr=[obs[k][4 + j] for k in "ABC"],
            fmt="o",
            capsize=5,
            color="#142735",
            label="Microscopy (k = 2)",
        )
        for name, label, offset, color, marker in zip(
            data["models"],
            ["Original", "Fitted surface", "Fitted depth spread"],
            [-0.18, -0.09, 0.12],
            ["#b45622", "#586cc1", "#007971"],
            ["s", "^", "D"],
        ):
            rows = [
                r
                for r in data["results"]
                if [r["a"], r["sigma_um"]] == data["models"][name]
                and r["variant"] == "standard"
            ]
            ax.scatter(
                locations + offset,
                [r[key] for r in rows],
                color=color,
                marker=marker,
                s=52,
                label=label,
            )
        ax.set_xticks(locations, ["A · transfer", "B · fit", "C · transfer"])
        ax.set(title=title, ylabel="µm", xlim=(-0.45, 2.45))
        ax.legend(
            frameon=False,
            fontsize=9,
            ncols=2,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.11),
        )
    fig.savefig("docs/evidence.png", dpi=160)
    fig.savefig("docs/evidence.pdf")


if __name__ == "__main__":
    main()
