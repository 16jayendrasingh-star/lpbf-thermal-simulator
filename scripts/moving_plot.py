"""Render separate optical and fusion comparisons from the archived runs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

docs = Path("docs")
sections = json.loads((docs / "sections.json").read_text())["rows"]
optical = json.loads((docs / "moving.json").read_text())[:7]
fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), layout="constrained")
for ax, metric, title in zip(
    axes,
    ["coupling", "width", "depth"],
    ["Laser coupling (%)", "Fusion width (µm)", "Fusion depth (µm)"],
    strict=True,
):
    if metric == "coupling":
        x = 100 * np.array([r["measured"] for r in optical])
        y = 100 * np.array([r["coupling"] for r in optical])
        spread = None
    else:
        x = np.array([r[f"meas_{metric}_um"] for r in sections])
        y = np.array([r[f"fusion_{metric}_um"] for r in sections])
        spread = [r[f"meas_{metric}_sd_um"] for r in sections]
    ma = np.mean(abs(x - y))
    upper = max(max(x), max(y)) * 1.12
    ax.plot([0, upper], [0, upper], "--", color="#79909d")
    ax.errorbar(x, y, xerr=spread, fmt="o", capsize=3, color="#007e80", alpha=0.85)
    ax.set(xlim=(0, upper), ylim=(0, upper), aspect="equal", xlabel="NIST measurement")
    ax.set_title(
        f"{title}\nMAE {ma:.2f} {'pp' if metric == 'coupling' else 'µm'}",
        loc="left",
        fontweight="bold",
        color="#142c44",
    )
    ax.grid(alpha=0.16)
    ax.spines[["right", "top"]].set_visible(False)
axes[0].set_ylabel("Moving-grid prediction")
fig.savefig(docs / "moving.png", dpi=160)
