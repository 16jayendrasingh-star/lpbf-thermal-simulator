"""Fixed physical probes coincident with cell centres on every mesh."""

import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from .experiment import base
from .solver import solve
from .study import reference


def aligned(n):
    # Beam ends at x=400 µm. Probe x coordinates are multiples of 60 µm.
    c = replace(base(), latent_J_kg=0, cooldown_s=0, dx_m=60e-6 / n, dt_s=0.5e-6)
    summary, f = solve(c)
    samples = []
    for x in [180, 240, 300, 360, 420]:
        for y, z in [(30, 30), (30, 90), (90, 30)]:
            coords = np.array([z, y, x]) * 1e-6
            ids = tuple(
                abs(f[k] - v).argmin() for k, v in zip(("z_m", "y_m", "x_m"), coords)
            )
            if any(
                abs(f[k][i] - v) > 1e-12
                for k, i, v in zip(("z_m", "y_m", "x_m"), ids, coords)
            ):
                raise ValueError("Probe misalignment")
            exact = reference(c, c.track_m / c.speed_m_s, *coords[::-1])
            samples.append([x, y, z, exact, float(f["final_K"][ids])])
    arr = np.array(samples)
    rms = float(np.sqrt(np.mean((arr[:, 4] - arr[:, 3]) ** 2)))
    return {
        "dx_m": c.dx_m,
        "dt_s": summary["actual_dt_s"],
        "rms_K": rms,
        "samples": samples,
    }


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(aligned, [3, 5, 7, 9]))
    for a, b in itertools.pairwise(rows):
        b["order"] = float(
            np.log(a["rms_K"] / b["rms_K"]) / np.log(a["dx_m"] / b["dx_m"])
        )
    Path("docs/aligned.json").write_text(json.dumps(rows, indent=2) + "\n")
