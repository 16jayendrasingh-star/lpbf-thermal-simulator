"""Compare fixed-point cooling histories against spatial snapshots."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .resolved import TS, run


def last_down(line, threshold):
    hits = np.flatnonzero((line[:-1] >= threshold) & (line[1:] < threshold))
    if not hits.size or line[-1] >= threshold:
        return None
    i = hits[-1]
    return float(i + (line[i] - threshold) / (line[i] - line[i + 1]))


def sample(spec):
    label, p, v, h, step = spec
    lines, dt = run(p, v, 170, h, step, history=True)
    times = []
    for x in (250, 300, 350):
        # Use the nearest actual column. Avoid interpolating a latent-heat kink.
        j = round((x - 400) / h)
        temp = lines[:, lines.shape[1] // 2 + j]
        upper = last_down(temp, TS)
        lower = last_down(temp, TS - 100)
        rate = (
            1e-4 / (dt * (lower - upper))
            if upper is not None and lower is not None
            else None
        )
        times.append(
            {
                "x_um": 400 + j * h,
                "rate_MK_s": rate,
                "upper_us": (upper + 0.5) * dt * 1e6 if upper is not None else None,
                "lower_us": (lower + 0.5) * dt * 1e6 if lower is not None else None,
            }
        )
    return {"case": label, "h_um": h, "step_us": step, "probes": times}


if __name__ == "__main__":
    specs = [
        (label, p, v, h, step)
        for label, p, v in (("A", 137.9, 0.4), ("B", 179.2, 0.8), ("C", 179.2, 1.2))
        for h, step in [(10, 0.5), (7.5, 0.5), (5, 0.5), (4.2, 0.5), (5, 0.25)]
    ]
    with ThreadPoolExecutor(5) as pool:
        records = list(pool.map(sample, specs))
    Path("docs/cooling.json").write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n"
    )
