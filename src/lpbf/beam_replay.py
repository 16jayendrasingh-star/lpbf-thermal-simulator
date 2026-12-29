"""Freeze V4 near-midpass surfaces to isolate optical sampling from feedback."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from .optics3d import bundle, corners, gaussian_weights
from .ray_study import save
from .sharp import historical_simulation
from .sharp_study import digest


def replay(height, h_um, diameter):
    """Centre the incident beam at x=y=0 on each frozen graph."""
    ny, nx = height.shape
    nodes = corners(height)
    x = (np.arange(nx) + 0.5 - nx / 2) * h_um
    y = (np.arange(ny) + 0.5 - ny / 2) * h_um
    beam = np.exp(-8 * (y[:, None] ** 2 + x[None, :] ** 2) / diameter**2)
    beam /= beam.sum()
    rows = []
    for samples in range(1, 5):
        wy = gaussian_weights(ny, h_um, 0, diameter, samples)
        wx = gaussian_weights(nx, h_um, 0, diameter, samples)
        raw, out, rest = bundle(nodes, beam, 0.30, 32, samples)
        new, escaped, unresolved = bundle(nodes, None, 0.30, 32, samples, (wy, wx))
        residual = max(
            abs(raw.sum() + out + rest - 1),
            abs(new.sum() + escaped + unresolved - wy.sum() * wx.sum()),
        )
        if residual > 1e-10:
            raise ArithmeticError("Replay power imbalance")
        rows.append(
            {
                "rays_per_cell": samples**2,
                "original": float(raw.sum()),
                "integrated": float(new.sum()),
                "absorbed_map_l1": float(np.abs(new - raw).sum()),
                "max_unresolved": float(max(rest, unresolved)),
                "max_residual": float(residual),
            }
        )
    return rows


def freeze(job):
    integrated, step_us = job
    fields = {}
    inputs = [285.0, 0.96, 49.0]
    settings = {
        "pad_um": 60.0,
        "step_us": step_us,
        "integrated_beam": integrated,
        "samples": 1,
        "h_um": 10.0,
    }
    start = perf_counter()
    result = historical_simulation(*inputs, capture=fields, **settings)
    metal = fields["metal"]
    height = metal.shape[0] - metal.sum(axis=0)
    return {
        "inputs": inputs,
        "settings": settings,
        "result": result,
        "time_us": fields["time_us"],
        "replay": replay(height, settings["h_um"], inputs[2]),
        "seconds": perf_counter() - start,
    }


if __name__ == "__main__":
    jobs = [(flag, dt) for flag in (False, True) for dt in (0.2, 0.1)]
    with ProcessPoolExecutor(4) as pool:
        records = list(pool.map(freeze, jobs))
    save(
        Path("docs/beam-replay.json"),
        {
            "solver": digest(),
            "analysis": sha256(Path(__file__).read_bytes()).hexdigest(),
            "runs": records,
        },
    )
