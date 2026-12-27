"""Forward sensitivity to finite acquisition on the AMMT centreline."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .research import span
from .resolved import TS, run

PITCH = 3.28
EXPOSURE = 20e-6
C2 = 1.438776877e-2
WAVELENGTH = 850e-9
TRACKS = {"A": (137.9, 0.4), "B": (179.2, 0.8), "C": (179.2, 1.2)}
LEVELS = ((3.5, 0.35), (4.2, 0.35), (5, 0.5), (5, 0.25))


def acquire(lines, dt, h, centre, blur=2.90):
    """Integrate a 20 µs exposure and nine equal subpixels in radiance space."""
    lo, hi = centre - EXPOSURE / 2, centre + EXPOSURE / 2
    if lo < 0 or hi > len(lines) * dt:
        raise ValueError("Incomplete exposure")
    edges = np.arange(len(lines) + 1) * dt
    weights = np.diff(np.clip(edges, lo, hi)) / EXPOSURE
    valid = weights > 0
    x = (np.arange(lines.shape[1]) - lines.shape[1] // 2) * h
    core = np.abs(x) <= 510
    intensity = 1 / np.expm1(C2 / (WAVELENGTH * lines[valid][:, core]))
    image = weights[valid] @ intensity
    grid = np.arange(-130 * 9 - 4, 130 * 9 + 5) * PITCH / 9
    if grid[-1] > max(x[core]):
        raise ValueError("Insufficient uniform field of view")
    signal = np.interp(grid, x[core], image)
    if blur:
        signal = gaussian_filter1d(signal, blur * 9 / PITCH)
    pixels = signal.reshape(-1, 9).mean(axis=1)
    return C2 / (WAVELENGTH * np.log1p(1 / pixels))


def rate(profile, v):
    hot = span(profile, TS, PITCH)
    low = span(profile, TS - 100, PITCH)
    if hot is None or low is None or hot[0] <= low[0]:
        return None
    return float(100 * v / (hot[0] - low[0]))


def measure(spec, cache=None):
    name, h, step = spec
    p, v = TRACKS[name]
    if cache is None:
        lines, dt = run(p, v, 170, h, step, history=True)
    else:
        with np.load(cache / f"{name}-{h}-{step}.npz") as archive:
            lines = archive["lines"]
            dt = float(archive["step"])
    out = []
    for position in (560, 660, 760):
        for blur in (0.0, 2.9):
            profile = acquire(lines, dt, h, position * 1e-6 / v, blur)
            out.append(
                {
                    "position_um": position,
                    "blur_um": blur,
                    "cooling_MK_s": rate(profile, v),
                }
            )
    return {"case": name, "mesh_um": h, "step_us": step, "frames": out}


def study(cache=None):
    with ThreadPoolExecutor(6) as pool:
        rows = list(
            pool.map(
                lambda spec: measure(spec, cache),
                [(k, h, s) for h, s in LEVELS for k in TRACKS],
            )
        )
    Path("docs/camera.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    study()
