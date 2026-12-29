"""Pair optical methods on identical incident graphs along complete V4 scans."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from numba import njit

from .optics3d import bundle, corners, gaussian_weights
from .pass_history import CASES, record, save_arrays
from .ray_study import save
from .sharp_study import digest


def inputs(history, samples, integrated=True):
    """One separable incident beam per accepted illuminated step."""
    meta = json.loads(str(history["metadata"]))
    diameter = meta["inputs"][2] * 1e-6
    h = meta["settings"]["h_um"] * 1e-6
    steps = history["steps"]
    on = np.isfinite(steps[:, 2])
    height = history["height"][on]
    n, ny, nx = height.shape
    loc = steps[on, 2]
    if integrated:
        wx = np.stack([gaussian_weights(nx, h, s, diameter, samples) for s in loc])
        wy = gaussian_weights(ny, h, 0, diameter, samples)
    else:
        if samples != 1:
            raise ValueError("Centre control uses one ray")
        x = (np.arange(nx) + 0.5 - nx / 2) * h
        y = (np.arange(ny) + 0.5 - ny / 2) * h
        wx = np.exp(-8 * ((x[None, :] - loc[:, None]) / diameter) ** 2)
        wy = np.exp(-8 * (y / diameter) ** 2)
        wx = (wx / wx.sum(axis=1, keepdims=True))[:, :, None]
        wy = (wy / wy.sum())[:, None]
    return np.stack([corners(z) for z in height]), np.repeat(wy[None], n, axis=0), wx


@njit(cache=True)
def trace(nodes, wy, wx):
    n, ny, s = wy.shape
    nx = wx.shape[1]
    maps = np.empty((n, ny, nx))
    escaped = np.empty(n)
    unresolved = np.empty(n)
    for i in range(n):
        maps[i], escaped[i], unresolved[i] = bundle(
            nodes[i], None, 0.30, 32, s, (wy[i], wx[i])
        )
    return maps, escaped, unresolved


def intervals(steps, duration, count=20):
    """Exact overlap, avoiding equal weights for unequal adaptive steps."""
    time = steps[:, 0]
    end = time + steps[:, 1]
    if not (
        np.isfinite(time).all()
        and np.isfinite(end).all()
        and np.all(end > time)
        and np.isclose(time[0], 0, atol=1e-15)
        and np.allclose(time[1:], end[:-1], rtol=0, atol=1e-15)
        and np.isclose(end[-1], duration, rtol=0, atol=1e-15)
    ):
        raise ValueError("Invalid accepted step intervals")
    edges = np.linspace(0, duration, count + 1)
    overlap = np.minimum(end, edges[1:, None]) - np.maximum(time, edges[:-1, None])
    return np.maximum(overlap, 0) / (duration / count)


def replay(case):
    with np.load(record(*case)) as f:
        frames = {k: f[k] for k in f.files}
    meta = json.loads(str(frames.pop("metadata")))
    if "time_us" in frames:
        save_arrays(
            Path("docs/v4-pass.npz"),
            **{k: v for k, v in frames.items() if k not in {"height", "steps"}},
        )
    frames["metadata"] = json.dumps(meta)
    steps = frames["steps"]
    light = steps[np.isfinite(steps[:, 2])]
    duration = meta["settings"]["span_um"] * 1e-6 / meta["inputs"][1]
    bins = intervals(light, duration)
    weights = light[:, 1] / duration
    modes = {}
    for samples in (1, 0, 2, 3, 4):
        nodes, wy, wx = inputs(frames, max(1, samples), samples != 0)
        maps, out, rest = trace(nodes, wy, wx)
        capture = maps.sum(axis=(1, 2))
        incident = wy.sum(axis=(1, 2)) * wx.sum(axis=(1, 2))
        residual = float(np.max(abs(capture + out + rest - incident)))
        if residual > 1e-10:
            raise ArithmeticError("Unbalanced optical replay")
        if samples == 1:
            np.testing.assert_allclose(capture, light[:, 3], atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                weights @ capture, meta["output"]["coupling"], atol=1e-11, rtol=0
            )
            reference = maps
            original = capture
        l1 = abs(maps - reference).sum(axis=(1, 2))
        modes["centre" if not samples else str(samples**2)] = {
            "coupling": float(weights @ capture),
            "mean_absolute_change": float(weights @ abs(capture - original)),
            "max_absolute_change": float(abs(capture - original).max()),
            "mean_map_l1": float(weights @ l1),
            "unresolved": float(weights @ rest),
            "max_residual": residual,
            "capture_by_distance": (bins @ capture).tolist(),
            "map_change_by_distance": (bins @ l1).tolist(),
        }
    h = meta["settings"]["h_um"]
    depths = (frames["height"][: len(light)].max(axis=(1, 2)) - round(220 / h)) * h
    return {
        "inputs": meta["inputs"],
        "settings": meta["settings"],
        "reference": meta["output"],
        "illuminated_steps": len(light),
        "recorder": meta["recorder"],
        "depth_by_distance_um": (bins @ depths).tolist(),
        "modes": modes,
    }


if __name__ == "__main__":
    results = [replay(job) for job in CASES]
    save(
        Path("docs/v4-pass.json"),
        {
            "solver": digest(),
            "analysis": sha256(Path(__file__).read_bytes()).hexdigest(),
            "runs": results,
        },
    )
