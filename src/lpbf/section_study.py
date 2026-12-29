"""Diagnose V4 section measurements without changing the thermal calculation."""

import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from .ray_study import save
from .sharp import historical_simulation
from .sharp_study import digest
from .track3d import TS


def controls():
    rows = json.loads(Path("docs/confined.json").read_text())["runs"]
    for row in rows:
        name = row["case"]
        if name.startswith("section") or name in {
            "fine",
            "coarse",
            "half_dt",
            "four_rays",
        }:
            yield name, row["inputs"], row["settings"]
    narrow = next(row for row in rows if row["case"] == "section2")
    for name, change in [
        ("narrow_half_dt", {"step_us": 0.1}),
        ("narrow_four_rays", {"samples": 2}),
    ]:
        yield name, narrow["inputs"], {**narrow["settings"], **change}
    central = next(row for row in rows if row["case"] == "section3")
    for name, change in [
        ("cool80", {"cool_us": 80.0}),
        ("cool160", {"cool_us": 160.0}),
        ("span240", {"span_um": 240.0}),
        ("span320", {"span_um": 320.0}),
        ("quarter_dt", {"step_us": 0.05}),
        ("nine_rays", {"samples": 3}),
        ("sixteen_rays", {"samples": 4}),
        ("fine_half_dt", {"h_um": 8.0, "step_us": 0.1}),
        ("four_half_dt", {"samples": 2, "step_us": 0.1}),
    ]:
        yield name, central["inputs"], {**central["settings"], **change}


def cases():
    for name, inputs, settings in controls():
        yield name, inputs, settings
        if name.startswith(("section", "narrow_")) or name in {
            "fine",
            "half_dt",
            "four_rays",
            "nine_rays",
            "sixteen_rays",
            "quarter_dt",
        }:
            yield "integrated_" + name, inputs, {**settings, "integrated_beam": True}


def collect(job):
    name, inputs, settings = job
    record = {"case": name, "inputs": inputs, "settings": settings}
    key = sha256((digest() + json.dumps(record)).encode()).hexdigest()
    path = Path("results/sections") / (key + ".npz")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        section = {}
        start = perf_counter()
        try:
            record.update(historical_simulation(*inputs, **settings, section=section))
        except (ArithmeticError, ValueError) as exc:
            return {**record, "error": str(exc)}
        record["seconds"] = perf_counter() - start
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, record=json.dumps(record), **section)
        temp.replace(path)
        print(
            name, record["width_um"], record["depth_um"], record["warnings"], flush=True
        )
    return path


def crossings(profile):
    """Outer solidus crossings in cell-centre index coordinates."""
    hot = np.flatnonzero(profile >= TS)
    if not hot.size:
        return None
    left, right = hot[0], hot[-1]
    if left == 0 or right == len(profile) - 1:
        raise ValueError("Solidus reaches a section boundary")

    def edge(i, direction):
        return i + direction * (profile[i] - TS) / (profile[i] - profile[i + direction])

    return edge(left, -1), edge(right, 1)


def dimensions(peak, air, h_um):
    """Interpolate maxima projected onto the transverse and depth axes."""
    if (
        peak.ndim != 2
        or not np.isfinite(peak).all()
        or not 0 < air < len(peak)
        or not np.isfinite(h_um)
        or h_um <= 0
    ):
        raise ValueError("Invalid section")
    edges = crossings(peak.max(axis=0))
    if edges is None:
        return {"width_um": 0.0, "depth_um": 0.0, "gap_cells": 0}
    _, bottom = crossings(peak.max(axis=1))
    hot = np.flatnonzero(peak.max(axis=0) >= TS)
    return {
        "width_um": float((edges[1] - edges[0]) * h_um),
        "depth_um": float(max(0, bottom + 0.5 - air) * h_um),
        "gap_cells": int(hot[-1] - hot[0] + 1 - hot.size),
    }


def summarize(path):
    if isinstance(path, dict):
        return path
    with np.load(path) as f:
        row = json.loads(str(f["record"]))
        row["hot_cells_end"] = int(f["hot_cells_end"])
        for label, key in (("interpolated", "peak_K"), ("upstream", "upstream_K")):
            row[label] = dimensions(f[key], int(f["air_cells"]), row["h_um"])
        return row


def main():
    with ProcessPoolExecutor(6) as pool:
        rows = [summarize(path) for path in pool.map(collect, cases())]
    save(
        Path("docs/section-study.json"),
        {
            "solver": digest(),
            "analysis": sha256(Path(__file__).read_bytes()).hexdigest(),
            "runs": rows,
        },
    )


if __name__ == "__main__":
    main()
