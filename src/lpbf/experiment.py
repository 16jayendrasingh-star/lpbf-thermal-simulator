"""Deterministic, resumable IN625 experiments."""

import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np
import scipy

from .solver import Case, extent, solve

ROOT = Path(__file__).parent


def fingerprint():
    return sha256(
        b"".join((ROOT / f).read_bytes() for f in ("solver.py", "material.py"))
    ).hexdigest()


def base():
    return Case(**json.loads(Path("configs/in625.json").read_text()))


def run(c):
    manifest = {
        "inputs": asdict(c),
        "solver_sha256": fingerprint(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    key = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    folder = Path("results/cache")
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / (key + ".json")
    if target.exists():
        try:
            previous = json.loads(target.read_text())
            if previous["status"] == "completed" and previous["run_id"] == key:
                return previous
        except (ValueError, KeyError):
            pass
    manifest["run_id"] = key
    try:
        out, f = solve(c)
        section = f["section_max_K"]
        out.update(
            liquid_width_m=2 * extent(section[0], c.liquidus_K, c.dx_m),
            liquid_depth_m=extent(section[:, 0], c.liquidus_K, c.dx_m),
        )
        manifest.update(status="completed", outputs=out)
    except (ArithmeticError, ValueError, RuntimeError) as e:
        manifest.update(status="failed", error=str(e))
    tmp = folder / uuid4().hex
    tmp.write_text(json.dumps(manifest, allow_nan=False))
    os.replace(tmp, target)
    return manifest


def design():
    b = base()
    jobs = {
        "B": b,
        "A": replace(b, power_W=137.9, speed_m_s=0.4),
        "C": replace(b, speed_m_s=1.2),
    }
    jobs["convection"] = replace(b, convection_W_m2K=100)
    for field in ("absorptivity", "cp_J_kgK", "k_W_mK", "radius_m", "initial_K"):
        for scale in (0.9, 1.1):
            jobs[f"{field}_{scale}"] = replace(b, **{field: getattr(b, field) * scale})
    for p in (90, 115, 140, 165, 190):
        for v in (0.4, 0.6, 0.8, 1.0, 1.2):
            jobs[f"map_{p}_{v}"] = replace(b, power_W=p, speed_m_s=v)
    return jobs


if __name__ == "__main__":
    jobs = design()
    # Deduplicate before distributing work.
    cases = list(dict.fromkeys(jobs.values()))
    with ProcessPoolExecutor(6) as pool:
        rows = dict(zip(cases, pool.map(run, cases)))
    data = {name: rows[c] for name, c in jobs.items()}
    Path("docs/runs.json").write_text(json.dumps(data, indent=2) + "\n")
    print([k for k, r in data.items() if r["status"] != "completed"])
