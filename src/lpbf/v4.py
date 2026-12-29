"""Paired short-track study. Reuse measured conditions, never fitted outputs."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .track3d import solve


def run(job):
    inputs, spacing, step = job
    params = {"inputs": inputs, "h_um": spacing, "step_us": step}
    try:
        row = solve(*inputs, h_um=spacing, step_us=step)
    except (ValueError, ArithmeticError) as exc:
        return {**params, "error": str(exc)}
    return {**params, **row}


def main():
    obs = json.loads(Path("docs/sections.json").read_text())["rows"]
    jobs = [(r["inputs"], h, 0.4) for h in (10.0, 8.0) for r in obs]
    jobs.extend(
        (obs[3]["inputs"], h, dt) for h, dt in [(12.0, 0.4), (8.0, 0.2), (6.0, 0.2)]
    )
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run, jobs))
    Path("docs/track3d.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
