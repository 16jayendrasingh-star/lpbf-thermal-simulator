"""Reproduce the moving-grid comparison without modifying earlier studies."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .meltflow import simulate
from .v3 import measurements


def run(job):
    key, obs, h, dt = job
    inputs = obs["inputs"]
    result = {
        "case": key,
        "inputs": inputs,
        "h_um": h,
        "step_us": dt,
        "measured": obs["measured"],
    }
    try:
        row, _ = simulate(
            *inputs, h_um=h, step_us=dt, geometric=True, constrained=True, moving=True
        )
    except (ValueError, ArithmeticError) as exc:
        return dict(result, error=str(exc))
    return dict(result, **row, error_pp=100 * (row["coupling"] - obs["measured"]))


def main():
    obs = measurements()
    jobs = [(k, v, 5.0, 0.04) for k, v in obs.items()]
    jobs.extend(
        ("0", obs["0"], h, dt) for h, dt in [(5.0, 0.02), (4.0, 0.02), (3.0, 0.02)]
    )
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(run, jobs))
    Path("docs/moving.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
