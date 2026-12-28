"""Controlled finite-slope capillarity comparison using the saved optical records."""

import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from .meltflow import simulate


def evaluate(job):
    label, inputs, options = job
    try:
        result, fields = simulate(*inputs, **options)
    except (ArithmeticError, ValueError) as e:
        return {"error": str(e), "settings": options}
    if label == "0_limited":
        np.savez_compressed("docs/curvature-demo.npz", **fields)
    return {**result, "settings": options}


def main():
    source = Path("docs/v3.json").read_bytes()
    data = json.loads(source)
    obs = data["observations"]
    jobs = [(key, r["inputs"], {"geometric": True}) for key, r in obs.items()]
    nominal = obs["0"]["inputs"]
    for name, opts in [
        ("coarse", {"h_um": 6.25}),
        ("fine", {"h_um": 4.0}),
        ("finer", {"h_um": 3.125}),
        ("half_dt", {"step_us": 0.02}),
        ("64_hits", {"budget": 64}),
        ("no_flow", {"flow": False}),
    ]:
        jobs.append((name, nominal, {"geometric": True, **opts}))
    jobs += [
        (name + "_limited", inputs, {**opts, "constrained": True})
        for name, inputs, opts in jobs
    ]
    jobs.append(("control", nominal, {"geometric": False}))
    with ThreadPoolExecutor(5) as pool:
        rows = dict(zip((j[0] for j in jobs), pool.map(evaluate, jobs)))
    report = {
        "baseline_sha256": sha256(source).hexdigest(),
        "solver_sha256": sha256(
            Path(__file__).with_name("meltflow.py").read_bytes()
        ).hexdigest(),
        "results": rows,
    }
    Path("docs/curvature.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for key, row in rows.items():
        print(
            key,
            row.get("error", ""),
            row.get("coupling"),
            row.get("max_displacement_um"),
            row.get("max_slope"),
        )


if __name__ == "__main__":
    main()
