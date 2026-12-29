"""Retrospective transfer and domain checks for transverse ray feedback."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .ray_study import run, save

if __name__ == "__main__":
    transfer = json.loads(Path("docs/v4-transfer.json").read_text())
    jobs = [
        ("transfer", transfer["inputs"], 10.0, 0.0),
        ("pad", [285, 0.96, 67], 10.0, 80.0),
    ]
    with ProcessPoolExecutor(2) as pool:
        controls = list(pool.map(run, jobs))
    save(Path("docs/ray-controls.json"), controls)
