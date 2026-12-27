"""Paired smaller time step on two fine meshes, independent of the 5 µm protocol."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .cooling import sample
from .resolved import run


def check(spec):
    label, p, v, h, history = spec
    return (
        sample((label, p, v, h, 0.35))
        if history
        else dict(case=label, **run(p, v, 170, h, 0.35))
    )


if __name__ == "__main__":
    jobs = [
        (label, p, v, h, history)
        for h in (3.5, 4.2)
        for label, p, v in (("A", 137.9, 0.4), ("B", 179.2, 0.8), ("C", 179.2, 1.2))
        for history in (True, False)
    ]
    with ThreadPoolExecutor(8) as pool:
        data = list(pool.map(check, jobs))
    Path("docs/fine.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
