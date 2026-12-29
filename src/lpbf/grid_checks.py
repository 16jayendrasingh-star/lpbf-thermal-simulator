"""Additional domain and melt-triggered refinement controls."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .track3d import solve


def control(options):
    return {"settings": options, "result": solve(285, 0.96, 67, **options)}


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        rows = list(
            pool.map(
                control,
                [{"h_um": 16.0, "adaptive": True}, {"h_um": 8.0, "pad_um": 80.0}],
            )
        )
    Path("docs/grid-checks.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
