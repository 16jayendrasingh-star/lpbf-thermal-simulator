"""Numerical checks for the selected surface fit without re-optimizing."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .protocol import job

if __name__ == "__main__":
    record = json.loads(Path("docs/transfer.json").read_text())
    a, sigma = record["models"]["surface"]
    with ThreadPoolExecutor(5) as pool:
        cases = list(
            pool.map(
                job,
                [
                    (case, a, sigma, v)
                    for case in "ABC"
                    for v in ("time", "fine", "large", "long", "coarse")
                ],
            )
        )
    Path("docs/surface-checks.json").write_text(
        json.dumps(cases, indent=2, allow_nan=False) + "\n"
    )
