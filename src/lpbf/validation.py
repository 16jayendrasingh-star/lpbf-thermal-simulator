"""Exploratory leave-one-condition-out evaluation after the frozen B-only study."""

import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from .protocol import OBS, job


def residual(case, row):
    w, d, _, _, uw, ud, _ = OBS[case]
    return ((row["width_um"] - w) / uw) ** 2 + ((row["depth_um"] - d) / ud) ** 2


def folds(grid):
    by_case = {
        case: {(r["a"], r["sigma_um"]): r for r in grid if r["case"] == case}
        for case in "ABC"
    }
    results = []
    for hold in "ABC":
        train = [k for k in "ABC" if k != hold]
        for kind in ("surface", "distributed"):
            options = [
                p for p in by_case[train[0]] if kind == "distributed" or p[1] == 0
            ]
            scores = {
                p: sum(residual(k, by_case[k][p]) for k in train) for p in options
            }
            winner = min(scores, key=scores.get)
            results.append(
                {
                    "model": kind,
                    "held": hold,
                    "train": train,
                    "fit_score": scores[winner],
                    "prediction": by_case[hold][winner],
                }
            )
    return results


if __name__ == "__main__":
    source = Path("docs/transfer.json").read_bytes()
    b = json.loads(source)["grid"]
    with ThreadPoolExecutor(5) as pool:
        rest = list(
            pool.map(
                job,
                [(case, r["a"], r["sigma_um"], "standard") for case in "AC" for r in b],
            )
        )
    Path("docs/folds.json").write_text(
        json.dumps(
            {
                "transfer_sha256": sha256(source).hexdigest(),
                "additional": rest,
                "folds": folds(b + rest),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
