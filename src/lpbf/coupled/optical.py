"""Additional first-track optical check against Deisenroth et al. Fig. 6."""

import argparse
from pathlib import Path

import pandas as pd

from ..flow_cases import evaluate
from ..ray_study import save
from ..sharp_scores import load
from .results import check, usable
from .study import engine, signature

# Track 1 orange square centres, top-down pixel y in the 3571 x 1399
# Fig. 6 image. Low powers use the magnified right panel.
ZOOM = {
    50: 1116,
    85: 1090,
    95: 1055,
    105: 1045,
    107: 930,
    111: 848,
    115: 711,
    125: 509,
    135: 385,
    150: 229,
}
MAIN = {
    170: 592.5,
    185: 550.5,
    235: 445,
    285: 382,
    335: 312.5,
    385: 262,
    485: 217,
    545: 169,
}
PATH = Path("docs/v4-optical.json")


def point(power):
    if power in ZOOM:
        return 30 + (1148 - ZOOM[power]) * 25 / (1148 - 96)
    return 20 + (1148 - MAIN[power]) * 70 / (1148 - 86.5)


def jobs():
    for p in {**ZOOM, **MAIN}:
        yield (
            str(p),
            [float(p), 0.96, 72.0],
            {"angle_deg": 6.0, "span_um": 320.0, "gas_limit": 0.5, "sections": True},
        )


def results():
    rows = check(load(PATH.name), signature(), jobs())
    data = []
    for r in rows:
        power = int(r["case"])
        measured = point(power)
        row = {
            "power_W": power,
            "figure_pct": round(measured, 1),
            "status": r.get("error", "boundary" if not usable(r) else "ok"),
        }
        if usable(r):
            full = 100 * r["coupling"]
            central = 100 * r["central_coupling"]
            row.update(
                whole_pct=full,
                central_pct=central,
                error_pp=central - row["figure_pct"],
                escape_gap_fraction=(measured - central) / (100 - central)
                if central < 100
                else None,
            )
        data.append(row)
    return pd.DataFrame(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", default=3, type=int, choices=range(1, 9))
    args = p.parse_args()
    save(PATH, evaluate(engine, signature(), list(jobs()), args.workers))
    results().to_csv("docs/v4-optical.csv", index=False)
