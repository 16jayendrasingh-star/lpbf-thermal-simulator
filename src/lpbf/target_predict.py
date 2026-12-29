"""Run a V4 IN718 case with separate calibrated and raw predictions."""

import argparse
import json

import pandas as pd

from .clearance import resolve
from .target_models import METRICS, Setting, fit, predict
from .target_scores import simulations, training_rows


def estimate(power, speed, diameter):
    """Apply archived 30% calibration only within each output's input ranges."""
    point = Setting(power, speed, diameter)
    table = pd.read_csv("docs/confined-scores.csv")
    archive = simulations()
    models = {}
    for metric in METRICS:
        group = table[table.metric == metric]
        train = list(training_rows(group, archive, metric).values())
        if not all(
            min(values) <= value <= max(values)
            for value, values in (
                (power, [r.setting.power_W for r in train]),
                (speed, [r.setting.speed_m_s for r in train]),
                (diameter, [r.setting.beam_um for r in train]),
            )
        ):
            continue
        train = [r for r in train if r.setting != point]
        models[metric] = (len(train), fit(train, metric, hybrid=True, exclude=point))
    if not models:
        raise ValueError("Outside the 2022 ranges for every output")
    result = resolve(
        [power, speed, diameter],
        integrated_beam=True,
        absorption=0.30,
        historical_curvature=True,
    )
    result["control"] = "historical_curvature"
    result["calibrated"] = {}
    if result["passed"]:
        for metric, (n, coef) in models.items():
            result["calibrated"][metric] = {
                "training_settings": n,
                "estimate": predict(coef, metric, point, result["attempts"][-1]),
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("power_W", type=float)
    parser.add_argument("speed_m_s", type=float)
    parser.add_argument("beam_um", type=float)
    args = parser.parse_args()
    print(
        json.dumps(
            estimate(args.power_W, args.speed_m_s, args.beam_um),
            indent=2,
            allow_nan=False,
        )
    )
