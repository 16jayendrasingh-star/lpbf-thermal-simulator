"""IN718 NIST pad check with finite prior scans and alternating turnaround."""

import argparse
import json
from functools import cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from .coupled.material import RHO, T0, table
from .ray_study import save
from .target_models import Observation, Setting, fit, predict

SOURCE = Path(
    "data/raw/AMB2022-718-SH1-MeltPool_Cross-Section_Measurement_Results.xlsx"
)
SHA = "2cfaac96aaca3dabb77b7029f842cdcc7e75c5a2cf3577d0734823246364a931"
FORECAST = Path("docs/v4-pad-forecast.json")
REFERENCE = Path("docs/v4-targets.csv")
POINT = Setting(285.0, 0.96, 67.0)
SECTIONS = {
    "X": {"P2": 1.3, "P4": 0.9},
    "Y": {"P1": 1.9, "P2": 0.6, "P3": 2.9, "P4": 1.5},
}


@cache
def quadrature(n):
    return np.polynomial.legendre.leggauss(n)


def memory(axis, position_mm, n=48):
    if axis not in SECTIONS or type(n) is not int or not 2 <= n <= 256:
        raise ValueError("Invalid pad parameters")
    count, length = (47, 0.0025) if axis == "X" else (23, 0.005)
    velocity = POINT.speed_m_s
    duration = length / velocity
    x = position_mm * 0.001
    if not 0 <= x <= length:
        raise ValueError("Position outside scan")
    k = np.arange(count)
    delay = np.where((axis == "X") & (k % 2 == 0), 0.0402, 0.0053)
    starts = np.r_[0.0, np.cumsum(duration + delay[:-1])]
    arrival = starts + np.where(k % 2 == 0, x, length - x) / velocity
    nodes, weights = quadrature(n)
    t = (nodes + 1) * duration / 2
    positions = np.where(k[:, None] % 2 == 0, t * velocity, length - t * velocity)
    r2 = (x - positions) ** 2
    rise = np.zeros(count)
    for i in range(1, count):
        age = arrival[i] - starts[:i, None] - t
        diffusion = 2 * 5.0e-6 * age
        variance = diffusion + (POINT.beam_um * 1.0e-6 / 4) ** 2
        dist = r2[:i] + ((i - k[:i, None]) * 110.0e-6) ** 2
        response = np.exp(-0.5 * dist / variance) / (
            2 * np.pi * variance * np.sqrt(np.pi * diffusion * 0.5)
        )
        rise[i] = (
            0.30
            * POINT.power_W
            / (RHO * 652)
            * duration
            * 0.5
            * np.sum(response @ weights)
        )
    return rise


def factors(rise):
    h, t, _ = table()
    return np.sqrt(h[-3] / (h[-3] - np.interp(T0 + rise, t, h)))


def controls():
    rows = pd.read_csv(REFERENCE, dtype={"campaign": str})
    result = {}
    for metric in ("depth_um", "width_um"):
        train = [
            Observation(
                Setting(r.power_W, r.speed_m_s, r.beam_um),
                r.measured,
                {},
                metric,
                "2022",
            )
            for r in rows.itertuples()
            if r.metric == metric and r.campaign == "2022"
        ]
        result[metric] = predict(fit(train, metric, hybrid=False), metric, POINT) / (
            2 if metric == "width_um" else 1
        )
    return result


def digest():
    return sha256(
        b"".join(
            p.read_bytes()
            for p in [
                Path(__file__),
                Path("docs/v4-pads-protocol.md"),
                REFERENCE,
                Path("src/lpbf/target_models.py"),
                Path("src/lpbf/coupled/material.py"),
                Path("configs/in718.json"),
            ]
        )
    ).hexdigest()


def forecasts():
    cold = controls()
    predictions = []
    error = 0.0
    for axis, parts in SECTIONS.items():
        for part, x in parts.items():
            rise = memory(axis, x)
            error = max(error, float(np.max(abs(memory(axis, x, 96) - rise))))
            variants = np.array([memory(axis, x + d) for d in (-0.2, 0, 0.2)])
            scale = factors(variants)
            for i, temperature in enumerate(rise):
                row = {
                    "axis": axis,
                    "part": part,
                    "track": i + 1,
                    "position_mm": x,
                    "rise_K": temperature,
                }
                for metric, y in cold.items():
                    row[metric] = float(scale[1, i] * y)
                    row[metric + "_position_range"] = float(np.ptp(scale[:, i]) * y)
                predictions.append(row)
    return {
        "digest": digest(),
        "cold": cold,
        "quadrature_error_K": error,
        "predictions": predictions,
    }


def score():
    if sha256(SOURCE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected pad workbook")
    saved = json.loads(FORECAST.read_text())
    if saved != forecasts():
        raise ValueError("Pad forecast changed")
    predicted = {(r["axis"], r["part"], r["track"]): r for r in saved["predictions"]}
    book = openpyxl.load_workbook(SOURCE, read_only=True, data_only=True)
    sheet = book.active
    headers = next(sheet.values)
    if headers[7:9] != ("Depth (µm)", "Width (µm)"):
        raise ValueError("Check pad measurement columns")
    matched = []
    for sample, part, x, track, v, p, d, depth, width, *_ in sheet.iter_rows(
        min_row=2, values_only=True
    ):
        if sample in (None, "AMB2022-718-SH1-BP1"):
            continue
        axis = {"AMB2022-718-SH1-BP2": "X", "AMB2022-718-SH1-BP3": "Y"}[sample]
        row = predicted.pop((axis, part, track))
        if (x, v, p, d) != (row["position_mm"], 960, 285, 67):
            raise ValueError("Mismatched pad conditions")
        for metric, y in (("depth_um", depth), ("width_um", width)):
            if y is not None and (not np.isfinite(y) or y <= 0):
                raise ValueError("Invalid pad measurement")
            matched.append(
                {
                    "axis": axis,
                    "part": part,
                    "track": track,
                    "metric": metric,
                    "observation": y,
                    "cold": saved["cold"][metric],
                    "memory": row[metric],
                    "position_range": row[metric + "_position_range"],
                }
            )
    book.close()
    if predicted:
        raise ValueError("Missing pad track")
    rows = pd.DataFrame(matched)
    result = []
    for (axis, metric), data in rows.groupby(["axis", "metric"]):
        group = {
            "axis": axis,
            "metric": metric,
            "rows": len(data),
            "matched": int(data.observation.count()),
            "max_position_range": float(data.position_range.max()),
        }
        for name in ("cold", "memory"):
            delta = data[name] - data.observation
            group[name] = {
                "mae": float(delta.abs().mean()),
                "bias": float(delta.mean()),
            }
        result.append(group)
    return {
        "source": SHA,
        "forecast": sha256(FORECAST.read_bytes()).hexdigest(),
        "results": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["forecast", "score"])
    if p.parse_args().phase == "forecast":
        if FORECAST.exists():
            raise FileExistsError("Preserve the recorded forecast")
        save(FORECAST, forecasts())
    else:
        save(Path("docs/v4-pads.json"), score())
