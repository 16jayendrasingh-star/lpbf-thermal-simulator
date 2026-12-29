"""Transfer the V4 reduced pad calculation from 2022 to NIST AMB2025-06 and 07."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import openpyxl
import pandas as pd

from .pads import FORECAST, REFERENCE, SHA, SOURCE, factors, quadrature
from .ray_study import save
from .target_models import Observation, Setting, fit, predict

ROOT = Path("data/raw/4103")
FILES = {
    "SampleIParameters.csv": "ad3efdd8757d19f435bb234483ed6ebdaea3e3ee5149aee77113d0d7bdff9e8c",
    "depths.csv": "b8dac45c0b8d6e32bc44b642b1357e88080929a4b7fb56835e8cd959189d14ce",
    "widths.csv": "004b35eff80d4300b508b58d7ecc98ce94a1c9108b41c0af4aceaef7cecadfbf",
    "depths_avg.csv": "8d65caae37318ce80392324b7766c0396c004169548054e7d5fce18e090d7a9d",
    "widths_avg.csv": "57af616d371087157c48ceac346f86383a332fbb9166934c6c2e7a4ee0a71079",
}
MODELS = ("cold", "memory", "pad_fit")
KEYS = ["powder_um", "delay_ms", "size_mm", "location_mm"]
PLAN = Path("docs/v4-4103-forecast.json")


def file(name, fetch=False):
    path = ROOT / name
    if fetch and not path.exists():
        ROOT.mkdir(exist_ok=True, parents=True)
        prefix = "" if name.startswith("Sample") else "Cross_Sections/Tracks_Results/"
        with urlopen(
            "https://data.nist.gov/od/ds/mds2-4103/" + prefix + name, timeout=60
        ) as response:
            data = response.read()
        if sha256(data).hexdigest() != FILES[name]:
            raise ValueError("Wrong download digest")
        path.write_bytes(data)
    if sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError("Wrong AMB2025 file")
    return path


def rise(size_mm, location_mm, delay_ms, n=48):
    length = (size_mm - 0.16) * 0.001
    x = (location_mm - 0.08) * 0.001
    if not (size_mm in (1, 5) and 0 <= x <= length and delay_ms in (0.75, 5.0)):
        raise ValueError("Wrong AMB2025 inputs")
    k = np.arange(45)
    duration = length / 0.96
    start = k * (duration + delay_ms * 0.001)
    arrival = start + np.where(k % 2 == 0, x, length - x) / 0.96
    node, w = quadrature(n)
    time = (node + 1) * duration / 2
    positions = np.where(k[:, None] % 2 == 0, time * 0.96, length - time * 0.96)
    out = np.zeros(len(k))
    for i in range(1, len(k)):
        age = arrival[i] - start[:i, None] - time
        variance = (72.0e-6 / 4) ** 2 + 1.0e-5 * age
        d2 = (x - positions[:i]) ** 2 + ((i - k[:i, None]) * 110.0e-6) ** 2
        green = np.exp(-0.5 * d2 / variance) / (
            2 * np.pi * variance * np.sqrt(np.pi * 5.0e-6 * age)
        )
        out[i] = 0.3 * 285 / (8190 * 652) * duration * 0.5 * np.sum(green @ w)
    return out


def training():
    if sha256(SOURCE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected training workbook")
    if (
        sha256(FORECAST.read_bytes()).hexdigest()
        != json.loads(Path("docs/v4-pads.json").read_text())["forecast"]
    ):
        raise ValueError("Unexpected training forecast")
    archive = {
        (r["axis"], r["part"], r["track"]): r
        for r in json.loads(FORECAST.read_text())["predictions"]
    }
    book = openpyxl.load_workbook(SOURCE, read_only=True, data_only=True)
    ratios = []
    for sample, part, _, track, *rest in book.active.iter_rows(
        min_row=44, values_only=True
    ):
        if not sample:
            continue
        r = archive.pop(("X" if sample.endswith("BP2") else "Y", part, track))
        ratios.append([rest[3] / r["depth_um"], rest[4] / r["width_um"]])
    book.close()
    if archive or len(ratios) != 186:
        raise ValueError("Incomplete training pads")
    return np.mean(ratios, axis=0)


def forecast():
    inputs = pd.read_csv(file("SampleIParameters.csv"))
    if len(inputs) != 36 or not np.all(
        inputs.iloc[:, 1:5].values == [285, 72, 960, 0.11]
    ):
        raise ValueError("Unknown scan settings")
    conditions = inputs.iloc[:, 5:].drop_duplicates()
    if len(conditions) != 12:
        raise ValueError("Expected twelve pad conditions")
    scales = training()
    table = pd.read_csv(REFERENCE, dtype={"campaign": str})
    records = []
    error = 0.0
    for j, metric in enumerate(("depth_um", "width_um")):
        train = [
            Observation(
                Setting(r.power_W, r.speed_m_s, r.beam_um),
                r.measured,
                {},
                metric,
                "2022",
            )
            for r in table.itertuples()
            if r.metric == metric and r.campaign == "2022"
        ]
        base = predict(
            fit(train, metric, hybrid=False), metric, Setting(285.0, 0.96, 72.0)
        ) / (j + 1)
        for powder, delay, size, x in conditions.to_numpy():
            temperature = rise(size, x, delay)
            error = max(
                error, float(np.max(abs(temperature - rise(size, x, delay, 96))))
            )
            for i, y in enumerate(base * factors(temperature)):
                records.append(
                    {
                        "metric": metric,
                        "powder_um": powder,
                        "delay_ms": delay,
                        "size_mm": size,
                        "location_mm": x,
                        "track": i + 1,
                        "cold": base,
                        "memory": y,
                        "pad_fit": y * scales[j],
                        "rise_K": temperature[i],
                    }
                )
    return {
        "parameters": FILES["SampleIParameters.csv"],
        "quadrature_error_K": error,
        "fit_2022": scales.tolist(),
        "predictions": records,
    }


def read_rows(name):
    with file(name).open(encoding="cp1252", newline="") as f:
        return list(csv.reader(f))


def number(x):
    if x.strip() in ("", "#N/A", "NaN", "N/A"):
        return np.nan
    y = float(x)
    if not np.isfinite(y):
        raise ValueError("Invalid observation")
    return y


def measurements():
    manifest = pd.read_csv(file("SampleIParameters.csv"))
    inputs = {
        row[0] + "s": tuple(row[5:])
        for row in manifest.itertuples(index=False, name=None)
    }
    all_rows = []
    for metric, short in (("depth_um", "depths"), ("width_um", "widths")):
        rows = read_rows(short + ".csv")
        raw = {}
        seen = set()
        for row in rows[1:]:
            condition = tuple(map(float, row[1:5]))
            if inputs[row[0]] != condition or row[0] in seen:
                raise ValueError("Repeated or mismatched raw measurement")
            seen.add(row[0])
            raw.setdefault(condition, []).append([number(x) for x in row[5:50]])
        if len(seen) != 36 or any(len(v) != 3 for v in raw.values()):
            raise ValueError("Incomplete repeats")
        avg = read_rows(short + "_avg.csv")
        if "Expanded Uncertainty" not in avg[91][4]:
            raise ValueError("Wrong uncertainty field")
        for i in range(1, 13):
            key = tuple(map(float, avg[i][:4]))
            if key != tuple(map(float, avg[i + 91][:4])):
                raise ValueError("Mismatched uncertainty")
            a = np.array(raw[key])
            for track in range(45):
                y = number(avg[i][4 + track])
                uncertainty = number(avg[i + 91][4 + track])
                values = a[:, track]
                valid = values[np.isfinite(values)]
                all_rows.append(
                    {
                        **dict(zip(KEYS, key, strict=True)),
                        "track": track + 1,
                        "metric": metric,
                        "measured": y,
                        "expanded_um": uncertainty,
                        "repeats": len(valid),
                        "raw_mean": valid.mean() if len(valid) else np.nan,
                    }
                )
    return pd.DataFrame(all_rows)


def evaluate(data):
    result = []
    for (metric, powder, delay), g in data.groupby(["metric", "powder_um", "delay_ms"]):
        for model in MODELS:
            delta = g[model] - g.measured
            support = delta.notna() & g.expanded_um.notna()
            result.append(
                {
                    "metric": metric,
                    "powder_um": powder,
                    "delay_ms": delay,
                    "model": model,
                    "expected": len(g),
                    "matched": int(delta.count()),
                    "mae": delta.abs().mean(),
                    "bias": delta.mean(),
                    "within_expanded": int(
                        (delta.abs()[support] <= g.expanded_um[support]).sum()
                    ),
                    "with_uncertainty": int(support.sum()),
                }
            )
    return pd.DataFrame(result)


def score():
    plan = json.loads(PLAN.read_text())
    if plan != forecast():
        raise ValueError("Predictions changed")
    data = pd.DataFrame(plan["predictions"]).merge(
        measurements(),
        on=[*KEYS, "track", "metric"],
        how="outer",
        validate="1:1",
        indicator=True,
    )
    if len(data) != 1080 or (data._merge != "both").any():
        raise ValueError("Unmatched pad conditions")
    diffs = (data.measured - data.raw_mean).abs()
    print(
        "Missing means, raw count, worst discrepancy",
        data.measured.isna().sum(),
        data.repeats.sum(),
        diffs.max(),
    )
    if (diffs > 0.11).any():
        print(data[diffs > 0.11].head())
        raise ValueError("Review supplied and recomputed means")
    return evaluate(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fetch", "forecast", "score"])
    phase = parser.parse_args().phase
    if phase == "fetch":
        for k in FILES:
            file(k, True)
    elif phase == "forecast":
        if PLAN.exists():
            raise FileExistsError("Preserve the previous forecast")
        save(PLAN, forecast())
    else:
        result = score()
        result.to_csv("docs/v4-4103.csv", index=False)
        print(result.round(2).to_string(index=False))
