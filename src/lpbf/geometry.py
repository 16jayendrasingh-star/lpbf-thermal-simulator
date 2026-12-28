"""Separate comparisons for fusion sections and live transverse cavity traces."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .meltflow import simulate
from .stage3_study import IN718_SHA256


def predict(inputs):
    return simulate(
        *inputs, h_um=4.0, step_us=0.02, geometric=True, constrained=True, moving=True
    )


def section(case):
    inputs = [case[x] for x in ("power_W", "speed_m_s", "d4sigma_um")]
    result = {"inputs": inputs, "n": case["n_rep"]}
    for axis in ("width", "depth"):
        for suffix in ("", "_sd"):
            name = f"meas_{axis}{suffix}_um"
            result[name] = case[name]
    try:
        row, _ = predict(inputs)
    except (ValueError, ArithmeticError) as exc:
        return dict(result, error=str(exc))
    for axis in ("width", "depth"):
        result[axis + "_error_um"] = (
            row[f"fusion_{axis}_um"] - result[f"meas_{axis}_um"]
        )
    return {**result, **row}


def sections():
    data = json.loads(Path("docs/v2_stage3.json").read_text())["in718_amb2022"]
    if data["sha256"] != IN718_SHA256:
        raise ValueError("Unexpected microscopy source")
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(section, data["conditions"]))
    return {"source": data["source"], "observable": "fusion_section", "rows": rows}


def score_trace(t, depth, model_t, model_depth):
    """No lag optimization, clipping or extrapolation."""
    t, depth, model_t, model_depth = [
        np.asarray(x, float) for x in (t, depth, model_t, model_depth)
    ]
    for times, values in ((t, depth), (model_t, model_depth)):
        if (
            times.ndim != 1
            or times.shape != values.shape
            or len(times) < 2
            or not np.all(np.isfinite(times))
            or not np.all(np.isfinite(values))
            or np.any(values < 0)
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError("Invalid cavity trace")
    if t[0] < model_t[0] or t[-1] > model_t[-1]:
        raise ValueError("Trace outside simulation window")
    sampled = np.interp(t, model_t, model_depth)
    err = sampled - depth
    return {
        "frames": len(t),
        "mae_um": float(np.mean(abs(err))),
        "bias_um": float(err.mean()),
        "rmse_um": float(np.sqrt(np.mean(err**2))),
        "sampled_peak_error_um": float(sampled.max() - depth.max()),
    }


def traces(path):
    groups = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {
            "source",
            "track",
            "material",
            "surface",
            "observable",
            "power_W",
            "speed_m_s",
            "d4sigma_um",
            "time_us",
            "depth_um",
        }
        names = reader.fieldnames or []
        if not required.issubset(names) or len(names) != len(set(names)):
            raise ValueError("Missing or duplicate cavity CSV headers")
        for r in reader:
            if None in r or any(not (r[k] or "").strip() for k in required):
                raise ValueError(f"Malformed record at line {reader.line_num}")
            if (
                r["observable"] != "transverse_cavity_depth"
                or r["material"] != "IN718"
                or r["surface"] != "bare"
                or not r["source"].strip()
                or not r["track"].strip()
            ):
                raise ValueError("Expected sourced bare IN718 transverse cavity depth")
            key = (r["source"], r["track"])
            inputs = tuple(float(r[k]) for k in ("power_W", "speed_m_s", "d4sigma_um"))
            if not all(np.isfinite(x) and x > 0 for x in inputs):
                raise ValueError("Invalid laser settings")
            params, t, d = groups.setdefault(key, (inputs, [], []))
            if params != inputs:
                raise ValueError("Settings changed within track")
            t.append(float(r["time_us"]))
            d.append(float(r["depth_um"]))
    if not groups:
        raise ValueError("No tracks")
    for _, t, d in groups.values():
        if (
            len(t) < 2
            or not np.all(np.isfinite(t))
            or not np.all(np.diff(t) > 0)
            or not np.all(np.isfinite(d))
            or min(d) < 0
        ):
            raise ValueError("Invalid cavity trace")
    results = []
    cache = {}
    for (source, track), (inputs, t, d) in groups.items():
        if inputs not in cache:
            row, fields = predict(inputs)
            times = fields["time_s"] * 1e6
            # Laser samples are midpoints. Deformation is stored at step end.
            cache[inputs] = (
                row,
                times + 0.5 * (times[1] - times[0]),
                fields["history"][:, 0] * 1e6,
            )
        row, times, depth = cache[inputs]
        results.append(
            {
                "source": source,
                "track": track,
                "inputs": inputs,
                "warnings": row["warnings"],
                **score_trace(t, d, times, depth),
            }
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path)
    args = parser.parse_args()
    try:
        output = traces(args.traces) if args.traces else sections()
        print(json.dumps(output, indent=2, allow_nan=False))
    except (ValueError, ArithmeticError, OSError, csv.Error) as exc:
        parser.error(str(exc))
