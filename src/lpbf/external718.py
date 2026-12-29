"""Disjoint IN718 stress tests. Never distribute source observations or inputs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .ray_study import save
from .sharp_study import digest
from .target_models import Setting, fit, predict
from .target_runs import run, signature
from .target_scores import simulations, training_rows
from .ti64_study import REG_CSV, REG_SHA256

PROTOCOL = Path("docs/v4-external-protocol.md")
FORECAST = Path("docs/v4-external-forecast.json")
METRICS = {"width_um": "width of melt pool", "depth_um": "depth of meltpool"}


def settings(path=REG_CSV):
    if sha256(path.read_bytes()).hexdigest() != REG_SHA256:
        raise ValueError("Wrong MeltpoolNet source")
    df = pd.read_csv(
        path,
        usecols=[
            "Material",
            "Process",
            "Sub-process",
            "Power",
            "Velocity",
            "beam D",
            "layer thickness",
            "paper ID",
        ],
    )
    chosen = df[
        (df.Material == "IN718")
        & (df.Process == "PBF")
        & (df["Sub-process"] == "SLM")
        & df["layer thickness"].isna()
        & df["beam D"].between(40, 150)
    ]
    if (
        chosen["paper ID"].value_counts().to_dict() != {"38": 11, "Runbo data": 38}
        or chosen.duplicated(["Power", "Velocity", "beam D"]).any()
    ):
        raise ValueError("Unexpected external cohort")
    return {
        str(i): (r["paper ID"], [r.Power, r.Velocity / 1000, r["beam D"]])
        for i, r in chosen.iterrows()
    }


def simulate(job):
    key, (_, inputs) = job
    attempts = []
    for pad in (60, 100, 140, 160):
        options = {
            "step_us": 0.2,
            "h_um": 10.0,
            "integrated_beam": True,
            "absorption": 0.30,
            "samples": 1,
            "pad_um": pad,
        }
        row = run(("external" + key, inputs, options))
        attempts.append(
            {
                "pad_um": pad,
                "error": row.get("error"),
                "warnings": row.get("warnings", []),
            }
        )
        if "boundary_heating" not in row.get("warnings", []):
            break
    return row, attempts


def provenance():
    root = Path(__file__).parent
    return {
        "source": REG_SHA256,
        "solver": digest(),
        "driver": signature(),
        "protocol": sha256(PROTOCOL.read_bytes()).hexdigest(),
        "predictors": sha256(
            b"".join(
                (root / f).read_bytes()
                for f in ("target_models.py", "target_scores.py", "external718.py")
            )
        ).hexdigest(),
        "training": sha256(
            Path("docs/confined-scores.csv").read_bytes()
            + json.dumps(
                [
                    {k: v for k, v in row.items() if k != "seconds"}
                    for row in json.loads(Path("docs/v4-target-runs.json").read_text())[
                        "runs"
                    ]
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest(),
    }


def forecast(workers):
    cohort = settings()
    with ProcessPoolExecutor(workers) as pool:
        computed = list(pool.map(simulate, cohort.items()))
    archive = simulations()
    df = pd.read_csv("docs/confined-scores.csv")
    train = {
        metric: list(training_rows(df[df.metric == metric], archive, metric).values())
        for metric in METRICS
    }
    rows = {}
    for (key, (group, x)), (r, attempts) in zip(cohort.items(), computed, strict=True):
        setting = Setting(*x)
        supported = 245 <= x[0] <= 325 and 0.8 <= x[1] <= 1.2 and 49 <= x[2] <= 82
        record = {"group": group, "inside": supported, "attempts": attempts}
        ok = "error" not in r and "boundary_heating" not in r["warnings"]
        for metric, samples in train.items():
            fold = [s for s in samples if s.setting != setting]
            baseline = fit(fold, metric, hybrid=False, exclude=setting)
            output = {"scaling": predict(baseline, metric, setting)}
            if ok:
                factor = fit(fold, metric, hybrid=True, exclude=setting)
                output.update(
                    raw=r["interpolated"][metric],
                    energy=predict(factor, metric, setting, r),
                )
            record[metric] = output
        rows[key] = record
    save(FORECAST, {"provenance": provenance(), "predictions": rows})


def summarize(rows, values):
    results = []
    for group in sorted({r["group"] for r in rows.values()}):
        for subset in ("all", "inside"):
            selected = {
                i: r
                for i, r in rows.items()
                if r["group"] == group and (subset == "all" or r["inside"])
            }
            for metric, col in METRICS.items():
                actual = {
                    i: float(values.loc[int(i), col])
                    for i in selected
                    if pd.notna(values.loc[int(i), col])
                }
                if any(not np.isfinite(v) or v < 0 for v in actual.values()):
                    raise ValueError("Invalid observation")
                matched = [i for i in actual if "raw" in selected[i][metric]]
                output = {
                    "group": group,
                    "subset": subset,
                    "metric": metric,
                    "settings": len(selected),
                    "missing": len(selected) - len(actual),
                    "failed_with_measurement": len(actual) - len(matched),
                    "matched": len(matched),
                }
                for m in ("raw", "energy", "scaling"):
                    if matched:
                        err = np.array(
                            [selected[i][metric][m] - actual[i] for i in matched]
                        )
                        output[m] = {
                            "mae_um": float(abs(err).mean()),
                            "bias_um": float(err.mean()),
                        }
                results.append(output)
    return results


def score():
    saved = json.loads(FORECAST.read_text())
    cohort = settings()
    if saved["provenance"] != provenance() or list(cohort) != list(
        saved["predictions"]
    ):
        raise ValueError("Inputs or model changed since forecast")
    # First access to the response columns in this pipeline.
    data = pd.read_csv(REG_CSV, usecols=list(METRICS.values()))
    summary = summarize(saved["predictions"], data)
    save(
        Path("docs/v4-external.json"),
        {
            "forecast_sha256": sha256(FORECAST.read_bytes()).hexdigest(),
            "summary": summary,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["solve", "forecast", "score"])
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    if args.stage == "solve":
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(simulate, settings().items()))
    elif args.stage == "forecast":
        forecast(args.workers)
    else:
        score()
