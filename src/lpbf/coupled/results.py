"""Validate V4 result bundles and compare matched experiments by setting."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..flow_cases import final_attempts, fingerprint, paired
from ..sharp_scores import load
from ..target_models import METRICS
from .study import comparison, controls, hatch, resolution, signature

JOBS = {
    "capillary": paired,
    "coupled": comparison,
    "controls": controls,
    "resolution": resolution,
    "hatch": hatch,
}


def check(study, key, jobs):
    """Enforce the prescribed retry sequence. Never fall back to failed predecessors."""
    if study["signature"] != key:
        raise ValueError("Stale V4 simulation")

    def slot(name, x, opts):
        return json.dumps([name, x, opts], sort_keys=True)

    pending = list(jobs)
    attempts = iter(study["attempts"])
    for pad in (60.0, 100.0, 140.0, 160.0):
        if not pending:
            break
        expected = Counter(slot(n, x, dict(o, pad_um=pad)) for n, x, o in pending)
        batch = [next(attempts, None) for _ in pending]
        if (
            None in batch
            or Counter(slot(r["case"], r["inputs"], r["settings"]) for r in batch)
            != expected
        ):
            raise ValueError("Missing or unpaired V4 settings")
        flagged = {
            r["case"] for r in batch if "boundary_heating" in r.get("warnings", [])
        }
        pending = [j for j in pending if j[0] in flagged]
    if next(attempts, None) is not None:
        raise ValueError("Unexpected V4 run")
    # A paired retry family may vary the physical inputs, e.g. beam diameter.
    # Preserve all distinct settings while keeping the same padding per family.
    keyed = [
        dict(r, case=json.dumps([r["case"], r["inputs"]])) for r in study["attempts"]
    ]
    return [
        dict(r, case=json.loads(r["case"])[0])
        for r in final_attempts({"attempts": keyed})
    ]


def runs(group):
    key = fingerprint() if group == "capillary" else signature()
    return check(load("v4-" + group + ".json"), key, JOBS[group]())


def usable(row):
    return "error" not in row and "boundary_heating" not in row["warnings"]


def value(row, metric, location="interpolated"):
    if not usable(row):
        return np.nan
    if metric == "coupling_pct":
        return row["coupling"] * 100
    return row[location][metric]


def paired_scores():
    table = pd.read_csv("docs/v4-targets.csv", dtype={"setting": str, "campaign": str})
    if (
        len(table) != 35
        or table.duplicated(["setting", "metric"]).any()
        or set(table.metric) != set(METRICS)
    ):
        raise ValueError("Incomplete reference table")
    data = {}
    for group in ("capillary", "coupled"):
        data[group] = {(r["case"], r["settings"]["step_us"]): r for r in runs(group)}
    rows = []
    for r in table.itertuples():
        row = {
            k: getattr(r, k)
            for k in (
                "campaign",
                "setting",
                "metric",
                "power_W",
                "speed_m_s",
                "beam_um",
                "measured",
                "raw30",
                "energy",
                "scaling",
            )
        }
        for group, items in data.items():
            s = items[r.setting, 0.2]
            if not np.allclose(
                s["inputs"], [r.power_W, r.speed_m_s, r.beam_um], atol=1e-10, rtol=0
            ):
                raise ValueError("Unmatched experimental condition")
            row[group] = value(s, r.metric)
            if (r.setting, 0.1) in items:
                row[group + "_half"] = value(items[r.setting, 0.1], r.metric)
        if usable(s):
            if r.metric == "coupling_pct":
                row["central_60_pct"] = 100 * s["central_coupling"]
            else:
                row["midpoint"] = value(s, r.metric, "midpoint")
        rows.append(row)
    return pd.DataFrame(rows)


def summary(table, models):
    """Include the support of every score. Unresolved simulations stay missing."""
    rows = []
    for (campaign, metric), group in table.groupby(["campaign", "metric"], sort=False):
        for model in models:
            residuals = group[model] - group.measured
            rows.append(
                {
                    "campaign": campaign,
                    "metric": metric,
                    "model": model,
                    "matched": int(residuals.count()),
                    "expected": len(group),
                    "mae": residuals.abs().mean(),
                    "bias": residuals.mean(),
                    "worst": residuals.abs().max(),
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    table = paired_scores()
    table.to_csv(Path("docs/v4-coupled.csv"), index=False)
    print(
        summary(table, ["raw30", "capillary", "coupled", "energy", "scaling"])
        .round(2)
        .to_string(index=False)
    )
