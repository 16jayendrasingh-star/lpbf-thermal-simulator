"""Compare like-for-like V4 runs and held-setting predictions."""

from pathlib import Path

import numpy as np
import pandas as pd

from .sharp_scores import load
from .sharp_study import digest
from .target_models import METRICS, Observation, Setting, fit, predict
from .target_refinement import jobs as refinement_jobs
from .target_runs import jobs, signature
from .target_transfer import jobs as additional_jobs

MODELS = ("raw30", "raw45", "energy", "scaling")


def index_runs(records, expected):
    """Reject incomplete comparisons even when a failed run has a valid predecessor."""
    slots = {
        (name, opts["absorption"], opts["step_us"]): (x, opts)
        for name, x, opts in expected
    }
    runs = {}
    for row in records:
        opts = row["settings"]
        key = (row["case"], opts["absorption"], opts["step_us"])
        if key not in slots:
            raise ValueError("Unexpected case")
        x, wanted = slots[key]
        pad = opts["pad_um"]
        if (
            pad not in (60, 100, 140, 160)
            or row["inputs"] != x
            or opts != {**wanted, "pad_um": pad}
        ):
            raise ValueError("Incorrect solver settings")
        if key in runs and pad <= runs[key]["settings"]["pad_um"]:
            raise ValueError("Repeated or unordered case")
        runs[key] = row
    if runs.keys() != slots.keys():
        raise ValueError("Missing case")
    for (name, a, dt), r in runs.items():
        if "error" in r or "boundary_heating" in r["warnings"]:
            raise ValueError(f"Unresolved simulation at {name}, {a}, {dt}")
        if (
            dt == 0.1
            and runs[name, a, 0.2]["settings"]["pad_um"] != r["settings"]["pad_um"]
        ):
            raise ValueError("Different domains across time steps")
    return runs


def simulations():
    result = {}
    for filename, selected in [
        ("v4-target-runs.json", jobs),
        ("v4-target-transfer.json", additional_jobs),
        ("v4-target-refinement.json", refinement_jobs),
    ]:
        study = load(filename)
        if study["solver"] != digest() or study["driver"] != signature():
            raise ValueError(f"Regenerate {filename}")
        result.update(index_runs(study["runs"], selected()))
    for (name, a, dt), r in result.items():
        if (
            dt == 0.05
            and r["settings"]["pad_um"] != result[name, a, 0.1]["settings"]["pad_um"]
        ):
            raise ValueError("Different domains for quarter step")
    return result


def raw(row, metric):
    if metric == "coupling_pct":
        return 100 * row["coupling"]
    return row["interpolated"][metric]


def training_rows(group, runs, metric):
    original = group[group.campaign == "2022"]
    if len(original) != 7 or original.setting.nunique() != 7:
        raise ValueError("Expected seven original settings")
    training = {}
    for r in original.itertuples():
        training[r.setting] = Observation(
            Setting(r.power_W, r.speed_m_s, r.beam_um),
            r.measured,
            runs[r.setting, 0.30, 0.2],
            metric,
            r.campaign,
        )
    return training


def evaluate(df, runs):
    if set(df.metric) != set(METRICS) or df.duplicated(["setting", "metric"]).any():
        raise ValueError("Unknown or duplicate measurement")
    records = []
    for metric in METRICS:
        group = df[df.metric == metric]
        training = training_rows(group, runs, metric)
        for r in group.itertuples():
            point = Setting(r.power_W, r.speed_m_s, r.beam_um)
            train = [
                obs
                for key, obs in training.items()
                if key != r.setting or r.campaign != "2022"
            ]
            entry = {
                "campaign": r.campaign,
                "setting": r.setting,
                "metric": metric,
                "power_W": r.power_W,
                "speed_m_s": r.speed_m_s,
                "beam_um": r.beam_um,
                "measured": r.measured,
            }
            primary = r.campaign == "2022"
            paired = primary and metric != "coupling_pct"
            sim = runs[r.setting, 0.30, 0.2]
            if Setting(*sim["inputs"]) != point:
                raise ValueError("Mismatched measurement")
            entry["raw30"] = raw(sim, metric)
            if primary:
                entry["raw45"] = raw(runs[r.setting, 0.45, 0.2], metric)
            if paired:
                half = runs[r.setting, 0.30, 0.1]
                quarter = runs[r.setting, 0.30, 0.05]
                entry["raw30_quarter"] = raw(quarter, metric)
                entry["raw30_half"] = raw(half, metric)
                entry["raw45_half"] = raw(runs[r.setting, 0.45, 0.1], metric)
            for model, hybrid in (("energy", True), ("scaling", False)):
                coef = fit(train, metric, hybrid=hybrid, exclude=point)
                entry[model + "_scale"] = coef
                entry[model] = predict(coef, metric, point, sim if hybrid else None)
                if paired and hybrid:
                    entry[model + "_half"] = predict(coef, metric, point, half)
                    entry[model + "_quarter"] = predict(coef, metric, point, quarter)
            records.append(entry)
    return pd.DataFrame(records)


def scorecard(df):
    original = df[df.campaign == "2022"]
    summary = {}
    for model in MODELS:
        row = {}
        for metric in METRICS:
            rows = original[original.metric == metric]
            if (
                len(rows) != 7
                or rows.setting.nunique() != 7
                or not np.isfinite(rows[[model, "measured"]]).all().all()
            ):
                raise ValueError("Incomplete metric")
            row[metric] = (rows[model] - rows.measured).abs().mean()
            if metric == "coupling_pct" or model == "scaling":
                continue
            change = (rows[model + "_half"] - rows[model]).abs()
            if not np.isfinite(change).all():
                raise ValueError("Missing paired result")
            row["max_change_" + metric] = change.max()
            if metric == "width_um":
                row["change_49_um"] = change[rows.setting == "section2"].item()
        summary[model] = row
    return pd.DataFrame.from_dict(summary, orient="index")


def main():
    table = evaluate(pd.read_csv("docs/confined-scores.csv"), simulations())
    stats = scorecard(table)
    table.to_csv(Path("docs/v4-targets.csv"), index=False)
    print(stats.round(3).to_string())
    for name, group in table[table.campaign != "2022"].groupby("campaign"):
        errors = group[["raw30", "energy", "scaling"]].sub(group.measured, axis=0).abs()
        print(name, errors.groupby(group.metric).mean().round(3))


if __name__ == "__main__":
    main()
