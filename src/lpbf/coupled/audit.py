"""Matched V4 errors, numerical acceptance checks and isolated scaling intervals."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from ..target_models import LIMITS, Setting, feature, thickness
from . import fine, scenario
from .experiments import read
from .results import check, paired_scores, summary, usable, value
from .study import signature

DIMS = ("depth_um", "width_um")
MODELS = [
    "raw30",
    "capillary",
    "coupled",
    "bounded",
    "long",
    "effective",
    "energy",
    "scaling",
]


def records(name):
    if name in ("fine", "effective"):
        module = fine if name == "fine" else scenario
        data = json.loads(Path(f"docs/v4-{name}.json").read_text())
        return check(data, signature(), module.jobs())
    return read(name)


def setting(row):
    return Setting(row.power_W, row.speed_m_s, row.beam_um)


def prediction_interval(table, target):
    """95% model-based interval for a new observation using only other settings."""
    rows = table[(table.campaign == "2022") & (table.metric == target.metric)]
    test = setting(target)
    train = {setting(r): r.measured for r in rows.itertuples() if setting(r) != test}
    if len(rows) != 7 or len(train) != (6 if target.campaign == "2022" else 7):
        raise ValueError("Missing or repeated training setting")
    optical = target.metric == "coupling_pct"
    ratios = np.array(
        [
            (thickness(y / 100) if optical else y) / feature(x, target.metric)
            for x, y in train.items()
        ]
    )
    n = len(ratios)
    delta = t.ppf(0.975, n - 1) * ratios.std(ddof=1) * np.sqrt(1 + 1 / n)
    interval = feature(test, target.metric) * (
        ratios.mean() + np.array([-delta, 0.0, delta])
    )
    if optical:
        interval = -100 * np.expm1(-interval)
    axes = np.array([(x.power_W, x.speed_m_s, x.beam_um) for x in train])
    q = np.array([test.power_W, test.speed_m_s, test.beam_um])
    return *interval, bool(np.any((q < axes.min(axis=0)) | (q > axes.max(axis=0))))


def replicate_sd():
    rows = json.loads(Path("docs/sections.json").read_text())["rows"]
    result = {
        (Setting(*r["inputs"]), key): r["meas_" + key.replace("_um", "_sd_um")]
        for key in DIMS
        for r in rows
    }
    for _, r in pd.read_csv("docs/v3-coupling.csv").iterrows():
        result[
            (Setting(r["Power (W)"], r["Speed (m/s)"], r["Beam (µm)"]), "coupling_pct")
        ] = r["SD (pp)"]
    if len(result) != 21:
        raise ValueError("Missing replicate statistics")
    return result


def predictions():
    table = paired_scores()
    groups = {
        group: {(r["case"], r["settings"]["step_us"]): r for r in records(group)}
        for group in ("bounded", "long", "effective")
    }
    sd = replicate_sd()
    for r in table.itertuples():
        idx = r.Index
        lo, point, hi, extrapolation = prediction_interval(table, r)
        if not np.isclose(r.scaling, point, rtol=1.0e-10):
            raise ValueError("Scaling predictions disagree")
        table.loc[idx, "scaling_low"] = lo
        table.loc[idx, "scaling_high"] = hi
        table.loc[idx, "outside_training_box"] = extrapolation
        if r.campaign == "2022":
            table.loc[idx, "repeat_sd"] = sd[setting(r), r.metric]
        for name, data in groups.items():
            a = data[r.setting, 0.2]
            if Setting(*a["inputs"]) != setting(r):
                raise ValueError("Unmatched experiment")
            table.loc[idx, name] = value(a, r.metric)
            table.loc[idx, name + "_status"] = a.get("error") or ", ".join(
                a["warnings"]
            )
            if r.metric == "coupling_pct" and usable(a):
                table.loc[idx, name + "_central"] = 100 * a["central_coupling"]
            if (r.setting, 0.1) in data:
                table.loc[idx, name + "_half"] = value(data[r.setting, 0.1], r.metric)
    return table


def score(table):
    totals = summary(table, MODELS)
    totals["target"] = totals.metric.map(LIMITS)
    totals["passes"] = (totals.matched == totals.expected) & (
        totals.mae < totals.target
    )
    return totals


def pair(case, quantity, a, b, limit):
    """Reject unresolved or domain-mismatched pairs before checking both axes."""
    row = {"case": case, "control": quantity, "limit_um": limit, "status": "unresolved"}
    if (
        not usable(a)
        or not usable(b)
        or a["settings"]["pad_um"] != b["settings"]["pad_um"]
    ):
        return row
    if a["case"] != case or b["case"] != case or a["inputs"] != b["inputs"]:
        raise ValueError("Crossed conditions")
    for key in DIMS:
        row[key] = abs(value(a, key) - value(b, key))
    row["coupling_pp"] = abs(a["coupling"] - b["coupling"]) * 100
    row["status"] = "pass" if max(row[k] for k in DIMS) < limit else "fail"
    return row


def gates():
    runs = records("fine")
    lengths = records("span")
    vapor = records("vapor")
    result = []
    for case in ("section2", "section3"):
        mesh = {
            (
                r["settings"]["h_um"],
                r["settings"]["step_us"],
                r["settings"].get("adaptive", False),
            ): r
            for r in runs
            if r["case"] == case
        }
        spans = {
            (r["settings"]["span_um"], r["settings"].get("window_um", 0)): r
            for r in lengths
            if r["case"] == case
        }
        gas = {r["settings"]["gas_limit"]: r for r in vapor if r["case"] == case}
        base = mesh[5, 0.1, False]
        for label, a, b, limit in [
            ("Mesh 5 → 4 µm", base, mesh[4, 0.1, False], 5),
            ("Time 0.1 → 0.05 µs at 5 µm", base, mesh[5, 0.05, False], 3),
            ("Adaptive at 5 µm", base, mesh[5, 0.1, True], 5),
            ("Scan 480 → 640 µm", spans[480, 0], spans[640, 0], 3),
            ("Window at 640 µm", spans[640, 0], spans[640, 240], 3),
            ("Gas 0.5 → 0.25 cells", gas[0.5], gas[0.25], 3),
        ]:
            result.append(pair(case, label, a, b, limit))
    return pd.DataFrame(result)


def sensitivity():
    rows = []
    for r in records("sensitivity"):
        opts = {
            k: v
            for k, v in r["settings"].items()
            if k not in ("pad_um", "angle_deg", "gas_limit", "sections")
        }
        key, x = next(iter(opts.items()), ("baseline", 0))
        rows.append(
            {
                "case": r["case"],
                "parameter": key,
                "value": x,
                **{k: value(r, k) for k in LIMITS},
                "hot_fraction": r.get("hot_skin_absorbed_fraction"),
                "status": r.get("error", "ok" if usable(r) else "boundary"),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    table = predictions()
    for name, data in [
        ("predictions", table),
        ("scores", score(table)),
        ("gates", gates()),
        ("effects", sensitivity()),
    ]:
        data.to_csv(f"docs/v4-{name}.csv", index=False)
    print(score(table).round(2).to_string(index=False))
    print(gates().round(2).to_string(index=False))
