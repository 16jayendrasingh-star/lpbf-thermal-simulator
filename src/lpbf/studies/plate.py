"""Repeat the substrate projection for the full 7 × 4 resolution matrix."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from ..flow_cases import conditions, run
from ..ray_study import save
from ..resolution import LEVELS, assess
from . import benchmark, stability, substrate

OUTPUT = Path("docs/joint-plate.json")


def jobs():
    base = dict(benchmark.load(stability.MODEL), sections=True, pad_um=60.0)
    points = conditions()
    for h, step in sorted(LEVELS.values(), key=lambda level: level[0] ** 3 * level[1]):
        for index in range(7):
            case = f"section{index}"
            yield case, points[case], dict(base, h_um=h, step_us=step)


def checked_rows(data):
    """Require the same original section geometry and controls on every rerun."""
    if data["signature"] != substrate.signature():
        raise ValueError("Stale plate study")
    reference = stability.resolution_runs()
    pilot = substrate.validate(benchmark.load(substrate.OUTPUT))
    observed = {(r["case"], r["settings"]["h_um"]): r for r in pilot}
    records = {}
    for job, row in zip(jobs(), data["attempts"], strict=True):
        case, _, settings = job
        if (row["case"], row["inputs"], row["settings"]) != job:
            raise ValueError("Unexpected plate setting")
        h, step = settings["h_um"], settings["step_us"]
        original = reference[case, h, step]
        if "error" not in row:
            for field in ("inputs", "settings", "interpolated", "midpoint", "warnings"):
                if row[field] != original[field]:
                    raise ValueError(f"Changed original {field}")
            if (
                step == 0.1
                and (case, h) in observed
                and observed[case, h]["substrate"] != row["substrate"]
            ):
                raise ValueError("Pilot result changed")
        records[case, h, step] = row
    return records


def comparison(data):
    records = checked_rows(data)
    predictions = stability.predictions()
    rows = []
    for target in predictions.itertuples():
        if target.campaign != "2022" or target.metric == "coupling_pct":
            continue
        runs = {
            key: records[target.setting, h, step] for key, (h, step) in LEVELS.items()
        }
        checks = assess(runs, ("substrate",))
        row = {
            "case": target.setting,
            "metric": target.metric,
            "measured": target.measured,
        }
        if checks:
            (check,) = (c for c in checks if c["metric"] == target.metric)
            row.update({k: r["substrate"][target.metric] for k, r in runs.items()})
            row.update(check, status="pass" if check["passed"] else "fail")
            del row["passed"]
        else:
            row["status"] = "unresolved"
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument(
        "--verify", action="store_true", help="Replay saved results only"
    )
    args = parser.parse_args()
    if args.verify:
        table = comparison(benchmark.load(OUTPUT))
        pd.testing.assert_frame_equal(
            table,
            pd.read_csv(OUTPUT.with_suffix(".csv")),
            rtol=0,
            atol=1e-6,
            check_dtype=False,
        )
        print(table.groupby(["metric", "status"]).size().to_string())
        return
    key = substrate.signature()
    tasks = [(substrate.engine, key, *job) for job in jobs()]
    with ProcessPoolExecutor(args.workers) as pool:
        data = {"signature": key, "attempts": list(pool.map(run, tasks))}
    table = comparison(data)
    save(OUTPUT, data)
    table.to_csv(OUTPUT.with_suffix(".csv"), index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
