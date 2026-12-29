"""One further time halving for the two flagged substrate widths."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from math import isclose

import pandas as pd

from ..flow_cases import run
from ..quality import verify_flow, verify_output
from ..ray_study import save
from . import benchmark, flow, plate, substrate

OUTPUT = plate.OUTPUT.with_name("joint-plate-time.json")


def controls():
    runs = plate.checked_rows(benchmark.load(plate.OUTPUT))
    for case in ("section0", "section2"):
        yield runs[case, 4.0, 0.05]


def job(row):
    return row["case"], row["inputs"], dict(row["settings"], step_us=0.025)


def comparison(data):
    if data["signature"] != substrate.signature():
        raise ValueError("Stale temporal follow-up")
    rows = []
    for original, row in zip(controls(), data["attempts"], strict=True):
        case = original["case"]
        if (row["case"], row["inputs"], row["settings"]) != job(original):
            raise ValueError("Unexpected time setting")
        if "error" not in row:
            verify_flow(row)
            if not isclose(row["ceiling_us"], 0.025, rel_tol=1e-12):
                raise ValueError("Changed time ceiling")
        for key in ("interpolated", "midpoint", "substrate"):
            pair = []
            for r in (original, row):
                if "error" in r:
                    pair.append(r)
                else:
                    verify_output(r[key])
                    pair.append(dict(r, interpolated=r[key]))
            rows.append(flow.screen(case, key, *pair, 3))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        data = benchmark.load(OUTPUT)
    else:
        key = substrate.signature()
        tasks = [(substrate.engine, key, *job(r)) for r in controls()]
        with ProcessPoolExecutor(2) as pool:
            data = {"signature": key, "attempts": list(pool.map(run, tasks))}
    table = comparison(data)
    if not args.verify:
        save(OUTPUT, data)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
