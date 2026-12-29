"""Supplemental evaluation only. Use the same digest-pinned workbook as V1."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path

from openpyxl import load_workbook

from . import supplement
from .geometry import predict
from .ray_study import save
from .sharp_study import digest, run


def measured(path):
    supplement.extract(path)
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = [
            {
                "case": f"s{i}",
                "machine": r[1],
                "inputs": [r[3], r[4] / 1000, r[2]],
                "n": r[5],
                "width_um": r[9],
                "depth_um": r[14],
                "width_U_um": r[13],
                "depth_U_um": r[18],
            }
            for i, r in enumerate(wb["Summary"].values, 1)
            if r[0] == "IN718"
        ]
    finally:
        wb.close()
    if len(rows) != 6 or sum(r["n"] for r in rows) != 60:
        raise ValueError("Unexpected supplemental subset")
    return rows


def evaluate(row):
    job = (
        row["case"],
        row["inputs"],
        {"h_um": 10.0, "pad_um": 60.0, "step_us": 0.2, "samples": 1},
    )
    result = run(job)
    try:
        previous = predict(row["inputs"])[0]
    except (ArithmeticError, ValueError) as exc:
        previous = {"error": str(exc)}
    return {"observed": row, "confined": result, "v3": previous}


if __name__ == "__main__":
    observations = measured(Path("data/raw/Master_TrackList_Measurements.xlsx"))
    folder = Path("results/transfer") / digest()
    folder.mkdir(exist_ok=True, parents=True)
    results = {}
    with ProcessPoolExecutor(2) as pool:
        tasks = {}
        for row in observations:
            key = sha256(
                (json.dumps(row) + Path(__file__).read_text()).encode()
            ).hexdigest()
            path = folder / (key + ".json")
            if path.exists():
                results[row["case"]] = json.loads(path.read_text())
            else:
                tasks[pool.submit(evaluate, row)] = path
        for f in as_completed(tasks):
            record = f.result()
            case = record["observed"]["case"]
            results[case] = record
            save(tasks[f], record)
            print(case, record["confined"].get("error", "completed"), flush=True)
    save(
        Path("docs/in718-supplement.json"),
        {
            "dataset": "10.18434/mds2-2923",
            "sha256": supplement.DIGEST,
            "solver": digest(),
            "rows": [results[o["case"]] for o in observations],
        },
    )
