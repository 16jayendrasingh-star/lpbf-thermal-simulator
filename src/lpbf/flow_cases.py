"""Common IN718 comparison jobs. Preserve failures and pair domain changes."""

import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .ray_study import save
from .section_study import dimensions
from .sharp import simulate
from .sharp_scores import load
from .sharp_study import digest


def conditions():
    original = load("confined.json")["runs"][:15]
    return {
        row["case"]: row["inputs"]
        for row in [
            *original,
            *(r["observed"] for r in load("in718-supplement.json")["rows"]),
        ]
    }


def reference(inputs, options):
    section = {}
    row = simulate(*inputs, section=section, integrated_beam=True, **options)
    return {
        **row,
        "interpolated": dimensions(
            section["peak_K"], section["air_cells"], section["h_um"]
        ),
    }


def fingerprint():
    root = Path(__file__).parent
    return sha256(
        digest().encode()
        + Path(__file__).read_bytes()
        + (root / "section_study.py").read_bytes()
    ).hexdigest()


def run(task):
    engine, key, case, inputs, options = task
    row = {"case": case, "inputs": inputs, "settings": options}
    signature = sha256((key + json.dumps(row, sort_keys=True)).encode()).hexdigest()
    folder = Path("results/flow-cases")
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (signature + ".json")
    if path.is_file():
        return json.loads(path.read_text())
    start = perf_counter()
    try:
        row.update(engine(inputs, options))
    except (ValueError, ArithmeticError) as error:
        row["error"] = str(error)
    row["seconds"] = perf_counter() - start
    save(path, row)
    print(
        case,
        options,
        row.get("interpolated"),
        row.get("coupling"),
        row.get("warnings", row.get("error")),
        flush=True,
    )
    return row


def evaluate(engine, key, jobs, workers=4):
    """All variants of a setting use the same final padding, even after a retry."""
    history = []
    with ProcessPoolExecutor(workers) as pool:
        for pad in (60.0, 100.0, 140.0, 160.0):
            if not jobs:
                break
            batch = list(
                pool.map(
                    run,
                    [
                        (engine, key, name, x, dict(opts, pad_um=pad))
                        for name, x, opts in jobs
                    ],
                )
            )
            history.extend(batch)
            flagged = {
                r["case"] for r in batch if "boundary_heating" in r.get("warnings", [])
            }
            jobs = [j for j in jobs if j[0] in flagged]
    return {"signature": key, "attempts": history}


def paired():
    for name, x in conditions().items():
        for step in (0.2, 0.1) if name.startswith("section") else (0.2,):
            yield name, x, {"h_um": 10.0, "step_us": step, "samples": 1}


def final_attempts(study):
    final = {}
    for r in study["attempts"]:
        options = {k: v for k, v in r["settings"].items() if k != "pad_um"}
        key = (r["case"], json.dumps(options, sort_keys=True))
        if key in final and r["settings"]["pad_um"] <= final[key]["settings"]["pad_um"]:
            raise ValueError("Duplicate or reordered domain")
        final[key] = r
    return list(final.values())


if __name__ == "__main__":
    save(
        Path("docs/v4-capillary.json"),
        evaluate(reference, fingerprint(), list(paired()), 3),
    )
