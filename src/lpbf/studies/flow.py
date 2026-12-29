"""Run paired numerical checks and measurement comparisons, keeping every attempt."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pandas as pd

from ..coupled.audit import pair
from ..coupled.results import check
from ..flow.solver import FlowSettings, Scan, solve
from ..flow_cases import conditions, evaluate
from ..quality import admissible, verify_flow
from ..ray_study import save
from ..study_keys import archive_key


def signature():
    root = Path(__file__).parents[1]
    sources = [
        *sorted((root / "flow").glob("*.py")),
        *(
            root / (f + ".py")
            for f in (
                "material",
                "confined",
                "section_study",
                "track3d",
                "optics3d",
                "flow_cases",
                "coupled/mesh",
                "coupled/light",
                "coupled/gas",
                "coupled/material",
                "coupled/diagnostics",
            )
        ),
        Path("configs/in718.json"),
        Path("configs/ti64.json"),
        Path("uv.lock"),
    ]
    digest = sha256()
    for path in sources:
        digest.update(sha256(path.read_bytes()).digest())
    current = digest.hexdigest()
    return archive_key(current)


def run(inputs, options):
    return solve(Scan(*inputs), FlowSettings(**options))


# Each pair changes exactly one numerical control. All other settings are shared.
CHECKS = (
    ("Mesh 5 → 4 µm", 5, "base", "mesh"),
    ("Time 0.1 → 0.05 µs at 5 µm", 3, "base", "time"),
    ("Adaptive at 5 µm", 5, "base", "adaptive"),
    ("Scan 480 → 640 µm", 3, "span", "long"),
    ("Window at 640 µm", 3, "long", "window"),
    ("Gas 0.5 → 0.25 cells", 3, "gas", "substep"),
)
FINE = {"h_um": 5.0, "step_us": 0.1}
TESTS = {
    "mesh": dict(FINE, h_um=4.0),
    "time": dict(FINE, step_us=0.05),
    "base": FINE,
    "adaptive": dict(FINE, adaptive=True),
    "long": {"span_um": 640.0},
    "window": {"span_um": 640.0, "window_um": 240.0},
    "span": {"span_um": 480.0},
    "gas": {"gas_limit": 0.5},
    "substep": {"gas_limit": 0.25},
}


def jobs(group, model):
    points = conditions()
    opts = dict(model, sections=True)
    if group == "checks":
        for settings in TESTS.values():
            for name in ("section2", "section3"):
                yield name, points[name], opts | settings
    elif group == "time4":
        for index in range(7):
            name = f"section{index}"
            for step in (0.1, 0.05):
                yield name, points[name], dict(opts, h_um=4.0, step_us=step)
    elif group == "finest":
        for index in (5, 0, 1, 2, 3, 4, 6):
            name = f"section{index}"
            if index == 5:
                yield name, points[name], dict(opts, h_um=4.0, step_us=0.05)
            yield name, points[name], dict(opts, h_um=3.5, step_us=0.1)
    elif group == "resolution":
        # Run the remaining time failure first. Pair all retries by condition.
        for index in (5, 0, 1, 2, 3, 4, 6):
            name = f"section{index}"
            if index == 5:
                yield name, points[name], dict(opts, h_um=5.0, step_us=0.025)
                yield name, points[name], opts | TESTS["time"]
            for kind in ("mesh", "base"):
                yield name, points[name], opts | TESTS[kind]
    elif group == "fine":
        # The same mesh, two actual step ceilings and downstream plane on all seven.
        for index in (0, 6, 2, 3, 1, 4, 5):
            name = f"section{index}"
            for kind in ("time", "base"):
                yield name, points[name], opts | TESTS[kind]
    elif group == "rays":
        for step in (0.0125, 0.025, 0.05, 0.1, 0.2):
            for name in ("section0", "section2"):
                yield (
                    name,
                    points[name],
                    dict(opts, angle_deg=0.0, step_us=step, samples=4),
                )
    elif group in ("refinement", "time"):
        steps = (0.05, 0.025, 0.0125) if group == "time" else (0.2, 0.1, 0.05)
        for index in range(7):
            name = f"section{index}"
            for step in steps:
                yield name, points[name], dict(opts, angle_deg=0.0, step_us=step)
            if group == "refinement" and index in (2, 3):
                for limit in (0.5, 0.25, 0.125, 0.1):
                    yield name, points[name], dict(opts, gas_limit=limit)
    elif group == "compare":
        for name, inputs in points.items():
            optical = name[0].isdigit()
            for step in [0.2, 0.1] if name.startswith("section") else [0.2]:
                yield (
                    name,
                    inputs,
                    dict(opts, angle_deg=8.0 if optical else 0.0, step_us=step),
                )
    else:
        raise ValueError("Unknown study group")


# The only solver difference between these revisions is the validated
# minimum spacing. No calculation on the earlier grid changed operators.
MESH_4 = "64a626433543a59498e80cf8c70cb0da8227a028620fc86f3f111cde1ff14ff6"
MESH_35 = "c835ed35f68c1ad0785de468242880d1a00a222c82621129f53f2f3632eb378b"


def validate(study, group, model, *, archived_key=None):
    if study["model"] != asdict(FlowSettings(**model)):
        raise ValueError("Model defaults changed")
    key = archived_key or signature()
    if (
        key == MESH_35
        and study["signature"] == MESH_4
        and all(r["settings"].get("h_um", 10) >= 4 for r in study["attempts"])
    ):
        key = MESH_4
    rows = check(study, key, jobs(group, model))
    for r in study["attempts"]:
        if "error" not in r:
            verify_flow(r)
    return rows


def screen(name, label, a, b, limit):
    if not admissible(a) or not admissible(b):
        return {
            "case": name,
            "control": label,
            "limit_um": limit,
            "status": "unresolved",
        }
    return pair(name, label, a, b, limit)


def checks(study, model):
    return numerical_checks(validate(study, "checks", model), model)


def numerical_checks(rows, model):
    results = []
    for name in ("section2", "section3"):
        runs = {}
        for kind, opts in TESTS.items():
            expected = dict(model, sections=True) | opts
            (runs[kind],) = [
                r
                for r in rows
                if r["case"] == name
                and r["settings"] == dict(expected, pad_um=r["settings"]["pad_um"])
            ]
        for label, limit, a, b in CHECKS:
            results.append(screen(name, label, runs[a], runs[b], limit))
    return pd.DataFrame(results)


def campaign(group, model, workers, path):
    key = signature()
    record = evaluate(run, key, list(jobs(group, model)), workers)
    record["model"] = asdict(FlowSettings(**model))
    validate(record, group, model)
    save(path, record)
    if group == "checks":
        df = checks(record, model)
        df.to_csv(path.with_suffix(".csv"), index=False)
        print(df.round(3).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "group",
        choices=[
            "checks",
            "compare",
            "refinement",
            "time",
            "rays",
            "fine",
            "resolution",
            "finest",
            "time4",
        ],
    )
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    p.add_argument("--model", type=Path, default=Path("configs/flow.json"))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.model != Path("configs/flow.json") and not args.output:
        p.error("Specify --output for a custom model to preserve the control study")
    path = args.output or Path(f"docs/flow-{args.group}.json")
    campaign(args.group, json.loads(args.model.read_text()), args.workers, path)


if __name__ == "__main__":
    main()
