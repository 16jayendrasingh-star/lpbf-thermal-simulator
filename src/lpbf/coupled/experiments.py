"""Bounded gas transport, mesh, scan length, hatch and material experiments."""

import argparse
from pathlib import Path

from ..flow_cases import conditions, evaluate
from ..ray_study import save
from .results import check
from .study import comparison, engine, signature


def variants(group, name):
    if group == "refine":
        for h in (5.0, 20 / 3, 8.0, 10.0):
            yield {"h_um": h, "step_us": 0.1}
        for step in (0.05, 0.025):
            yield {"h_um": 10.0, "step_us": step}
        yield {"h_um": 8.0, "step_us": 0.1, "adaptive": True}
    if group == "span":
        for size in (640.0, 480.0, 320.0, 160.0):
            yield {"span_um": size}
            if size >= 480:
                yield {"span_um": size, "window_um": 240.0}
    if group == "vapor":
        for limit in (0.0, 1.0, 0.5, 0.25):
            yield {"gas_limit": limit}
    if group == "sensitivity":
        yield {}
        for key, values in {
            "liquid_k": (0.8, 1.2),
            "viscosity_scale": (0.75, 1.25),
            "tension_scale": (0.75, 1.25),
            "capture_slope": (-0.000025, 0.000025),
            "liquid_absorption": (0.30, 0.38),
            "gas_layer_um": (200.0, 400.0),
        }.items():
            for x in values:
                yield {key: x}
    if group == "layers":
        for tracks, dwell, hatch in [
            (1, 40.0, 90.0),
            (2, 40.0, 90.0),
            (2, 200.0, 90.0),
            (2, 40.0, 140.0),
            (3, 40.0, 90.0),
        ]:
            yield {"tracks": tracks, "dwell_us": dwell, "hatch_um": hatch}


def jobs(group):
    if group in ("bounded", "long"):
        for name, x, opts in comparison():
            yield (
                name,
                x,
                dict(
                    opts,
                    gas_limit=0.5,
                    sections=True,
                    span_um=320.0 if group == "long" else 160.0,
                ),
            )
        return
    names = ["section2", "section3", "0"]
    if group == "layers":
        names = ["section3"]
    if group == "refine":
        names = names[:2]
    inputs = conditions()
    for name in names:
        for opts in variants(group, name):
            yield (
                name,
                inputs[name],
                {
                    "gas_limit": 0.5,
                    "sections": True,
                    "angle_deg": 8.0 if name == "0" else 0.0,
                }
                | opts,
            )


def read(group):
    import json

    return check(
        json.loads(Path(f"docs/v4-{group}.json").read_text()), signature(), jobs(group)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "groups",
        nargs="+",
        choices=["bounded", "long", "span", "vapor", "sensitivity", "layers", "refine"],
    )
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    for group in args.groups:
        batch = list(jobs(group))
        record = evaluate(engine, signature(), batch, args.workers)
        check(record, signature(), batch)
        save(Path(f"docs/v4-{group}.json"), record)
