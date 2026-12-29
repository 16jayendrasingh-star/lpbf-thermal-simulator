"""Reproducible single-track, discretization and hatch studies for V4."""

import argparse
from hashlib import sha256
from pathlib import Path

from ..flow_cases import conditions, evaluate, fingerprint, paired
from ..ray_study import save
from .solver import simulate


def signature():
    root = Path(__file__).parent
    key = sha256(fingerprint().encode())
    for name in ("study", "material", "gas", "light", "mesh", "diagnostics", "solver"):
        key.update((root / (name + ".py")).read_bytes())
    return key.hexdigest()


def engine(inputs, options):
    return simulate(*inputs, **({"gas_limit": 0.0} | options))


def comparison():
    for name, x, options in paired():
        # Only the 2022 coupling experiment specifies an 8 degree tilt.
        optical = name[0].isdigit()
        yield name, x, dict(options, samples=2, angle_deg=8.0 if optical else 0.0)


def resolution():
    for name in ("section2", "section3", "0"):
        x = conditions()[name]
        angle = 8.0 if name == "0" else 0.0
        for h, step in (
            (12.0, 0.1),
            (10.0, 0.2),
            (10.0, 0.1),
            (10.0, 0.05),
            (10.0, 0.025),
            (8.0, 0.1),
            (20 / 3, 0.1),
        ):
            yield (
                name,
                x,
                {"h_um": h, "step_us": step, "angle_deg": angle, "samples": 2},
            )
        for n in (1, 3, 4):
            yield (
                name,
                x,
                {"h_um": 10.0, "step_us": 0.2, "angle_deg": angle, "samples": n},
            )


def controls():
    for name in ("section2", "section3", "0"):
        x = conditions()[name]
        standard = {
            "h_um": 10.0,
            "step_us": 0.2,
            "angle_deg": 8.0 if name == "0" else 0.0,
            "samples": 2,
        }
        for opts in (
            {},
            {"vapor_feedback": False},
            {"liquid_absorption": 0.385},
            {"solid_absorption": 0.30, "liquid_absorption": 0.30},
            {"span_um": 320.0},
            {"cool_us": 100.0},
            {"adaptive": True},
            {"local_flow": False},
        ):
            yield name, x, standard | opts
        if name == "0":
            for a in (0.0, -8.0):
                yield name, x, standard | {"angle_deg": a}


def hatch():
    x = conditions()["section3"]
    for tracks, hatch_um, dwell_us in (
        (1, 90.0, 40.0),
        (2, 90.0, 40.0),
        (2, 90.0, 200.0),
        (2, 140.0, 40.0),
        (3, 90.0, 40.0),
    ):
        yield (
            "section3",
            x,
            {"tracks": tracks, "hatch_um": hatch_um, "dwell_us": dwell_us},
        )


def main():
    groups = {
        "coupled": comparison,
        "resolution": resolution,
        "controls": controls,
        "hatch": hatch,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=groups)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    args = parser.parse_args()
    jobs = list(groups[args.group]())
    study = evaluate(engine, signature(), jobs, args.workers)
    save(Path(f"docs/v4-{args.group}.json"), study)


if __name__ == "__main__":
    main()
