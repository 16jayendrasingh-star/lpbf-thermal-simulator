"""V4 domain escalation with a retained record of each failed edge check."""

import json
from pathlib import Path

from .ray_study import save
from .sharp import simulate
from .sharp_study import digest


def resolve(inputs, *, start=None, historical_curvature=False, **settings):
    """Run at the specified padding, increasing clearance only on boundary alarms."""
    options = {"h_um": 10.0, "step_us": 0.2, "samples": 1, "pad_um": 60.0, **settings}
    attempts = []
    while True:
        if start is not None:
            if start["inputs"] != list(inputs) or start["settings"] != options:
                raise ValueError("Previously recorded case has different inputs")
            row = start
            start = None
        else:
            row = {
                **simulate(
                    *inputs, historical_curvature=historical_curvature, **options
                ),
                "inputs": list(inputs),
                "settings": options.copy(),
            }
        attempts.append(row)
        if "boundary_heating" not in row["warnings"]:
            return {"passed": True, "attempts": attempts}
        if options["pad_um"] >= 160:
            return {"passed": False, "attempts": attempts}
        options["pad_um"] = min(options["pad_um"] + 40, 160)


if __name__ == "__main__":
    original = json.loads(Path("docs/confined.json").read_text())
    if original["sha256"] != digest():
        raise ValueError("Regenerate the constrained-interface study first")
    output = {}
    for case in original["runs"][:15]:
        output[case["case"]] = resolve(
            case["inputs"], start=case, historical_curvature=True, **case["settings"]
        )
    save(Path("docs/clearance.json"), output)
