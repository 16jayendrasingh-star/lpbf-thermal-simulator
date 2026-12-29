"""Local mesh and time checks for a single V4 flow calculation."""

from dataclasses import replace
from math import isclose

from .quality import DIMENSIONS, admissible, verify_flow, verify_output
from .simulation import FlowSettings, Scan, run

# The 4 µm solution is shared by both adjacent mesh pairs and the time pair.
LEVELS = {
    "coarse": (5.0, 0.1),
    "base": (4.0, 0.1),
    "fine": (3.5, 0.1),
    "half": (4.0, 0.05),
}
PAIRS = (
    ("mesh_5_to_4", "coarse", "base", 5.0),
    ("mesh_4_to_3p5", "base", "fine", 5.0),
    ("time_4", "base", "half", 3.0),
)


def assess(rows, planes=("interpolated", "midpoint")):
    """Require the prescribed ceilings and matching controls on all four runs.

    The original downstream plane remains primary. Report the fixed physical
    midpoint separately to distinguish motion of the section from grid error.
    """
    base_h, base_step = LEVELS["base"]
    common = None
    for label, (h, step) in LEVELS.items():
        row = rows[label]
        settings = FlowSettings(**row["settings"])
        if (settings.h_um, settings.step_us) != (h, step):
            raise ValueError("Unexpected resolution level")
        identity = (row["inputs"], replace(settings, h_um=base_h, step_us=base_step))
        if common is not None and common != identity:
            raise ValueError("Unmatched scan or flow settings")
        common = identity
        if not admissible(row):
            return []
        verify_flow(row)
        for plane in planes:
            verify_output(row[plane])
        if not isclose(row["ceiling_us"], step, rel_tol=1e-12):
            return []
    checks = []
    for plane in planes:
        for axis in DIMENSIONS:
            shifts = {}
            passed = True
            for name, left, right, limit in PAIRS:
                delta = abs(rows[left][plane][axis] - rows[right][plane][axis])
                shifts[name] = delta
                passed &= delta < limit
            checks.append(dict(plane=plane, metric=axis, **shifts, passed=passed))
    return checks


def checked_flow(scan: Scan, options: FlowSettings):
    """Return the 4 µm result with its controls and a local sensitivity screen."""
    if (options.h_um, options.step_us) != LEVELS["base"]:
        raise ValueError("Resolution checks require h_um=4 and step_us=0.1")
    controls = {}
    for name, (h, step) in LEVELS.items():
        setting = replace(options, h_um=h, step_us=step, sections=True)
        _, _, ceiling = setting.domain(scan)
        if not isclose(ceiling * 1e6, step, rel_tol=1e-12):
            raise ValueError("Stability ceiling would change the requested time pair")
        controls[name] = setting

    runs = {name: run(scan, setting) for name, setting in controls.items()}
    result = runs["base"].copy()
    result["resolution_runs"] = {k: v for k, v in runs.items() if k != "base"}
    result["base_runtime_s"] = result["runtime_s"]
    result["runtime_s"] = sum(r["runtime_s"] for r in runs.values())
    checks = []
    substrate_checks = []
    if all(r["status"] == "ok" for r in runs.values()):
        rows = {
            name: dict(r["diagnostics"], settings=r["settings"], inputs=r["scan"])
            for name, r in runs.items()
        }
        checks = assess(rows)
        if all("substrate" in row for row in rows.values()):
            substrate_checks = assess(rows, ("substrate",))
    result["substrate_checks"] = substrate_checks
    result["resolution_checks"] = checks
    if not checks or not all(c["passed"] for c in checks + substrate_checks):
        result["numerical_convergence"] = "sensitive" if checks else "unresolved"
        if result["status"] == "ok":
            result["status"] = "unresolved"
    else:
        result["numerical_convergence"] = "local_checks_passed"
    return result
