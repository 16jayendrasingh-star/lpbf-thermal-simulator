"""Compare the fixed vapor stencil with the archived emitting-cell mask."""

import argparse
from pathlib import Path

import pandas as pd

from ..quality import admissible
from ..resolution import LEVELS, assess
from . import benchmark, flow, window

MODEL = Path("configs/flow-joint.json")
ROOT = Path("docs")


def candidate(group):
    data = benchmark.load(ROOT / f"joint-{group}.json")
    return flow.validate(data, group, benchmark.load(MODEL))


def centered_checks():
    """Match the final full-domain padding, never the first attempted one."""
    full = candidate("checks")
    centered = window.validate(benchmark.load(window.OUTPUT))
    rows = []
    for ref in full:
        controls = ref["settings"]
        if controls.get("span_um") != 640.0 or controls.get("window_um"):
            continue
        expected = dict(controls, window_um=240.0)
        (match,) = (
            r
            for r in centered
            if r["case"] == ref["case"] and r["settings"] == expected
        )
        rows.append(
            flow.screen(ref["case"], "Centered window at 640 µm", ref, match, 3)
        )
    if len(rows) != 2:
        raise ValueError("Missing full-domain controls")
    return pd.DataFrame(rows)


def mesh_checks():
    """Diagnose coarse-grid effects at identical step ceilings and padding."""
    coarse = {
        (r["case"], r["settings"].get("step_us")): r
        for r in candidate("refinement")
        if "step_us" in r["settings"]
    }
    rows = []
    for fine in candidate("fine"):
        name = fine["case"]
        step = fine["settings"]["step_us"]
        base = coarse[name, step]
        rows.append(flow.screen(name, f"Mesh 10 → 5 µm at {step} µs", base, fine, 5))
    return pd.DataFrame(rows)


def resolution_runs():
    """Ensure repeated controls reproduce before combining study groups."""
    runs = {}
    for group in ("resolution", "finest", "time4"):
        for row in candidate(group):
            settings = row["settings"]
            key = row["case"], settings["h_um"], settings["step_us"]
            prior = runs.setdefault(key, row)
            for field in (
                "inputs",
                "settings",
                "warnings",
                "error",
                "interpolated",
                "midpoint",
            ):
                if prior.get(field) != row.get(field):
                    raise ValueError(f"Changed repeated control {key}: {field}")
    return runs


def local_checks():
    """Replay the CLI resolution protocol without needing a new simulation."""
    runs = resolution_runs()
    rows = []
    for case in sorted({key[0] for key in runs}):
        controls = {name: runs[case, h, step] for name, (h, step) in LEVELS.items()}
        checks = assess(controls)
        if not checks:
            rows.append({"case": case, "status": "unresolved"})
        for check in checks:
            status = "pass" if check.pop("passed") else "fail"
            rows.append(dict(case=case, status=status, **check))
    return pd.DataFrame(rows)


def resolution_checks():
    """Hold the time ceiling fixed for mesh pairs and spacing fixed for time pairs."""
    runs = resolution_runs()
    rows = []
    cases = sorted({key[0] for key in runs})
    for name in cases:
        for coarse, fine in ((5, 4), (4, 3.5)):
            a, b = runs[name, coarse, 0.1], runs[name, fine, 0.1]
            rows.append(flow.screen(name, f"Mesh {coarse} → {fine} µm", a, b, 5))
    for h, first, names in ((5, 0.05, ["section5"]), (4, 0.1, cases)):
        label = f"Time {first} → {first / 2} µs at {h} µm"
        for case in names:
            rows.append(
                flow.screen(
                    case, label, runs[case, h, first], runs[case, h, first / 2], 3
                )
            )
    return pd.DataFrame(rows)


def screens():
    comparison = []
    for name, loader, config in (
        ("mask", benchmark.records, Path("configs/flow.json")),
        ("joint", candidate, MODEL),
    ):
        primary = flow.numerical_checks(loader("checks"), benchmark.load(config))
        extra = benchmark.refinement_checks(loader("refinement"))
        comparison.extend(
            [
                primary.assign(source=name, group="original"),
                extra.assign(source=name, group="followup"),
            ]
        )
    for group in ("time", "rays", "fine"):
        fine = benchmark.refinement_checks(candidate(group))
        comparison.append(fine.assign(source="joint", group=group))
    comparison.append(resolution_checks().assign(source="joint", group="resolution"))
    comparison.append(mesh_checks().assign(source="joint", group="coarse_mesh"))
    comparison.append(centered_checks().assign(source="joint", group="centered"))
    return pd.concat(comparison, ignore_index=True)


def predictions():
    table = benchmark.matched_flow(joint=candidate("compare"))
    table = table.drop(columns="flow_before").rename(columns={"flow_after": "mask"})
    for group, h, step, label in (
        ("fine", 5, 0.1, "fine_base"),
        ("fine", 5, 0.05, "fine_half"),
        ("resolution", 4, 0.1, "mesh_4um"),
        ("finest", 3.5, 0.1, "mesh_3p5um"),
        ("time4", 4, 0.05, "mesh_4um_half"),
    ):
        table[label] = float("nan")
        rows = {
            r["case"]: r
            for r in candidate(group)
            if r["settings"]["step_us"] == step and r["settings"]["h_um"] == h
        }
        if len(rows) != 7:
            raise ValueError("Missing fine-grid condition")
        for target in table.itertuples():
            if target.setting not in rows:
                continue
            r = rows[target.setting]
            if r["inputs"] != [target.power_W, target.speed_m_s, target.beam_um]:
                raise ValueError("Mismatched fine simulation")
            if admissible(r):
                table.loc[target.Index, label] = r["interpolated"][target.metric]
    return table


def errors(table):
    for (campaign, metric), frame in table.groupby(["campaign", "metric"]):
        models = ["mask", "joint"]
        if campaign == "2022" and metric != "coupling_pct":
            models.extend(
                ["fine_base", "fine_half", "mesh_4um", "mesh_3p5um", "mesh_4um_half"]
            )
        matched = frame.dropna(subset=models)
        yield {
            "campaign": campaign,
            "metric": metric,
            "total": len(frame),
            "paired": len(matched),
            **{
                label: (matched[label] - matched.measured).abs().mean()
                for label in models
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Refresh derived tables after reviewing changes",
    )
    args = parser.parse_args()
    results = screens()
    matched = predictions()
    local = local_checks()
    for name, table in (
        ("screens", results),
        ("predictions", matched),
        ("local", local),
    ):
        path = ROOT / f"joint-{name}.csv"
        if args.write:
            table.to_csv(path, index=False, float_format="%.9f")
        else:
            recorded = pd.read_csv(path, dtype={"setting": str, "campaign": str})
            pd.testing.assert_frame_equal(
                table, recorded, rtol=0, atol=1e-6, check_dtype=False
            )
    print(results.groupby(["source", "group", "status"]).size().to_string())
    print(local.groupby(["plane", "metric", "status"], dropna=False).size().to_string())
    print(pd.DataFrame(errors(matched)).round(3).to_string(index=False))
    if not results.loc[results.source == "joint", "status"].eq("pass").all():
        print("Unresolved flow sensitivity. See docs/joint-screens.csv.")


if __name__ == "__main__":
    main()
