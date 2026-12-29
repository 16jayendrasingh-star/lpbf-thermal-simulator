"""Reproduce matched V2/V4 research comparisons from bundled observations."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..quality import DIMENSIONS, admissible
from ..simulation import ReducedSettings, Scan, ThermalSettings, run
from . import flow
from .scoring import paired_metrics

DOCS = Path("docs")
BEFORE = DOCS / "flow-before"
RETRY_KEY = "d6ea5d19d0326556e75bee814b33a48f4abb1b51729b60b1bc913bf96e145902"
OLD_KEY = "f82c8d87324bf5b279d852d6530db3b8496cabd31b4cd2993a2b5ebf3bfff6c5"


def load(path):
    return json.loads(path.read_text())


def records(group, before=False):
    model = load(Path("configs/flow.json"))
    root = BEFORE if before else DOCS
    data = load(root / f"flow-{group}.json")
    if before and group == "refinement":
        # The initial follow-up stored only overrides. Its parent used the
        # same solver digest and records every default.
        data["model"] = load(BEFORE / "flow-compare.json")["model"]
    key = OLD_KEY if before else RETRY_KEY
    # Both frozen generations predate the joint vapor-source switch.
    if data["signature"] == key:
        data["model"].setdefault("joint_source", False)
        return flow.validate(data, group, model, archived_key=key)
    if before:
        raise ValueError("Changed historical flow source")
    return flow.validate(data, group, model)


def refinement_checks(rows):
    results = []
    for case in sorted({r["case"] for r in rows}):
        for option in ("step_us", "gas_limit"):
            runs = {
                r["settings"][option]: r
                for r in rows
                if r["case"] == case and option in r["settings"]
            }
            levels = sorted(runs, reverse=True)
            for a, b in itertools.pairwise(levels):
                results.append(
                    flow.screen(case, f"{option} {a} → {b}", runs[a], runs[b], 3)
                )
    return pd.DataFrame(results)


def verify_v2(scan, reference):
    row = run(scan, ThermalSettings())
    if row["status"] != reference["status"]:
        raise ValueError(f"V2 status changed for {scan}")
    if row["status"] == "failed":
        if row["error"] != reference["error"]:
            raise ValueError("Different V2 failure")
        return
    for key in DIMENSIONS:
        if not np.isclose(row[key], reference["pred_" + key], atol=1e-6, rtol=0):
            raise ValueError(f"V2 {key} changed for {scan}")


def measurement_cases():
    a = load(DOCS / "v2_stage3.json")["in718_amb2022"]["conditions"]
    b = load(DOCS / "v2_printability_in625.json")["experimental_regimes"]
    if len(a) != 7 or len(b) != 34:
        raise ValueError("Incomplete V2 benchmark")
    for alloy, cases in (("IN718", a), ("IN625", b)):
        for r in cases:
            scan = Scan(r["power_W"], r["speed_m_s"], r["d4sigma_um"], alloy)
            yield scan, r


def matched_flow(**candidates):
    """Join by campaign setting, then verify the beam and both laser controls."""
    targets = pd.read_csv(
        DOCS / "v4-targets.csv", dtype={"setting": str, "campaign": str}
    )
    keys = ["campaign", "setting", "metric"]
    if len(targets) != 35 or targets.duplicated(keys).any():
        raise ValueError("Incomplete flow observations")
    table = targets[keys + ["power_W", "speed_m_s", "beam_um", "measured"]].copy()
    bundles = {
        "flow_before": records("compare", True),
        "flow_after": records("compare"),
    }
    if set(candidates).intersection([*bundles, *table.columns]):
        raise ValueError("Duplicate comparison label")
    for label, rows in (bundles | candidates).items():
        selected = {r["case"]: r for r in rows if r["settings"]["step_us"] == 0.2}
        if set(selected) != set(table.setting):
            raise ValueError("Incomplete flow settings")
        values = []
        for target in table.itertuples():
            r = selected[target.setting]
            inputs = (target.power_W, target.speed_m_s, target.beam_um)
            if not np.allclose(r["inputs"], inputs, atol=1e-10, rtol=0):
                raise ValueError("Mismatched flow inputs")
            if not admissible(r):
                values.append(None)
            elif target.metric == "coupling_pct":
                values.append(100 * r["coupling"])
            else:
                values.append(r["interpolated"][target.metric])
        table[label] = values
    return table


def geometry(replay=False, matched=None):
    if matched is None:
        matched = matched_flow()
    sections = matched[(matched.campaign == "2022") & matched.metric.isin(DIMENSIONS)]
    references = {
        (r.power_W, r.speed_m_s, r.beam_um, r.metric): r for r in sections.itertuples()
    }
    if len(references) != 14:
        raise ValueError("Missing or duplicate flow geometry")
    results = []
    for scan, ref in measurement_cases():
        inputs = scan.power_W, scan.speed_m_s, scan.beam_um
        if scan.alloy == "IN718":
            if replay:
                verify_v2(scan, ref)
            name = references[(*inputs, "depth_um")].setting
            prefix = "pred_"
        else:
            name = ref["id"]
            prefix = "pred_control_"
        base = run(scan, ReducedSettings())
        fine = run(scan, ReducedSettings(order=96, stations=321))
        if any(r["status"] != "ok" for r in (base, fine)):
            raise ValueError(f"Reduced calculation failed for {scan}")
        for key in DIMENSIONS:
            row = {
                "alloy": scan.alloy,
                "case": name,
                "power_W": scan.power_W,
                "speed_m_s": scan.speed_m_s,
                "beam_um": scan.beam_um,
                "metric": key,
                "observed": ref["meas_" + key],
                "v2": ref.get(prefix + key),
                "v2_status": ref.get("status", "ok"),
                "balanced": base[key],
                "refined": fine[key],
                "shift_um": abs(base[key] - fine[key]),
            }
            if scan.alloy == "IN718":
                target = references.pop((*inputs, key))
                if target.setting != name or not np.isclose(
                    target.measured, row["observed"], atol=1e-8, rtol=0
                ):
                    raise ValueError("V2 and V4 observations disagree")
                row.update(flow_before=target.flow_before, flow_after=target.flow_after)
            results.append(row)
    return pd.DataFrame(results)


def summary(table):
    scores = []
    for (alloy, metric), rows in table.groupby(["alloy", "metric"]):
        models = ["balanced", "refined"]
        if alloy == "IN718":
            models += ["flow_before", "flow_after"]
        for model in models:
            score = paired_metrics(rows.observed, rows.v2, rows[model])
            scores.append(
                {
                    "alloy": alloy,
                    "metric": metric,
                    "model": model,
                    "total": score["total"],
                    "paired": score["paired"],
                    "v2_mae": score["v2"]["paired_mae_um"],
                    "v4_mae": score["v4"]["paired_mae_um"],
                    "v4_wins": score["v4_wins"],
                    "v4_completed": score["v4"]["completed"],
                    "v4_all_mae": score["v4"]["mae_um"],
                }
            )
    return pd.DataFrame(scores)


def tables(replay=False):
    matched = matched_flow()
    rows = geometry(replay, matched)
    tests = []
    for before in (True, False):
        model = load(Path("configs/flow.json"))
        checks = flow.numerical_checks(records("checks", before), model)
        expected = pd.read_csv((BEFORE if before else DOCS) / "flow-checks.csv")
        pd.testing.assert_frame_equal(checks, expected, atol=1e-8, rtol=0)
        extra = refinement_checks(records("refinement", before))
        for group, data in (("original", checks), ("followup", extra)):
            tests.append(
                data.assign(version="before" if before else "after", group=group)
            )
    return {
        "flow": matched,
        "geometry": rows,
        "summary": summary(rows),
        "screens": pd.concat(tests, ignore_index=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay-v2",
        action="store_true",
        help="Recompute the seven IN718 thermal controls",
    )
    parser.add_argument(
        "--write", action="store_true", help="Replace the derived score tables"
    )
    args = parser.parse_args()
    result = tables(args.replay_v2)
    for name, frame in result.items():
        path = DOCS / f"v4-reliability-{name}.csv"
        if args.write:
            frame.to_csv(path, index=False, float_format="%.9f")
        else:
            pd.testing.assert_frame_equal(
                frame,
                pd.read_csv(path, dtype={"campaign": str, "setting": str}),
                atol=1e-6,
                rtol=0,
                check_dtype=False,
            )
    print(result["summary"].round(3).to_string(index=False))
    print(result["screens"].groupby(["version", "group", "status"]).size().to_string())
    print("Maximum reduced-model shift (µm)", result["geometry"].shift_um.max())


if __name__ == "__main__":
    main()
