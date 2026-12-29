"""Compare fixed and reflected 3D runs at 10 µm with separate measurement sets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def comparison():
    observed = json.loads(Path("docs/sections.json").read_text())["rows"]
    fixed = json.loads(Path("docs/track3d.json").read_text())
    laser = json.loads(Path("docs/v3.json").read_text())
    moving = json.loads(Path("docs/moving.json").read_text())
    rows = json.loads(Path("docs/rays10.json").read_text())
    if len(rows) != 14 or len({tuple(r["inputs"]) for r in rows}) != 14:
        raise ValueError("Incomplete or duplicated ray study")

    def match(data, inputs):
        records = [r for r in data if r["inputs"] == inputs]
        if len(records) != 1:
            raise ValueError("Expected one matching condition")
        return records[0]

    records = []
    for row in rows:
        inputs = row["inputs"]
        key = row["case"]
        base = {
            "setting": key,
            "power_W": inputs[0],
            "speed_m_s": inputs[1],
            "beam_um": inputs[2],
            "status": row.get("error", ", ".join(row.get("warnings", []))),
        }
        if key.startswith("section"):
            obs = match(observed, inputs)
            control = match([r for r in fixed if r["h_um"] == 10], inputs)
            for axis in ("width", "depth"):
                metric = axis + "_um"
                records.append(
                    {
                        **base,
                        "metric": metric,
                        "measured": obs["meas_" + metric],
                        "v3": obs["fusion_" + metric],
                        "fixed": control[metric],
                        "reflected": row.get(metric),
                    }
                )
        else:
            obs = laser["observations"][key]
            if inputs != obs["inputs"]:
                raise ValueError("Optical settings mismatch")
            m = match(
                [r for r in moving if r["h_um"] == 5 and r["step_us"] == 0.04], inputs
            )
            records.append(
                {
                    **base,
                    "metric": "coupling_pct",
                    "measured": 100 * obs["measured"],
                    "v3": 100 * m["coupling"],
                    "fixed": 30.0,
                    "reflected": 100 * row.get("coupling", np.nan),
                }
            )
    return pd.DataFrame(records)


if __name__ == "__main__":
    df = comparison()
    df.to_csv("docs/ray-comparison.csv", index=False)
    for name, group in df.groupby("metric"):
        complete = group.dropna()
        print(
            name,
            len(complete),
            complete[["v3", "fixed", "reflected"]]
            .sub(complete.measured, axis=0)
            .abs()
            .mean(),
        )
