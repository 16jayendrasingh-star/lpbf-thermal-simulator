"""Re-run V2 and V4 on Ti64. Export aggregate errors only (no source rows)."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pandas as pd

from ..ray_study import save
from ..simulation import ReducedSettings, Scan, ThermalSettings, run
from ..ti64_study import REG_CSV, REG_SHA256, _check_sha256
from .flow import signature
from .scoring import paired_metrics


def evaluate(scan, thermal, balanced):
    key = sha256(
        (
            repr(scan)
            + repr(thermal)
            + REG_SHA256
            + signature()
            + Path("src/lpbf/quality.py").read_text()
            + Path("src/lpbf/research.py").read_text()
            + Path("src/lpbf/resolved.py").read_text()
            + Path("src/lpbf/alloy.py").read_text()
            + Path("configs/ti64.json").read_text()
            + Path("src/lpbf/simulation.py").read_text()
        ).encode()
    ).hexdigest()
    path = Path("results/titanium") / (key + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        a = json.loads(path.read_text())
    else:
        a = run(scan, thermal)
        save(path, a)
    if a["scan"] != asdict(scan) or a["settings"] != asdict(thermal):
        raise ValueError("Cache entry does not match the requested scan")
    return a, run(scan, balanced)


def summarize(group, thermal, balanced):
    rows = group.to_dict("records")
    points = [
        Scan(
            float(r["Power"]), float(r["Velocity"]) * 1.0e-3, float(r["beam D"]), "Ti64"
        )
        for r in rows
    ]
    with ThreadPoolExecutor(4) as pool:
        pairs = list(pool.map(lambda x: evaluate(x, thermal, balanced), points))
    result = {"thermal": asdict(thermal), "balanced": asdict(balanced)}
    for metric, key in (
        ("depth_um", "depth of meltpool"),
        ("width_um", "width of melt pool"),
    ):
        if not group[key].notna().any():
            continue
        y = [r[key] for r in rows]
        estimates = [
            [p[i][metric] if p[i]["status"] == "ok" else None for p in pairs]
            for i in range(2)
        ]
        result[metric] = paired_metrics(y, *estimates)
    for i, model in enumerate(("thermal", "balanced")):
        result[model + "_failures"] = dict(
            pd.Series(
                [
                    p[i].get("error", p[i]["status"])
                    for p in pairs
                    if p[i]["status"] != "ok"
                ],
                dtype=str,
            )
            .value_counts()
            .to_dict()
        )
    return result


def main():
    _check_sha256(REG_CSV, REG_SHA256)
    table = pd.read_csv(REG_CSV)
    study = {"source": REG_SHA256}
    for case, paper, count, pad in [
        ("Cunningham", "34", 70, 450.0),
        ("Dilip", "2", 16, 400.0),
    ]:
        group = table[(table.Material == "Ti-6Al-4V") & (table["paper ID"] == paper)]
        if len(group) != count:
            raise ValueError("Unexpected cohort size")
        study[case] = summarize(group, ThermalSettings(pad_um=pad), ReducedSettings())
        print(case, study[case], flush=True)
    save(Path("docs/flow-titanium.json"), study)


if __name__ == "__main__":
    main()
