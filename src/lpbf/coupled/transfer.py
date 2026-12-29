"""Replay the already observed external cohorts without fitting or exporting rows."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from ..external718 import METRICS, REG_CSV, settings
from ..flow_cases import run
from ..ray_study import save
from .results import usable
from .study import engine, signature


def predict(item, *, expand=False):
    name, (source, x) = item
    attempts = []
    for pad in (60.0, 100.0, 140.0, 160.0):
        row = run(
            (engine, signature(), "cohort" + name, x, {"pad_um": pad, "gas_limit": 0.5})
        )
        attempts.append(row)
        if "boundary_heating" not in row.get("warnings", []) and not (
            expand and row.get("error") == "Surface outside computational domain"
        ):
            break
    return source, int(name), attempts


def summarize(runs, observed):
    rows = []
    for group in sorted({r[0] for r in runs}):
        cases = [(idx, history) for source, idx, history in runs if source == group]
        failures = Counter()
        for _, history in cases:
            r = history[-1]
            if not usable(r):
                failures[r.get("error", "boundary_heating")] += 1
        metrics = {}
        for key, col in METRICS.items():
            err = []
            missing = 0
            for idx, history in cases:
                actual = observed.loc[idx, col]
                if pd.isna(actual):
                    missing += 1
                elif not np.isfinite(actual) or actual < 0:
                    raise ValueError("Invalid observation")
                elif usable(history[-1]):
                    err.append(history[-1]["interpolated"][key] - actual)
            metrics[key] = {
                "missing": missing,
                "matched": len(err),
                "failed_with_measurement": len(cases) - missing - len(err),
                "mae": float(np.abs(err).mean()) if err else None,
                "bias": float(np.mean(err)) if err else None,
            }
        rows.append(
            {
                "group": group,
                "count": len(cases),
                "failures": dict(failures),
                "attempts": sum(len(h) for _, h in cases),
                "metrics": metrics,
            }
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expand", action="store_true")
    expand = parser.parse_args().expand
    inputs = settings()
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(partial(predict, expand=expand), inputs.items()))
    obs = pd.read_csv(REG_CSV, usecols=list(METRICS.values()))
    save(
        Path(
            "docs/v4-transfer-expanded.json"
            if expand
            else "docs/v4-transfer-bounded.json"
        ),
        {
            "solver": signature(),
            "source": sha256(REG_CSV.read_bytes()).hexdigest(),
            "summary": summarize(results, obs),
        },
    )
