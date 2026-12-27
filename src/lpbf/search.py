"""Replay equal-budget searches on the discrete process map."""

import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtr

from .experiment import base, run


def loss(row):
    if row["status"] != "completed":
        return 100.0
    o = row["outputs"]
    if {"high_temperature", "outer_boundary_heating", "section_still_hot"}.intersection(
        o["warnings"]
    ):
        return 100.0
    return abs(o["depth_m"] * 1e6 - 36) + 2 * max(0, o["width_m"] * 1e6 - 123)


def propose(x, ids, values, available):
    # Fixed GP prior mean 40 µm, standard deviation 40 µm.
    def kernel(a, b):
        return np.exp(-0.5 * cdist(a, b, "sqeuclidean") / 0.32**2)

    k = kernel(x[ids], x[available])
    w = np.linalg.solve(kernel(x[ids], x[ids]) + 1e-6 * np.eye(len(ids)), k)
    mu = 40 + (np.array(values) - 40) @ w
    sigma = 40 * np.sqrt(np.maximum(1e-12, 1 - (w * k).sum(axis=0)))
    improvement = min(values) - mu
    z = improvement / sigma
    ei = improvement * ndtr(z) + sigma * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
    return available[int(np.argmax(ei))]


def replay(data, method, seed):
    start = perf_counter()
    keys = sorted(k for k in data if k.startswith("map_"))
    inputs = [data[k]["inputs"] for k in keys]
    x = np.array(
        [[(i["power_W"] - 90) / 100, (i["speed_m_s"] - 0.4) / 0.8] for i in inputs]
    )
    order = np.random.default_rng(seed).permutation(len(keys)).tolist()
    grid = [i for i, p in enumerate(x) if np.allclose(2 * p, np.round(2 * p))]
    ids = []
    scores = []
    for i in range(9):
        if method == "grid":
            idx = grid[i]
        elif method == "random" or i < 3:
            idx = order[i]
        else:
            idx = propose(x, ids, scores, [j for j in order if j not in ids])
        ids.append(idx)
        scores.append(loss(data[keys[idx]]))
    sequence = [keys[j] for j in ids]
    return {
        "method": method,
        "seed": seed,
        "sequence": sequence,
        "scores": scores,
        "best": np.minimum.accumulate(scores).tolist(),
        "overhead_s": perf_counter() - start,
        "solver_s": sum(
            data[k].get("outputs", {}).get("runtime_s", 0) for k in sequence
        ),
    }


if __name__ == "__main__":
    data = json.loads(Path("docs/runs.json").read_text())
    traces = [replay(data, "grid", 0)] + [
        replay(data, m, s) for m in ("random", "GP") for s in range(10)
    ]
    winners = {
        t["sequence"][int(np.argmin(t["scores"]))]
        for t in traces
        if min(t["scores"]) < 100
    }
    checks = {}
    for k in sorted(winners):
        b = replace(base(), **data[k]["inputs"])
        for a in (0.315, 0.35, 0.385):
            checks[f"{k}_{a}"] = run(replace(b, absorptivity=a, dt_s=1e-6))
    Path("docs/search.json").write_text(
        json.dumps({"traces": traces, "checks": checks}, indent=2) + "\n"
    )
