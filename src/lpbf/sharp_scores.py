"""Grouped validation of the V4 confined model and explicit statistical controls."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .ray_results import comparison


def predictions(train, target, metric):
    """Predict a single setting. The target supplies inputs and raw physics only."""
    axes = ["power_W", "speed_m_s", "beam_um"]
    x = train[axes].to_numpy(float)
    q = target[axes].to_numpy(float)
    if (
        len(x) < 6
        or (x <= 0).any()
        or (q <= 0).any()
        or len(np.unique(x, axis=0)) != len(x)
        or np.any(np.all(x == q, axis=1))
    ):
        raise ValueError("Overlapping or incomplete settings")
    y = train.measured.to_numpy(float)
    raw = train.confined.to_numpy(float)
    coupling = metric == "coupling_pct"

    def link(v):
        return logit(v / 100.0) if coupling else np.log(v)

    def invert(v):
        return 100 * expit(v) if coupling else np.exp(v)

    centre = np.mean(np.log(x), axis=0)
    design = np.log(x) - centre

    def predict(values):
        weights = np.linalg.solve(
            design.T @ design + 0.03 * np.eye(3), design.T @ (values - values.mean())
        )
        return values.mean() + (np.log(q) - centre) @ weights

    estimate = predict(link(y))
    residual = predict(link(y) - link(raw))
    out = {
        "mean": y.mean(),
        "empirical": invert(estimate),
        "hybrid": invert(link(target.confined) + residual),
    }
    if metric == "depth_um":
        energy = x[:, 0] / (x[:, 1] * x[:, 2])
        out["area"] = float(energy @ y / (energy @ energy)) * q[0] / (q[1] * q[2])
    if not np.isfinite(list(out.values())).all():
        raise ValueError("Invalid statistical estimate")
    return out


def load(name):
    return json.loads((Path("docs") / name).read_text())


def results():
    ray = comparison()
    study = load("confined.json")
    transfer = load("v4-transfer.json")
    checks = load("in718-supplement.json")
    if study["sha256"] != checks["solver"]:
        raise ValueError("Solver revisions differ")
    simulations = {r["case"]: r for r in study["runs"]}
    for i, r in ray.iterrows():
        s = simulations[r.setting]
        if s["inputs"] != [r.power_W, r.speed_m_s, r.beam_um]:
            raise ValueError("Inputs differ from baseline")
        ray.loc[i, "confined"] = (
            s[r.metric] if r.metric != "coupling_pct" else 100 * s["coupling"]
        )
    ray["campaign"] = "2022"
    ray["machine"] = "NIST"
    ray["n"] = np.where(ray.metric == "coupling_pct", 3, 6)
    more = []
    additional = [
        *checks["rows"],
        {
            "observed": {
                "inputs": transfer["inputs"],
                "machine": "FLaM1",
                "case": "transfer",
                "depth_um": 125.1,
                "width_um": 137.8,
                "n": 6,
                "depth_U_um": 12.6,
                "width_U_um": 5.9,
            },
            "confined": simulations["transfer"],
            "v3": transfer["v3"],
        },
    ]
    for row in additional:
        obs, s, v3 = row["observed"], row["confined"], row["v3"]
        p, v, d = obs["inputs"]
        if s["inputs"] != obs["inputs"]:
            raise ValueError("Unmatched evaluation setting")
        for metric in ("depth_um", "width_um"):
            more.append(
                {
                    "campaign": "2024" if obs["case"] == "transfer" else "Supplement",
                    "machine": obs["machine"],
                    "setting": obs["case"],
                    "power_W": p,
                    "speed_m_s": v,
                    "beam_um": d,
                    "metric": metric,
                    "n": obs["n"],
                    "measured": obs[metric],
                    "expanded_U": obs[metric.replace("_um", "_U_um")],
                    "v3": v3["fusion_" + metric],
                    "confined": s[metric],
                }
            )
    df = pd.concat([ray.drop(columns="status"), pd.DataFrame(more)], ignore_index=True)
    for i, r in df.iterrows():
        train = df[(df.metric == r.metric) & (df.campaign == "2022") & (df.index != i)]
        for key, value in predictions(train, r, r.metric).items():
            df.loc[i, key] = value
    return df


def errors(df):
    columns = ["v3", "reflected", "confined", "mean", "area", "empirical", "hybrid"]
    return (
        df[columns]
        .sub(df.measured, axis=0)
        .abs()
        .groupby([df.campaign, df.metric])
        .mean()
    )


if __name__ == "__main__":
    df = results()
    df.to_csv("docs/confined-scores.csv", index=False)
    print(errors(df).round(3).to_string())
