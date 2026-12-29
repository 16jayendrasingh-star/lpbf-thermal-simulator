import json
from math import pi
from pathlib import Path

import numpy as np
import pytest

from lpbf.stage3_study import _digest_sources
from lpbf.study_keys import archive_key
from lpbf.uq_bo import (
    MaternGP,
    baseline_search_run,
    bayesian_posterior_ab,
    constrained_bo_run,
    saltelli_design,
    sobol_indices_jansen,
)


def test_sobol_ishigami_analytic():
    # Ishigami function: f = sin(x1) + 7 sin(x2)^2 + 0.1 x3^4 sin(x1) on [-pi, pi]^3.
    bounds = [(-pi, pi)] * 3
    n_base = 1024
    pts, d = saltelli_design(n_base, bounds, seed=0)
    y = (
        np.sin(pts[:, 0])
        + 7.0 * np.sin(pts[:, 1]) ** 2
        + 0.1 * (pts[:, 2] ** 4) * np.sin(pts[:, 0])
    )
    res = sobol_indices_jansen(y, n_base, d, n_boot=50, seed=0)
    # Exact analytical values: S1 ~ [0.314, 0.442, 0.0], ST ~ [0.558, 0.442, 0.244].
    assert res["S1"][0] == pytest.approx(0.314, abs=0.06)
    assert res["S1"][1] == pytest.approx(0.442, abs=0.06)
    assert res["S1"][2] == pytest.approx(0.0, abs=0.06)
    assert res["ST"][0] == pytest.approx(0.558, abs=0.06)
    assert res["ST"][2] == pytest.approx(0.244, abs=0.06)


def test_matern_gp_interpolation():
    X = np.linspace(0, 1, 8)[:, None]
    y = np.sin(2 * pi * X[:, 0])
    gp = MaternGP(noise=1e-5).fit(X, y)
    mu, std = gp.predict(X)
    np.testing.assert_allclose(mu, y, atol=1e-2)
    assert np.all(std < 0.05)


def test_constrained_bo_handles_failures_and_improves():
    def synth(x):
        x0, x1 = float(x[0]), float(x[1])
        if x0 > 0.85:
            return {
                "status": "failed",
                "feasible": False,
                "obj": None,
                "runtime_s": 0.0,
            }
        obj = (x0 - 0.5) ** 2 + (x1 - 0.5) ** 2
        feas = x0 <= 0.7 and x1 >= 0.25
        return {"status": "ok", "feasible": feas, "obj": float(obj), "runtime_s": 0.0}

    bo = constrained_bo_run(
        synth, [(0.0, 1.0), (0.0, 1.0)], budget=15, n_init=5, seed=1
    )
    lhs = baseline_search_run(
        synth, [(0.0, 1.0), (0.0, 1.0)], method="lhs", budget=15, seed=1
    )
    assert len(bo["history"]) == 15
    assert bo["final_best_feasible"] is not None
    assert bo["final_best_feasible"] <= max(0.05, lhs["final_best_feasible"] + 0.02)


def test_constrained_bo_ignores_nonfinite_obj():
    def synth_nan(x):
        if x[0] > 0.7:
            return {
                "status": "ok",
                "feasible": False,
                "obj": float("nan"),
                "runtime_s": 0.0,
            }
        return {
            "status": "ok",
            "feasible": True,
            "obj": float(abs(x[0] - 0.3)),
            "runtime_s": 0.0,
        }

    bo = constrained_bo_run(
        synth_nan, [(0.0, 1.0), (0.0, 1.0)], budget=8, n_init=4, seed=0
    )
    assert bo["final_best_feasible"] is not None
    assert np.isfinite(bo["final_best_feasible"])


def test_bayesian_posterior_normalized():
    grid = [
        {
            "case": "B",
            "a": 0.28,
            "sigma_um": 0,
            "width_um": 120.0,
            "depth_um": 35.0,
            "length_um": 350.0,
            "peak_K": 3100.0,
        },
        {
            "case": "B",
            "a": 0.30,
            "sigma_um": 0,
            "width_um": 123.0,
            "depth_um": 36.0,
            "length_um": 360.0,
            "peak_K": 3250.0,
        },
        {
            "case": "B",
            "a": 0.32,
            "sigma_um": 8,
            "width_um": 124.0,
            "depth_um": 36.2,
            "length_um": 365.0,
            "peak_K": 3150.0,
        },
    ]
    eval_rows = grid + [
        {
            "case": "A",
            "a": 0.28,
            "sigma_um": 0,
            "width_um": 145.0,
            "depth_um": 40.0,
            "length_um": 300.0,
            "peak_K": 3100.0,
        },
        {
            "case": "A",
            "a": 0.30,
            "sigma_um": 0,
            "width_um": 148.0,
            "depth_um": 42.0,
            "length_um": 310.0,
            "peak_K": 3300.0,
        },
        {
            "case": "A",
            "a": 0.32,
            "sigma_um": 8,
            "width_um": 149.0,
            "depth_um": 42.5,
            "length_um": 315.0,
            "peak_K": 3150.0,
        },
        {
            "case": "C",
            "a": 0.28,
            "sigma_um": 0,
            "width_um": 105.0,
            "depth_um": 28.0,
            "length_um": 360.0,
            "peak_K": 2700.0,
        },
        {
            "case": "C",
            "a": 0.30,
            "sigma_um": 0,
            "width_um": 106.0,
            "depth_um": 30.0,
            "length_um": 370.0,
            "peak_K": 2800.0,
        },
        {
            "case": "C",
            "a": 0.32,
            "sigma_um": 8,
            "width_um": 107.0,
            "depth_um": 30.2,
            "length_um": 375.0,
            "peak_K": 2750.0,
        },
    ]
    out = bayesian_posterior_ab(
        grid, [123.0, 36.0, 359.0, 1.08, 6.3, 3.97, 21.26], eval_rows
    )
    assert np.sum(out["posterior_matrix"]) == pytest.approx(1.0)
    assert out["map_pair"]["a"] == 0.30
    assert 0.0 <= out["predictive"]["A"]["prob_exceeds_boiling_proxy"] <= 1.0
    # Step-function discrete quantiles must land strictly on support values.
    assert out["predictive"]["A"]["peak_K"]["q05"] in {3100.0, 3150.0, 3300.0}
    assert out["predictive"]["A"]["peak_K"]["q50"] in {3100.0, 3150.0, 3300.0}
    assert out["predictive"]["A"]["peak_K"]["q95"] in {3100.0, 3150.0, 3300.0}


def test_stage3_artifact_integrity():
    path = Path("docs/v2_stage3.json")
    assert path.exists()
    d = json.loads(path.read_text())
    current = _digest_sources()
    assert d["source_digest"] in {current, archive_key(current)}
    assert d["in718_amb2022"]["n_conditions"] == 7
    assert d["in718_amb2022"]["n_replicates_total"] == 42
    assert (
        sum(d["in718_amb2022"]["error_counts"].values())
        == d["in718_amb2022"]["n_failed"]
    )
    assert d["sobol_uq"]["n_fvm_evals"] == 1792
    assert d["sobol_uq"]["max_abs_residual"] < 1e-8
    assert np.sum(d["bayesian_identifiability"]["posterior_matrix"]) == pytest.approx(
        1.0
    )
    assert len(d["constrained_bo"]["bo_runs"]) == 5
    assert len(d["constrained_bo"]["lhs_runs"]) == 5
