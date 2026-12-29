from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from lpbf import target_runs
from lpbf.sharp_scores import load
from lpbf.target_models import LIMITS, METRICS
from lpbf.target_scores import evaluate, index_runs, scorecard, simulations


@pytest.fixture(scope="module")
def archive():
    return pd.read_csv("docs/confined-scores.csv"), simulations()


def test_score_reproduction(archive):
    df, runs = archive
    assert len(runs) == 56
    for r in runs.values():
        for name in ("mass_residual", "thermal_residual", "optical_residual", "div_dt"):
            assert abs(r[name]) < 1e-8
        assert r["cfl"] <= 0.8
        assert "boundary_heating" not in r["warnings"]
    saved = pd.read_csv("docs/v4-targets.csv")
    assert len(saved) == 35
    pd.testing.assert_frame_equal(evaluate(df, runs), saved)
    stats = scorecard(saved)
    for metric, limit in LIMITS.items():
        assert stats.loc["energy", metric] < limit
    assert stats.loc["energy", "change_49_um"] < 5
    assert np.isnan(stats.loc["scaling", "change_49_um"])


@pytest.mark.parametrize("metric", METRICS)
def test_entire_setting_held_out(archive, metric):
    df, runs = archive
    truth = evaluate(df, runs)
    selected = df[(df.metric == metric) & (df.campaign == "2022")]
    for row in selected.itertuples():
        changed = df.copy()
        changed.loc[changed.setting == row.setting, "measured"] *= 0.5
        updated = evaluate(changed, runs)
        mask = (truth.metric == metric) & (truth.setting == row.setting)
        assert mask.sum() == 1
        cols = [
            "energy",
            "energy_scale",
            "scaling",
            "scaling_scale",
            "energy_half",
            "energy_quarter",
        ]
        pd.testing.assert_frame_equal(
            updated.loc[mask, cols], truth.loc[mask, cols], check_exact=True
        )


def test_no_transfer_measurements_enter_fit(archive):
    df, runs = archive
    original = evaluate(df, runs)
    changed = df.copy()
    changed.loc[changed.campaign != "2022", "measured"] = 1e6
    pd.testing.assert_frame_equal(
        original.drop(columns="measured"),
        evaluate(changed, runs).drop(columns="measured"),
        check_exact=True,
    )


def test_retry_pairs_and_retains_failures(monkeypatch):
    tasks = list(target_runs.jobs())[:2]

    class Local:
        map = staticmethod(map)

    def flagged(job):
        name, x, opts = job
        return {
            "case": name,
            "inputs": x,
            "settings": opts,
            "warnings": ["boundary_heating"] if opts["step_us"] == 0.1 else [],
        }

    monkeypatch.setattr(target_runs, "run", flagged)
    rows = target_runs.resolve(Local(), tasks)
    assert [r["settings"]["pad_um"] for r in rows] == [
        60,
        60,
        100,
        100,
        140,
        140,
        160,
        160,
    ]
    with pytest.raises(ValueError, match="Unresolved"):
        index_runs(rows, tasks)


def test_invalid_repeat_cannot_replace_good_record():
    rows = load("v4-target-runs.json")["runs"]
    failed = deepcopy(rows[0])
    failed["settings"]["pad_um"] = 100
    failed["error"] = "failed"
    with pytest.raises(ValueError, match="Unresolved"):
        index_runs([*rows, failed], target_runs.jobs())


def test_reject_unpaired_domain_change():
    rows = load("v4-target-runs.json")["runs"]
    rows[0]["settings"]["pad_um"] = 100
    with pytest.raises(ValueError, match="Different domains"):
        index_runs(rows, target_runs.jobs())


def test_steps_reuse_the_original_fold_coefficients(archive):
    table = evaluate(*archive)
    for r in table[table.energy_half.notna()].itertuples():
        for dt, estimate in ((0.1, r.energy_half), (0.05, r.energy_quarter)):
            run = archive[1][r.setting, 0.3, dt]
            incident = r.power_W * 160e-6 / r.speed_m_s
            net = (run["absorbed_J"] - run["vapor_J"]) / incident
            q = net * r.power_W / r.speed_m_s
            expected = (
                q / r.beam_um if r.metric == "depth_um" else np.sqrt(q * r.beam_um)
            )
            assert estimate == pytest.approx(expected * r.energy_scale, rel=1e-12)


@pytest.mark.parametrize("column", ["energy", "raw30_half", "measured"])
def test_missing_values_cannot_improve_score(column):
    table = pd.read_csv("docs/v4-targets.csv")
    table.loc[0, column] = np.nan
    with pytest.raises(ValueError, match="Incomplete|Missing"):
        scorecard(table)


def test_predict_disjoint_experiment_ranges(monkeypatch, archive):
    from lpbf import target_predict

    def fake(inputs, **options):
        assert options == {
            "absorption": 0.3,
            "integrated_beam": True,
            "historical_curvature": True,
        }
        run = next(
            r
            for r in archive[1].values()
            if r["inputs"] == inputs
            and r["settings"]["absorption"] == 0.30
            and r["settings"]["step_us"] == 0.2
        )
        return {"passed": True, "attempts": [run]}

    monkeypatch.setattr(target_predict, "resolve", fake)
    geometry = target_predict.estimate(285, 0.96, 49)["calibrated"]
    assert set(geometry) == {"depth_um", "width_um"}
    assert geometry["depth_um"]["training_settings"] == 6
    assert geometry["width_um"]["estimate"] == pytest.approx(124.873884, abs=1e-5)
    optics = target_predict.estimate(285, 0.96, 110)["calibrated"]
    assert set(optics) == {"coupling_pct"}
    assert optics["coupling_pct"]["training_settings"] == 6
    with pytest.raises(ValueError, match="Outside"):
        target_predict.estimate(285, 0.96, 145)


def test_no_estimate_after_unsuccessful_domain_retry(monkeypatch):
    from lpbf import target_predict

    monkeypatch.setattr(
        target_predict, "resolve", lambda *a, **kw: {"passed": False, "attempts": []}
    )
    assert target_predict.estimate(285, 0.96, 67)["calibrated"] == {}
