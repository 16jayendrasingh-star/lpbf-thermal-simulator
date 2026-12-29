import numpy as np
import pandas as pd
import pytest

from lpbf import clearance
from lpbf.sharp_scores import load, predictions, results
from lpbf.sharp_study import digest
from lpbf.supplement import DIGEST


def test_holdout_scores():
    df = results()
    pd.testing.assert_frame_equal(df, pd.read_csv("docs/confined-scores.csv"))
    for i, target in df.iterrows():
        train = df[
            (df.campaign == "2022") & (df.metric == target.metric) & (df.index != i)
        ]
        expected = predictions(train, target, target.metric)
        changed = target.copy()
        changed.measured = -1e9
        assert predictions(train, changed, target.metric) == expected
        for k, val in expected.items():
            assert val == pytest.approx(target[k])
    with pytest.raises(ValueError):
        predictions(train, train.iloc[0], target.metric)


def test_study_coverage_and_balance():
    study = load("confined.json")
    check = load("in718-supplement.json")
    assert digest() == study["sha256"] == check["solver"]
    assert check["sha256"] == DIGEST
    assert sum(r["observed"]["n"] for r in check["rows"]) == 60
    assert len(study["runs"]) == 21
    checked = load("clearance.json")
    assert len(checked) == 15 and all(r["passed"] for r in checked.values())
    for r in [
        *study["runs"],
        *(s["confined"] for s in check["rows"]),
        *(s["attempts"][-1] for s in checked.values()),
    ]:
        assert abs(r["thermal_residual"]) < 1e-8 and abs(r["mass_residual"]) < 1e-9
        assert abs(r["optical_residual"]) < 1e-8 and r["div_dt"] < 1e-8
        assert 0 < r["coupling"] <= 1 and 0 <= r["cfl"] <= 0.8
    with np.load("docs/confined.npz") as f:
        cold = (f["metal"] > 0.99) & (f["temperature"] < 1500)
        assert cold.any()
        assert all(np.max(abs(f[k][cold])) == 0 for k in ("vx", "vy", "vz"))


def test_boundary_retry_stops(monkeypatch):
    def flag(*args, **kwargs):
        return {"warnings": ["boundary_heating"]}

    monkeypatch.setattr(clearance, "simulate", flag)
    record = clearance.resolve([285, 0.96, 67])
    assert not record["passed"]
    assert [x["settings"]["pad_um"] for x in record["attempts"]] == [60, 100, 140, 160]
    with pytest.raises(ValueError):
        clearance.resolve([285, 0.96, 76], start=record["attempts"][0])
