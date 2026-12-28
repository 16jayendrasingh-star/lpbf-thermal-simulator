import json
from pathlib import Path

import numpy as np
import pytest

from lpbf import geometry


def test_interpolated_depth_and_guards():
    ref = ([0, 1, 2], [0, 4, 0])
    score = geometry.score_trace([0.5, 1], [1, 5], *ref)
    assert score == {
        "frames": 2,
        "mae_um": 1,
        "bias_um": 0,
        "rmse_um": 1,
        "sampled_peak_error_um": -1,
    }
    for t, d in [
        ([0, 0], [1, 1]),
        ([-1, 1], [1, 1]),
        ([0, 1], [np.nan, 1]),
        ([0, 1], [-1, 1]),
    ]:
        with pytest.raises(ValueError):
            geometry.score_trace(t, d, *ref)


def test_cavity_track_matching(tmp_path, monkeypatch):
    def fake(inputs):
        assert inputs == (285, 0.96, 110)
        return {"warnings": []}, {
            "time_s": np.array([-0.5, 0.5]) * 1e-6,
            "history": np.array([[1.0], [3.0]]) * 1e-6,
        }

    monkeypatch.setattr(geometry, "predict", fake)
    path = tmp_path / "test.csv"
    data = (
        "source,track,material,surface,observable,power_W,speed_m_s,d4sigma_um,time_us,depth_um\n"
        "fixture,1,IN718,bare,transverse_cavity_depth,285,.96,110,0,1\n"
        "fixture,1,IN718,bare,transverse_cavity_depth,285,.96,110,1,3\n"
    )
    path.write_text(data)
    assert geometry.traces(path)[0]["mae_um"] == pytest.approx(0.0)
    for wrong in (
        data.replace("transverse_cavity_depth", "fusion_depth"),
        data.replace("110,1,3", "76,1,3"),
    ):
        path.write_text(wrong)
        with pytest.raises(ValueError):
            geometry.traces(path)


def test_separate_geometry_benchmarks():
    obs = json.loads(Path("docs/sections.json").read_text())
    rows = obs["rows"]
    optical = json.loads(Path("docs/moving.json").read_text())
    assert obs["observable"] == "fusion_section"
    assert len(rows) == 7 and sum(r["n"] for r in rows) == 42
    assert not {tuple(r["inputs"]) for r in rows}.intersection(
        tuple(r["inputs"]) for r in optical
    )
    for r in rows:
        assert abs(r["thermal_residual"]) < 1e-10
        assert r["fusion_depth_um"] > r["max_displacement_um"]
        assert r["depth_error_um"] == pytest.approx(
            r["fusion_depth_um"] - r["meas_depth_um"]
        )


def test_depth_baselines_are_isolated():
    from lpbf.depth import benchmark

    rows = json.loads(Path("docs/sections.json").read_text())["rows"]
    df = benchmark(rows)
    for i, r in enumerate(rows):
        perturbed = rows.copy()
        perturbed[i] = {**r, "meas_depth_um": r["meas_depth_um"] + 100}
        changed = benchmark(perturbed)
        for col in ("Energy per area", "Other six mean"):
            assert df.loc[i, col] == changed.loc[i, col]
    with pytest.raises(ValueError):
        benchmark(rows[:-1] + rows[:1])
    rows[0]["error"] = "failed"
    with pytest.raises(ValueError):
        benchmark(rows)


def test_invalid_tracks_rejected_before_simulation(tmp_path, monkeypatch):
    path = tmp_path / "bad.csv"
    monkeypatch.setattr(geometry, "predict", lambda _: pytest.fail("unexpected run"))
    header = "source,track,material,surface,observable,power_W,speed_m_s,d4sigma_um,time_us,depth_um\n"
    line = "fixture,1,IN718,bare,transverse_cavity_depth,285,.96,110,0,1\n"
    for content in (
        "",
        header + "short,row",
        header + line * 2,
        header + line.replace("285", "nan"),
        header + line,
    ):
        path.write_text(content)
        with pytest.raises(ValueError):
            geometry.traces(path)
