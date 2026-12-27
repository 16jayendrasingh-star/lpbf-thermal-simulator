import numpy as np
import pytest

from lpbf.camera import acquire, rate


def test_uniform_radiance_and_complete_exposure():
    frames = np.full((40, 201), 1550.0)
    np.testing.assert_allclose(acquire(frames, 1e-6, 5, 20e-6), 1550, atol=1e-8)
    with pytest.raises(ValueError, match="Incomplete"):
        acquire(frames, 1e-6, 5, 1e-6)
    assert rate(frames[0], 0.8) is None


def test_exposure_averages_radiance_before_inversion():
    lines = np.full((40, 201), 1300.0)
    lines[20:] = 1700
    observed = acquire(lines, 1e-6, 5, 20e-6)
    assert np.all((observed > 1500) & (observed < 1700))
    assert rate(
        np.array([1400.0, 1500.0, 1600.0, 1500.0, 1400.0]), 0.8
    ) == pytest.approx(80 / 3.28)


def test_campaign_recomputes_damaged_cache(tmp_path, monkeypatch):
    from lpbf import campaign

    monkeypatch.chdir(tmp_path)
    (tmp_path / "uv.lock").write_text("test dependencies")
    calls = []

    def fake(*args):
        calls.append(args)
        return {"width_um": 123.0}

    monkeypatch.setattr(campaign, "run", fake)
    job = ("B", (179.2, 0.8, 170, 5, 0.5, "loss", 450))
    campaign.execute(job)
    campaign.execute(job)
    assert len(calls) == 1
    (entry,) = (tmp_path / "results/resolution").glob("*.json")
    entry.write_text(entry.read_text().replace("123.0", "888.0"))
    assert campaign.execute(job)["width_um"] == 123.0
    assert len(calls) == 2


def test_camera_records_and_missing_crossing_mean():
    import json
    from pathlib import Path

    from lpbf.replication_ui import _mean_rate

    assert _mean_rate(
        [
            {"blur_um": 0.0, "cooling_MK_s": 3.0},
            {"blur_um": 0.0, "cooling_MK_s": None},
            {"blur_um": 2.9, "cooling_MK_s": None},
        ],
        0.0,
    ) == pytest.approx(3.0)
    assert _mean_rate([{"blur_um": 2.9, "cooling_MK_s": None}], 2.9) is None

    records = json.loads(Path("docs/camera.json").read_text())
    assert len(records) == 12
    assert sum(len(r["frames"]) for r in records) == 72
    assert {(r["mesh_um"], r["step_us"]) for r in records} == {
        (3.5, 0.35),
        (4.2, 0.35),
        (5, 0.5),
        (5, 0.25),
    }
    for row in records:
        for frame in row["frames"]:
            assert frame["cooling_MK_s"] > 0
            assert np.isfinite(frame["cooling_MK_s"])
    for case in "ABC":
        r35 = next(r for r in records if r["case"] == case and r["mesh_um"] == 3.5)
        r42 = next(r for r in records if r["case"] == case and r["mesh_um"] == 4.2)
        for a, b in zip(r35["frames"], r42["frames"]):
            limit = 0.021 if a["blur_um"] == 0.0 else 0.019
            assert abs(a["cooling_MK_s"] / b["cooling_MK_s"] - 1) < limit
        r5 = next(
            r
            for r in records
            if r["case"] == case and r["mesh_um"] == 5 and r["step_us"] == 0.5
        )
        r5t = next(
            r
            for r in records
            if r["case"] == case and r["mesh_um"] == 5 and r["step_us"] == 0.25
        )
        for a, b in zip(r5["frames"], r5t["frames"]):
            assert abs(a["cooling_MK_s"] / b["cooling_MK_s"] - 1) < 0.005
