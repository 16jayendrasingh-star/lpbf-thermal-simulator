import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lpbf import pad_transfer, pads
from lpbf.coupled import eos_results
from lpbf.coupled.audit import prediction_interval, replicate_sd
from lpbf.coupled.results import check, paired_scores
from lpbf.coupled.transfer import summarize
from lpbf.layer_study import signature
from lpbf.layered import recoat, simulate


def test_eos_forecasts_preserve_all_input_variants():
    result = eos_results.results()
    saved = pd.read_csv("docs/v4-eos.csv")
    pd.testing.assert_frame_equal(result, saved)
    assert len(result) == 18
    assert list(result.groupby("case").size()) == [6, 6, 6]
    assert np.all(result.raw.notna())
    assert result[
        (result.metric == "depth_um") & (result.beam_um == 100)
    ].raw_error.abs().mean() == pytest.approx(66.277396, abs=1.0e-6)


def test_same_case_paired_retry_varies_beam():
    items = [("A", [195.0, 0.4, d], {}) for d in (90.0, 100.0, 110.0)]
    rows = [
        {
            "case": n,
            "inputs": x,
            "settings": {"pad_um": pad},
            "warnings": ["boundary_heating"] if x[2] == 90 and pad == 60 else [],
        }
        for pad in (60.0, 100.0)
        for n, x, _ in items
    ]
    data = {"signature": "test", "attempts": rows}
    assert check(data, "test", items) == rows[3:]
    with pytest.raises(ValueError):
        check({"signature": "test", "attempts": rows[:-1]}, "test", items)


def test_independent_training_intervals():
    df = paired_scores()
    assert len(replicate_sd()) == 21
    for row in df.itertuples():
        pred = prediction_interval(df, row)
        assert pred[0] < pred[1] < pred[2]
        assert pred[1] == pytest.approx(row.scaling)
        altered = df.copy()
        altered.loc[row.Index, "measured"] += 20
        assert prediction_interval(altered, row) == pred


def test_2022_pad_replay_and_manifest():
    saved = json.loads(pads.FORECAST.read_text())
    assert saved["digest"] == pads.digest()
    assert saved["quadrature_error_K"] < 1.0e-6
    assert len(saved["predictions"]) == 186
    restored = pads.forecasts()
    for a, b in zip(saved["predictions"], restored["predictions"], strict=True):
        assert a == pytest.approx(b)
    report = json.loads(Path("docs/v4-pads.json").read_text())
    assert report["forecast"] == sha256(pads.FORECAST.read_bytes()).hexdigest()
    assert sum(r["matched"] for r in report["results"]) == 372
    if pads.SOURCE.exists():
        assert pads.score() == report


@pytest.mark.parametrize("axis,x,count", [("X", 1.3, 47), ("Y", 2.9, 23)])
def test_heat_kernel_uses_only_earlier_tracks(axis, x, count):
    a = pads.memory(axis, x)
    assert len(a) == count and a[0] == 0 and a[1:].min() > 0
    assert pads.factors(a)[0] == 1
    assert pads.factors(a)[1:].min() > 1
    with pytest.raises(ValueError):
        pads.memory(axis, 10.0)


def test_transfer_manifest_and_supplied_uncertainties():
    raw = pad_transfer.PLAN.read_bytes()
    assert (
        sha256(raw).hexdigest()
        == "7641011216a8004762dd6d7862009525044774562d27dbdff5f547070c8563c0"
    )
    plan = json.loads(raw)
    assert len(plan["predictions"]) == 1080
    scores = pd.read_csv("docs/v4-4103.csv")
    assert len(scores) == 24
    assert (scores.within_expanded <= scores.with_uncertainty).all()
    assert np.all(scores.groupby("model").matched.sum() == 963)
    assert np.all(scores.groupby("model").expected.sum() == 1080)
    if pads.SOURCE.exists() and all(
        (pad_transfer.ROOT / f).exists() for f in pad_transfer.FILES
    ):
        pd.testing.assert_frame_equal(scores, pad_transfer.score())


def test_warm_and_cold_limiting_cases():
    for n in (1.0, 5.0):
        fast = pad_transfer.rise(n, 0.46, 0.75)
        slow = pad_transfer.rise(n, 0.46, 5.0)
        assert fast[0] == slow[0] == 0
        assert np.all(fast[1:] > slow[1:])
        np.testing.assert_allclose(
            fast, pad_transfer.rise(n, 0.46, 0.75, n=96), atol=1.0e-7
        )
    with pytest.raises(ValueError):
        pad_transfer.rise(1.0, 0.98, 0.75)


def test_external_error_includes_missing_and_failed():
    df = pd.DataFrame(
        {"width of melt pool": [np.nan, 50.0], "depth of meltpool": [11.0, 12.0]}
    )
    runs = [
        ("A", 0, [{"warnings": [], "interpolated": {"depth_um": 15.0}}]),
        ("A", 1, [{"error": "surface"}]),
    ]
    row = summarize(runs, df)[0]
    assert row["count"] == 2 and row["failures"] == {"surface": 1}
    assert row["metrics"]["width_um"]["missing"] == 1
    assert row["metrics"]["width_um"]["failed_with_measurement"] == 1
    assert row["metrics"]["depth_um"]["mae"] == 4


def test_recoating_preserves_existing_material():
    a = np.zeros((6, 3, 4))
    a[3:] = 1.0
    a[2, 1, 1] = 0.2
    before = a.sum()
    dm = recoat(a, 3, 2, 0.6)
    assert a.sum() == pytest.approx(before + dm)
    assert a[2, 1, 1] == pytest.approx(0.68)
    with pytest.raises(ValueError):
        simulate(180.0, 0.96, 90.0, layers=2, thickness_um=19.0)


def test_heated_layer_controls_and_optional_device():
    d = json.loads(Path("docs/v4-recoat.json").read_text())
    assert d["signature"] == signature()
    assert len(d["attempts"]) == 6
    for r in d["attempts"]:
        assert "error" not in r
        assert (
            max(
                abs(r[k])
                for k in (
                    "mass_residual",
                    "thermal_residual",
                    "optical_residual",
                    "div_dt",
                )
            )
            < 1.0e-8
        )
        if len(r["layers"]) > 1:
            assert r["layers"][1]["initial_peak_K"] > 300
            assert r["layers"][1]["repeat_hot_area_um2"] > 0
    gpu = json.loads(Path("docs/v4-device.json").read_text())
    assert gpu["signature"] == signature()
    assert len(gpu["field_errors"]) == 12 and max(gpu["field_errors"]) < 1.0e-9
    for r in gpu["comparisons"]:
        for k in ("peak_K", "absorbed_J", "evaporated_kg"):
            assert r["cpu"][k] == pytest.approx(r["gpu"][k], rel=1.0e-6, abs=1.0e-18)
