from dataclasses import replace
from math import exp, log, sqrt

import pytest

from lpbf.target_models import (
    METRICS,
    Observation,
    Setting,
    feature,
    fit,
    predict,
    thickness,
)


def field(p=285, v=0.96, d=67):
    return {
        "inputs": [p, v, d],
        "coupling": 0.5,
        "absorbed_J": 0.02,
        "vapor_J": 0.004,
        "warnings": ["properties_extrapolated"],
    }


@pytest.mark.parametrize(
    "args",
    [
        (0, 1, 70),
        (280, -1, 70),
        (280, 1, 0),
        (float("nan"), 1, 67),
        (285, float("inf"), 67),
    ],
)
def test_invalid_process_settings(args):
    with pytest.raises(ValueError):
        Setting(*args)


@pytest.mark.parametrize(
    "metric,analytic,hybrid",
    [
        ("width_um", sqrt(200 * 64), sqrt(80 * 64)),
        ("depth_um", 200 / 512, 80 / 64),
        ("coupling_pct", sqrt(200) / 64**0.75, log(2)),
    ],
)
def test_hand_calculation(metric, analytic, hybrid):
    x = Setting(200, 1, 64)
    assert feature(x, metric) == pytest.approx(analytic)
    assert feature(x, metric, field(200, 1, 64)) == pytest.approx(hybrid)


@pytest.mark.parametrize("lost", [-1e-3, 0.02, 0.021, float("nan")])
def test_invalid_vapor_budget(lost):
    with pytest.raises(ValueError, match="energy"):
        feature(Setting(285, 0.96, 67), "depth_um", {**field(), "vapor_J": lost})


@pytest.mark.parametrize("metric", METRICS)
def test_response_to_vaporization(metric):
    x = Setting(285, 0.96, 67)
    dry = feature(x, metric, {**field(), "vapor_J": 0})
    factor = {"depth_um": 0.8, "width_um": sqrt(0.8), "coupling_pct": 1}
    assert feature(x, metric, field()) == pytest.approx(dry * factor[metric])


@pytest.mark.parametrize("a", [0, 1, 1.1, float("nan")])
def test_optical_domain(a):
    with pytest.raises(ValueError, match="fraction"):
        thickness(a)


@pytest.mark.parametrize("a", [1e-12, 0.45, 0.9999999])
def test_optical_inversion(a):
    y = predict(1, "coupling_pct", Setting(285, 0.96, 67), {**field(), "coupling": a})
    assert y == pytest.approx(100 * a, rel=1e-12, abs=0)


def observations(metric="width_um", hybrid=True):
    rows = []
    for i in range(6):
        d = 50 + 5 * i
        x = Setting(280, 1, d)
        r = field(280, 1, d)
        r["coupling"] = 0.3 + 0.05 * i
        value = feature(x, metric, r if hybrid else None) * 1.4
        if metric == "coupling_pct":
            value = 100 * (1 - exp(-value))
        rows.append(Observation(x, value, r, metric, "2022"))
    return rows


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("hybrid", [True, False], ids=["solver", "scaling"])
def test_recovers_known_coefficient(metric, hybrid):
    samples = observations(metric, hybrid)
    assert fit(samples, metric, hybrid=hybrid) == pytest.approx(1.4)


def test_repeated_setting_with_different_outcome():
    train = observations()
    train.append(replace(train[0], measured=30))
    with pytest.raises(ValueError, match="repeated"):
        fit(train, "width_um", hybrid=True)


def test_excluded_inputs():
    train = observations()
    with pytest.raises(ValueError, match="overlapping"):
        fit(train, "width_um", hybrid=True, exclude=train[-1].setting)


@pytest.mark.parametrize(
    "updates",
    [
        {"metric": "depth_um"},
        {"campaign": "Supplement"},
        {"campaign": "2024"},
        {"measured": float("nan")},
        {"measured": 0},
        {"simulation": field(d=80)},
        {"simulation": {**field(), "warnings": ["boundary_heating"]}},
        {"simulation": {"error": "Conservation check failed"}},
    ],
)
def test_fit_rejects_invalid_training_data(updates):
    train = observations()
    train[0] = replace(train[0], **updates)
    with pytest.raises(ValueError):
        fit(train, "width_um", hybrid=True)
