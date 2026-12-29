"""V4 coupled solves, domain retries and saved numerical experiments."""

import itertools
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from lpbf.coupled.material import T0
from lpbf.coupled.results import check, paired_scores, runs, summary, usable, value
from lpbf.coupled.solver import Settings, simulate
from lpbf.flow_cases import final_attempts

CASES = (285.0, 0.96, 67.0)
SHORT = {"span_um": 40.0, "cool_us": 2.0, "pad_um": 0.0}


def balanced(row):
    for key in (
        "thermal_residual",
        "optical_residual",
        "mass_residual",
        "gas_mass_residual",
        "gas_energy_residual",
        "div_dt",
    ):
        assert abs(row[key]) < 1.0e-8
    assert 0 < row["coupling"] < 1
    assert 0 < row["central_coupling"] < 1
    assert row["coupling"] + row["escaped"] + row["unresolved"] + row[
        "missed"
    ] == pytest.approx(1.0, abs=1.0e-11)
    assert row["vapor_in_domain_kg"] <= row["mass_loss_kg"] + 1e-18
    assert row["vapor_J"] + row["radiation_J"] < row["absorbed_J"]


@pytest.mark.parametrize(
    "bad",
    [
        {"samples": 1.5},
        {"tracks": True},
        {"step_us": 0.0},
        {"h_um": float("nan")},
        {"angle_deg": 22.0},
        {"gas_layer_um": 0.0},
        {"hatch_um": 0.0},
        {"dwell_us": -1.0},
        {"adaptive": "False"},
        {"solid_absorption": 1.01},
        {"liquid_absorption": 0.0},
        {"wind_m_s": np.inf},
    ],
)
def test_unphysical_or_oversized_solver_settings_rejected(bad):
    with pytest.raises(ValueError):
        Settings(**bad)


def test_resource_and_laser_guards():
    for values in ((285.0, 0.96, 39.0), (-10.0, 0.8, 67.0), (500.0, 0.0, 67.0)):
        with pytest.raises(ValueError, match="laser"):
            Settings().geometry(*values)
    with pytest.raises(ValueError, match="resource"):
        Settings(step_us=1.0e-4).geometry(*CASES)
    with pytest.raises(ValueError, match="resource"):
        Settings(h_um=4.0, tracks=4, span_um=640.0, hatch_um=250.0).geometry(*CASES)


def test_time_ceiling_scales_with_diffusion_and_bounded_motion():
    _, _, base = Settings(h_um=8.0, step_us=2.0).geometry(*CASES)
    _, _, small = Settings(h_um=4.0, step_us=2.0, pad_um=0.0).geometry(*CASES)
    _, _, fast = Settings(h_um=8.0, step_us=2.0, liquid_k=2.0).geometry(*CASES)
    assert small == pytest.approx(base / 4)
    assert fast == pytest.approx(base / 2)


def test_every_accepted_step_has_consistent_state_and_energy():
    steps = []

    def collect(time, dt, track, spot, metal, t, v, flux, levels):
        assert track == 0
        assert t.shape == metal.shape == v.shape[1:]
        assert flux.shape == t.shape[1:] == levels.shape
        assert np.all((metal >= 0) & (metal <= 1.0))
        assert np.all(levels == 1)
        assert (spot is None) == (flux.sum() == 0.0)
        steps.append((time, dt, spot, flux.sum(), t.max()))

    row = simulate(*CASES, observer=collect, **SHORT)
    balanced(row)
    assert row["steps"] == len(steps)
    assert max(s[-1] for s in steps) == row["peak_K"]
    assert sum(s[1] for s in steps) == pytest.approx((40 / 0.96 + 2) * 1.0e-6)
    assert sum(s[1] * s[3] for s in steps) * 285 == pytest.approx(row["absorbed_J"])
    assert row["gas_peak_Pa"] > 0 and row["vapor_in_domain_kg"] > 0
    assert row["mass_loss_kg"] > 0 and row["max_component_m_s"] > 0
    for previous, s in itertools.pairwise(steps):
        assert previous[0] + previous[1] == pytest.approx(s[0], abs=1.0e-15)


def test_no_melting_does_not_require_any_liquid_projection():
    row = simulate(2.0, 1.2, 110.0, **SHORT)
    balanced(row)
    assert row["mean_flow_fraction"] == row["max_component_m_s"] == 0
    assert not row["mass_loss_kg"] and not row["vapor_J"]
    assert row["missed"] > 0.0
    assert row["coupling"] == pytest.approx(0.385 * (1 - row["missed"]), abs=1.0e-12)
    assert row["interpolated"]["width_um"] == row["interpolated"]["depth_um"] == 0


def test_serpentine_hatch_retains_metal_heat_through_dwell():
    positions = [[], []]

    def collect(time, dt, track, spot, *args):
        if spot:
            positions[track].append(spot)

    row = simulate(
        *CASES, **SHORT, tracks=2, hatch_um=80.0, dwell_us=1.3, observer=collect
    )
    balanced(row)
    a, b = row["passes"]
    assert [a["y_um"], b["y_um"]] == pytest.approx([-40.0, 40.0])
    assert a["skin_start_K"] == T0 and b["skin_start_K"] > T0
    assert b["start_us"] == pytest.approx(40 / 0.96 + 1.3)
    assert (a["coupling"] + b["coupling"]) * 0.5 == pytest.approx(row["coupling"])
    assert np.all(np.diff(np.array(positions[0])[:, 1]) > 0)
    assert np.all(np.diff(np.array(positions[1])[:, 1]) < 0)


def test_no_vapor_feedback_moves_all_emitted_energy_to_exhaust():
    row = simulate(*CASES, **SHORT, vapor_feedback=False)
    balanced(row)
    assert row["gas_peak_Pa"] == row["vapor_in_domain_kg"] == 0
    assert row["mass_loss_kg"] > 0
    assert "vapor_escapes" in row["warnings"]


def test_thermal_adaptation_tracks_motion_without_losing_volume_or_energy():
    row = simulate(*CASES, **SHORT, adaptive=True)
    balanced(row)
    assert row["regrids"] > 0
    assert 0 < row["mean_fine_fraction"] < 1


def test_cropped_and_full_pressure_projection_fields_agree():
    def fields(local):
        data = []

        def collect(time, dt, track, spot, m, t, v, flux, level):
            if len(data) == 0 or time + dt >= 43e-6:
                data.append((m.copy(), t.copy(), v.copy(), flux.copy()))

        r = simulate(*CASES, **SHORT, local_flow=local, observer=collect)
        return r, data

    a, first = fields(True)
    b, second = fields(False)
    assert a["mean_flow_fraction"] < 0.5 and b["mean_flow_fraction"] == 1.0
    for frame, other in zip(first, second, strict=True):
        for x, y in zip(frame, other, strict=True):
            np.testing.assert_allclose(x, y, rtol=1.0e-11, atol=1.0e-10)
    for key in ("absorbed_J", "peak_K", "max_displacement_um", "vapor_J"):
        assert a[key] == pytest.approx(b[key], rel=1.0e-12)


@pytest.mark.parametrize(
    ("group", "n"),
    [
        ("capillary", 28),
        ("coupled", 28),
        ("controls", 26),
        ("resolution", 30),
        ("hatch", 5),
    ],
)
def test_full_comparisons_have_intact_inputs_and_balances(group, n):
    records = runs(group)
    assert len(records) == n
    for r in records:
        assert usable(r)
        assert r["cfl"] <= 1
        if group != "capillary":
            balanced(r)
            assert "single_valued_surface" in r["warnings"]
        else:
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


def test_domain_retry_keeps_failure_and_never_cherry_picks_predecessor():
    def records(pad, flag):
        return [
            {
                "case": "A",
                "inputs": [1, 2, 3],
                "settings": {"step_us": dt, "pad_um": pad},
                "warnings": ["boundary_heating"] if flag and dt == 0.2 else [],
            }
            for dt in (0.2, 0.1)
        ]

    attempts = [*records(60.0, True), *records(100.0, False)]
    attempts[-1]["error"] = "failed"
    jobs = [("A", [1, 2, 3], {"step_us": dt}) for dt in (0.2, 0.1)]
    study = {"signature": "key", "attempts": attempts}
    result = check(study, "key", jobs)
    assert result == attempts[2:]
    assert np.isnan(value(result[1], "depth_um"))
    with pytest.raises(ValueError, match="Stale"):
        check(study, "different", jobs)
    with pytest.raises(ValueError, match="unpaired"):
        check({"signature": "key", "attempts": attempts[:-1]}, "key", jobs)
    old = deepcopy(study)
    old["attempts"][0]["warnings"] = []
    with pytest.raises(ValueError, match="Unexpected"):
        check(old, "key", jobs)
    with pytest.raises(ValueError, match="Duplicate"):
        final_attempts({"attempts": attempts[::-1]})


def test_comparison_table_uses_distinct_optical_and_geometry_settings():
    df = paired_scores()
    saved = pd.read_csv("docs/v4-coupled.csv", dtype={"campaign": str, "setting": str})
    pd.testing.assert_frame_equal(df, saved)
    assert len(df) == 35
    original = df[df.campaign == "2022"]
    narrow = original[
        (original.metric == "width_um") & (original.beam_um == 49.0)
    ].iloc[0]
    assert abs(narrow.coupled - narrow.coupled_half) < 0.5
    assert set(original[original.central_60_pct.notna()].metric) == {"coupling_pct"}
    assert set(original[original.coupled_half.notna()].metric) == {
        "width_um",
        "depth_um",
    }
    broken = original.copy()
    broken.loc[broken.index[0], "coupled"] = np.nan
    assert summary(broken, ["coupled"]).matched.sum() == 20
