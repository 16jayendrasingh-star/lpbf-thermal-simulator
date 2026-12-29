"""Checks for matching, extraction, rejection and the CLI's resolution status."""

import json
from dataclasses import replace

import numpy as np
import pytest

from lpbf import resolution
from lpbf.flow.sections import Measurements
from lpbf.simulate import main
from lpbf.simulation import FlowSettings, Scan
from lpbf.studies import stability, substrate


@pytest.fixture
def quartet():
    # Section 5 already has all four runs in the original fine studies.
    records = stability.candidate("resolution") + stability.candidate("finest")
    indexed = {
        (r["settings"]["h_um"], r["settings"]["step_us"]): r
        for r in records
        if r["case"] == "section5"
    }
    return {name: indexed[level] for name, level in resolution.LEVELS.items()}


def test_width_failure_does_not_hide_passing_depth(quartet):
    rows = resolution.assess(quartet)
    assert len(rows) == 4
    for row in rows:
        assert row["passed"] == (row["metric"] == "depth_um")
    assert rows[1]["mesh_4_to_3p5"] == pytest.approx(9.944918, abs=1e-6)


def test_local_checks_require_matched_controls(quartet):
    quartet["fine"]["settings"]["pad_um"] = 100
    with pytest.raises(ValueError, match="Unmatched"):
        resolution.assess(quartet)


def test_clipped_time_pair_or_warning_cannot_pass(quartet):
    quartet["half"]["ceiling_us"] = 0.04
    assert not resolution.assess(quartet)
    quartet["half"]["ceiling_us"] = 0.05
    quartet["fine"]["warnings"].append("boundary_heating")
    assert not resolution.assess(quartet)


def test_limits_are_strict_on_both_planes(quartet):
    for row in quartet.values():
        for key in ("interpolated", "midpoint"):
            row[key].update(width_um=100, depth_um=80)
    assert all(r["passed"] for r in resolution.assess(quartet))
    quartet["half"]["midpoint"]["width_um"] += 3
    quartet["coarse"]["interpolated"]["depth_um"] -= 5
    assert [r["passed"] for r in resolution.assess(quartet)] == [
        False,
        True,
        True,
        False,
    ]


def test_live_cli_returns_nonzero_for_sensitive_geometry(
    quartet, monkeypatch, tmp_path, capsys
):
    controls = {level: quartet[k] for k, level in resolution.LEVELS.items()}
    monkeypatch.setattr(
        "lpbf.simulation.solve_flow",
        lambda scan, opts: controls[opts.h_um, opts.step_us],
    )
    cfg = tmp_path / "settings.json"
    cfg.write_text(json.dumps(quartet["base"]["settings"]))
    code = main(
        ["flow", "325", "0.96", "67", "--check-resolution", "--settings", str(cfg)]
    )
    result = json.loads(capsys.readouterr().out)
    assert code == 1 and result["status"] == "unresolved"
    assert result["numerical_convergence"] == "sensitive"
    assert len(result["resolution_runs"]) == 3
    assert result["resolution_checks"] == resolution.assess(quartet)


def test_resource_preflight_precedes_all_solves(monkeypatch):
    monkeypatch.setattr(resolution, "run", lambda *_: pytest.fail("started solver"))
    options = FlowSettings(h_um=4, step_us=0.1, pad_um=100)
    with pytest.raises(ValueError, match="resource"):
        resolution.checked_flow(Scan(285, 0.96, 67), options)
    with pytest.raises(ValueError, match="require"):
        resolution.checked_flow(Scan(285, 0.96, 67), replace(options, h_um=5))


def test_substrate_projection_excludes_uplift_without_mutating_history():
    scan = Scan(285, 0.96, 67)
    planes = Measurements((10, 12, 12), 4, scan, FlowSettings())
    planes.middle[3, 2:10] = 1800
    planes.middle[4:7, 4:8] = 1800
    before = planes.middle.copy()
    full = planes.measure(before)
    restricted = substrate.substrate(planes)
    assert restricted["width_um"] == pytest.approx(full["width_um"] - 40)
    assert restricted["depth_um"] == full["depth_um"]
    np.testing.assert_array_equal(planes.middle, before)


def test_failure_in_control_is_visible_and_cannot_pass(quartet, monkeypatch):
    def solve(scan, settings):
        if settings.h_um == 3.5:
            raise ArithmeticError("failed refinement")
        return quartet["base"]

    monkeypatch.setattr("lpbf.simulation.solve_flow", solve)
    record = resolution.checked_flow(
        Scan(*quartet["base"]["inputs"]), FlowSettings(**quartet["base"]["settings"])
    )
    assert record["status"] == "unresolved"
    assert record["resolution_checks"] == []
    assert record["resolution_runs"]["fine"]["error"] == "failed refinement"
    assert record["runtime_s"] >= record["base_runtime_s"]


def test_command_rejects_nonflow_and_conflicting_mesh(tmp_path):
    with pytest.raises(SystemExit, match="2"):
        main(["thermal", "180", "1.2", "90", "--check-resolution"])
    settings = tmp_path / "settings.json"
    settings.write_text('{"h_um": 10}')
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "flow",
                "180",
                "1.2",
                "90",
                "--settings",
                str(settings),
                "--check-resolution",
            ]
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [("cfl", 0.80001, "CFL"), ("max_gas_travel_cells", 0.5001, "gas travel")],
)
def test_invalid_transport_is_rejected_even_with_closed_balances(
    quartet, field, value, message
):
    quartet["base"][field] = value
    with pytest.raises(ArithmeticError, match=message):
        resolution.assess(quartet)


@pytest.mark.parametrize("air", [1, 3, 5])
@pytest.mark.parametrize("alloy", ["IN718", "Ti64", "IN625"])
def test_public_plate_projection_matches_independent_mask(air, alloy):
    from lpbf.simulation import plate_section

    scan = Scan(285, 0.96, 67, alloy)
    planes = Measurements((12, 12, 12), air, scan, FlowSettings())
    assert plate_section(planes) == substrate.substrate(planes)
    planes.middle[air - 1 : air + 4, 3:9] = scan.material.solidus + 300
    planes.middle[air - 1, 1:11] = scan.material.solidus + 400
    assert plate_section(planes) == pytest.approx(substrate.substrate(planes))


def test_full_time_study_and_both_planes():
    local = stability.local_checks()
    assert len(local) == 28
    assert not local.duplicated(["case", "plane", "metric"]).any()
    for _, frame in local.groupby("plane"):
        depth = frame.loc[frame.metric == "depth_um"]
        width = frame.loc[frame.metric == "width_um"]
        assert len(depth) == 7 and depth.status.eq("pass").all()
        assert width.loc[width.status == "pass", "case"].tolist() == ["section1"]
        assert set(width.loc[width.time_4 >= 3, "case"]) == {"section2", "section6"}


def test_repeated_grid_controls_must_agree(monkeypatch):
    original = stability.candidate

    def altered(group):
        rows = original(group)
        if group == "time4":
            rows[0]["midpoint"]["width_um"] += 1
        return rows

    monkeypatch.setattr(stability, "candidate", altered)
    with pytest.raises(ValueError, match="Changed repeated control"):
        stability.resolution_runs()


def test_plate_study_preserves_measurements_and_failed_time_pairs():
    from lpbf.studies import benchmark, plate

    data = benchmark.load(plate.OUTPUT)
    result = plate.comparison(data)
    assert len(result) == 14 and len(data["attempts"]) == 28
    assert result.mesh_5_to_4.max() < 5
    assert result.mesh_4_to_3p5.max() < 5
    assert set(result.loc[result.status == "fail", "case"]) == {"section0", "section2"}
    assert result.loc[result.metric == "depth_um", "status"].eq("pass").all()
    assert result.loc[result.metric == "width_um", "time_4"].max() > 3.7
    data["attempts"][0]["midpoint"]["depth_um"] += 1
    with pytest.raises(ValueError, match="Changed original"):
        plate.checked_rows(data)


def test_sensitive_substrate_does_not_silently_pass(quartet, monkeypatch):
    def solve(scan, settings):
        row = quartet["base"]
        return dict(
            row,
            ceiling_us=settings.step_us,
            substrate=dict(
                row["midpoint"], width_um=100 if settings.h_um == 4 else 106
            ),
        )

    monkeypatch.setattr("lpbf.simulation.solve_flow", solve)
    result = resolution.checked_flow(
        Scan(*quartet["base"]["inputs"]), FlowSettings(**quartet["base"]["settings"])
    )
    assert all(check["passed"] for check in result["resolution_checks"])
    assert not result["substrate_checks"][1]["passed"]
    assert result["status"] == "unresolved"


def test_followup_covers_only_two_flagged_cases_and_keeps_limits():
    from lpbf.studies import benchmark, plate_time

    data = benchmark.load(plate_time.OUTPUT)
    table = plate_time.comparison(data)
    assert len(table) == 6 and table.status.eq("pass").all()
    assert set(table.case) == {"section0", "section2"}
    assert table.limit_um.eq(3).all()
    assert table.depth_um.max() == pytest.approx(2.841, abs=1e-3)
    data["attempts"][0]["ceiling_us"] = 0.05
    with pytest.raises(ValueError, match="ceiling"):
        plate_time.comparison(data)
