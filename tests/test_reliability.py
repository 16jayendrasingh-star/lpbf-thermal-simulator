"""Exercise simulation failure boundaries without requiring experimental inputs."""

import json
from dataclasses import asdict

import numpy as np
import pytest

from lpbf.flow import accounting, solver
from lpbf.simulate import main
from lpbf.simulation import FlowSettings, ReducedSettings, Scan, run


def test_vapor_rejection_is_atomic(monkeypatch):
    observations = []
    sim = solver.Simulation(
        Scan(285, 0.96, 67),
        FlowSettings(span_um=40, cool_us=0, pad_um=0),
        lambda *args: observations.append(args[0]),
    )
    dt = sim.dt
    before = asdict(sim.ledger)

    def reject(vapor, *_):
        vapor.fill(9)
        raise ArithmeticError("Unresolved vapor transport")

    def move(*args):
        args[5].fill(7)
        return 0, 0, 0, 0

    with monkeypatch.context() as patch:
        patch.setattr(accounting.gas, "advance", reject)
        patch.setattr(solver.momentum, "advance", move)
        sim.step(0, (0, 0), 1)
    assert sim.dt == dt / 2 and sim.rejected == 1
    assert sim.steps == sim.time == 0 and not observations
    assert not any(x.any() for x in (sim.e, sim.v, sim.gas))
    assert np.all(sim.m[sim.air :] == 1) and not sim.m[: sim.air].any()
    for key, value in asdict(sim.ledger).items():
        np.testing.assert_array_equal(value, before[key])
    sim.step(0, (0, 0), 1)
    assert observations == [0] and sim.time == dt / 2


def test_wide_beam_guard_applies_to_flow_only():
    scan = Scan(195, 0.8, 322.22, "IN625")
    assert run(scan, ReducedSettings())["status"] == "ok"
    failed = run(scan, FlowSettings())
    assert failed["status"] == "failed" and failed["depth_um"] is None
    assert "too wide" in failed["error"]


def test_cli_preserves_failure_record(tmp_path, capsys):
    path = tmp_path / "nested" / "failure.json"
    assert main(["flow", "200", "1", "10", "--output", str(path)]) == 1
    record = json.loads(path.read_text())
    assert record == json.loads(capsys.readouterr().out)
    assert record["status"] == "failed" and "Unresolved beam" in record["error"]


@pytest.mark.parametrize(
    "flag", ["boundary_heating", "beam_missed", "bounce_limit", "unresolved_gas_travel"]
)
def test_live_and_archived_results_share_blocking_flags(flag, monkeypatch):
    from lpbf import simulation
    from lpbf.studies.benchmark import records
    from lpbf.studies.flow import screen

    row = records("compare")[0]
    bad = dict(row, warnings=[flag])
    monkeypatch.setattr(simulation, "solve_flow", lambda *_: bad)
    result = run(Scan(*row["inputs"]), FlowSettings())
    assert result["status"] == "unresolved"
    assert screen(row["case"], "blocked", bad, row, 3)["status"] == "unresolved"


def test_numerical_guard_rejects_corrupted_studies():
    from pathlib import Path

    from lpbf.studies.flow import validate

    study = json.loads(Path("docs/joint-compare.json").read_text())
    model = json.loads(Path("configs/flow-joint.json").read_text())
    row = study["attempts"][0]
    row["thermal_residual"] = float("nan")
    with pytest.raises(ArithmeticError, match="thermal_residual"):
        validate(study, "compare", model)
    row["settings"]["step_us"] = 0.3
    with pytest.raises(ValueError, match="unpaired"):
        validate(study, "compare", model)


def test_reduced_model_screen_and_paired_coverage():
    from lpbf.studies.benchmark import geometry, summary

    df = geometry()
    assert len(df) == 82 and not df.duplicated(["alloy", "case", "metric"]).any()
    assert df.shift_um.max() < 0.5
    scores = summary(df)
    assert set(scores.loc[scores.alloy == "IN718", "paired"]) == {6}
    assert set(scores.loc[scores.alloy == "IN625", "paired"]) == {34}
    assert (scores.total == scores.v4_completed).all()
    assert df.loc[df.v2_status == "failed", "v2"].isna().all()


def test_recovered_refinement_remains_outside_tolerance():
    from lpbf.studies.benchmark import records, refinement_checks

    before = refinement_checks(records("refinement", True))
    after = refinement_checks(records("refinement"))
    idx = (before.case == "section2") & (before.control == "gas_limit 0.125 → 0.1")
    assert before.loc[idx, "status"].item() == "unresolved"
    assert after.loc[idx, "status"].item() == "fail"
    assert after.loc[idx, "depth_um"].item() > 3


def test_eos_relative_path_requires_exact_digests():
    from lpbf.coupled.eos import FORECAST, provenance
    from lpbf.coupled.eos_integrity import verify

    saved = json.loads(FORECAST.read_text())["provenance"]
    assert set(saved) == set(provenance())
    assert all(not key.startswith("/") for key in saved)
    current = provenance()
    verify(saved, current)
    verify(current, current)
    for key in current:
        with pytest.raises(ValueError, match="Changed protocol"):
            verify(saved, {**current, key: "0" * 64})
    for key in saved:
        with pytest.raises(ValueError, match="Changed protocol"):
            verify({**saved, key: "0" * 64}, current)
