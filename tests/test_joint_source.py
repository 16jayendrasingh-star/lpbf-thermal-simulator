"""Manufactured controls for conservative vapor-source redistribution."""

from dataclasses import replace

import numpy as np
import pytest

from lpbf.flow.accounting import Ledger
from lpbf.flow.settings import FlowSettings, Scan
from lpbf.flow.thermal import average_pressure, distribute_source


@pytest.mark.parametrize("location", [(0, 0), (0, 7), (5, 7)])
def test_planar_source_conservation_and_uniform_ratios(location):
    j, i = location
    source = np.zeros((3, 11, 15))
    source[:, j, i] = [2e-7, 1.8, 4e5]
    after = distribute_source(source, 1.2)
    np.testing.assert_allclose(after.sum(axis=(1, 2)), source[:, j, i], rtol=1e-14)
    assert (after >= 0).all()
    for component in range(3):
        np.testing.assert_allclose(
            after[component] / source[component, j, i], after[0] / source[0, j, i]
        )
    np.testing.assert_array_equal(distribute_source(source, 0), source)


def test_source_is_continuous_at_emission_onset():
    source = np.zeros((3, 11, 11))
    source[:, 5, 5] = [1, 2, 3]
    perturbed = source.copy()
    perturbed[:, 5, 6] = source[:, 5, 5] * 1e-10
    before, after = (distribute_source(s, 1.2) for s in (source, perturbed))
    np.testing.assert_allclose(
        (after - before).sum(axis=(1, 2)), perturbed[:, 5, 6], atol=1e-15
    )
    assert np.max(abs(after - before)) < 3e-10
    masked = [average_pressure(x[2], 1.2) for x in (source, perturbed)]
    assert np.max(abs(masked[0] - masked[1])) > 1


def test_gas_injection_closes_on_inclined_plane():
    """Constant slopes give an independent planar impulse calculation."""
    y, x = np.mgrid[:24, :28]
    depth = 5.0 + 0.2 * x - 0.1 * y
    source = np.zeros((3, *x.shape))
    source[:, 12, 14] = [1e-6, 8, 1e5]
    h, dt = 1e-5, 1e-7
    scan = Scan(285, 0.96, 49)
    expected = np.array([1e-6, 8, 0.2e5 * dt, -0.1e5 * dt])
    for limit in (0.5, 0.1):
        gas = np.zeros((4, *x.shape))
        ledger = Ledger(1, 1, 1)
        options = FlowSettings(joint_source=True, gas_limit=limit)
        ledger.emit(
            gas, distribute_source(source, 1.2), depth, dt, h, scan.material, options
        )
        np.testing.assert_allclose(
            gas.sum(axis=(1, 2)) + ledger.exhaust, expected, rtol=1e-12
        )
        assert ledger.gas_travel <= limit + 1e-10


def test_switch_is_explicit_and_boolean():
    assert not FlowSettings().joint_source
    with pytest.raises(ValueError):
        replace(FlowSettings(), joint_source=1)


def test_source_comparison_holds_other_inputs_fixed():
    from lpbf.studies import benchmark, stability
    from lpbf.studies.flow import jobs

    original = benchmark.load(stability.MODEL.with_name("flow.json"))
    candidate = benchmark.load(stability.MODEL)
    assert candidate == {**original, "joint_source": True}
    for group in ("checks", "refinement", "compare"):
        for base, new in zip(
            jobs(group, original), jobs(group, candidate), strict=True
        ):
            assert base[:2] == new[:2]
            assert new[2] == {**base[2], "joint_source": True}


def test_all_gas_pairs_stable_with_shared_source():
    from lpbf.studies import benchmark, stability
    from lpbf.studies.flow import signature

    rows = stability.candidate("refinement")
    for r in rows:
        assert r["max_gas_travel_cells"] <= r["settings"].get("gas_limit", 0.5) + 1e-10
        assert "error" not in r and r["steps"] > 0
    df = benchmark.refinement_checks(rows)
    gas = df[df.control.str.startswith("gas_limit")]
    assert len(gas) == 6 and gas.status.eq("pass").all()
    assert max(gas.depth_um.max(), gas.width_um.max()) < 3
    assert signature() != benchmark.RETRY_KEY


def test_sources_replay_and_benchmark_coverage():
    from lpbf.studies import stability

    table = stability.predictions()
    results = list(stability.errors(table))
    assert len(results) == 7
    assert all(row["total"] == row["paired"] for row in results)
    assert sum(row["paired"] for row in results) == 35


def test_centered_translation_never_discards_the_leading_half_early():
    from lpbf.window import CenteredWindow

    scan = Scan(285, 1, 67)
    options = FlowSettings(span_um=640, window_um=240)
    sim = CenteredWindow(scan, options, None)
    assert sim.start == 20
    for time, expected in [(0, 0), (119, 0), (131, 1), (321, 20), (521, 40), (639, 40)]:
        sim.move(time * 1e-6)
        assert sim.shift == expected
    assert sim.ledger.discarded == 0
    assert sim.ledger.net_out == 0
    assert np.all(sim.m[sim.air :] == 1)


def test_public_window_uses_delayed_translation():
    from lpbf.simulation import run

    options = FlowSettings(
        span_um=100, window_um=80, cool_us=0, pad_um=0, joint_source=True
    )
    row = run(Scan(100, 2, 67), options)
    assert row["status"] == "ok"
    assert row["diagnostics"]["window_scheme"] == "centered"
    assert row["diagnostics"]["window_shifts"] == 2


def test_original_limits_and_centered_window_with_paired_retries():
    import pandas as pd

    from lpbf.studies import benchmark, flow, stability

    final = stability.candidate("checks")
    assert len(final) == 18
    assert {row["settings"]["pad_um"] for row in final} == {100.0}
    verified = flow.numerical_checks(final, benchmark.load(stability.MODEL))
    saved = pd.read_csv(stability.ROOT / "joint-checks.csv")
    pd.testing.assert_frame_equal(verified, saved, rtol=0, atol=1e-8)
    assert len(verified) == 12 and verified.status.eq("pass").all()
    assert verified.limit_um.tolist() == [5, 3, 5, 3, 3, 3] * 2
    for key in ("width_um", "depth_um"):
        assert (verified[key] < verified.limit_um).all()
    centered = stability.centered_checks()
    assert len(centered) == 2 and centered.status.eq("pass").all()


def test_wrong_solver_digest_rejected():
    from lpbf.studies import benchmark, flow, stability

    data = benchmark.load(stability.ROOT / "joint-refinement.json")
    data["signature"] = benchmark.RETRY_KEY
    with pytest.raises(ValueError, match="Stale"):
        flow.validate(data, "refinement", benchmark.load(stability.MODEL))


def test_fine_example_matches_the_seven_time_pairs():
    from dataclasses import asdict

    from lpbf.flow.materials import configuration
    from lpbf.studies.stability import candidate

    settings = FlowSettings(**configuration("flow-fine.json"))
    rows = candidate("fine")
    examples = [r for r in rows if r["settings"]["step_us"] == settings.step_us]
    assert len(examples) == 7
    for row in examples:
        assert asdict(FlowSettings(**row["settings"])) == asdict(settings)
        assert row["ceiling_us"] == pytest.approx(settings.step_us)
        assert abs(row["thermal_residual"]) < 1e-8


def test_finest_spacing_keeps_conduction_and_resource_limits():
    from lpbf.flow.materials import configuration

    scan = Scan(285, 0.96, 49)
    settings = FlowSettings(**configuration("flow-joint.json"), h_um=3.5, step_us=0.1)
    shape, _, ceiling = settings.domain(scan)
    assert np.prod(shape) == 2871792
    assert ceiling == pytest.approx(1e-7)
    assert replace(settings, step_us=0.2).domain(scan)[2] < 1.03e-7
    with pytest.raises(ValueError, match="resource"):
        replace(settings, pad_um=100).domain(scan)
    with pytest.raises(ValueError, match="mesh"):
        replace(settings, h_um=3.49)
