import json
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

from lpbf.cooling import last_down
from lpbf.resolved import TL, TS, constitutive, face, losses, run, weights


def test_nonuniform_flux_conservation():
    dx = np.array([1.0, 1.0, 1.3, 2.0, 3.0])
    left, right = weights(dx)
    temperature = np.array([340.0, 300.0, 705.0, 512.0, 313.0])
    divergence = left * (np.roll(temperature, 1) - temperature) + right * (
        np.roll(temperature, -1) - temperature
    )
    assert dx @ divergence == pytest.approx(0, abs=1e-12)


def test_liquid_limits_and_latent():
    t, H, P, _ = constitutive(True)
    increments = np.diff(np.interp([TS, TL, TL + 100], t, H))
    assert increments[0] == pytest.approx(290000 + 60 * (500 + 670) / 2)
    assert increments[1] == pytest.approx(50000)
    assert np.diff(np.interp([TL, TL + 100], t, P))[0] == pytest.approx(2320)


def test_flux_root_and_energy():
    t, _, P, _ = constitutive(True)
    temp = np.interp(np.arange(0, P[-1], 8.0), P, t)
    assert losses(298.15) == (0.0, 0.0)
    for initial, q in [(298.15, 3e9), (3050.0, 0.0), (3400.0, 2e10)]:
        p = np.interp(initial, t, P)
        actual, v, r = face(p, q, 5e-6, temp, True)
        target = brentq(
            lambda x, p=p, q=q: np.interp(x, t, P) - p - 2.5e-6 * (q - sum(losses(x))),
            298.15,
            10000,
        )
        assert actual == pytest.approx(target, abs=0.01)
        assert v > 0 and r > 0
    row = run(179.2, 0.8, 170, 15, 2)
    assert row["stored_J"] + row["evap_J"] + row["rad_J"] == pytest.approx(
        row["absorbed_J"], abs=1e-10
    )


def test_time_interpolation_and_incomplete_tracks():
    assert last_down(np.array([1.0, 5.0, 2.0, 6.0, 2.0]), 3.0) == pytest.approx(3.75)
    assert last_down(np.array([1.0, 5.0, 2.0, 6.0]), 3.0) is None
    with pytest.raises(ValueError, match="resolution"):
        run(195, 0.8, 50, 10)


def test_supplement_selection():
    records = json.loads(Path("docs/supplement.json").read_text())["rows"]
    assert len(records) == 31
    assert sum(r["machine"] == "AMMT" for r in records.values()) == 7
    assert all(
        r["machine"] == "AMMT" or r["diameter_um"] >= 120 for r in records.values()
    )


def test_paired_refinement_and_energy_records():
    fine = json.loads(Path("docs/fine.json").read_text())
    for k in "ABC":
        pair = [r for r in fine if r["case"] == k and "probes" not in r]
        assert {r["h_um"] for r in pair} == {3.5, 4.2}
        for key in ("width_um", "depth_um"):
            assert abs(pair[0][key] - pair[1][key]) < 1.0
        histories = [r for r in fine if r["case"] == k and "probes" in r]
        rates = np.array([[p["rate_MK_s"] for p in r["probes"]] for r in histories])
        assert np.all(abs(rates[0] / rates[1] - 1) < 0.05)
    rows = json.loads(Path("docs/resolution.json").read_text())
    for row in rows.values():
        assert abs(row["residual"]) < 1e-8
        if row["model"] != "loss":
            assert row["evap_J"] == row["rad_J"] == 0


def test_all_measurements_reported():
    from lpbf.replication import comparisons

    df = comparisons()
    assert len(df) == 62
    assert df.groupby(["machine", "sheet_row"]).size().eq(2).all()
    assert df.status.eq("ok").all()
    assert df[df.machine == "EOS M270"].shape[0] == 48
