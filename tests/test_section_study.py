import json
from hashlib import sha256
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pytest

from lpbf import section_study
from lpbf.optics3d import bundle, gaussian_weights
from lpbf.section_study import cases, dimensions
from lpbf.sharp import simulate
from lpbf.sharp_study import digest
from lpbf.track3d import TS


def test_subcell_gaussian_against_analytic_flat_plate():
    # Unit standard deviation. Only part of the beam falls on this domain.
    for n in (1, 2, 3, 4):
        wx = gaussian_weights(4, 1, 0.5, 4, n)
        wy = gaussian_weights(2, 1, 0, 4, n)
        flux, out, rest = bundle(np.zeros((3, 5)), None, 0.3, 32, n, (wy, wx))
        x_integral = np.diff([erf((i - 0.5) / sqrt(2)) for i in range(-2, 3)]) / 2
        expected = np.outer([erf(1 / sqrt(2)) / 2] * 2, x_integral)
        np.testing.assert_allclose(flux, 0.3 * expected, atol=1e-15)
        assert out == pytest.approx(0.7 * expected.sum())
        assert rest == 0
        assert np.all(wx > 0)
        np.testing.assert_allclose(wy, wy[::-1, ::-1], atol=1e-15, rtol=0)
    with pytest.raises(ValueError):
        bundle(np.zeros((3, 5)), None, 0.3, 32, 1, (wy, wx))


def test_weighted_groove():
    nodes = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    wx = gaussian_weights(2, 1, -0.3, 2, 3)
    wy = gaussian_weights(1, 1, 0, 2, 3)
    rays = bundle(nodes, None, 0.3, 32, 3, (wy, wx))
    power = wx.sum(axis=1) * wy.sum()
    np.testing.assert_allclose(rays[0][0], 0.3 * (power + 0.7 * power[::-1]))
    assert rays[1] == pytest.approx(0.49 * power.sum())
    assert rays[2] == 0


def test_interpolated_section():
    peak = np.full((6, 7), TS - 30)
    peak[2:4, 2:5] = TS + 10
    # Edges at indices 1.75 and 4.25, bottom at 3.25, datum at 1.5.
    assert dimensions(peak, 2, 10) == {"width_um": 25, "depth_um": 17.5, "gap_cells": 0}
    peak[:, 3] = TS - 30
    assert dimensions(peak, 2, 10)["gap_cells"] == 1
    assert dimensions(peak * 0, 2, 10)["width_um"] == 0
    peak[-1, 2] = TS
    with pytest.raises(ValueError, match="boundary"):
        dimensions(peak, 2, 10)
    peak[-1, 2] = np.nan
    with pytest.raises(ValueError, match="Invalid"):
        dimensions(peak, 2, 10)


def test_section_capture_and_truncated_beam():
    opts = {
        "span_um": 40,
        "cool_us": 0,
        "samples": 2,
        "integrated_beam": True,
        "h_um": 16,
    }
    section = {}
    r = simulate(100, 1, 150, section=section, **opts)
    assert r == simulate(100, 1, 150, **opts)
    assert abs(r["optical_residual"]) < 1e-10
    assert 0.299 < r["coupling"] < 0.30
    melted = section["peak_K"] >= TS
    assert r["width_um"] == melted.any(axis=0).sum() * 16
    assert section["upstream_K"].shape == melted.shape


def test_section_archive():
    study = json.loads(Path("docs/section-study.json").read_text())
    assert study["solver"] == digest()
    assert (
        study["analysis"]
        == sha256(Path(section_study.__file__).read_bytes()).hexdigest()
    )
    old = json.loads(Path("docs/confined.json").read_text())
    controls = {r["case"]: r for r in old["runs"]}
    assert len(study["runs"]) == 37
    for row, (name, inputs, settings) in zip(study["runs"], cases(), strict=True):
        assert (row["case"], row["inputs"], row["settings"]) == (name, inputs, settings)
        if name in controls:
            assert all(row[k] == v for k, v in controls[name].items())
        for key in ("thermal_residual", "mass_residual", "optical_residual"):
            assert abs(row[key]) < 1e-8
        assert "boundary_heating" not in row["warnings"]
        metric = row["interpolated"]
        assert metric["gap_cells"] == 0
        assert abs(metric["width_um"] - row["width_um"]) <= row["h_um"]
        assert abs(metric["depth_um"] - row["depth_um"]) <= row["h_um"] / 2


def test_frozen_replay():
    from lpbf import beam_replay

    for row in beam_replay.replay(np.ones((26, 26)), 10, 49):
        assert row["original"] == pytest.approx(0.3)
        assert row["integrated"] == pytest.approx(0.3)
        assert row["absorbed_map_l1"] > 0
    study = json.loads(Path("docs/beam-replay.json").read_text())
    assert study["solver"] == digest()
    assert (
        study["analysis"] == sha256(Path(beam_replay.__file__).read_bytes()).hexdigest()
    )
    cases_by_name = {
        r["case"]: r
        for r in json.loads(Path("docs/section-study.json").read_text())["runs"]
    }
    assert len(study["runs"]) == 4
    for r in study["runs"]:
        opts = r["settings"]
        name = ("integrated_" if opts["integrated_beam"] else "") + (
            "section2" if opts["step_us"] == 0.2 else "narrow_half_dt"
        )
        assert all(cases_by_name[name][k] == v for k, v in r["result"].items())
        assert 80 / 0.96 <= r["time_us"] <= 80 / 0.96 + opts["step_us"]
        assert [s["rays_per_cell"] for s in r["replay"]] == [1, 4, 9, 16]
        for s in r["replay"]:
            assert s["max_residual"] < 1e-10
            assert abs(s["original"] - s["integrated"]) <= s["absorbed_map_l1"] + 1e-14
