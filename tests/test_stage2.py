import json
from pathlib import Path

import numpy as np
import pytest

from lpbf.alloy import eval_ti64_ref, load_ti64, run_alloy, ti64_properties
from lpbf.resolved import run as resolved_run
from lpbf.stage3_study import in625_properties
from lpbf.study_keys import archive_key
from lpbf.ti64_study import _digest_sources, roc_auc


def test_ti64_properties_monotone_and_limits():
    cfg = load_ti64()
    props = ti64_properties(cfg)
    assert np.all(np.diff(props["H"]) > 0)
    assert np.all(np.diff(props["P"]) > 0)
    k_mid, cp_mid = eval_ti64_ref(cfg, cfg["ref_T_mid_K"])
    assert 15.0 < k_mid < 22.0
    assert 650.0 < cp_mid < 760.0
    k_liq, cp_liq = eval_ti64_ref(cfg, 3000.0)
    assert k_liq == pytest.approx(33.4)
    assert cp_liq == pytest.approx(831.0)
    # Latent heat check across [T_s, T_l].
    h_s, h_l = np.interp([cfg["solidus_K"], cfg["liquidus_K"]], props["t"], props["H"])
    assert (h_l - h_s) > cfg["latent_J_kg"]


def test_alloy_validation_and_energy_conservation():
    props = ti64_properties(load_ti64())
    with pytest.raises(ValueError, match="stability"):
        run_alloy(
            props,
            power_W=200.0,
            speed_m_s=0.8,
            d4sigma_um=95.0,
            absorptivity=0.35,
            h_um=5.0,
            step_us=2.0,
        )
    with pytest.raises(ValueError, match="Beam radius"):
        run_alloy(
            props,
            power_W=200.0,
            speed_m_s=0.8,
            d4sigma_um=20.0,
            absorptivity=0.35,
            h_um=10.0,
            step_us=0.5,
        )
    out = run_alloy(
        props,
        power_W=180.0,
        speed_m_s=0.8,
        d4sigma_um=95.0,
        absorptivity=0.35,
        h_um=12.0,
        step_us=1.0,
        margin_um=300.0,
    )
    assert abs(out["residual"]) < 1e-8
    assert out["width_um"] > 0 and out["depth_um"] > 0
    assert out["boiling_proxy"] == (out["peak_face_K"] > props["t_v"])


def test_alloy_matches_resolved_in625():
    ref = resolved_run(179.2, 0.8, 170.0, 10.0, 0.5, "control", 450.0)
    got = run_alloy(
        in625_properties(),
        power_W=179.2,
        speed_m_s=0.8,
        d4sigma_um=170.0,
        absorptivity=0.30,
        h_um=10.0,
        step_us=0.5,
        margin_um=450.0,
    )
    assert got["width_um"] == pytest.approx(ref["width_um"], abs=0.05)
    assert got["depth_um"] == pytest.approx(ref["depth_um"], abs=0.05)
    assert got["peak_face_K"] == pytest.approx(ref["peak_face_K"], abs=0.5)


def test_roc_auc_exact():
    assert roc_auc([1.0, 2.0, 3.0, 4.0], [0, 0, 1, 1]) == pytest.approx(1.0)
    assert roc_auc([4.0, 3.0, 2.0, 1.0], [0, 0, 1, 1]) == pytest.approx(0.0)
    assert roc_auc([1.0, 1.0, 1.0, 1.0], [0, 0, 1, 1]) == pytest.approx(0.5)
    assert roc_auc([1.0, 2.0], [1, 1]) is None


def test_stage2_artifact_integrity():
    path = Path("docs/v2_ti64_stage2.json")
    assert path.exists()
    data = json.loads(path.read_text())
    current = _digest_sources()
    assert data["source_digest"] in {current, archive_key(current)}
    assert data["sweep"]["n_total"] == 121
    assert len(data["grid"]) == 121
    cun = data["cunningham_2019_summary"]
    dil = data["dilip_2017_summary"]
    assert cun["n_total"] == 70
    assert sum(cun["error_counts"].values()) == cun["n_failed"]
    assert dil["n_total"] == 16
    assert sum(dil["error_counts"].values()) == dil["n_failed"]
    assert data["classification_summary"]["n_binary_eval"] > 50
    for rec in data["grid"]:
        if rec["status"] == "ok":
            assert abs(rec["residual"]) < 1e-8
    for lbl in ("Ti-A", "Ti-B", "Ti-C"):
        assert data["solidification_gr"][lbl]["n_points"] > 5
