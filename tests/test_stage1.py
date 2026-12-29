import json
from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest

from lpbf.analytical import eagar_tsai, eagar_tsai_dimensions, rosenthal
from lpbf.printability import _digest_sources
from lpbf.regimes import (
    KING_TO_HANN_FACTOR,
    aspect_ratio,
    balling_ratio,
    classify_point,
    keyhole_threshold_power,
    lof_index,
    normalized_enthalpy,
    peclet_number,
    solidification_gr,
)
from lpbf.solver import Case
from lpbf.study import reference
from lpbf.study_keys import archive_key


def test_rosenthal_pde_and_singularity():
    p, v, a, k, alpha, t0 = 180.0, 0.8, 0.3, 20.8, 4.177e-6, 298.15
    with pytest.raises(ValueError, match="singular"):
        rosenthal(
            0.0,
            0.0,
            0.0,
            power_W=p,
            speed_m_s=v,
            absorptivity=a,
            k_W_mK=k,
            alpha_m2_s=alpha,
            initial_K=t0,
        )
    # Check steady moving-frame PDE: v * dT/dx + alpha * laplacian(T) = 0 away from origin.
    x0, y0, z0, h = -150e-6, 60e-6, 40e-6, 1e-6

    def f(x, y, z):
        return rosenthal(
            x,
            y,
            z,
            power_W=p,
            speed_m_s=v,
            absorptivity=a,
            k_W_mK=k,
            alpha_m2_s=alpha,
            initial_K=t0,
        )

    t_c = f(x0, y0, z0)
    dtx = (f(x0 + h, y0, z0) - f(x0 - h, y0, z0)) / (2 * h)
    lap = (
        f(x0 + h, y0, z0)
        + f(x0 - h, y0, z0)
        + f(x0, y0 + h, z0)
        + f(x0, y0 - h, z0)
        + f(x0, y0, z0 + h)
        + f(x0, y0, z0 - h)
        - 6 * t_c
    ) / (h * h)
    residual = v * dtx + alpha * lap
    assert abs(residual) < 1e-3 * abs(v * dtx)


def test_eagar_tsai_matches_reference_and_rosenthal():
    sc = Case(**json.loads(Path("configs/ammt-b.json").read_text()))
    t_end = sc.track_m / sc.speed_m_s
    ref = reference(sc, t_end, 0.0003, 30e-6, 20e-6)
    et = eagar_tsai(
        0.0003 - sc.track_m / 2.0,
        30e-6,
        20e-6,
        power_W=sc.power_W,
        speed_m_s=sc.speed_m_s,
        radius_m=sc.radius_m,
        absorptivity=sc.absorptivity,
        k_W_mK=sc.k_W_mK,
        rho_kg_m3=sc.density_kg_m3,
        cp_J_kgK=sc.cp_J_kgK,
        initial_K=sc.initial_K,
        time_s=t_end,
    )
    assert et == pytest.approx(ref, abs=1e-9)

    ros = rosenthal(
        -0.0005,
        100e-6,
        100e-6,
        power_W=sc.power_W,
        speed_m_s=sc.speed_m_s,
        absorptivity=sc.absorptivity,
        k_W_mK=sc.k_W_mK,
        alpha_m2_s=sc.alpha,
        initial_K=sc.initial_K,
    )
    et_narrow = eagar_tsai(
        -0.0005,
        100e-6,
        100e-6,
        power_W=sc.power_W,
        speed_m_s=sc.speed_m_s,
        radius_m=5e-6,
        absorptivity=sc.absorptivity,
        k_W_mK=sc.k_W_mK,
        rho_kg_m3=sc.density_kg_m3,
        cp_J_kgK=sc.cp_J_kgK,
        initial_K=sc.initial_K,
    )
    assert et_narrow == pytest.approx(ros, abs=0.5)
    zero = eagar_tsai_dimensions(
        power_W=0.0,
        speed_m_s=0.8,
        radius_m=85e-6,
        absorptivity=0.3,
        k_W_mK=20.8,
        rho_kg_m3=8440,
        cp_J_kgK=590,
        initial_K=298.15,
        solidus_K=1563.15,
    )
    assert zero["width_m"] == zero["depth_m"] == zero["length_m"] == 0.0


def test_regimes_conventions_and_classification():
    kw = {
        "power_W": 195.0,
        "speed_m_s": 0.8,
        "d4sigma_m": 80e-6,
        "absorptivity": 0.30,
        "rho_kg_m3": 8440.0,
        "cp_J_kgK": 590.0,
        "k_W_mK": 20.8,
        "melt_K": 1563.15,
        "initial_K": 298.15,
    }
    b_king = normalized_enthalpy(**kw, convention="king_sigma")
    b_hann = normalized_enthalpy(**kw, convention="hann_w0")
    assert b_king / b_hann == pytest.approx(KING_TO_HANN_FACTOR, rel=1e-12)
    p_thr = keyhole_threshold_power(
        0.8,
        d4sigma_m=80e-6,
        absorptivity=0.30,
        rho_kg_m3=8440.0,
        cp_J_kgK=590.0,
        k_W_mK=20.8,
        melt_K=1563.15,
        initial_K=298.15,
        threshold=30.0,
    )
    assert normalized_enthalpy(
        **{**kw, "power_W": p_thr}, convention="king_sigma"
    ) == pytest.approx(30.0, rel=1e-12)
    assert peclet_number(0.8, 20e-6, 4e-6) == pytest.approx(2.0)
    assert lof_index(100e-6, 40e-6, 100e-6, 0.0 + 1e-12) == pytest.approx(1.0, abs=1e-9)
    assert lof_index(0.0, 40e-6, 90e-6, 30e-6) == float("inf")
    assert aspect_ratio(40e-6, 100e-6) == pytest.approx(0.4)
    assert balling_ratio(350e-6, 100e-6) == pytest.approx(3.5)
    assert balling_ratio(None, 100e-6) is None

    c_win = classify_point(
        width_m=140e-6,
        depth_m=40e-6,
        length_m=300e-6,
        peak_K=2800.0,
        dh_hs_king=12.0,
        hatch_m=90e-6,
        layer_m=20e-6,
    )
    assert c_win["regime"] == "conduction_window"
    c_kh = classify_point(
        width_m=140e-6,
        depth_m=90e-6,
        length_m=300e-6,
        peak_K=3500.0,
        dh_hs_king=32.0,
        hatch_m=90e-6,
        layer_m=30e-6,
    )
    assert c_kh["regime"] == "keyhole_risk"
    c_ball = classify_point(
        width_m=120e-6,
        depth_m=35e-6,
        length_m=420e-6,
        peak_K=2900.0,
        dh_hs_king=10.0,
        hatch_m=80e-6,
        layer_m=20e-6,
    )
    assert c_ball["regime"] == "balling_risk" and c_ball["l_over_w"] > pi


def test_solidification_gr_exact_linear_plane():
    # T = 1000 + 2e6 * x - 1e6 * y - 2e6 * z -> exact G = 3e6, R = v * 2/3.
    x = np.linspace(0.0, 5e-4, 21)
    y = np.linspace(0.0, 2e-4, 9)
    z = np.linspace(0.0, 2e-4, 9)
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    T = 1000.0 + 2e6 * X - 1e6 * Y - 2e6 * Z
    pts = solidification_gr(
        T, x, y, z, speed_m_s=0.9, solidus_K=1500.0, beam_x_m=4.5e-4
    )
    assert len(pts) > 0
    for pt in pts:
        assert pt["G_K_m"] == pytest.approx(sqrt(4 + 1 + 4) * 1e6, rel=1e-6)
        assert pt["R_m_s"] == pytest.approx(0.9 * 2.0 / 3.0, rel=1e-6)
        assert pt["cooling_K_s"] == pytest.approx(1.8e6, rel=1e-6)
        assert pt["G_over_R_K_s_m2"] == pytest.approx(3e6 / 0.6, rel=1e-6)


def test_stage1_artifact_integrity():
    path = Path("docs/v2_printability_in625.json")
    assert path.exists()
    data = json.loads(path.read_text())
    current = _digest_sources()
    assert data["source_digest"] in {current, archive_key(current)}
    assert data["sweep"]["n_total"] == 121
    assert len(data["grid"]) == 121
    assert len(data["experimental_regimes"]) == 34
    missing_len = []
    for rec in data["grid"]:
        if rec["status"] == "ok":
            assert abs(rec["residual"]) < 1e-8
            assert rec["width_um"] >= 0 and rec["depth_um"] >= 0
            if rec["length_um"] is None:
                missing_len.append((rec["power_W"], rec["speed_m_s"], rec["regime"]))
    assert missing_len == [
        (60.0, 1.4, "no_melt"),
        (60.0, 1.7, "no_melt"),
        (60.0, 2.0, "no_melt"),
    ]
    assert data["analytical_comparison"]["rms_fvm_vs_et_finite_K"] < 50.0
    for case in ("A", "B", "C"):
        assert data["solidification_gr"][case]["n_points"] >= 10
