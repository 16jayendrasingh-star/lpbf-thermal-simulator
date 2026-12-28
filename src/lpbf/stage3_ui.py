"""Streamlit view for Stage 3 v2: Sobol UQ, Bayesian (A,sigma), BO & IN718."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st


def render():
    path = Path("docs/v2_stage3.json")
    if not path.exists():
        st.error("Stage 3 output not found. Run `python -m lpbf.stage3_study`.")
        return
    data = json.loads(path.read_text())
    sob = data["sobol_uq"]
    bay = data["bayesian_identifiability"]
    bo = data["constrained_bo"]
    in718 = data["in718_amb2022"]

    st.subheader(
        "Global UQ, Bayesian Identifiability, Continuous BO & IN718 (v2 · Stage 3)"
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Sobol direct FVM runs",
        sob["n_fvm_evals"],
        f"max |res| {sob['max_abs_residual']:.1e}",
    )
    c2.metric(
        "Bayes P(T_A > 3186 K)",
        f"{bay['predictive']['A']['prob_exceeds_boiling_proxy']:.2%}",
        f"ESS {bay['effective_sample_size']:.1f}",
    )
    bo_s = bo["summary"]["constrained_bo"]
    c3.metric(
        "BO mean best |D−45|",
        f"{bo_s['mean_final_best']:.2f} µm",
        f"vs LHS {bo['summary']['lhs']['mean_final_best']:.2f} µm",
    )
    c4.metric(
        "IN718 AMB2022-03",
        f"{in718['n_ok']}/{in718['n_conditions']} ok",
        f"D MAE {in718['depth_mae_um']:.1f} µm"
        if in718["depth_mae_um"] is not None
        else "Keyhole regime",
    )

    st.image("docs/v2_stage3_uq_bo.png")
    st.image("docs/v2_stage3_in718.png")

    with st.expander("Continuous BO benchmark summary & robustness verification"):
        st.dataframe(pd.DataFrame(bo["summary"]).T)
        if bo["best_bo_verification"]:
            st.write(
                "**Best BO optimum verified at 5 µm mesh and A ∈ {0.27, 0.30, 0.33}**"
            )
            st.dataframe(pd.DataFrame(bo["best_bo_verification"]).T)

    with st.expander("Sobol sensitivity tables & IN718 AMB2022-03 conditions"):
        rows = []
        for metric in ("width_um", "depth_um", "peak_face_K"):
            m = sob["sobol_fvm"][metric]
            if m["status"] == "ok":
                for p, s1, st_v in zip(sob["parameters"], m["S1"], m["ST"]):
                    rows.append(
                        {"Metric": metric, "Parameter": p, "S1": s1, "ST": st_v}
                    )
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.dataframe(pd.DataFrame(in718["conditions"]), hide_index=True)
