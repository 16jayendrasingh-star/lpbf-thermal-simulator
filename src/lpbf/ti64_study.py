"""Stage 2 v2 study: Ti-6Al-4V preregistered validation, printability & G-R.

Follows docs/stage2-protocol.md frozen prior to inspecting any Ti-6Al-4V
outcome column. Raw MeltpoolNet CSVs remain gitignored under data/raw/ and
are never redistributed; only SHA-256 digests, model predictions, and
aggregate/binned validation summaries are written to docs/v2_ti64_stage2.json.
"""

import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .alloy import eval_ti64_ref, load_ti64, run_alloy, ti64_properties
from .regimes import (
    KING_TO_HANN_FACTOR,
    aspect_ratio,
    classify_point,
    normalized_enthalpy,
    peclet_number,
    solidification_gr,
)

REG_CSV = Path("data/raw/meltpoolnet_regression.csv")
CLS_CSV = Path("data/raw/meltpoolnet_classification.csv")
REG_SHA256 = "197b111bcb3c531d38c8dd7ea0d4e1f78c8b6b03e0fd900a5505c2b18414a4f6"
CLS_SHA256 = "5c2a2a719af790acd5f948f7f17c22c806b41f48283ca31e7cdf439c63a2bf80"

# Frozen protocol parameters (docs/stage2-protocol.md).
POWERS_W = [60.0 + 40.0 * i for i in range(11)]  # 60..460 W
SPEEDS_M_S = [0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 1.1, 1.25, 1.4, 1.7, 2.0]
MAP_D4SIGMA_UM = 95.0
MAP_MESH_UM = 7.5
MAP_STEP_US = 0.4
MAP_MARGIN_UM = 400.0
DEFAULT_HATCH_UM = 90.0
DEFAULT_LAYER_UM = 30.0
ALT_HATCH_UM = 110.0
ALT_LAYER_UM = 40.0


def _check_sha256(path, expected):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. See data/README.md for acquisition instructions."
        )
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}: got {actual}, expected {expected}"
        )


def _digest_sources():
    here = Path(__file__).parent
    h = sha256()
    for name in (
        "alloy.py",
        "regimes.py",
        "ti64_study.py",
        "resolved.py",
        "research.py",
    ):
        h.update(name.encode())
        h.update((here / name).read_bytes())
    h.update(Path("configs/ti64.json").read_bytes())
    h.update(Path("uv.lock").read_bytes())
    return h.hexdigest()


def roc_auc(scores, labels):
    """Exact Mann-Whitney U ROC-AUC for binary labels {0, 1}."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    if pos == 0 or neg == 0:
        return None
    ranks = rankdata(s)
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def _binary_metrics(scores, labels, threshold):
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pred = (s >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (tp + tn) / len(y) if len(y) else 0.0
    return {
        "threshold": float(threshold),
        "n": len(y),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": roc_auc(s, y),
    }


def _make_enthalpy_fn(cfg):
    k_mid, cp_mid = eval_ti64_ref(cfg, cfg["ref_T_mid_K"])
    k_rt = float(cfg["ref_k_rt_tab_W_mK"])
    cp_rt = float(cfg["ref_cp_rt_tab_J_kgK"])
    rho = float(cfg["density_kg_m3"])
    t_s = float(cfg["solidus_K"])
    t_0 = float(cfg["initial_K"])
    alpha_mid = k_mid / (rho * cp_mid)

    def calc(power_W, speed_m_s, d4sigma_um, *, rt=False):
        k_val, cp_val = (k_rt, cp_rt) if rt else (k_mid, cp_mid)
        return normalized_enthalpy(
            power_W=power_W,
            speed_m_s=speed_m_s,
            d4sigma_m=d4sigma_um * 1e-6,
            absorptivity=float(cfg["absorptivity_conduction"]),
            rho_kg_m3=rho,
            cp_J_kgK=cp_val,
            k_W_mK=k_val,
            melt_K=t_s,
            initial_K=t_0,
            convention="king_sigma",
        )

    meta = {
        "k_mid_W_mK": float(k_mid),
        "cp_mid_J_kgK": float(cp_mid),
        "alpha_mid_m2_s": float(alpha_mid),
        "h_s_mid_J_m3": float(rho * cp_mid * (t_s - t_0)),
        "k_rt_tab_W_mK": k_rt,
        "cp_rt_tab_J_kgK": cp_rt,
        "h_s_rt_tab_J_m3": float(rho * cp_rt * (t_s - t_0)),
    }
    return calc, meta


def _cached_run(props, digest, spec):
    cache_dir = Path("results/v2_stage2")
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = sha256(f"{digest}:{spec!r}".encode()).hexdigest()
    target = cache_dir / f"{key}.json"
    if target.exists():
        try:
            saved = json.loads(target.read_text())
            if saved.get("key") == key:
                return saved["record"]
        except (ValueError, KeyError, TypeError):
            pass
    power, speed, d4s, a, h_um, step_us, margin_um = spec
    start = perf_counter()
    try:
        out = run_alloy(
            props,
            power_W=power,
            speed_m_s=speed,
            d4sigma_um=d4s,
            absorptivity=a,
            h_um=h_um,
            step_us=step_us,
            margin_um=margin_um,
        )
        record = {"status": "ok", "runtime_s": float(perf_counter() - start), **out}
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        record = {
            "status": "failed",
            "error": str(exc),
            "power_W": float(power),
            "speed_m_s": float(speed),
            "d4sigma_um": float(d4s),
            "absorptivity": float(a),
            "h_um": float(h_um),
            "step_us": float(step_us),
            "runtime_s": float(perf_counter() - start),
        }
    tmp = cache_dir / uuid4().hex
    tmp.write_text(json.dumps({"key": key, "record": record}, allow_nan=False))
    tmp.replace(target)
    return record


def _normalize_shape(val):
    if pd.isna(val):
        return "unlabeled"
    s = str(val).strip().lower()
    if "keyhole" in s:
        return "keyhole"
    if "lof" in s or "lack" in s:
        return "LOF"
    if "ball" in s:
        return "balling"
    if "desir" in s or "conduc" in s:
        return "conduction"
    if "spatter" in s:
        return "spatter"
    return s


def _evaluate_classification(cfg, calc_dh):
    df = pd.read_csv(CLS_CSV)
    ti = df[(df["Material"] == "Ti-6Al-4V") & (df["Sub-process"] == "SLM")].copy()
    ti["label"] = ti["meltpool shape"].map(_normalize_shape)
    valid = ti.dropna(subset=["Power", "Velocity", "beam D"])
    valid = valid[
        (valid["Power"] > 0) & (valid["Velocity"] > 0) & (valid["beam D"] > 0)
    ].copy()
    # Velocity in MeltpoolNet is mm/s -> convert to m/s.
    valid["dh_mid"] = [
        calc_dh(
            float(r["Power"]), float(r["Velocity"]) * 1e-3, float(r["beam D"]), rt=False
        )
        for r in valid.to_dict("records")
    ]
    valid["dh_rt"] = [
        calc_dh(
            float(r["Power"]), float(r["Velocity"]) * 1e-3, float(r["beam D"]), rt=True
        )
        for r in valid.to_dict("records")
    ]

    by_label = {}
    for lbl, g in valid.groupby("label"):
        q25, q50, q75 = np.percentile(g["dh_mid"], [25, 50, 75])
        q25r, q50r, q75r = np.percentile(g["dh_rt"], [25, 50, 75])
        by_label[lbl] = {
            "n": len(g),
            "dh_mid_median": float(q50),
            "dh_mid_iqr": [float(q25), float(q75)],
            "dh_rt_median": float(q50r),
            "dh_rt_iqr": [float(q25r), float(q75r)],
        }

    known = valid[valid["label"].isin(["keyhole", "conduction", "LOF", "balling"])]
    y_kh = (known["label"] == "keyhole").astype(int).to_numpy()
    y_lof = (known["label"] == "LOF").astype(int).to_numpy()
    return {
        "n_total_ti64_slm": len(ti),
        "n_valid_inputs": len(valid),
        "n_excluded_missing_inputs": int(len(ti) - len(valid)),
        "by_label": by_label,
        "keyhole_vs_rest_mid": _binary_metrics(known["dh_mid"], y_kh, 30.0),
        "keyhole_vs_rest_rt": _binary_metrics(known["dh_rt"], y_kh, 30.0),
        "lof_inverted_roc_auc_mid": roc_auc(-known["dh_mid"].to_numpy(), y_lof),
        "n_binary_eval": len(known),
    }


def run_stage2():
    t0 = perf_counter()
    _check_sha256(REG_CSV, REG_SHA256)
    _check_sha256(CLS_CSV, CLS_SHA256)
    cfg = load_ti64()
    props = ti64_properties(cfg)
    calc_dh, ref_meta = _make_enthalpy_fn(cfg)
    digest = _digest_sources()
    a_fixed = float(cfg["absorptivity_conduction"])
    alpha_mid = ref_meta["alpha_mid_m2_s"]

    # Warm up Numba kernel before multi-threading.
    run_alloy(
        props,
        power_W=200.0,
        speed_m_s=0.8,
        d4sigma_um=95.0,
        absorptivity=a_fixed,
        h_um=10.0,
        step_us=0.5,
        margin_um=300.0,
    )

    # 1. Dense 121-cell Ti-6Al-4V printability sweep (D4sigma = 95 um).
    grid_specs = [
        (p, v, MAP_D4SIGMA_UM, a_fixed, MAP_MESH_UM, MAP_STEP_US, MAP_MARGIN_UM)
        for p in POWERS_W
        for v in SPEEDS_M_S
    ]

    # 2. Primary bare-plate validation: Cunningham et al. (2019), paper ID = '34'.
    reg_df = pd.read_csv(REG_CSV)
    cun = reg_df[
        (reg_df["Material"] == "Ti-6Al-4V") & (reg_df["paper ID"] == "34")
    ].copy()
    cun["label"] = cun["meltpool shape"].map(_normalize_shape)
    cun_specs = [
        (
            float(r["Power"]),
            float(r["Velocity"]) * 1e-3,
            float(r["beam D"]),
            a_fixed,
            5.0,
            0.35,
            450.0,
        )
        for r in cun.to_dict("records")
    ]

    # 3. Secondary powder-bed validation: Dilip et al. (2017), paper ID = '2'.
    dil = reg_df[
        (reg_df["Material"] == "Ti-6Al-4V") & (reg_df["paper ID"] == "2")
    ].copy()
    dil["label"] = dil["meltpool shape"].map(_normalize_shape)
    dil_specs = [
        (
            float(r["Power"]),
            float(r["Velocity"]) * 1e-3,
            float(r["beam D"]),
            a_fixed,
            5.0,
            0.35,
            400.0,
        )
        for r in dil.to_dict("records")
    ]

    with ThreadPoolExecutor(min(10, os.cpu_count() or 1)) as pool:
        grid_raw = list(pool.map(lambda s: _cached_run(props, digest, s), grid_specs))
        cun_raw = list(pool.map(lambda s: _cached_run(props, digest, s), cun_specs))
        dil_raw = list(pool.map(lambda s: _cached_run(props, digest, s), dil_specs))

    # Annotate printability grid with dimensionless regimes.
    grid = []
    for rec in grid_raw:
        dh_mid = calc_dh(rec["power_W"], rec["speed_m_s"], MAP_D4SIGMA_UM, rt=False)
        dh_rt = calc_dh(rec["power_W"], rec["speed_m_s"], MAP_D4SIGMA_UM, rt=True)
        entry = {
            "power_W": rec["power_W"],
            "speed_m_s": rec["speed_m_s"],
            "status": rec["status"],
            "dh_hs_king": float(dh_mid),
            "dh_hs_hann": float(dh_mid / KING_TO_HANN_FACTOR),
            "dh_hs_rt": float(dh_rt),
            "pe_sigma": float(
                peclet_number(rec["speed_m_s"], MAP_D4SIGMA_UM * 0.25e-6, alpha_mid)
            ),
            "runtime_s": rec["runtime_s"],
        }
        if rec["status"] == "ok":
            cls = classify_point(
                width_m=rec["width_um"] * 1e-6,
                depth_m=rec["depth_um"] * 1e-6,
                length_m=None if rec["length_um"] is None else rec["length_um"] * 1e-6,
                peak_K=rec["peak_face_K"],
                dh_hs_king=dh_mid,
                hatch_m=DEFAULT_HATCH_UM * 1e-6,
                layer_m=DEFAULT_LAYER_UM * 1e-6,
                boiling_proxy_K=float(cfg["boiling_proxy_K"]),
            )
            entry.update(
                width_um=rec["width_um"],
                depth_um=rec["depth_um"],
                length_um=rec["length_um"],
                cooling_MK_s=rec["cooling_MK_s"],
                peak_face_K=rec["peak_face_K"],
                edge_K=rec["edge_K"],
                residual=rec["residual"],
                boundary_heating=bool(
                    (rec["edge_K"] - props["t_0"])
                    > 0.01 * (rec["peak_face_K"] - props["t_0"])
                ),
                **cls,
            )
        else:
            entry["error"] = rec.get("error", "unknown")
        grid.append(entry)

    # Summarize Cunningham et al. (2019) WITHOUT redistributing raw CSV rows.
    cun_pairs = list(zip(cun.to_dict("records"), cun_raw))
    cun_ok = sum(rec["status"] == "ok" for _, rec in cun_pairs)
    cun_fail = len(cun_pairs) - cun_ok
    cun_errs = []
    cun_errs_below30 = []
    cun_errs_above30 = []
    cun_by_label = {}
    cun_cls_scores = []
    cun_cls_labels = []
    for row, rec in cun_pairs:
        d4s = float(row["beam D"])
        p = float(row["Power"])
        v = float(row["Velocity"]) * 1e-3
        meas_d = float(row["depth of meltpool"])
        dh_mid = calc_dh(p, v, d4s, rt=False)
        lbl = row["label"]
        bucket = cun_by_label.setdefault(
            lbl,
            {"n": 0, "n_ok": 0, "abs_err_um": [], "signed_err_um": [], "dh_mid": []},
        )
        bucket["n"] += 1
        bucket["dh_mid"].append(dh_mid)
        if lbl in ("keyhole", "conduction"):
            cun_cls_scores.append(dh_mid)
            cun_cls_labels.append(1 if lbl == "keyhole" else 0)
        if rec["status"] == "ok":
            bucket["n_ok"] += 1
            err = rec["depth_um"] - meas_d
            cun_errs.append(err)
            bucket["abs_err_um"].append(abs(err))
            bucket["signed_err_um"].append(err)
            if dh_mid < 30.0:
                cun_errs_below30.append(err)
            else:
                cun_errs_above30.append(err)

    cun_label_summary = {}
    for lbl, b in cun_by_label.items():
        cun_label_summary[lbl] = {
            "n": b["n"],
            "n_ok": b["n_ok"],
            "depth_mae_um": float(np.mean(b["abs_err_um"]))
            if b["abs_err_um"]
            else None,
            "depth_bias_um": float(np.mean(b["signed_err_um"]))
            if b["signed_err_um"]
            else None,
            "dh_mid_range": [float(min(b["dh_mid"])), float(max(b["dh_mid"]))],
        }

    # Summarize Dilip et al. (2017) powder-bed mismatch check (aggregate stats only).
    dil_pairs = list(zip(dil.to_dict("records"), dil_raw))
    dil_ok = sum(rec["status"] == "ok" for _, rec in dil_pairs)
    dil_w_err = []
    dil_d_err = []
    dil_dw_meas = []
    dil_dw_pred = []
    dil_dh = []
    for row, rec in dil_pairs:
        if rec["status"] != "ok":
            continue
        mw = float(row["width of melt pool"])
        md = float(row["depth of meltpool"])
        dil_w_err.append(rec["width_um"] - mw)
        dil_d_err.append(rec["depth_um"] - md)
        dil_dw_meas.append(aspect_ratio(md, mw))
        dil_dw_pred.append(aspect_ratio(rec["depth_um"], rec["width_um"]))
        dil_dh.append(
            calc_dh(
                float(row["Power"]),
                float(row["Velocity"]) * 1e-3,
                float(row["beam D"]),
                rt=False,
            )
        )

    # 4. Solidification G-R extraction on Ti-6Al-4V (200 W, 0.4/0.8/1.2 m/s, 95 um).
    gr = {}
    for label, p, v in (
        ("Ti-A", 200.0, 0.4),
        ("Ti-B", 200.0, 0.8),
        ("Ti-C", 200.0, 1.2),
    ):
        out, field_T, xc, yc, zc, beam_x = run_alloy(
            props,
            power_W=p,
            speed_m_s=v,
            d4sigma_um=MAP_D4SIGMA_UM,
            absorptivity=a_fixed,
            h_um=7.5,
            step_us=0.35,
            margin_um=400.0,
            return_field=True,
        )
        pts = solidification_gr(field_T, xc, yc, zc, v, props["t_s"], beam_x_m=beam_x)
        gr[label] = {
            "power_W": p,
            "speed_m_s": v,
            "d4sigma_um": MAP_D4SIGMA_UM,
            "dx_um": 7.5,
            "residual": out["residual"],
            "n_points": len(pts),
            "G_range_K_m": [min(x["G_K_m"] for x in pts), max(x["G_K_m"] for x in pts)]
            if pts
            else [],
            "R_range_m_s": [min(x["R_m_s"] for x in pts), max(x["R_m_s"] for x in pts)]
            if pts
            else [],
            "cooling_range_K_s": [
                min(x["cooling_K_s"] for x in pts),
                max(x["cooling_K_s"] for x in pts),
            ]
            if pts
            else [],
            "points": pts,
        }

    # 5. MeltpoolNet Ti-6Al-4V classification evaluation.
    cls_summary = _evaluate_classification(cfg, calc_dh)

    n_ok = sum(r["status"] == "ok" for r in grid)
    max_res = max(abs(r["residual"]) for r in grid if r["status"] == "ok")
    payload = {
        "schema_version": "v2-stage2-ti64",
        "protocol_file": "docs/stage2-protocol.md",
        "source_digest": digest,
        "dataset_sha256": {
            "regression_csv": REG_SHA256,
            "classification_csv": CLS_SHA256,
        },
        "material": {**cfg, **ref_meta, "king_to_hann_factor": KING_TO_HANN_FACTOR},
        "sweep": {
            "powers_W": POWERS_W,
            "speeds_m_s": SPEEDS_M_S,
            "d4sigma_um": MAP_D4SIGMA_UM,
            "absorptivity": a_fixed,
            "mesh_um": MAP_MESH_UM,
            "step_us": MAP_STEP_US,
            "margin_um": MAP_MARGIN_UM,
            "default_hatch_um": DEFAULT_HATCH_UM,
            "default_layer_um": DEFAULT_LAYER_UM,
            "alt_hatch_um": ALT_HATCH_UM,
            "alt_layer_um": ALT_LAYER_UM,
            "n_total": len(grid),
            "n_ok": n_ok,
            "n_failed": len(grid) - n_ok,
            "max_abs_residual": float(max_res),
        },
        "grid": grid,
        "cunningham_2019_summary": {
            "note": "Bare-plate Ti-6Al-4V X-ray vapor-depression depth (NOT full conduction solidus depth).",
            "n_total": len(cun_pairs),
            "n_ok": cun_ok,
            "n_failed": cun_fail,
            "error_counts": dict(
                Counter(
                    r.get("error", "unknown")
                    for _, r in cun_pairs
                    if r["status"] != "ok"
                )
            ),
            "max_abs_residual": float(
                max(abs(r["residual"]) for _, r in cun_pairs if r["status"] == "ok")
            ),
            "all_depth_mae_um": float(np.mean(np.abs(cun_errs))) if cun_errs else None,
            "all_depth_bias_um": float(np.mean(cun_errs)) if cun_errs else None,
            "below_dh30_n": len(cun_errs_below30),
            "below_dh30_depth_mae_um": float(np.mean(np.abs(cun_errs_below30)))
            if cun_errs_below30
            else None,
            "below_dh30_depth_bias_um": float(np.mean(cun_errs_below30))
            if cun_errs_below30
            else None,
            "above_dh30_n": len(cun_errs_above30),
            "above_dh30_depth_mae_um": float(np.mean(np.abs(cun_errs_above30)))
            if cun_errs_above30
            else None,
            "above_dh30_depth_bias_um": float(np.mean(cun_errs_above30))
            if cun_errs_above30
            else None,
            "by_label": cun_label_summary,
            "binary_keyhole_vs_conduction": _binary_metrics(
                cun_cls_scores, cun_cls_labels, 30.0
            )
            if cun_cls_labels
            else None,
        },
        "dilip_2017_summary": {
            "note": "30 um powder-layer mismatch vs bare-plate conduction model; 30 um beam diameter.",
            "n_total": len(dil_pairs),
            "n_ok": dil_ok,
            "n_failed": len(dil_pairs) - dil_ok,
            "error_counts": dict(
                Counter(
                    r.get("error", "unknown")
                    for _, r in dil_pairs
                    if r["status"] != "ok"
                )
            ),
            "width_mae_um": float(np.mean(np.abs(dil_w_err))) if dil_w_err else None,
            "width_bias_um": float(np.mean(dil_w_err)) if dil_w_err else None,
            "depth_mae_um": float(np.mean(np.abs(dil_d_err))) if dil_d_err else None,
            "depth_bias_um": float(np.mean(dil_d_err)) if dil_d_err else None,
            "meas_dw_range": [float(min(dil_dw_meas)), float(max(dil_dw_meas))]
            if dil_dw_meas
            else [],
            "pred_dw_range": [float(min(dil_dw_pred)), float(max(dil_dw_pred))]
            if dil_dw_pred
            else [],
            "dh_mid_range": [float(min(dil_dh)), float(max(dil_dh))] if dil_dh else [],
        },
        "classification_summary": cls_summary,
        "solidification_gr": gr,
        "total_runtime_s": float(perf_counter() - t0),
    }

    target = Path("docs/v2_ti64_stage2.json")
    target.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(
        f"Stage 2 done in {payload['total_runtime_s']:.1f}s: "
        f"grid {n_ok}/{len(grid)} (max|res|={max_res:.2e}), "
        f"Cunningham {cun_ok}/{len(cun_pairs)}, Dilip {dil_ok}/{len(dil_pairs)}, "
        f"cls KH ROC-AUC={cls_summary['keyhole_vs_rest_mid']['roc_auc']}"
    )
    return payload


if __name__ == "__main__":
    run_stage2()
