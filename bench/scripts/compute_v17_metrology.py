#!/usr/bin/env python3
"""
Standalone Persisted Metrology, Cross-Validation & Extended Verification Script (Paper v1.6).

Runs out-of-the-box in BOTH:
  - Research workspace (`paper/v1.6/scripts/compute_v16_metrology.py`
    -> writes `paper/v1.6/data/v16_metrology.json`), and
  - Open-hardware release repository (`bench/scripts/compute_v16_metrology.py`
    -> writes `bench/data/seat_reinforced_610g_a10/v16_metrology.json`).

Covers:
  1. Literature-synchronized multi-metric performance table across BOTH the 610 g
     seat-reinforced housing (`a10` + `a7` beam gains) and the 373.3 g sparse-infill
     housing (`fixture_bench` + `a3` empirical fit + `a7` beam gains):
     - Evaluation sets: `dw_holdout` (N=15, rank=3), `diag_vert` (N=8, rank=3),
       `diag_rad` (N=8, rank=2), `diag_pooled` (N=16, rank=5), `cardinal_fit`
       (N=45, rank=6), and `sparse_dw_holdout` (N=15, rank=3).
     - Decoders: Analytical Rigid (C_ideal_d), Level-1 Print-Informed FEM
       (C_FEM @ K_beam^-1), Level-1a Single-Weight FEM (dedicated
       `P1_0_kcal_C0_2w_gain` on 610 g with zero holdout leakage; in-sample
       centered trials on 373.3 g where no separate gain-only trial was logged),
       and Level-2 Empirical Fit (C_fit).
     - Metrics: Per-axis Absolute RMSE, MAE, Max Abs Error; % of Modeled Full Scale
       ([3, 3, 5 N*m, 40, 40, 80 N]) and % of Tested Maximum
       ([2.4752, 3.092, 2.50352 N*m, 31.294, 42.4, 38.65 N]) + 6-axis arithmetic means/max;
       scalar normalized wrench RMS error E_RMS (%) (L* = 0.080 m); and exact
       strict-causal vs legacy block-ID zeroing reconciliation.
  2. Standard 6x6 cross-axis interference / cross-talk analysis on the 610 g build
     under Level-1 and Level-2 (reporting both RMSE and single-trial Max Abs Error,
     synthesized opposed-arm differential tipping responses, and consistent FS-scaled
     vs L*-normalized Yuan Eq. 28 interference indices).
  3. 15-station grouped Leave-One-Station-Out (LOO) cross-validation, 3-arm
     Tangential-Arm Holdout for nonzero Mz (with exact reference-matrix unloaded-axis
     detection `max(|W_te|) < 1e-10`, per-arm & pooled Mz ranges, identity R^2_id and
     ordinary OLS R^2 + intercept), Radial 45 deg squared-error
     variance decomposition, and 1,000-trial 15-station, 45-push Monte Carlo aiming
     sensitivity perturbing force direction about the actual CAD dimple coordinates
     `r_cad` (+2.09 mm hub spacer) alongside the reference `r_perp` line-of-action
     model and 500-trial single-weight FEM vs rigid simulation provenance.
  4. Forensic audits & unloaded noise characterization:
     - Exact `a10` frame accounting (`22,918` total = `20,326` accepted + `2,592`
       rejected/superseded across 142 attempts; `86.1563 Hz` within-attempt mean rate),
     - Neighboring-sample audit of the 5 all-ones (`-1` / `0xFFFFFF`) rejections
       (1,000-count jump criterion; 4 during unloaded zeros, 1 during a push),
     - Complete webcam OCR frame & warning chain across all 61 accepted SF-50 pushes
       (`2,268` frames = `1,938` retained + `304` transition/blank + `26` MAD-rejected),
     - Unloaded noise under strict-causal `C_fit` across BOTH the 47 accepted `2.0 s`
       zero captures (`23 zero_pre + 23 zero_post + 1 zero_mid`; `13.10 mN` / `0.731 mN*m`
       median 3D norm) AND the dedicated `10 s` `P1_noise_floor` capture
       (`29.70 mN` / `2.479 mN*m`), with explicit frame-level undetrended, linearly
       detrended, and uncorrelated-channel propagation estimators,
     - `fixture_bench` 22-capture (`15 loaded + 7 unloaded zeros`, `5,904` frames)
       `252` (`t_us`) vs `253` (`seq`) trimming reconciliation,
     - Dynamic Phase-0 isolated-beam 30-pair inactive-channel coupling audit (`a7`),
       coupled Spider contact 17- vs 15-station & explicit `g0 = 2.09 mm` gap audit,
       coordinate-twist estimator sensitivity, and verified literature survey.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

AX_NAMES = ["Mx", "My", "Mz", "Fx", "Fy", "Fz"]
AX_UNITS = ["N*m", "N*m", "N*m", "N", "N", "N"]
CH_NAMES = ["T1_1", "T1_2", "T1_3", "T2_1", "T2_2", "T2_3"]

L_STAR = 0.080  # m
S_VEC = np.array([1.0 / L_STAR, 1.0 / L_STAR, 1.0 / L_STAR, 1.0, 1.0, 1.0], dtype=float)
D_L = np.diag(S_VEC)

FS_MODELED = np.array([3.0, 3.0, 5.0, 40.0, 40.0, 80.0], dtype=float)
FS_TESTED_EXPECTED = np.array([2.4752, 3.092, 2.50352, 31.294, 42.4, 38.65], dtype=float)


def resolve_repo_paths() -> dict[str, Any]:
    """Auto-detect research workspace vs standalone open-hardware release checkout."""
    here = Path(__file__).resolve()
    # Layout A: <root>/paper/v1.{5,6,7}/scripts/compute_v1{5,6,7}_metrology.py
    if here.parents[1].name in ("v1.5", "v1.6", "v1.7") and here.parents[2].name == "paper":
        root = here.parents[3]
        return {
            "layout": "research_workspace",
            "root": root,
            "out_json": here.parents[1] / "data" / "v17_metrology.json",
            "p0_summary": root / "results/recordings/a7/phase0_posthoc_summary.json",
            "a7_json": root / "results/recordings/a7/guided_bench_v2_run_2026-12-10T09-28-40-745Z.json",
            "a10_json": root / "results/recordings/a10/guided_bench_v2_run_2026-12-10T15-26-16-900Z.json",
            "a10_csv": root / "results/recordings/a10/guided_bench_v2_run_2026-12-10T15-26-16-900Z_raw.csv",
            "a3_json": root / "results/recordings/a3/tal220-hardware-2026-12-08T19-03-33.141Z.json",
            "fb_dir": root / "results/recordings/fixture_bench_2026-12-09T18-22-28",
            "fem_reinf": root / "paper/v1.1/data/current_print_2w15_model.json",
            "fem_sparse": root / "paper/v1.3/data/print_373g_fem_model.json",
            "infill_pareto": root / "paper/v1.1/data/infill_pareto_study.json",
            "spider_contact": root / "paper/v1.3/data/spider_effect_study.json",
            "m2_verification": root / "paper/v1.3/data/v13_m2_verification.json",
            "creep_metrics": root / "paper/v1.3/creep_study/creep_metrics.json",
            "spider_points_csv": root / "calibration_kit/sf50_calibration_points.csv",
            "firmware_main_cpp": root / "firmware/esp32-hx711/src/main.cpp",
        }
    # Layout B: <release_root>/bench/scripts/compute_v17_metrology.py
    root = here.parents[2]
    return {
        "layout": "release_repository",
        "root": root,
        "out_json": root / "bench/data/seat_reinforced_610g_a10/v17_metrology.json",
        "p0_summary": root / "bench/data/isolated_beams_a7/phase0_posthoc_summary.json",
        "a7_json": root / "bench/data/isolated_beams_a7/guided_bench_v2_run_2026-12-10T09-28-40-745Z.json",
        "a10_json": root / "bench/data/seat_reinforced_610g_a10/guided_bench_v2_run_2026-12-10T15-26-16-900Z.json",
        "a10_csv": root / "bench/data/seat_reinforced_610g_a10/guided_bench_v2_run_2026-12-10T15-26-16-900Z_raw.csv",
        "a3_json": root / "bench/data/m2_spider_a3/m2_spider_a3_frozen.json",
        "fb_dir": root / "bench/data/m2_fixture_a6",
        "fem_reinf": root / "simulation/data/m2_midpoint_model.json",
        "fem_sparse": root / "simulation/data/sparse_373g_fem_model.json",
        "infill_pareto": root / "simulation/data/infill_pareto_study.json",
        "spider_contact": root / "simulation/data/spider_contact_study.json",
        "m2_verification": root / "simulation/data/m2_verification.json",
        "creep_metrics": root / "bench/data/m2_creep_16h/creep_metrics.json",
        "spider_points_csv": root / "cad/calibration_spider/sf50_calibration_points.csv",
        "firmware_main_cpp": root / "firmware/esp32-hx711/src/main.cpp",
    }


def build_ideal_decoder_SI(
    d_m: float = 0.010, R1_m: float = 0.060, t1_m: float = -0.035, R2_m: float = 0.060
) -> np.ndarray:
    """Analytical rigid-body equilibrium decoder C_{ideal,d} = D_s A_bar_d."""
    upper_ports = [
        [
            R1_m * math.cos(math.radians(a)) - t1_m * math.sin(math.radians(a)),
            R1_m * math.sin(math.radians(a)) + t1_m * math.cos(math.radians(a)),
        ]
        for a in (0.0, 120.0, 240.0)
    ]
    lower_dirs = [[-math.sin(math.radians(a)), math.cos(math.radians(a))] for a in (60.0, 180.0, 300.0)]
    return np.array([
        [p[1] for p in upper_ports] + [d_m * u[1] for u in lower_dirs],
        [-p[0] for p in upper_ports] + [-d_m * u[0] for u in lower_dirs],
        [0.0, 0.0, 0.0, R2_m, R2_m, R2_m],
        [0.0, 0.0, 0.0] + [u[0] for u in lower_dirs],
        [0.0, 0.0, 0.0] + [u[1] for u in lower_dirs],
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
    ], dtype=float)


def load_clean_fixture_bench(
    fb_dir: Path, guard_frames: int = 2, trim_mode: str = "t_us"
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, dict[str, Any]], dict[str, Any]]:
    """Standalone loader for 373.3 g sparse-housing fixture_bench.{json,_raw.csv}."""
    json_path = fb_dir / "fixture_bench.json"
    csv_path = fb_dir / "fixture_bench_raw.csv"
    dfb = json.loads(json_path.read_text())
    if dfb.get("channels") is not None and list(dfb["channels"]) != CH_NAMES:
        raise ValueError(f"Unexpected channel order in {json_path}")
    if int(dfb.get("firmwarePolarity", dfb.get("firmwarePolarityMask", 0))) != 0:
        raise ValueError(f"Non-zero firmware polarity in {json_path}")

    grouped: dict[str, list[tuple[int, int, list[float]]]] = defaultdict(list)
    total_raw_rows = 0
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            total_raw_rows += 1
            grouped[row["step_id"]].append((int(row["t_us"]), int(row["seq"]), [float(row[c]) for c in CH_NAMES]))

    clean_means: dict[str, np.ndarray] = {}
    per_step_audit: dict[str, dict[str, Any]] = {}
    trimmed_total = 0
    seq_anomalies: list[dict[str, Any]] = []

    for sid, rows in grouped.items():
        t_cut = 0
        seq_cut = 0
        for i in range(1, len(rows)):
            dt_us = rows[i][0] - rows[i - 1][0]
            dseq = rows[i][1] - rows[i - 1][1]
            if dt_us > 500_000:
                t_cut = i
            if dseq > 5:
                seq_cut = i
            if abs(dt_us) < 50_000 and (rows[i][1] < 0 or abs(dseq) > 5):
                seq_anomalies.append({
                    "step_id": sid,
                    "row_in_step": i,
                    "prev_seq": rows[i - 1][1],
                    "seq": rows[i][1],
                    "dt_us": dt_us,
                })

        if trim_mode == "none":
            cut = 0
        elif trim_mode == "seq":
            cut = min(seq_cut + guard_frames, len(rows) - 10) if seq_cut > 0 else 0
        else:
            cut = min(t_cut + guard_frames, len(rows) - 10) if t_cut > 0 else 0

        trimmed_total += cut
        arr = np.array([r[2] for r in rows[cut:]], dtype=float)
        clean_means[sid] = arr.mean(axis=0)
        per_step_audit[sid] = {
            "total_frames": len(rows),
            "t_us_boundary_idx": t_cut,
            "seq_boundary_idx": seq_cut,
            "trimmed_frames": cut,
            "kept_frames": len(arr),
        }

    trials = dfb["session"]["trials"]
    first_id = trials[0]["label"]
    cur_z = clean_means[first_id].copy()
    cur_z_id = first_id
    X_list, W_list, ids = [], [], []
    by_id: dict[str, dict[str, Any]] = {}
    n_local_pre_zeros = 0
    for t in trials:
        sid = t["label"]
        mu = clean_means[sid]
        fx = t.get("fixture") or {}
        if fx.get("is_local_zero"):
            cur_z = mu.copy()
            cur_z_id = sid
            n_local_pre_zeros += 1
        dx = mu - cur_z
        wt = np.array(t["wrench"], dtype=float)
        by_id[sid] = {"dx": dx, "wt": wt, "fixture": fx, "tare_id": cur_z_id}
        if not fx.get("is_local_zero") and float(np.linalg.norm(wt * S_VEC)) > 0.1:
            X_list.append(dx)
            W_list.append(wt)
            ids.append(sid)

    return np.array(X_list), np.array(W_list), ids, by_id, {
        "trim_mode": trim_mode,
        "guard_frames": guard_frames,
        "total_raw_frames": total_raw_rows,
        "n_total_steps": len(trials),
        "n_loaded_steps": len(X_list),
        "n_unloaded_zero_steps": len(trials) - len(X_list),
        "n_local_pre_zero_steps": n_local_pre_zeros,
        "n_post_loop_zero_return_steps": (len(trials) - len(X_list)) - n_local_pre_zeros,
        "total_trimmed_frames": trimmed_total,
        "seq_anomalies": seq_anomalies,
        "per_step_audit": per_step_audit,
    }


def scaled_rms(P: np.ndarray, T: np.ndarray, idx: list[int] | None = None) -> float | None:
    if idx is None:
        idx = list(range(6))
    e = (P[:, idx] - T[:, idx]) * S_VEC[idx]
    r = T[:, idx] * S_VEC[idx]
    denom = float(np.mean(np.sum(r**2, axis=1)))
    if denom <= 1e-18:
        return None
    return float(100.0 * np.sqrt(np.mean(np.sum(e**2, axis=1)) / denom))


def matrix_rank_scaled(W: np.ndarray) -> int:
    sv = np.linalg.svd(W @ D_L, compute_uv=False)
    if sv[0] <= 1e-18:
        return 0
    return int(np.sum(sv > 1e-6 * sv[0]))


def resolve_zero_strict_causal(all_attempts: list[dict[str, Any]], row: dict[str, Any]) -> tuple[np.ndarray, str, str]:
    """Strictly causal block pre-zero (`t_zero <= t_load` in the same `bootEpoch`):
    1. Latest accepted `zero_pre` in `row['blockId']` with `deviceMidMs <= row['deviceMidMs']` in same `bootEpoch`.
    2. If a later redo superseded that block's original `zero_pre` after the push, use the preceding superseded
       `zero_pre` in the same `blockId` and `bootEpoch`.
    3. Otherwise fallback to the latest preceding accepted `zero_*` in the same `bootEpoch`.
    """
    bid = row["blockId"]
    t_row = float(row["deviceMidMs"])
    epoch = row.get("bootEpoch", 0)

    cands = [
        a for a in all_attempts
        if a["accepted"]
        and a["blockId"] == bid
        and a["kind"] == "zero_pre"
        and a.get("bootEpoch", 0) == epoch
        and float(a["deviceMidMs"]) <= t_row
    ]
    if cands:
        return np.array(cands[-1]["capture"]["mean"], dtype=float), "accepted_block_zero_pre", cands[-1]["attemptId"]

    sup_cands = [
        a for a in all_attempts
        if a["blockId"] == bid
        and a["kind"] == "zero_pre"
        and a.get("bootEpoch", 0) == epoch
        and float(a["deviceMidMs"]) <= t_row
        and all("Superseded" in r for r in (a.get("rejectReasons") or ["other"]))
    ]
    if sup_cands:
        return np.array(sup_cands[-1]["capture"]["mean"], dtype=float), "preceding_superseded_block_zero_pre", sup_cands[-1]["attemptId"]

    any_prev = [
        a for a in all_attempts
        if a["accepted"]
        and a["kind"].startswith("zero_")
        and a.get("bootEpoch", 0) == epoch
        and float(a["deviceMidMs"]) <= t_row
    ]
    if any_prev:
        any_prev.sort(key=lambda x: float(x["deviceMidMs"]))
        return np.array(any_prev[-1]["capture"]["mean"], dtype=float), "latest_preceding_accepted_zero", any_prev[-1]["attemptId"]

    raise ValueError(f"No causal preceding zero found for {row['stepId']}")


def resolve_zero_block_id(accepted_attempts: list[dict[str, Any]], row: dict[str, Any]) -> tuple[np.ndarray, str]:
    """Legacy block-ID lookup (latest accepted `zero_pre` in `blockId`, regardless of timestamp)."""
    cands = [
        a for a in accepted_attempts
        if a["blockId"] == row["blockId"] and a["kind"] == "zero_pre"
    ]
    if not cands:
        raise ValueError(f"No accepted block zero_pre for {row['stepId']}")
    return np.array(cands[-1]["capture"]["mean"], dtype=float), cands[-1]["attemptId"]


def compute_multi_metrics(
    P: np.ndarray,
    T: np.ndarray,
    fs_modeled: np.ndarray = FS_MODELED,
    fs_tested: np.ndarray = FS_TESTED_EXPECTED,
) -> dict[str, Any]:
    """Compute complete literature-synchronized error metrics for predictions P vs targets T (Nx6)."""
    err = P - T
    abs_err = np.abs(err)

    rmse = np.sqrt(np.mean(err**2, axis=0))
    mae = np.mean(abs_err, axis=0)
    max_ae = np.max(abs_err, axis=0)
    bias = np.mean(err, axis=0)

    def _pct_pack(vec: np.ndarray, denom: np.ndarray) -> dict[str, Any]:
        pct = (vec / denom) * 100.0
        return {
            "per_axis_pct": [float(v) for v in pct],
            "mean_6axis_pct": float(np.mean(pct)),
            "max_6axis_pct": float(np.max(pct)),
            "max_axis_name": AX_NAMES[int(np.argmax(pct))],
            "upper3_mean_pct": float(np.mean(pct[[0, 1, 5]])),
            "lower3_mean_pct": float(np.mean(pct[[2, 3, 4]])),
        }

    scaled_err_sq = np.mean((err * S_VEC[None, :]) ** 2, axis=0)
    total_scaled_mse = float(np.sum(scaled_err_sq))
    scaled_ref_sq = np.mean((T * S_VEC[None, :]) ** 2, axis=0)
    total_scaled_ref = float(np.sum(scaled_ref_sq))
    var_share_pct = (
        [(float(v) / total_scaled_mse * 100.0) for v in scaled_err_sq]
        if total_scaled_mse > 0.0
        else [0.0] * 6
    )

    return {
        "n_trials": int(len(T)),
        "per_axis_physical": {
            "axes": AX_NAMES,
            "units": AX_UNITS,
            "rmse": [float(v) for v in rmse],
            "mae": [float(v) for v in mae],
            "max_abs_err": [float(v) for v in max_ae],
            "mean_signed_bias": [float(v) for v in bias],
        },
        "pct_modeled_fs": {
            "denominator_half_scale_SI": [float(v) for v in fs_modeled],
            "note": "Arithmetic mean and per-axis % normalized by modeled design half-widths [3, 3, 5 N*m, 40, 40, 80 N]; divide by 2 for full-span (% FSO).",
            "rmse": _pct_pack(rmse, fs_modeled),
            "mae": _pct_pack(mae, fs_modeled),
            "max_abs_err": _pct_pack(max_ae, fs_modeled),
        },
        "pct_tested_max": {
            "denominator_tested_max_SI": [float(v) for v in fs_tested],
            "note": "Arithmetic mean and per-axis % normalized by exact a10 tested maxima [2.4752, 3.092, 2.50352 N*m, 31.294, 42.4, 38.65 N].",
            "rmse": _pct_pack(rmse, fs_tested),
            "mae": _pct_pack(mae, fs_tested),
            "max_abs_err": _pct_pack(max_ae, fs_tested),
        },
        "normalized_wrench_rms_pct": {
            "L_star_m": L_STAR,
            "e_rms_6axis_pct": scaled_rms(P, T, [0, 1, 2, 3, 4, 5]),
            "e_rms_upper3_MxMyFz_pct": scaled_rms(P, T, [0, 1, 5]),
            "e_rms_lower3_MzFxFy_pct": scaled_rms(P, T, [2, 3, 4]),
        },
        "scaled_squared_error_decomposition": {
            "components": ["(Mx/L*)^2", "(My/L*)^2", "(Mz/L*)^2", "Fx^2", "Fy^2", "Fz^2"],
            "mean_scaled_sq_err_N2": [float(v) for v in scaled_err_sq],
            "total_mean_scaled_sq_err_N2": total_scaled_mse,
            "total_mean_scaled_ref_N2": total_scaled_ref,
            "share_of_total_sq_err_pct": var_share_pct,
            "upper3_share_pct": float(sum(var_share_pct[i] for i in (0, 1, 5))),
            "lower3_share_pct": float(sum(var_share_pct[i] for i in (2, 3, 4))),
        },
    }


def regression_1d(y_pred: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    """Linear regression metrics distinguishing identity R^2_id from ordinary OLS R^2."""
    slope_ols, intercept_ols = np.polyfit(y_true, y_pred, 1)
    y_ols_fit = slope_ols * y_true + intercept_ols
    slope_through_zero = float(np.dot(y_pred, y_true) / np.dot(y_true, y_true))

    ss_res_identity = float(np.sum((y_pred - y_true) ** 2))
    ss_tot_true = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2_identity = float(1.0 - ss_res_identity / ss_tot_true) if ss_tot_true > 0 else float("nan")

    ss_res_ols = float(np.sum((y_pred - y_ols_fit) ** 2))
    ss_tot_pred = float(np.sum((y_pred - np.mean(y_pred)) ** 2))
    r2_ordinary_ols = float(1.0 - ss_res_ols / ss_tot_pred) if ss_tot_pred > 0 else float("nan")

    corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if len(y_true) > 1 else float("nan")
    err = y_pred - y_true
    return {
        "n": int(len(y_true)),
        "slope_ols": float(slope_ols),
        "intercept_ols": float(intercept_ols),
        "slope_through_origin": slope_through_zero,
        "r2_vs_identity": r2_identity,
        "r2_ordinary_ols": r2_ordinary_ols,
        "pearson_r2": float(corr**2) if not math.isnan(corr) else None,
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "max_abs_err": float(np.max(np.abs(err))),
    }


def run_monte_carlo_sweep(
    geom_list: list[tuple[np.ndarray, np.ndarray, float]],
    gains_p0: np.ndarray,
    H_SI: np.ndarray,
    W_fit: np.ndarray,
    T_dw: np.ndarray,
    corners: np.ndarray,
    seed: int = 20261212,
    n_trials: int = 1000,
) -> dict[str, Any]:
    """Run 1,000-trial 15-station, 45-push Monte Carlo aiming & reference uncertainty sweep."""
    rng = np.random.default_rng(seed)
    mc_out: dict[str, Any] = {}
    for aim_deg in (0.5, 1.0, 1.5, 3.0, 5.0):
        aim_rad = math.radians(aim_deg)
        errs_64, errs_dw = [], []
        for _ in range(n_trials):
            k_true = gains_p0 * rng.uniform(0.985, 1.015, size=6)
            Q_sim = np.zeros((len(geom_list), 6), dtype=float)
            for idx_p, (r_nom, u_n, f_m) in enumerate(geom_list):
                rand_vec = rng.normal(0.0, 1.0, size=3)
                perp = rand_vec - np.dot(rand_vec, u_n) * u_n
                perp /= np.linalg.norm(perp)
                dtheta = rng.normal(0.0, aim_rad)
                u_true = u_n * math.cos(dtheta) + perp * math.sin(dtheta)
                r_true = r_nom + rng.normal(0.0, 0.00025, size=3)
                f_true = max(1.0, f_m + rng.normal(0.0, 0.30))
                w_true = np.concatenate([np.cross(r_true, f_true * u_true), f_true * u_true])
                b_sim = H_SI @ w_true + rng.normal(0.0, 0.004, size=6)
                Q_sim[idx_p] = k_true * b_sim
            C_est = np.linalg.lstsq(Q_sim, W_fit, rcond=None)[0].T
            P_64 = (C_est @ ((H_SI @ corners.T).T * k_true[None, :]).T).T
            errs_64.append(float(scaled_rms(P_64, corners)))
            P_dw = (C_est @ ((H_SI @ T_dw.T).T * k_true[None, :]).T).T
            errs_dw.append(float(scaled_rms(P_dw, T_dw)))

        mc_out[f"{aim_deg:.1f}_deg"] = {
            "box64_median_pct": float(np.median(errs_64)),
            "box64_p95_pct": float(np.percentile(errs_64, 95)),
            "dw15_median_pct": float(np.median(errs_dw)),
            "dw15_p95_pct": float(np.percentile(errs_dw, 95)),
        }
    return mc_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute Paper v1.6 metrology & verification JSON.")
    ap.add_argument("--out", type=Path, default=None, help="Optional output JSON override path.")
    args = ap.parse_args()

    paths = resolve_repo_paths()
    out_json = args.out if args.out is not None else paths["out_json"]

    p0_sum = json.loads(paths["p0_summary"].read_text())
    a7 = json.loads(paths["a7_json"].read_text())
    a10 = json.loads(paths["a10_json"].read_text())
    a3 = json.loads(paths["a3_json"].read_text())
    m1 = json.loads(paths["fem_reinf"].read_text())
    m3 = json.loads(paths["fem_sparse"].read_text())
    m2_ver = json.loads(paths["m2_verification"].read_text())
    creep_meta = json.loads(paths["creep_metrics"].read_text())

    assert p0_sum["phase0_isolated_beam_audit"]["firmware_polarity_mask"] == 0
    assert a10.get("firmwarePolarityMask", 0) == 0
    gains_p0 = np.array(
        [b["k_causal_exact_cnt_per_N"] for b in p0_sum["phase0_isolated_beam_audit"]["beams"]],
        dtype=float,
    )
    signs = np.array([-1.0] * 6, dtype=float)

    C_ideal_d = build_ideal_decoder_SI()
    C_reinf = np.array(m1["models"]["pla_m2_mid"]["C_SI"], dtype=float)
    H_reinf = np.array(m1["models"]["pla_m2_mid"]["H"], dtype=float)
    C_sparse = np.array(m3["models"]["pla_373g_mid"]["C_SI"], dtype=float)
    H_sparse = np.array(m3["models"]["pla_373g_mid"]["H"], dtype=float)

    D_ideal = C_ideal_d @ np.diag(signs / gains_p0)
    D_reinf = C_reinf @ np.diag(signs / gains_p0)
    D_sparse = C_sparse @ np.diag(signs / gains_p0)

    # -------------------------------------------------------------------------
    # Extract a10 subsets under strict-causal zeroing AND legacy block-ID zeroing
    # -------------------------------------------------------------------------
    all_atts = a10["attempts"]
    atts = [a for a in all_atts if a["accepted"]]

    fit_rows = [a for a in atts if a.get("phase") == 2 and a.get("role") == "fit" and a.get("kind") == "sf50_push"]
    dw_rows = [a for a in atts if a.get("phase") == 1 and a.get("role") == "dw_holdout" and a.get("kind") == "dw_load"]
    diag_rows = [a for a in atts if a.get("phase") == 2 and a.get("role") == "check" and a.get("kind") == "sf50_push"]
    diag_vert_rows = [a for a in diag_rows if a["stationId"].endswith("_dn")]
    diag_rad_rows = [a for a in diag_rows if not a["stationId"].endswith("_dn")]

    assert len(fit_rows) == 45
    assert len(dw_rows) == 15
    assert len(diag_rows) == 16 and len(diag_vert_rows) == 8 and len(diag_rad_rows) == 8

    all_a10_w = np.array([a["wrench"] for a in dw_rows + fit_rows + diag_rows], dtype=float)
    fs_tested = np.max(np.abs(all_a10_w), axis=0)
    assert np.allclose(fs_tested, FS_TESTED_EXPECTED, atol=1e-6), f"Unexpected tested max: {fs_tested}"

    zero_diff_steps = []
    zero_source_counts: dict[str, int] = defaultdict(int)
    for a in dw_rows + fit_rows + diag_rows:
        z_sc, src_sc, zid_sc = resolve_zero_strict_causal(all_atts, a)
        z_bl, zid_bl = resolve_zero_block_id(atts, a)
        zero_source_counts[src_sc] += 1
        if zid_sc != zid_bl:
            zero_diff_steps.append({
                "attemptId": a["attemptId"],
                "stepId": a["stepId"],
                "blockId": a["blockId"],
                "stationId": a["stationId"],
                "deviceMidMs": float(a["deviceMidMs"]),
                "strict_causal_zero_attemptId": zid_sc,
                "strict_causal_source": src_sc,
                "block_id_zero_attemptId": zid_bl,
                "delta_zero_counts": [float(v) for v in (z_bl - z_sc)],
            })

    def build_XY(rows: list[dict[str, Any]], policy: str = "strict_causal") -> tuple[np.ndarray, np.ndarray]:
        if policy == "strict_causal":
            X = np.array([np.array(a["capture"]["mean"], dtype=float) - resolve_zero_strict_causal(all_atts, a)[0] for a in rows])
        elif policy == "block_id":
            X = np.array([np.array(a["capture"]["mean"], dtype=float) - resolve_zero_block_id(atts, a)[0] for a in rows])
        else:
            raise ValueError(policy)
        W = np.array([np.array(a["wrench"], dtype=float) for a in rows])
        return X, W

    X_fit_sc, W_fit = build_XY(fit_rows, "strict_causal")
    X_dw_sc, W_dw = build_XY(dw_rows, "strict_causal")
    X_diag_sc, W_diag = build_XY(diag_rows, "strict_causal")
    X_dv_sc, W_dv = build_XY(diag_vert_rows, "strict_causal")
    X_dr_sc, W_dr = build_XY(diag_rad_rows, "strict_causal")

    # Verify reference subspace ranks explicitly!
    assert matrix_rank_scaled(W_dw) == 3
    assert matrix_rank_scaled(W_dv) == 3
    assert matrix_rank_scaled(W_dr) == 2
    assert matrix_rank_scaled(W_diag) == 5
    assert matrix_rank_scaled(np.vstack([W_dw, W_diag])) == 5
    assert matrix_rank_scaled(W_fit) == 6

    # C_Delta_r maps raw count difference (r - r_0) -> W; C_fit_q maps sign-aligned q = P_s (r - r_0) -> W
    C_fit_sc = np.linalg.lstsq(X_fit_sc, W_fit, rcond=None)[0].T

    # Dedicated non-holdout single-weight scalar gain k0 from Block P1_0 (`P1_0_kcal_C0_2w_gain`)
    kcal_rows = [a for a in atts if a.get("role") == "route1a_gain" and a.get("kind") == "dw_load"]
    assert len(kcal_rows) == 1 and kcal_rows[0]["stepId"] == "P1_0_kcal_C0_2w_gain"
    X_kcal, W_kcal = build_XY(kcal_rows, "strict_causal")
    k0_1wt_dedicated = float(abs((C_reinf[5, :] @ (signs * X_kcal[0])) / W_kcal[0, 5]))
    D_reinf_1wt = C_reinf @ np.diag(signs / k0_1wt_dedicated)

    # Also record C0_dn holdout-derived k0 purely for historical audit traceability
    c0_dw_rows = [a for a in dw_rows if a["stationId"] == "C0_dn"]
    X_c0_dw, W_c0_dw = build_XY(c0_dw_rows, "strict_causal")
    fz_unit_c0 = C_reinf[5, :] @ (signs[None, :] * X_c0_dw).T
    k0_1wt_c0_holdout_ref = float(np.dot(fz_unit_c0, W_c0_dw[:, 5]) / np.dot(W_c0_dw[:, 5], W_c0_dw[:, 5]))

    # Legacy block-ID fit & diagonal predictions
    X_fit_blk, _ = build_XY(fit_rows, "block_id")
    X_dw_blk, _ = build_XY(dw_rows, "block_id")
    X_diag_blk, _ = build_XY(diag_rows, "block_id")
    X_dv_blk, _ = build_XY(diag_vert_rows, "block_id")
    X_dr_blk, _ = build_XY(diag_rad_rows, "block_id")
    C_fit_blk = np.linalg.lstsq(X_fit_blk, W_fit, rcond=None)[0].T

    P_dr_sc = (C_fit_sc @ X_dr_sc.T).T
    P_dr_blk = (C_fit_blk @ X_dr_blk.T).T
    P_dv_sc = (C_fit_sc @ X_dv_sc.T).T
    P_dv_blk = (C_fit_blk @ X_dv_blk.T).T
    P_diag_sc = (C_fit_sc @ X_diag_sc.T).T

    rad_fy_rmse_sc = float(np.sqrt(np.mean((P_dr_sc[:, 4] - W_dr[:, 4]) ** 2)))
    rad_fy_rmse_blk = float(np.sqrt(np.mean((P_dr_blk[:, 4] - W_dr[:, 4]) ** 2)))
    vert_fz_rmse_sc = float(np.sqrt(np.mean((P_dv_sc[:, 5] - W_dv[:, 5]) ** 2)))
    vert_fz_rmse_blk = float(np.sqrt(np.mean((P_dv_blk[:, 5] - W_dv[:, 5]) ** 2)))
    vert_fy_rmse_sc = float(np.sqrt(np.mean((P_dv_sc[:, 4] - W_dv[:, 4]) ** 2)))
    pooled_fy_rmse_sc = float(np.sqrt(np.mean((P_diag_sc[:, 4] - W_diag[:, 4]) ** 2)))

    assert abs(rad_fy_rmse_sc - 1.481544) < 1e-5
    assert abs(rad_fy_rmse_blk - 1.609672) < 1e-5
    assert abs(vert_fz_rmse_sc - 0.125763) < 1e-5
    assert abs(pooled_fy_rmse_sc - 1.419971) < 1e-5

    # -------------------------------------------------------------------------
    # Sparse 373.3 g housing (`fixture_bench` + `a3` empirical fit)
    # -------------------------------------------------------------------------
    X_sp_tus, W_sp_tus, sp_ids, sp_by_id_tus, fb_audit_tus = load_clean_fixture_bench(
        paths["fb_dir"], guard_frames=2, trim_mode="t_us"
    )
    X_sp_seq, W_sp_seq, _, _, fb_audit_seq = load_clean_fixture_bench(
        paths["fb_dir"], guard_frames=2, trim_mode="seq"
    )
    assert len(W_sp_tus) == 15 and matrix_rank_scaled(W_sp_tus) == 3
    assert fb_audit_tus["n_total_steps"] == 22 and fb_audit_tus["n_unloaded_zero_steps"] == 7
    assert fb_audit_tus["total_raw_frames"] == 5904
    assert fb_audit_tus["total_trimmed_frames"] == 252
    assert fb_audit_seq["total_trimmed_frames"] == 253

    C_sp_fit = np.array(a3["solution"]["matrix"], dtype=float)
    z3 = np.array(a3["session"]["zero"]["mean"], dtype=float)
    fit3 = [t for t in a3["session"]["trials"] if t.get("role") == "fit"]
    X3_fit = np.array([np.array(t["capture"]["mean"], dtype=float) - z3 for t in fit3])
    W3_fit = np.array([np.array(t["wrench"], dtype=float) for t in fit3])
    assert np.allclose(C_sp_fit, np.linalg.lstsq(X3_fit, W3_fit, rcond=None)[0].T, atol=1e-10)

    sp_c0_ids = [sid for sid in sp_ids if sp_by_id_tus[sid]["fixture"].get("arm") == "C0"]
    X_sp_c0 = np.array([sp_by_id_tus[sid]["dx"] for sid in sp_c0_ids])
    W_sp_c0 = np.array([sp_by_id_tus[sid]["wt"] for sid in sp_c0_ids])
    fz_unit_sp = C_sparse[5, :] @ (signs[None, :] * X_sp_c0).T
    k0_1wt_sparse = float(np.dot(fz_unit_sp, W_sp_c0[:, 5]) / np.dot(W_sp_c0[:, 5], W_sp_c0[:, 5]))
    D_sparse_1wt = C_sparse @ np.diag(signs / k0_1wt_sparse)

    # =========================================================================
    # SECTION 1: Literature-Synchronized Multi-Metric Performance Table
    # =========================================================================
    eval_sets_spec = [
        ("dw_holdout", "610g_seat_reinforced", X_dw_sc, W_dw, D_ideal, D_reinf, D_reinf_1wt, C_fit_sc,
         "Independent gravity deadweight holdout on 610 g build (center + 4 eccentric arms at R=68 mm, Mz=Fx=Fy=0, reference rank=3)"),
        ("diag_vert", "610g_seat_reinforced", X_dv_sc, W_dv, D_ideal, D_reinf, D_reinf_1wt, C_fit_sc,
         "Untouched unguided 45 deg vertical spider check pushes at R=67 mm on 610 g build (N=8, Mz=Fx=Fy=0, reference rank=3)"),
        ("diag_rad", "610g_seat_reinforced", X_dr_sc, W_dr, D_ideal, D_reinf, D_reinf_1wt, C_fit_sc,
         "Untouched unguided 45 deg inward radial spider check pushes at R=88 mm on 610 g build (N=8, nominal Mz=Fz=0, reference rank=2)"),
        ("diag_pooled", "610g_seat_reinforced", X_diag_sc, W_diag, D_ideal, D_reinf, D_reinf_1wt, C_fit_sc,
         "All 16 untouched unguided 45 deg diagonal spider check pushes on 610 g build (same SF-50 gauge as fit, nominal Mz=0, reference rank=5)"),
        ("cardinal_fit", "610g_seat_reinforced", X_fit_sc, W_fit, D_ideal, D_reinf, D_reinf_1wt, C_fit_sc,
         "In-sample 15-station, 45-push V2-collimated cardinal calibration schedule on 610 g build (reference rank=6)"),
        ("sparse_dw_holdout", "373g_sparse_infill", X_sp_tus, W_sp_tus, D_ideal, D_sparse, D_sparse_1wt, C_sp_fit,
         "Independent gravity deadweight holdout on 373.3 g sparse build (t_us-cleaned 252 trimmed frames across 22 captures; Level-2 uses frozen a3 Spider fit, reference rank=3)"),
    ]

    multi_metric_table: dict[str, Any] = {}
    for key, build_tag, X_ev, W_ev, dec_id, dec_fem, dec_1wt, dec_fit, desc in eval_sets_spec:
        lvl1a_key = (
            "level1a_fem_1wt_insample_centered"
            if key == "sparse_dw_holdout"
            else "level1a_fem_1wt_dedicated"
        )
        entry: dict[str, Any] = {
            "housing": build_tag,
            "description": desc,
            "n_trials": int(len(W_ev)),
            "reference_subspace_rank": matrix_rank_scaled(W_ev),
            "tested_subset_max_abs_SI": [float(v) for v in np.max(np.abs(W_ev), axis=0)],
            "decoders": {
                "analytical_rigid": compute_multi_metrics((dec_id @ X_ev.T).T, W_ev, FS_MODELED, fs_tested),
                "level1_fem_kbeam": compute_multi_metrics((dec_fem @ X_ev.T).T, W_ev, FS_MODELED, fs_tested),
                lvl1a_key: compute_multi_metrics((dec_1wt @ X_ev.T).T, W_ev, FS_MODELED, fs_tested),
                "level2_empirical_fit": compute_multi_metrics((dec_fit @ X_ev.T).T, W_ev, FS_MODELED, fs_tested),
            },
        }
        if key == "sparse_dw_holdout":
            entry["single_weight_gain_note"] = (
                "The 373.3 g fixture_bench session did not record a separate dedicated gain-only trial; "
                "level1a_fem_1wt_insample_centered fits scalar k0 on its 3 centered C0 deadweight trials "
                "(unlike the 610 g build, which uses dedicated non-holdout P1_0_kcal_C0_2w_gain)."
            )
            entry["decoders"]["cross_housing_reinf_fem_kbeam"] = compute_multi_metrics(
                (D_reinf @ X_sp_tus.T).T, W_sp_tus, FS_MODELED, fs_tested
            )
        if key == "dw_holdout":
            entry["decoders"]["cross_housing_sparse_fem_kbeam"] = compute_multi_metrics(
                (D_sparse @ X_dw_sc.T).T, W_dw, FS_MODELED, fs_tested
            )
        multi_metric_table[key] = entry

    card_fit_mae = np.array(
        multi_metric_table["cardinal_fit"]["decoders"]["level2_empirical_fit"]["per_axis_physical"]["mae"],
        dtype=float,
    )
    assert np.allclose(
        card_fit_mae,
        [0.060902, 0.069095, 0.034382, 0.374206, 0.620582, 0.545876],
        atol=1e-6,
    ), f"Unexpected cardinal_fit Level-2 MAE: {card_fit_mae}"

    strict_causal_reconciliation = {
        "k0_1wt_dedicated_P1_0_cnt_per_N": k0_1wt_dedicated,
        "k0_1wt_c0_holdout_ref_cnt_per_N": k0_1wt_c0_holdout_ref,
        "dw_holdout_lvl1a_dedicated_e_rms_pct": scaled_rms((D_reinf_1wt @ X_dw_sc.T).T, W_dw),
        "diag_rad_Fy_rmse_strict_causal_N": rad_fy_rmse_sc,
        "diag_rad_Fy_rmse_block_id_N": rad_fy_rmse_blk,
        "diag_vert_Fy_rmse_strict_causal_N": vert_fy_rmse_sc,
        "diag_pooled_Fy_rmse_strict_causal_N": pooled_fy_rmse_sc,
        "pooled_check_from_strict_causal_N": float(math.sqrt(0.5 * (vert_fy_rmse_sc**2 + rad_fy_rmse_sc**2))),
        "diag_vert_Fz_rmse_strict_causal_N": vert_fz_rmse_sc,
        "diag_vert_Fz_rmse_strict_causal_rounded_2dp_N": round(vert_fz_rmse_sc, 2),
        "diag_vert_Fz_rmse_block_id_N": vert_fz_rmse_blk,
        "diag_vert_Fz_rmse_block_id_rounded_2dp_N": round(vert_fz_rmse_blk, 2),
        "block_id_vs_strict_causal_e_rms_pct": {
            "dw_holdout_strict_causal_pct": scaled_rms((C_fit_sc @ X_dw_sc.T).T, W_dw),
            "dw_holdout_block_id_pct": scaled_rms((C_fit_blk @ X_dw_blk.T).T, W_dw),
            "diag_pooled_strict_causal_pct": scaled_rms((C_fit_sc @ X_diag_sc.T).T, W_diag),
            "diag_pooled_block_id_pct": scaled_rms((C_fit_blk @ X_diag_blk.T).T, W_diag),
            "diag_rad_strict_causal_pct": scaled_rms(P_dr_sc, W_dr),
            "diag_rad_block_id_pct": scaled_rms(P_dr_blk, W_dr),
        },
        "zero_resolution_diff_count": len(zero_diff_steps),
        "zero_resolution_diff_steps": zero_diff_steps,
        "explanation": (
            "Three pushes in one cardinal calibration block (R_mY_in: att_0073, att_0074, att_0075) preceded a later "
            "redo zero_pre (att_0127) inside that block. Strictly causal same-block pre-zero resolution (t_zero <= t_load "
            "in the same bootEpoch) pairs those three pushes with their preceding superseded pre-zero (att_0072), giving "
            "Radial 45 deg Fy RMSE = 1.4815 N (1.482 N), pooled Fy RMSE = 1.4200 N (1.41997 N), and Vertical 45 deg Fz "
            "RMSE = 0.1258 N (0.13 N), whereas legacy block-ID lookup used att_0127 and gave 1.6097 N (1.61 N) and "
            "0.1237 N (0.12 N)."
        ),
    }

    # =========================================================================
    # SECTION 3: 15-Station Grouped LOO, 3-Arm Yaw Holdout, Radial 45 Var Decomp,
    #            and CAD-Dimple vs Line-of-Action Monte Carlo
    # =========================================================================
    fit_station_order = []
    for a in fit_rows:
        if a["stationId"] not in fit_station_order:
            fit_station_order.append(a["stationId"])
    assert len(fit_station_order) == 15

    # Note: W_fit is Nx6 (samples as rows), so singular values of W_fit @ D_L equal those of D_s^-1 W_train (6xN)!
    sv_full = np.linalg.svd(W_fit @ D_L, compute_uv=False)
    cond_W_full = float(sv_full[0] / sv_full[-1])
    cond_C_full = float(np.linalg.cond(D_L @ C_fit_sc))

    P_fit_loo = np.zeros_like(W_fit)
    station_loo_folds = []
    any_rank_drop = False
    for st in fit_station_order:
        tr_idx = [i for i, a in enumerate(fit_rows) if a["stationId"] != st]
        te_idx = [i for i, a in enumerate(fit_rows) if a["stationId"] == st]
        assert len(tr_idx) == 42 and len(te_idx) == 3

        W_tr_scaled = W_fit[tr_idx] @ D_L
        sv_tr = np.linalg.svd(W_tr_scaled, compute_uv=False)
        rank_tr = int(np.sum(sv_tr > 1e-6 * sv_tr[0]))
        if rank_tr < 6:
            any_rank_drop = True
        cond_W_tr = float(sv_tr[0] / sv_tr[-1])

        C_tr = np.linalg.lstsq(X_fit_sc[tr_idx], W_fit[tr_idx], rcond=None)[0].T
        cond_C_tr = float(np.linalg.cond(D_L @ C_tr))
        P_te = (C_tr @ X_fit_sc[te_idx].T).T
        P_fit_loo[te_idx] = P_te

        P_te_in = (C_fit_sc @ X_fit_sc[te_idx].T).T
        P_te_lvl1 = (D_reinf @ X_fit_sc[te_idx].T).T

        rmse_te = np.sqrt(np.mean((P_te - W_fit[te_idx]) ** 2, axis=0))
        station_loo_folds.append({
            "held_out_station": st,
            "n_train": len(tr_idx),
            "n_test": len(te_idx),
            "train_rank": rank_tr,
            "train_sigma_min_N": float(sv_tr[-1]),
            "train_cond_Ds_inv_Wtr": cond_W_tr,
            "train_cond_Ds_inv_Cfit": cond_C_tr,
            "lvl1_e_rms_pct": scaled_rms(P_te_lvl1, W_fit[te_idx]),
            "in_sample_lvl2_e_rms_pct": scaled_rms(P_te_in, W_fit[te_idx]),
            "loo_lvl2_e_rms_pct": scaled_rms(P_te, W_fit[te_idx]),
            "loo_per_axis_rmse_SI": [float(v) for v in rmse_te],
            "loo_per_axis_rmse_pct_modeled_fs": [float(v) for v in (rmse_te / FS_MODELED * 100.0)],
        })

    horiz_loo_scores = [
        float(f["loo_lvl2_e_rms_pct"]) for f in station_loo_folds if f["held_out_station"].startswith(("R_", "T_"))
    ]
    loo_pooled_metrics = compute_multi_metrics(P_fit_loo, W_fit, FS_MODELED, fs_tested)

    # 3-Arm Tangential Holdout for nonzero Mz
    tangential_arms = [
        ("plus_x_arm", ["T_pX_ccw", "T_pX_cw"]),
        ("minus_x_arm", ["T_mX_ccw", "T_mX_cw"]),
        ("minus_y_arm", ["T_mY_ccw", "T_mY_cw"]),
    ]
    tang_idx_all = [i for i, a in enumerate(fit_rows) if a["stationId"].startswith("T_")]
    assert len(tang_idx_all) == 18

    P_tang_arm_holdout: dict[int, np.ndarray] = {}
    arm_holdout_folds = []
    pooled_P_arm_ho = []
    pooled_W_arm_ho = []

    for arm_name, arm_stations in tangential_arms:
        te_idx = [i for i, a in enumerate(fit_rows) if a["stationId"] in arm_stations]
        tr_idx = [i for i, a in enumerate(fit_rows) if a["stationId"] not in arm_stations]
        assert len(te_idx) == 6 and len(tr_idx) == 39

        W_tr_scaled = W_fit[tr_idx] @ D_L
        sv_tr = np.linalg.svd(W_tr_scaled, compute_uv=False)
        rank_tr = int(np.sum(sv_tr > 1e-6 * sv_tr[0]))
        assert rank_tr == 6
        cond_W_tr = float(sv_tr[0] / sv_tr[-1])

        C_minus_a = np.linalg.lstsq(X_fit_sc[tr_idx], W_fit[tr_idx], rcond=None)[0].T
        cond_C_tr = float(np.linalg.cond(D_L @ C_minus_a))

        P_te = (C_minus_a @ X_fit_sc[te_idx].T).T
        W_te = W_fit[te_idx]
        P_te_lvl1 = (D_reinf @ X_fit_sc[te_idx].T).T

        for idx_local, idx_global in enumerate(te_idx):
            P_tang_arm_holdout[idx_global] = P_te[idx_local]
        pooled_P_arm_ho.append(P_te)
        pooled_W_arm_ho.append(W_te)

        # Determine genuinely unloaded axes directly from W_te!
        # (Tangential pushes at z_h = 8.09 mm excite Mx = -z_h * Fy on +-x arms, or My = z_h * Fx on -y arm!)
        unloaded_mask = np.max(np.abs(W_te), axis=0) < 1e-10
        excited_axes = [AX_NAMES[i] for i in range(6) if not unloaded_mask[i]]
        unloaded_axes = [AX_NAMES[i] for i in range(6) if unloaded_mask[i]]

        mz_reg_ho = regression_1d(P_te[:, 2], W_te[:, 2])
        mz_reg_lvl1 = regression_1d(P_te_lvl1[:, 2], W_te[:, 2])
        full_ho_metrics = compute_multi_metrics(P_te, W_te, FS_MODELED, fs_tested)

        unloaded_fs_map = {
            AX_NAMES[ax_i]: float(full_ho_metrics["pct_modeled_fs"]["rmse"]["per_axis_pct"][ax_i])
            for ax_i in range(6)
            if unloaded_mask[ax_i]
        }
        sorted_unloaded = sorted(unloaded_fs_map.items(), key=lambda kv: kv[1], reverse=True)

        arm_holdout_folds.append({
            "held_out_arm": arm_name,
            "held_out_stations": arm_stations,
            "n_train_pushes": len(tr_idx),
            "n_train_stations": 13,
            "n_test_pushes": len(te_idx),
            "train_rank": rank_tr,
            "train_sigma_min_N": float(sv_tr[-1]),
            "train_cond_Ds_inv_Wtr": cond_W_tr,
            "train_cond_Ds_inv_Cfit": cond_C_tr,
            "tested_Mz_min_Nm": float(np.min(W_te[:, 2])),
            "tested_Mz_max_Nm": float(np.max(W_te[:, 2])),
            "physically_excited_axes": excited_axes,
            "genuinely_unloaded_axes": unloaded_axes,
            "held_out_Mz_regression_lvl2": {
                **mz_reg_ho,
                "rmse_pct_modeled_fs_5Nm": float(mz_reg_ho["rmse"] / FS_MODELED[2] * 100.0),
                "rmse_pct_tested_max_2p50Nm": float(mz_reg_ho["rmse"] / fs_tested[2] * 100.0),
                "mae_pct_modeled_fs_5Nm": float(mz_reg_ho["mae"] / FS_MODELED[2] * 100.0),
                "max_abs_pct_modeled_fs_5Nm": float(mz_reg_ho["max_abs_err"] / FS_MODELED[2] * 100.0),
            },
            "held_out_Mz_regression_lvl1_fem": {
                **mz_reg_lvl1,
                "rmse_pct_modeled_fs_5Nm": float(mz_reg_lvl1["rmse"] / FS_MODELED[2] * 100.0),
                "rmse_pct_tested_max_2p50Nm": float(mz_reg_lvl1["rmse"] / fs_tested[2] * 100.0),
            },
            "unloaded_axes_leakage_rmse_SI": {
                AX_NAMES[ax_i]: float(full_ho_metrics["per_axis_physical"]["rmse"][ax_i])
                for ax_i in range(6)
                if unloaded_mask[ax_i]
            },
            "unloaded_axes_leakage_pct_modeled_fs": unloaded_fs_map,
            "largest_unloaded_axis_pct_modeled_fs": {
                "axis": sorted_unloaded[0][0],
                "rmse_pct_modeled_fs": sorted_unloaded[0][1],
            },
            "second_largest_unloaded_axis_pct_modeled_fs": {
                "axis": sorted_unloaded[1][0],
                "rmse_pct_modeled_fs": sorted_unloaded[1][1],
            },
            "held_out_all6_metrics": full_ho_metrics,
        })

    P_tang_ho_18 = np.vstack(pooled_P_arm_ho)
    W_tang_ho_18 = np.vstack(pooled_W_arm_ho)
    X_tang_18 = X_fit_sc[tang_idx_all]
    W_tang_18 = W_fit[tang_idx_all]
    P_tang_in_18 = (C_fit_sc @ X_tang_18.T).T
    P_tang_lvl1_18 = (D_reinf @ X_tang_18.T).T
    P_tang_loo_18 = P_fit_loo[tang_idx_all]

    pooled_mz_reg_ho = regression_1d(P_tang_ho_18[:, 2], W_tang_ho_18[:, 2])
    pooled_mz_reg_loo = regression_1d(P_tang_loo_18[:, 2], W_tang_18[:, 2])
    pooled_mz_reg_in = regression_1d(P_tang_in_18[:, 2], W_tang_18[:, 2])
    pooled_mz_reg_lvl1 = regression_1d(P_tang_lvl1_18[:, 2], W_tang_18[:, 2])
    pooled_all6_ho = compute_multi_metrics(P_tang_ho_18, W_tang_ho_18, FS_MODELED, fs_tested)

    # Subset-specific genuinely unloaded RMS across the 18 pooled tangential trials
    pooled_unloaded_by_axis = {}
    for ax_i, ax_n in enumerate(AX_NAMES):
        z_rows_mask = np.abs(W_tang_ho_18[:, ax_i]) < 1e-10
        n_unloaded = int(np.sum(z_rows_mask))
        if n_unloaded > 0:
            rmse_u = float(np.sqrt(np.mean((P_tang_ho_18[z_rows_mask, ax_i] - W_tang_ho_18[z_rows_mask, ax_i]) ** 2)))
            pooled_unloaded_by_axis[ax_n] = {
                "n_unloaded_trials": n_unloaded,
                "unloaded_in_all_18_trials": (n_unloaded == 18),
                "rmse_SI": rmse_u,
                "rmse_pct_modeled_fs": float(rmse_u / FS_MODELED[ax_i] * 100.0),
            }

    # CAD-dimple Monte Carlo vs closest-point line-of-action Monte Carlo
    cad_points: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    spacer_m = float(a10["config"]["spider_spacer_mm"]) / 1000.0
    assert abs(spacer_m - 0.00209) < 1e-9
    with open(paths["spider_points_csv"], newline="") as f:
        for row in csv.DictReader(f):
            r_cad = np.array([
                float(row["x_mm"]) / 1000.0,
                float(row["y_mm"]) / 1000.0,
                float(row["dz_mm"]) / 1000.0 + spacer_m,
            ], dtype=float)
            u_cad = np.array([float(row["ux"]), float(row["uy"]), float(row["uz"])], dtype=float)
            cad_points[row["point_id"]] = (r_cad, u_cad)

    fit_geom_cad: list[tuple[np.ndarray, np.ndarray, float]] = []
    fit_geom_rperp: list[tuple[np.ndarray, np.ndarray, float]] = []
    for a in fit_rows:
        st = a["stationId"]
        w = np.array(a["wrench"], dtype=float)
        f_mag = float(np.linalg.norm(w[3:]))
        u_nom = w[3:] / f_mag
        r_cad, u_csv = cad_points[st]
        assert np.allclose(u_csv, u_nom, atol=1e-6), f"Direction mismatch at {st}"
        assert np.allclose(np.cross(r_cad, f_mag * u_nom), w[:3], atol=1e-3), f"Moment mismatch at {st}"
        r_perp = np.cross(u_nom, w[:3] / f_mag)
        assert np.allclose(np.cross(r_perp, f_mag * u_nom), w[:3], atol=1e-9)
        fit_geom_cad.append((r_cad, u_nom, f_mag))
        fit_geom_rperp.append((r_perp, u_nom, f_mag))

    corners = np.array(np.meshgrid(*[[-1.0, 1.0]] * 6)).T.reshape(-1, 6) * FS_MODELED
    H_SI = H_reinf @ D_L
    mc_cad_dimple = run_monte_carlo_sweep(fit_geom_cad, gains_p0, H_SI, W_fit, W_dw, corners, seed=20261212)
    mc_r_perp = run_monte_carlo_sweep(fit_geom_rperp, gains_p0, H_SI, W_fit, W_dw, corners, seed=20261212)

    rad_lvl2_decomp = multi_metric_table["diag_rad"]["decoders"]["level2_empirical_fit"]["scaled_squared_error_decomposition"]
    rad_lvl1_decomp = multi_metric_table["diag_rad"]["decoders"]["level1_fem_kbeam"]["scaled_squared_error_decomposition"]
    rounded_tab_s5_rmse = np.array([0.0446, 0.0348, 0.1634, 1.390, 1.482, 0.550], dtype=float)
    rounded_tab_s5_sq = (rounded_tab_s5_rmse * S_VEC) ** 2

    loo_and_yaw_section = {
        "grouped_15station_loo": {
            "n_stations": 15,
            "n_total_pushes": 45,
            "full_45push_cond_Ds_inv_W": cond_W_full,
            "full_45push_cond_Ds_inv_Cfit": cond_C_full,
            "any_station_removal_drops_rank_below_6": any_rank_drop,
            "min_train_rank_across_15_folds": int(min(f["train_rank"] for f in station_loo_folds)),
            "min_train_cond_Ds_inv_Wtr_across_15_folds": float(min(f["train_cond_Ds_inv_Wtr"] for f in station_loo_folds)),
            "max_train_cond_Ds_inv_Wtr_across_15_folds": float(max(f["train_cond_Ds_inv_Wtr"] for f in station_loo_folds)),
            "horizontal_10station_loo_median_e_rms_pct": float(np.median(horiz_loo_scores)),
            "in_sample_e_rms_6axis_pct": scaled_rms((C_fit_sc @ X_fit_sc.T).T, W_fit),
            "loo_pooled_e_rms_6axis_pct": loo_pooled_metrics["normalized_wrench_rms_pct"]["e_rms_6axis_pct"],
            "loo_pooled_metrics": loo_pooled_metrics,
            "per_station_folds": station_loo_folds,
        },
        "tangential_3arm_yaw_holdout": {
            "description": (
                "Internal nonzero-Mz cross-validation holding out all 6 pushes (3 CCW + 3 CW) on an entire "
                "spider arm at a time (+x, -x, -y) and fitting C_fit^(-a) on the remaining 39 pushes across 13 stations."
            ),
            "scope_caveat": (
                "Provides out-of-arm internal cross-validation of nonzero Mz prediction across [-2.504, +2.478] N*m "
                "under the same SF-50 gauge + V2 tangential collimator protocol; does not replace an independent "
                "pure-couple deadweight/pulley yaw calibration."
            ),
            "per_arm_folds": arm_holdout_folds,
            "pooled_18_tangential_pushes": {
                "tested_Mz_min_Nm": float(np.min(W_tang_ho_18[:, 2])),
                "tested_Mz_max_Nm": float(np.max(W_tang_ho_18[:, 2])),
                "arm_holdout_lvl2_Mz": {
                    **pooled_mz_reg_ho,
                    "rmse_pct_modeled_fs_5Nm": float(pooled_mz_reg_ho["rmse"] / FS_MODELED[2] * 100.0),
                    "rmse_pct_tested_max_2p50Nm": float(pooled_mz_reg_ho["rmse"] / fs_tested[2] * 100.0),
                },
                "station_loo_lvl2_Mz": {
                    **pooled_mz_reg_loo,
                    "rmse_pct_modeled_fs_5Nm": float(pooled_mz_reg_loo["rmse"] / FS_MODELED[2] * 100.0),
                    "rmse_pct_tested_max_2p50Nm": float(pooled_mz_reg_loo["rmse"] / fs_tested[2] * 100.0),
                },
                "in_sample_lvl2_Mz": {
                    **pooled_mz_reg_in,
                    "rmse_pct_modeled_fs_5Nm": float(pooled_mz_reg_in["rmse"] / FS_MODELED[2] * 100.0),
                    "rmse_pct_tested_max_2p50Nm": float(pooled_mz_reg_in["rmse"] / fs_tested[2] * 100.0),
                },
                "level1_fem_Mz": {
                    **pooled_mz_reg_lvl1,
                    "rmse_pct_modeled_fs_5Nm": float(pooled_mz_reg_lvl1["rmse"] / FS_MODELED[2] * 100.0),
                    "rmse_pct_tested_max_2p50Nm": float(pooled_mz_reg_lvl1["rmse"] / fs_tested[2] * 100.0),
                },
                "genuinely_unloaded_leakage_by_axis": pooled_unloaded_by_axis,
                "always_unloaded_Fz_rmse_pct_modeled_fs": pooled_unloaded_by_axis["Fz"]["rmse_pct_modeled_fs"],
                "arm_holdout_all6_metrics": pooled_all6_ho,
            },
        },
        "radial_45deg_variance_decomposition": {
            "exact_level2_strict_causal": rad_lvl2_decomp,
            "exact_level1_fem": rad_lvl1_decomp,
            "rounded_table_s5_check": {
                "rounded_rmse_SI": [float(v) for v in rounded_tab_s5_rmse],
                "scaled_sq_N2": [float(v) for v in rounded_tab_s5_sq],
                "total_scaled_sq_N2": float(np.sum(rounded_tab_s5_sq)),
                "yaw_Mz_scaled_sq_N2": float(rounded_tab_s5_sq[2]),
                "yaw_Mz_share_pct": float(rounded_tab_s5_sq[2] / np.sum(rounded_tab_s5_sq) * 100.0),
            },
            "finding": (
                f"In the 8-trial Radial 45 deg check under Level-2, (Mz/L*)^2 contributes "
                f"{rad_lvl2_decomp['mean_scaled_sq_err_N2'][2]:.4f} N^2 out of "
                f"{rad_lvl2_decomp['total_mean_scaled_sq_err_N2']:.4f} N^2 total scaled squared error "
                f"({rad_lvl2_decomp['share_of_total_sq_err_pct'][2]:.2f}%), while Fx^2 + Fy^2 contributes "
                f"{rad_lvl2_decomp['share_of_total_sq_err_pct'][3] + rad_lvl2_decomp['share_of_total_sq_err_pct'][4]:.2f}%."
            ),
        },
        "monte_carlo_15station_45push_aiming_sensitivity": {
            "seed": 20261212,
            "n_trials_per_angle": 1000,
            "assumptions": {
                "beam_gain_uniform_spread_pct": 1.5,
                "position_jitter_sd_mm": 0.25,
                "ocr_force_sd_N": 0.30,
                "bridge_noise_sd_N_equiv": 0.004,
                "hub_spacer_mm": 2.09,
                "static_gain_cancellation_note": (
                    "In full-rank Level-2 direct OLS calibration, static diagonal channel gain scaling K = diag(k_true) "
                    "applies identically to calibration and test measurements (Q = B K), canceling algebraically "
                    "(W^T (K B^T)^+ K B_test^T = W^T (B^T)^+ B_test^T); residual error is governed by aiming, dimple "
                    "position, reference-force, and bridge-readout perturbations."
                ),
            },
            "cad_dimple_monte_carlo": {
                "geometry_model": "Perturbs force direction u_true about actual CAD dimple coordinate r_cad (from sf50_calibration_points.csv + 2.09 mm spacer).",
                "results": mc_cad_dimple,
            },
            "line_of_action_r_perp_monte_carlo": {
                "geometry_model": "Reference model perturbing u_true about closest point on nominal force line r_perp = u_nom x (M / F).",
                "results": mc_r_perp,
            },
            "route1_500trial_64corner_single_weight_provenance": {
                "source_script": "simulation/verify_m2_and_symbolic.py",
                "seed": 20261208,
                "n_trials": 500,
                "assumptions": "±5% uniform load-cell gain scatter, single 0.5 kg (4.903 N) centered deadweight gain calibration, 0.02 N channel readout noise across the 64 full-scale load-box corners",
                "analytical_rigid_decoder_median_pct": float(m2_ver["m2_monte_carlo_500"]["route1_rigid_decoder"]["median_pct"]),
                "analytical_rigid_decoder_p95_pct": float(m2_ver["m2_monte_carlo_500"]["route1_rigid_decoder"]["p95_pct"]),
                "print_informed_fem_1wt_decoder_median_pct": float(m2_ver["m2_monte_carlo_500"]["route1_m2_decoder"]["median_pct"]),
                "print_informed_fem_1wt_decoder_p95_pct": float(m2_ver["m2_monte_carlo_500"]["route1_m2_decoder"]["p95_pct"]),
            },
        },
    }

    # =========================================================================
    # SECTION 2: Standard 6x6 Cross-Axis Interference / Cross-Talk Analysis
    # =========================================================================
    def analyze_axis_excitation(
        X_sub: np.ndarray,
        W_sub: np.ndarray,
        primary_ax: int,
        decoder_map: dict[str, np.ndarray],
        custom_preds: dict[str, np.ndarray] | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Compute primary gain/RMSE and off-axis cross-talk (both RMSE and single-trial Max Abs Error)."""
        unloaded_mask = np.max(np.abs(W_sub), axis=0) < 1e-10
        u_prim = W_sub[:, primary_ax]
        u_rms = float(np.sqrt(np.mean(u_prim**2)))
        u_max = float(np.max(np.abs(u_prim)))
        is_primary_moment = primary_ax < 3

        out_dec: dict[str, Any] = {}
        all_items: list[tuple[str, np.ndarray]] = [(k, (D @ X_sub.T).T) for k, D in decoder_map.items()]
        if custom_preds:
            all_items.extend(list(custom_preds.items()))

        for dname, P_sub in all_items:
            err = P_sub - W_sub
            rmse = np.sqrt(np.mean(err**2, axis=0))
            mae = np.mean(np.abs(err), axis=0)
            max_ae = np.max(np.abs(err), axis=0)

            prim_slope = float(np.dot(P_sub[:, primary_ax], u_prim) / np.dot(u_prim, u_prim))
            crosstalk_axes = {}
            for j, ax_n in enumerate(AX_NAMES):
                if j == primary_ax:
                    continue
                slope_err_per_prim = float(np.dot(err[:, j], u_prim) / np.dot(u_prim, u_prim))
                prim_N_equiv_rms = u_rms / L_STAR if is_primary_moment else u_rms
                err_j_N_equiv_rms = float(rmse[j] / L_STAR) if j < 3 else float(rmse[j])
                slope_N_equiv_pct = (
                    abs(slope_err_per_prim) * (L_STAR if is_primary_moment else 1.0) / (L_STAR if j < 3 else 1.0) * 100.0
                )
                physical_ratio_unit = (
                    "mN*m/N" if (j < 3 and not is_primary_moment)
                    else ("N/(N*m)" if (j >= 3 and is_primary_moment)
                          else ("mN*m/(N*m)" if (j < 3 and is_primary_moment) else "mN/N"))
                )
                physical_ratio_scale = 1000.0 if physical_ratio_unit.startswith("mN") else 1.0

                crosstalk_axes[ax_n] = {
                    "nominally_unloaded": bool(unloaded_mask[j]),
                    "rmse_SI": float(rmse[j]),
                    "mae_SI": float(mae[j]),
                    "max_abs_SI": float(max_ae[j]),
                    "signed_slope_vs_primary": float(slope_err_per_prim * physical_ratio_scale),
                    "signed_slope_unit": physical_ratio_unit,
                    "rmse_pct_of_applied_primary_Lstar": float(err_j_N_equiv_rms / prim_N_equiv_rms * 100.0),
                    "abs_slope_pct_of_applied_primary_Lstar": float(slope_N_equiv_pct),
                    "rmse_pct_target_modeled_fs": float(rmse[j] / FS_MODELED[j] * 100.0),
                    "max_abs_pct_target_modeled_fs": float(max_ae[j] / FS_MODELED[j] * 100.0),
                    "rmse_pct_target_tested_max": float(rmse[j] / fs_tested[j] * 100.0),
                    "max_abs_pct_target_tested_max": float(max_ae[j] / fs_tested[j] * 100.0),
                }

            unloaded_rmse_fs = [v["rmse_pct_target_modeled_fs"] for v in crosstalk_axes.values() if v["nominally_unloaded"]]
            unloaded_max_fs = [v["max_abs_pct_target_modeled_fs"] for v in crosstalk_axes.values() if v["nominally_unloaded"]]
            unloaded_app = [v["rmse_pct_of_applied_primary_Lstar"] for v in crosstalk_axes.values() if v["nominally_unloaded"]]

            out_dec[dname] = {
                "primary_axis": AX_NAMES[primary_ax],
                "primary_gain_slope": prim_slope,
                "primary_scale_err_pct": float((prim_slope - 1.0) * 100.0),
                "primary_rmse_SI": float(rmse[primary_ax]),
                "primary_mae_SI": float(mae[primary_ax]),
                "primary_max_abs_SI": float(max_ae[primary_ax]),
                "primary_rmse_pct_modeled_fs": float(rmse[primary_ax] / FS_MODELED[primary_ax] * 100.0),
                "primary_rmse_pct_tested_max": float(rmse[primary_ax] / fs_tested[primary_ax] * 100.0),
                "largest_unloaded_axis_rmse_pct_modeled_fs": float(max(unloaded_rmse_fs)) if unloaded_rmse_fs else None,
                "largest_unloaded_single_trial_max_abs_pct_modeled_fs": float(max(unloaded_max_fs)) if unloaded_max_fs else None,
                "largest_unloaded_axis_rmse_pct_applied_Lstar": float(max(unloaded_app)) if unloaded_app else None,
                "off_axis_crosstalk": crosstalk_axes,
            }

        res: dict[str, Any] = {
            "n_trials": int(len(W_sub)),
            "primary_axis": AX_NAMES[primary_ax],
            "co_excited_axes": [AX_NAMES[i] for i in range(6) if i != primary_ax and not unloaded_mask[i]],
            "genuinely_unloaded_axes": [AX_NAMES[i] for i in range(6) if unloaded_mask[i]],
            "primary_rms_SI": u_rms,
            "primary_max_abs_SI": u_max,
            "decoders": out_dec,
        }
        if note:
            res["methodological_note"] = note
        return res

    base_decs = {
        "level1_fem_kbeam": D_reinf,
        "level2_empirical_fit": C_fit_sc,
    }

    c0_fit_idx = [i for i, a in enumerate(fit_rows) if a["stationId"] == "C0_dn"]
    ct_pure_fz_dw = analyze_axis_excitation(
        X_c0_dw, W_c0_dw, 5, base_decs,
        note="Three centered deadweight holdout measurements (C0_dn: 4.77, 9.53, 4.77 N); Fz RMSE across all 15 eccentric+centered deadweight trials is 17.23 mN (Lvl-1) / 72.61 mN (Lvl-2), whereas on these 3 centered trials alone it is 13.66 mN / 56.73 mN."
    )
    ct_pure_fz_push = analyze_axis_excitation(
        X_fit_sc[c0_fit_idx], W_fit[c0_fit_idx], 5, base_decs,
        custom_preds={"level2_station_loo": P_fit_loo[c0_fit_idx]},
    )

    dw_mx_rows = [a for a in dw_rows if a["stationId"] in ("Z_pY_dn", "Z_mY_dn")]
    dw_my_rows_all = [a for a in dw_rows if a["stationId"] in ("Z_pX_dn", "Z_mX_dn")]
    dw_my_rows_bal = [a for a in dw_my_rows_all if not a["stepId"].endswith(("rep2", "rep3", "rep4"))]
    X_dw_mx, W_dw_mx = build_XY(dw_mx_rows, "strict_causal")
    X_dw_my_all, W_dw_my_all = build_XY(dw_my_rows_all, "strict_causal")
    X_dw_my_bal, W_dw_my_bal = build_XY(dw_my_rows_bal, "strict_causal")

    ct_dw_mx = analyze_axis_excitation(X_dw_mx, W_dw_mx, 0, base_decs)
    ct_dw_my_all = analyze_axis_excitation(X_dw_my_all, W_dw_my_all, 1, base_decs)
    ct_dw_my_bal = analyze_axis_excitation(X_dw_my_bal, W_dw_my_bal, 1, base_decs)

    def build_synthesized_diff_tipping(st_pos: str, st_neg: str) -> tuple[np.ndarray, np.ndarray]:
        X_c, W_c = [], []
        for fz_tag in (4.77, 9.53):
            pos_cands = [a for a in dw_rows if a["stationId"] == st_pos and round(abs(a["wrench"][5]), 2) == fz_tag]
            neg_cands = [a for a in dw_rows if a["stationId"] == st_neg and round(abs(a["wrench"][5]), 2) == fz_tag]
            assert pos_cands and neg_cands
            Xp, Wp = build_XY([pos_cands[0]], "strict_causal")
            Xm, Wm = build_XY([neg_cands[0]], "strict_causal")
            X_c.append(0.5 * (Xp[0] - Xm[0]))
            W_c.append(0.5 * (Wp[0] - Wm[0]))
        return np.array(X_c), np.array(W_c)

    X_diff_mx_dw, W_diff_mx_dw = build_synthesized_diff_tipping("Z_pY_dn", "Z_mY_dn")
    X_diff_my_dw, W_diff_my_dw = build_synthesized_diff_tipping("Z_pX_dn", "Z_mX_dn")
    assert np.allclose(W_diff_mx_dw[:, 5], 0.0, atol=1e-9)
    assert np.allclose(W_diff_my_dw[:, 5], 0.0, atol=1e-9)

    synth_note = (
        "Differential tipping responses synthesized algebraically as (q_+ - q_-)/2 across N=2 matched opposed-arm "
        "deadweight levels (1w = 4.77 N, 2w = 9.53 N), not a physical pure-couple apparatus."
    )
    ct_synth_mx_dw = analyze_axis_excitation(X_diff_mx_dw, W_diff_mx_dw, 0, base_decs, note=synth_note)
    ct_synth_my_dw = analyze_axis_excitation(X_diff_my_dw, W_diff_my_dw, 1, base_decs, note=synth_note)

    z_mx_idx = [i for i, a in enumerate(fit_rows) if a["stationId"] in ("Z_pY_dn", "Z_mY_dn")]
    z_my_idx = [i for i, a in enumerate(fit_rows) if a["stationId"] in ("Z_pX_dn", "Z_mX_dn")]
    ct_push_mx = analyze_axis_excitation(
        X_fit_sc[z_mx_idx], W_fit[z_mx_idx], 0, base_decs,
        custom_preds={"level2_station_loo": P_fit_loo[z_mx_idx]},
    )
    ct_push_my = analyze_axis_excitation(
        X_fit_sc[z_my_idx], W_fit[z_my_idx], 1, base_decs,
        custom_preds={"level2_station_loo": P_fit_loo[z_my_idx]},
    )

    fx_idx = [i for i, a in enumerate(fit_rows) if a["stationId"] in ("R_pX_in", "R_mX_in")]
    fy_idx = [i for i, a in enumerate(fit_rows) if a["stationId"] in ("R_pY_in", "R_mY_in")]
    ct_radial_fx = analyze_axis_excitation(
        X_fit_sc[fx_idx], W_fit[fx_idx], 3, base_decs,
        custom_preds={"level2_station_loo": P_fit_loo[fx_idx]},
    )
    ct_radial_fy = analyze_axis_excitation(
        X_fit_sc[fy_idx], W_fit[fy_idx], 4, base_decs,
        custom_preds={"level2_station_loo": P_fit_loo[fy_idx]},
    )

    P_tang_arm_ordered = np.array([P_tang_arm_holdout[i] for i in tang_idx_all])
    ct_tangential_mz = analyze_axis_excitation(
        X_tang_18, W_tang_18, 2, base_decs,
        custom_preds={
            "level2_station_loo": P_fit_loo[tang_idx_all],
            "level2_arm_holdout": P_tang_arm_ordered,
        },
    )

    def compute_6x6_response_matrix(P_all: np.ndarray, W_all: np.ndarray) -> dict[str, Any]:
        G_phys = np.linalg.lstsq(W_all, P_all, rcond=None)[0].T
        G_norm = D_L @ G_phys @ np.linalg.inv(D_L)
        G_fs_pct = np.zeros((6, 6), dtype=float)
        for i in range(6):
            for j in range(6):
                G_fs_pct[i, j] = (G_phys[i, j] * FS_MODELED[j] / FS_MODELED[i]) * 100.0
        # Explicitly separate FS-normalized interference I_i^(FS) = 100 * sum_{j!=i} |G_ij| W_FS,j / (|G_ii| W_FS,i)
        # from L*-normalized interference I_i^(L*) = 100 * sum_{j!=i} |G_norm,ij| / |G_norm,ii|
        fs_row_coupling_pct = [
            float(sum(abs(G_fs_pct[i, j]) for j in range(6) if j != i) / abs(G_fs_pct[i, i]) * 100.0)
            for i in range(6)
        ]
        lstar_row_coupling_pct = [
            float(sum(abs(G_norm[i, j]) for j in range(6) if j != i) / abs(G_norm[i, i]) * 100.0)
            for i in range(6)
        ]
        return {
            "axes_order": AX_NAMES,
            "G_physical_SI": [[float(v) for v in row] for row in G_phys],
            "G_Lstar_normalized": [[float(v) for v in row] for row in G_norm],
            "G_full_scale_pct_per_FS_input": [[float(v) for v in row] for row in G_fs_pct],
            "diagonal_gains": [float(G_phys[i, i]) for i in range(6)],
            "max_off_diagonal_FS_pct": float(max(abs(G_fs_pct[i, j]) for i in range(6) for j in range(6) if i != j)),
            "max_off_diagonal_Lstar_pct": float(max(abs(G_norm[i, j]) * 100.0 for i in range(6) for j in range(6) if i != j)),
            "yuan_eq28_row_interference_FS_pct": fs_row_coupling_pct,
            "yuan_eq28_row_interference_FS_min_max_pct": [float(min(fs_row_coupling_pct)), float(max(fs_row_coupling_pct))],
            "yuan_eq28_row_interference_Lstar_pct": lstar_row_coupling_pct,
            "yuan_eq28_row_interference_Lstar_min_max_pct": [float(min(lstar_row_coupling_pct)), float(max(lstar_row_coupling_pct))],
        }

    X_dw_plus_fit = np.vstack([X_dw_sc, X_fit_sc])
    W_dw_plus_fit = np.vstack([W_dw, W_fit])
    P_dw_plus_loo = np.vstack([(C_fit_sc @ X_dw_sc.T).T, P_fit_loo])

    crosstalk_section = {
        "pure_centered_Fz_deadweight_holdout_N3": ct_pure_fz_dw,
        "pure_centered_Fz_cardinal_pushes_N3": ct_pure_fz_push,
        "eccentric_deadweight_Mx_plus_Fz_N4": ct_dw_mx,
        "eccentric_deadweight_My_plus_Fz_all_N8": ct_dw_my_all,
        "eccentric_deadweight_My_plus_Fz_balanced_N5": ct_dw_my_bal,
        "synthesized_differential_Mx_deadweight_N2": ct_synth_mx_dw,
        "synthesized_differential_My_deadweight_N2": ct_synth_my_dw,
        "cardinal_vertical_tipping_Mx_pushes_N6": ct_push_mx,
        "cardinal_vertical_tipping_My_pushes_N6": ct_push_my,
        "cardinal_radial_Fx_pushes_N6": ct_radial_fx,
        "cardinal_radial_Fy_pushes_N6": ct_radial_fy,
        "cardinal_tangential_Mz_pushes_N18": ct_tangential_mz,
        "response_matrix_6x6_on_45_rank6_stations": {
            "level1_fem_kbeam": compute_6x6_response_matrix((D_reinf @ X_fit_sc.T).T, W_fit),
            "level2_in_sample": compute_6x6_response_matrix((C_fit_sc @ X_fit_sc.T).T, W_fit),
            "level2_15station_loo_cross_validated": compute_6x6_response_matrix(P_fit_loo, W_fit),
        },
        "response_matrix_6x6_pooled_dw15_plus_loo45_N60": {
            "level1_fem_kbeam": compute_6x6_response_matrix((D_reinf @ X_dw_plus_fit.T).T, W_dw_plus_fit),
            "level2_dw_holdout_plus_station_loo": compute_6x6_response_matrix(P_dw_plus_loo, W_dw_plus_fit),
        },
    }

    # =========================================================================
    # SECTION 4: Forensic Audits, Unloaded Noise Estimators & Literature Survey
    # =========================================================================
    raw_by_att: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total_a10_csv_frames = 0
    all_dt_us = []
    all_read_us = []
    seq_gaps_csv = 0
    with open(paths["a10_csv"], newline="") as f:
        prev_att = None
        prev_t = None
        prev_seq = None
        for row in csv.DictReader(f):
            total_a10_csv_frames += 1
            aid = row["attempt_id"]
            t_us = int(row["t_us"])
            seq = int(row["seq"])
            ru = int(row["read_us"])
            vals = [int(float(row[c])) for c in CH_NAMES]
            all_read_us.append(ru)
            if aid == prev_att and prev_t is not None:
                all_dt_us.append(t_us - prev_t)
                if seq != prev_seq + 1:
                    seq_gaps_csv += 1
            prev_att = aid
            prev_t = t_us
            prev_seq = seq
            raw_by_att[aid].append({"seq": seq, "t_us": t_us, "read_us": ru, "vals": vals})

    accepted_frames_total = sum(int(a["capture"]["samples"]) for a in atts)
    rejected_frames_total = sum(int(a["capture"]["samples"]) for a in all_atts if not a["accepted"])
    assert total_a10_csv_frames == 22918
    assert accepted_frames_total == 20326 and rejected_frames_total == 2592
    assert accepted_frames_total + rejected_frames_total == total_a10_csv_frames

    rejected_summary: dict[str, Any] = {
        "total_attempts": len(all_atts),
        "accepted_attempts": len(atts),
        "rejected_or_superseded_attempts": len(all_atts) - len(atts),
        "total_captured_frames": total_a10_csv_frames,
        "accepted_frames": accepted_frames_total,
        "rejected_or_superseded_frames": rejected_frames_total,
        "anomalous_jump_criterion_cnt": 1000.0,
        "minus_one_representation_note": (
            "In 24-bit two's-complement HX711 data, -1 and 0xFFFFFF have identical bit patterns. "
            "Neighboring-sample auditing tests whether any -1 event exceeds a 1,000-count (~44 mN) jump "
            "from the mean of its immediate predecessor and successor frames."
        ),
        "by_category": {
            "pre_mask_minus_one_trigger": [],
            "excessive_hold_motion": [],
            "superseded_by_redo": [],
            "other": [],
        },
    }

    anomalous_jumps_over_1000cnt = 0
    minus_one_zero_captures = 0
    minus_one_push_captures = 0
    for a in all_atts:
        if a["accepted"]:
            continue
        aid = a["attemptId"]
        reasons = a.get("rejectReasons") or []
        cap = a.get("capture") or {}
        rows = raw_by_att[aid]
        rec_base: dict[str, Any] = {
            "attemptId": aid,
            "stepId": a["stepId"],
            "blockId": a["blockId"],
            "phase": a.get("phase"),
            "role": a.get("role"),
            "kind": a.get("kind"),
            "stationId": a.get("stationId"),
            "samples": cap.get("samples"),
            "csv_frame_count": len(rows),
            "max_channel_sd_cnt": float(max(cap.get("sd") or [0.0])),
            "channel_sds_cnt": [float(v) for v in (cap.get("sd") or [])],
            "stats": cap.get("stats"),
            "rejectReasons": reasons,
        }
        if any("glitch" in r.lower() for r in reasons):
            if str(a.get("kind", "")).startswith("zero_"):
                minus_one_zero_captures += 1
            elif a.get("kind") == "sf50_push":
                minus_one_push_captures += 1
            minus_one_events = []
            for r_idx, r_obj in enumerate(rows):
                for ch_i, val in enumerate(r_obj["vals"]):
                    if val == -1:
                        ch_series = np.array([x["vals"][ch_i] for x in rows], dtype=float)
                        other = np.delete(ch_series, r_idx)
                        mu_excl = float(np.mean(other))
                        sd_excl = float(np.std(other, ddof=1))
                        prev_val = int(rows[r_idx - 1]["vals"][ch_i]) if r_idx > 0 else None
                        next_val = int(rows[r_idx + 1]["vals"][ch_i]) if r_idx + 1 < len(rows) else None
                        local_neighbors = [v for v in (prev_val, next_val) if v is not None]
                        local_interp = float(np.mean(local_neighbors))
                        local_jump_cnt = abs(-1.0 - local_interp)
                        z_vs_window = abs(-1.0 - mu_excl) / sd_excl if sd_excl > 0 else 0.0
                        exceeds_1000cnt = bool(local_jump_cnt > 1000.0)
                        if exceeds_1000cnt:
                            anomalous_jumps_over_1000cnt += 1
                        minus_one_events.append({
                            "frame_idx_in_attempt": r_idx,
                            "seq": r_obj["seq"],
                            "t_us": r_obj["t_us"],
                            "read_us": r_obj["read_us"],
                            "channel_index": ch_i,
                            "channel_name": CH_NAMES[ch_i],
                            "prev_frame_count": prev_val,
                            "trigger_frame_count": -1,
                            "next_frame_count": next_val,
                            "neighbor_mean_cnt": local_interp,
                            "abs_diff_from_neighbor_mean_cnt": local_jump_cnt,
                            "abs_diff_from_neighbor_mean_equiv_mN": float(local_jump_cnt / gains_p0[ch_i] * 1000.0),
                            "attempt_mean_excl_cnt": mu_excl,
                            "attempt_sd_excl_cnt": sd_excl,
                            "z_score_vs_attempt_window": float(z_vs_window),
                            "exceeds_1000cnt_jump_criterion": exceeds_1000cnt,
                        })
            rec_base["minus_one_forensics"] = minus_one_events
            rejected_summary["by_category"]["pre_mask_minus_one_trigger"].append(rec_base)
        elif any("moved too much" in r.lower() for r in reasons):
            rec_base["hold_sd_threshold_cnt"] = 18000
            rec_base["ocrSummary"] = a.get("ocrSummary")
            rejected_summary["by_category"]["excessive_hold_motion"].append(rec_base)
        elif all("superseded" in r.lower() for r in reasons):
            rejected_summary["by_category"]["superseded_by_redo"].append(rec_base)
        else:
            rejected_summary["by_category"]["other"].append(rec_base)

    rejected_summary["minus_one_trigger_breakdown"] = {
        "total_triggers": 5,
        "during_unloaded_zero_captures": minus_one_zero_captures,
        "during_sf50_push_captures": minus_one_push_captures,
        "events_exceeding_1000cnt_jump_criterion": anomalous_jumps_over_1000cnt,
    }
    assert anomalous_jumps_over_1000cnt == 0
    assert minus_one_zero_captures == 4 and minus_one_push_captures == 1

    # 4.2 Unloaded Noise Statistics with Explicit Estimators
    def compute_unloaded_noise_pack(decoder: np.ndarray) -> dict[str, Any]:
        zeros_47 = [a for a in atts if str(a.get("kind", "")).startswith("zero_")]
        assert len(zeros_47) == 47
        zero_kind_counts: dict[str, int] = defaultdict(int)
        for a in zeros_47:
            zero_kind_counts[str(a["kind"])] += 1
        assert dict(zero_kind_counts) == {"zero_pre": 23, "zero_post": 23, "zero_mid": 1}
        emp_sds, dt_sds, prop_sds, dur_s_list, n_frames_list = [], [], [], [], []
        for a in zeros_47:
            rows = raw_by_att[a["attemptId"]]
            ts = np.array([x["t_us"] for x in rows], dtype=float) / 1e6
            dur_s_list.append(float(ts[-1] - ts[0]))
            n_frames_list.append(len(rows))
            ts_c = ts - np.mean(ts)
            R = np.array([x["vals"] for x in rows], dtype=float)
            W_t = (R - np.mean(R, axis=0)) @ decoder.T
            emp_sds.append(np.std(W_t, axis=0, ddof=1))
            slopes = (ts_c @ W_t) / float(np.dot(ts_c, ts_c))
            W_dt = W_t - np.outer(ts_c, slopes)
            dt_sds.append(np.std(W_dt, axis=0, ddof=1))
            prop_sds.append(np.sqrt((decoder**2) @ (np.array(a["capture"]["sd"], dtype=float) ** 2)))

        emp_arr = np.array(emp_sds)
        dt_arr_z = np.array(dt_sds)
        prop_arr = np.array(prop_sds)

        def _summarize_windows(arr: np.ndarray) -> dict[str, Any]:
            med_ax = np.median(arr, axis=0)
            f_norms = np.linalg.norm(arr[:, 3:], axis=1)
            m_norms = np.linalg.norm(arr[:, :3], axis=1)
            return {
                "per_axis_median_sd_mNm_mN": [float(v * 1000.0) for v in med_ax],
                "per_axis_p95_sd_mNm_mN": [float(v * 1000.0) for v in np.percentile(arr, 95, axis=0)],
                "median_of_window_3D_force_norms_mN": float(np.median(f_norms) * 1000.0),
                "p95_of_window_3D_force_norms_mN": float(np.percentile(f_norms, 95) * 1000.0),
                "norm_of_median_axis_force_sds_mN": float(np.linalg.norm(med_ax[3:]) * 1000.0),
                "median_of_window_3D_moment_norms_mNm": float(np.median(m_norms) * 1000.0),
                "p95_of_window_3D_moment_norms_mNm": float(np.percentile(m_norms, 95) * 1000.0),
                "norm_of_median_axis_moment_sds_mNm": float(np.linalg.norm(med_ax[:3]) * 1000.0),
            }

        # Dedicated 10 s P1_noise_floor capture (att_0001, 861 frames)
        nf_att = [a for a in atts if a.get("kind") == "noise_floor"][0]
        nf_rows = raw_by_att[nf_att["attemptId"]]
        ts_nf = np.array([x["t_us"] for x in nf_rows], dtype=float) / 1e6
        nf_dur_s = float(ts_nf[-1] - ts_nf[0])
        ts_nf_c = ts_nf - np.mean(ts_nf)
        R_nf = np.array([x["vals"] for x in nf_rows], dtype=float)
        W_nf = (R_nf - np.mean(R_nf, axis=0)) @ decoder.T
        nf_sd_emp = np.std(W_nf, axis=0, ddof=1)
        nf_slopes = (ts_nf_c @ W_nf) / float(np.dot(ts_nf_c, ts_nf_c))
        nf_sd_dt = np.std(W_nf - np.outer(ts_nf_c, nf_slopes), axis=0, ddof=1)
        nf_sd_prop = np.sqrt((decoder**2) @ (np.array(nf_att["capture"]["sd"], dtype=float) ** 2))

        def _summarize_single(vec: np.ndarray) -> dict[str, Any]:
            return {
                "per_axis_sd_mNm_mN": [float(v * 1000.0) for v in vec],
                "force_3D_norm_mN": float(np.linalg.norm(vec[3:]) * 1000.0),
                "moment_3D_norm_mNm": float(np.linalg.norm(vec[:3]) * 1000.0),
            }

        return {
            "short_zero_windows_47x2s": {
                "n_windows": 47,
                "window_counts_by_kind": dict(zero_kind_counts),
                "median_frames_per_window": float(np.median(n_frames_list)),
                "median_duration_s": float(np.median(dur_s_list)),
                "frame_decoded_undetrended_ddof1": _summarize_windows(emp_arr),
                "frame_decoded_linearly_detrended_ddof1": _summarize_windows(dt_arr_z),
                "uncorrelated_channel_sd_propagation": _summarize_windows(prop_arr),
            },
            "dedicated_10s_P1_noise_floor": {
                "attemptId": nf_att["attemptId"],
                "stepId": nf_att["stepId"],
                "n_frames": len(nf_rows),
                "duration_s": nf_dur_s,
                "raw_channel_sd_cnt": [float(v) for v in nf_att["capture"]["sd"]],
                "frame_decoded_undetrended_ddof1": _summarize_single(nf_sd_emp),
                "frame_decoded_linearly_detrended_ddof1": _summarize_single(nf_sd_dt),
                "uncorrelated_channel_sd_propagation": _summarize_single(nf_sd_prop),
            },
        }

    unloaded_noise_audit = {
        "axes_order_and_units": ["Mx (mN*m)", "My (mN*m)", "Mz (mN*m)", "Fx (mN)", "Fy (mN)", "Fz (mN)"],
        "estimator_note": (
            "Primary estimator decodes raw 86.16 Hz frame counts frame-by-frame as W(t) = C (r(t) - r_bar), "
            "computes sample SD (ddof=1) per axis within each unloaded window without detrending, and takes "
            "the 3D Euclidean vector norm ||sigma_F||_2 and ||sigma_M||_2 per window before taking the median "
            "across the 47 short (2.0 s) zero captures (23 zero_pre + 23 zero_post + 1 zero_mid). Linearly detrended "
            "and uncorrelated-channel propagation results plus the initial 10.0 s (861-frame) P1_noise_floor recording "
            "are reported alongside."
        ),
        "level2_strict_causal_Cfit": compute_unloaded_noise_pack(C_fit_sc),
        "level1_fem_kbeam": compute_unloaded_noise_pack(D_reinf),
    }

    # 4.3 OCR Frame & Warning Chain Statistics across the 61 accepted Phase-2 SF-50 pushes
    sf50_accepted = fit_rows + diag_rows
    assert len(sf50_accepted) == 61

    ocr_total_counts, ocr_used_counts, ocr_outliers, ocr_null_frames = [], [], [], []
    ocr_sds, ocr_forces, ocr_mean_minus_med, ocr_signed_mean_minus_med, ocr_eff_hz_span = [], [], [], [], []
    warned_pushes = []

    for a in sf50_accepted:
        osum = a["ocrSummary"]
        osamps = a.get("ocrSamples") or []
        ocr_total_counts.append(int(osum["totalCount"]))
        ocr_used_counts.append(int(osum["usedCount"]))
        ocr_outliers.append(int(osum["rejectedOutliers"]))
        ocr_null_frames.append(int(sum(1 for s in osamps if s.get("f") is None)))
        ocr_sds.append(float(osum["sdN"]))
        ocr_forces.append(float(a["referenceForceN"]))
        signed_mm = float(osum["meanN"]) - float(osum["medianN"])
        ocr_signed_mean_minus_med.append(signed_mm)
        ocr_mean_minus_med.append(abs(signed_mm))
        if len(osamps) >= 2:
            span_s = (float(osamps[-1]["t"]) - float(osamps[0]["t"])) / 1000.0
            if span_s > 0.1:
                ocr_eff_hz_span.append((len(osamps) - 1) / span_s)
        if a.get("warnings"):
            warned_pushes.append({
                "attemptId": a["attemptId"],
                "stepId": a["stepId"],
                "role": a["role"],
                "warnings": a["warnings"],
            })

    def quantiles_dict(vals: list[float] | list[int]) -> dict[str, float]:
        arr = np.array(vals, dtype=float)
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        return {
            "min": float(np.min(arr)),
            "q25": float(q25),
            "median": float(q50),
            "q75": float(q75),
            "iqr": float(q75 - q25),
            "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr)),
            "mean": float(np.mean(arr)),
            "sd": float(np.std(arr, ddof=1)),
        }

    tot_ocr = int(sum(ocr_total_counts))
    kept_ocr = int(sum(ocr_used_counts))
    null_ocr = int(sum(ocr_null_frames))
    mad_ocr = int(sum(ocr_outliers))
    assert tot_ocr == kept_ocr + null_ocr + mad_ocr == 2268

    ocr_audit = {
        "n_accepted_pushes": 61,
        "n_fit_pushes": 45,
        "n_check_pushes": 16,
        "hardware_and_pipeline": {
            "force_gauge_model": "SF-50 digital push-pull force gauge (50 N capacity, 0.01 N display resolution, TRACK mode; no independent force-standard calibration certificate)",
            "gauge_lcd_refresh_and_sync": "LCD refresh rate unspecified by vendor; browser timestamps each webcam frame via requestVideoFrameCallback over the same 1.5 s host capture window as the drained Web Serial HX711 stream",
            "webcam_model": "Logitech HD Pro Webcam C920 (USB ID 046d:082d, verified via setup photo PXL_20261210_183522703.jpg and host USB peripheral enumeration)",
            "webcam_capture_config": "1280x720 ideal @ 30 fps via requestVideoFrameCallback with 25 ms minimum inter-frame gate (webapp/gauge-camera.mjs)",
            "outlier_filter": "Median Absolute Deviation (MAD) gate: |F_k - median(F)| <= max(1.5 N, 3.5 * 1.4826 * MAD), minimum 8 valid frames >= 0.5 N (webapp/guided-protocol.mjs)",
            "hold_duration_nominal_s": 1.5,
        },
        "frame_accounting_chain": {
            "total_webcam_frames_captured": tot_ocr,
            "retained_valid_frames": kept_ocr,
            "retained_valid_pct_of_captured": float(kept_ocr / tot_ocr * 100.0),
            "unreadable_or_lcd_transition_frames": null_ocr,
            "unreadable_or_lcd_transition_pct_of_captured": float(null_ocr / tot_ocr * 100.0),
            "mad_rejected_outlier_frames": mad_ocr,
            "mad_rejected_pct_of_captured": float(mad_ocr / tot_ocr * 100.0),
            "pushes_with_nonzero_mad_outliers": int(sum(1 for x in ocr_outliers if x > 0)),
        },
        "accepted_pushes_with_protocol_warnings": {
            "count": len(warned_pushes),
            "fit_count": sum(1 for w in warned_pushes if w["role"] == "fit"),
            "check_count": sum(1 for w in warned_pushes if w["role"] == "check"),
            "details": warned_pushes,
        },
        "total_frames_per_hold": quantiles_dict(ocr_total_counts),
        "used_valid_frames_per_hold": quantiles_dict(ocr_used_counts),
        "effective_webcam_poll_hz_over_hold_span": quantiles_dict(ocr_eff_hz_span),
        "effective_valid_ocr_hz_over_adc_window": quantiles_dict(
            [u / float(a["capture"]["stats"]["durationS"]) for u, a in zip(ocr_used_counts, sf50_accepted)]
        ),
        "within_hold_ocr_sd_N_all61": quantiles_dict(ocr_sds),
        "within_hold_ocr_sd_N_fit45": quantiles_dict(ocr_sds[:45]),
        "within_hold_ocr_sd_N_diag16": quantiles_dict(ocr_sds[45:]),
        "reference_force_N_all61": quantiles_dict(ocr_forces),
        "signed_mean_minus_median_N_all61": quantiles_dict(ocr_signed_mean_minus_med),
        "abs_mean_minus_median_N_all61": quantiles_dict(ocr_mean_minus_med),
    }

    # 4.4 fixture_bench 252 vs 253 frame trimming audit across all 22 captures
    step_diffs_252_vs_253 = []
    for sid, st_t in fb_audit_tus["per_step_audit"].items():
        st_s = fb_audit_seq["per_step_audit"][sid]
        if st_t["trimmed_frames"] != st_s["trimmed_frames"]:
            step_diffs_252_vs_253.append({
                "step_id": sid,
                "t_us_audit": st_t,
                "seq_audit": st_s,
            })

    ho_cmp = {
        "level2_C_a3_t_us_252_pct": float(scaled_rms((C_sp_fit @ X_sp_tus.T).T, W_sp_tus)),
        "level2_C_a3_seq_253_pct": float(scaled_rms((C_sp_fit @ X_sp_seq.T).T, W_sp_seq)),
        "level1_sparse_fem_t_us_252_pct": float(scaled_rms((D_sparse @ X_sp_tus.T).T, W_sp_tus)),
        "level1_sparse_fem_seq_253_pct": float(scaled_rms((D_sparse @ X_sp_seq.T).T, W_sp_seq)),
        "analytical_rigid_t_us_252_pct": float(scaled_rms((D_ideal @ X_sp_tus.T).T, W_sp_tus)),
        "analytical_rigid_seq_253_pct": float(scaled_rms((D_ideal @ X_sp_seq.T).T, W_sp_seq)),
    }
    fixture_trim_audit = {
        "recording": "fixture_bench_raw.csv",
        "total_raw_frames": int(fb_audit_tus["total_raw_frames"]),
        "n_total_captures": int(fb_audit_tus["n_total_steps"]),
        "n_loaded_captures": int(fb_audit_tus["n_loaded_steps"]),
        "n_unloaded_zero_captures": int(fb_audit_tus["n_unloaded_zero_steps"]),
        "t_us_mode_trimmed_frames": int(fb_audit_tus["total_trimmed_frames"]),
        "seq_mode_trimmed_frames": int(fb_audit_seq["total_trimmed_frames"]),
        "agreeing_captures_count": int(fb_audit_tus["n_total_steps"] - len(step_diffs_252_vs_253)),
        "step_level_differences": step_diffs_252_vs_253,
        "seq_anomalies_in_raw_csv": fb_audit_tus["seq_anomalies"],
        "holdout_e_rms_comparison_pct": ho_cmp,
        "root_cause": (
            f"Across all {fb_audit_tus['n_total_steps']} captures ({fb_audit_tus['n_loaded_steps']} loaded + "
            f"{fb_audit_tus['n_unloaded_zero_steps']} unloaded local zeros, {fb_audit_tus['total_raw_frames']} raw frames), "
            f"both policies trim stale USB-UART FIFO frames plus 2 guard frames and agree identically on "
            f"{fb_audit_tus['n_total_steps'] - len(step_diffs_252_vs_253)} of {fb_audit_tus['n_total_steps']} captures. "
            f"On unloaded zero capture C0_0_dn, row 10 (where dt_us > 0.5 s marks the true FIFO boundary) had a "
            f"malformed serial-resume token seq = -4129 followed by seq = 4130 at row 11 (dt_us = 10.757 ms), causing "
            f"seq-jump trimming to cut 13 frames (253 total) vs 12 frames (252 total) under timestamp-jump trimming. "
            f"Loaded 15-trial holdout scores are invariant ({ho_cmp['level2_C_a3_t_us_252_pct']:.4f}% vs "
            f"{ho_cmp['level2_C_a3_seq_253_pct']:.4f}% under Level-2 C_a3; "
            f"{ho_cmp['level1_sparse_fem_t_us_252_pct']:.4f}% vs {ho_cmp['level1_sparse_fem_seq_253_pct']:.4f}% under Level-1 Sparse FEM)."
        ),
    }

    # 4.5 Firmware Timing & Experiment Crosswalk Manifest
    dt_arr = np.array(all_dt_us, dtype=float)
    ru_arr = np.array(all_read_us, dtype=float)
    within_attempt_mean_hz = float(1e6 / np.mean(dt_arr))

    firmware_and_manifest_audit = {
        "firmware_timing_reconciliation_I08": {
            "source_file": "firmware/esp32-hx711/src/main.cpp",
            "kMinPeriod80SpsUs": 10500,
            "kMinPeriod10SpsUs": 85000,
            "kBurstAndRefreshReserveUs": 1500,
            "max_admitted_ready_edge_age_ms": 9.0,
            "nominal_kPollIntervalUs": 20,
            "kWatchdogYieldUs": 50000,
            "kPostBurstIdleTicks_ms": 1,
            "kSettlingTimeUs": 80000,
            "kSettlingSamples": 5,
            "scope_qualification": (
                "The finite-state TLA+/Python sweep checks the abstract deadline protocol under an assumed lossless "
                "falling-edge observer and 66 us burst budget; the deployed ESP32 firmware implements a 20 us polling "
                "observer (with 1 ms post-burst and conditional watchdog FreeRTOS yields, per-channel 80/10 SPS period "
                "classification, and 63–70 us observed bursts), achieving 86.02 Hz in the 16.79 h endurance log with "
                "zero sequence gaps and zero raw -1 words. Individual converter sampling skew and unread refresh-pulse "
                "widths were not independently scoped."
            ),
            "a10_stream_verification": {
                "total_captured_frames": total_a10_csv_frames,
                "accepted_frames": accepted_frames_total,
                "rejected_or_superseded_frames": rejected_frames_total,
                "within_attempt_seq_gaps": seq_gaps_csv,
                "raw_minus_one_screen_rejects": 5,
                "events_exceeding_1000cnt_jump_criterion": anomalous_jumps_over_1000cnt,
                "dt_mean_us": float(np.mean(dt_arr)),
                "dt_median_us": float(np.median(dt_arr)),
                "within_attempt_mean_hz": within_attempt_mean_hz,
                "legacy_N_over_span_stats_mean_hz": float(np.mean([a["capture"]["stats"]["hz"] for a in all_atts])),
                "read_us_min": int(np.min(ru_arr)),
                "read_us_median": int(np.median(ru_arr)),
                "read_us_max": int(np.max(ru_arr)),
            },
            "endurance_16p8h_stream_verification": {
                "release_dir": "bench/data/m2_creep_16h",
                "total_frames": int(creep_meta["reliability_audit"]["n_rows"]),
                "seq_gaps": int(creep_meta["reliability_audit"]["n_seq_gaps"]),
                "raw_minus_one_count": int(creep_meta["reliability_audit"]["n_neg1"]),
                "firmware_fault_lines": int(creep_meta["reliability_audit"]["firmware_fault_lines"]),
                "effective_hz": float(creep_meta["reliability_audit"]["fs_tus_hz"]),
                "read_us_median": int(creep_meta["reliability_audit"]["read_us_p50"]),
                "read_us_max": int(creep_meta["reliability_audit"]["read_us_max"]),
            },
        },
        "experiment_crosswalk_manifest_I01": [
            {
                "dataset_id": "a7_phase0_beams",
                "release_path": "bench/data/isolated_beams_a7/guided_bench_v2_run_2026-12-10T09-28-40-745Z.json",
                "physical_hardware": "6 isolated 10 kg TAL220 beams prior to housing assembly",
                "role_in_paper": "Level-1 isolated deadweight beam sensitivities K_beam (22,503.5..23,168.7 cnt/N)",
            },
            {
                "dataset_id": "a10_reinforced_610g",
                "release_path": "bench/data/seat_reinforced_610g_a10/guided_bench_v2_run_2026-12-10T15-26-16-900Z.{json,_raw.csv}",
                "physical_hardware": "Recommended 610 g seat-reinforced housing (609.5 g sliced Bambu PLA Basic: 4 perimeter walls solidifying the 2.3 mm leaf flexures, 15% grid bulk core, and 18 full R=20 mm 100%-rectilinear bolt-seat modifiers) + 2.09 mm central hub spacer",
                "role_in_paper": "Primary evaluation: 15 deadweight holdouts (rank 3), 45 cardinal fit pushes (15 stations, rank 6), 16 untouched 45 deg diagonal checks (rank 5), single-cycle loops, and unloaded noise",
            },
            {
                "dataset_id": "fixture_bench_sparse_373g",
                "release_path": "bench/data/m2_fixture_a6/fixture_bench.{json,_raw.csv}",
                "physical_hardware": "Secondary 373.3 g sparse-infill housing (archived Bambu PLA Matte 3MF: 2 perimeter walls leaving 2.3 mm flexure blades hollow, 15% grid bulk core on Base/Deck + 8% cubic bulk core on Intermediate plate, with undersized r≈6.7–8.8 mm 70–100% zig-zag local modifiers on Base/Mid seats and r≈14.7–20.0 mm 100% modifiers on Deck; ~734 g total with 6 beams, fasteners, and spider)",
                "role_in_paper": "Cross-housing FEM validation (22 captures = 15 loaded deadweight trials + 7 local zeros, 5,904 raw frames; bidirectional ~6.4 deg coordinate-twist cancellation; Level-2 uses frozen a3 90-push Spider calibration)",
            },
            {
                "dataset_id": "creep_16p8h_sparse_373g",
                "release_path": "bench/data/m2_creep_16h/{creep_1hz.csv,creep_metrics.json,metadata.json}",
                "physical_hardware": "373.3 g sparse-infill housing (historically folder-tagged 'm2' on Dec 8 prior to slicing the 609.5 g seat-reinforced print)",
                "role_in_paper": "16.79 h (5,200,788-frame) 86.02 Hz shared-clock endurance audit & 13.41 N centered vertical-load drift test (1 Hz summary & audit metrics archived in repo; 5.20M-row raw stream audited by bench/scripts/analyze_creep.py)",
            },
        ],
    }

    # 4.6 Verified Literature Sampling-Rate & Metric Survey
    literature_survey = [
        {
            "key": "this_work_2026",
            "citation": "This work (610 g seat-reinforced serial 3+3 TAL220 + ESP32/6x HX711)",
            "category": "3D-printed housing + commodity metal bending beams",
            "daq_hardware": "6x rate-modified HX711 24-bit ADCs (pin 15 -> DVDD, 80 SPS mode) + ESP32-WROOM-32 shared-clock polling observer over 460.8 kbaud USB-UART",
            "sampling_rate_hz": 86.02,
            "sampling_rate_detail": f"86.02 Hz continuous 6-channel group rate over 5,200,788 frames (16.79 h); {within_attempt_mean_hz:.2f} Hz within-attempt mean across 22,918 frames in a10 (64 us median 25-pulse burst)",
            "range_force_N": "±40 / ±40 / ±80 (modeled); tested to 31.3 / 42.4 / 38.7",
            "range_moment_Nm": "±3 / ±3 / ±5 (modeled); tested to 2.48 / 3.09 / 2.50",
            "reported_error_conventions": [
                "Per-axis Absolute RMSE, MAE, Max Error (N, N*m)",
                "% of Modeled Full Scale (% FS) and % of Tested Max",
                "6D L*-normalized relative wrench RMS E_RMS (%)",
            ],
            "headline_accuracy": (
                f"DW holdout (N=15, rank 3, Lvl-2): RMSE [32.2, 32.5, 11.3 mN*m, 0.202, 0.294, 0.073 N] = "
                f"mean {multi_metric_table['dw_holdout']['decoders']['level2_empirical_fit']['pct_modeled_fs']['rmse']['mean_6axis_pct']:.2f}% Modeled FS "
                f"(E_RMS = {multi_metric_table['dw_holdout']['decoders']['level2_empirical_fit']['normalized_wrench_rms_pct']['e_rms_6axis_pct']:.2f}%). "
                f"Diag 45 deg (N=16, rank 5): mean {multi_metric_table['diag_pooled']['decoders']['level2_empirical_fit']['pct_modeled_fs']['rmse']['mean_6axis_pct']:.2f}% FS "
                f"(E_RMS = {multi_metric_table['diag_pooled']['decoders']['level2_empirical_fit']['normalized_wrench_rms_pct']['e_rms_6axis_pct']:.2f}%). "
                f"15-station LOO (N=45): mean {loo_pooled_metrics['pct_modeled_fs']['rmse']['mean_6axis_pct']:.2f}% FS "
                f"(E_RMS = {loo_pooled_metrics['normalized_wrench_rms_pct']['e_rms_6axis_pct']:.2f}%). "
                f"3-arm yaw LOO (N=18): RMSE_Mz = {pooled_mz_reg_ho['rmse']:.4f} N*m ({pooled_mz_reg_ho['rmse']/FS_MODELED[2]*100:.2f}% FS, R^2_id = {pooled_mz_reg_ho['r2_vs_identity']:.4f}), "
                f"6-axis mean {pooled_all6_ho['pct_modeled_fs']['rmse']['mean_6axis_pct']:.2f}% FS (E_RMS = {pooled_all6_ho['normalized_wrench_rms_pct']['e_rms_6axis_pct']:.2f}%)."
            ),
        },
        {
            "key": "atiFTTransducerSection",
            "citation": "ATI Multi-Axis Force/Torque Sensor System Manual (9620-05-Transducer Section, Rev. 32, 2022) & Net F/T Manual (9620-05-NET FT, Rev. 23, 2023)",
            "category": "Commercial monolithic metal + silicon strain gauges",
            "daq_hardware": "ATI Net F/T Ethernet UDP controller (up to 7,000 Hz, 9620-05-NET FT Rev. 23 p. 78), 16-bit ATI DAQ F/T, or CTL Mux (-3 dB analog filter @ 235 Hz)",
            "sampling_rate_hz": 7000.0,
            "sampling_rate_detail": "Up to 7,000 Hz over Ethernet UDP on Net F/T (9620-05-NET FT Rev. 23, 2023, p. 78)",
            "range_force_N": "Mini45 SI-145-5: ±145/±145/±290; Nano25 SI-125-3: ±125/±125/±500",
            "range_moment_Nm": "Mini45 SI-145-5: ±5/±5/±5; Nano25 SI-125-3: ±3/±3/±3",
            "calculated_stiffness_MN_per_m": {
                "Nano25_Table_5_15": {"lateral_MN_per_m": 53.0, "axial_MN_per_m": 110.0, "ratio_vs_prototype": [100.0, 86.6]},
                "Mini45_Table_5_52": {"lateral_MN_per_m": 74.0, "axial_MN_per_m": 98.0, "ratio_vs_prototype": [139.6, 77.2]},
            },
            "reported_error_conventions": ["Measurement uncertainty (% of full-scale load) per NIST-traceable calibration certificate"],
            "headline_accuracy": "Factory NIST-traceable calibration; standard SI-125-3 (Table 5.17) and SI-145-5 (Table 5.54) effective force resolutions 20.8–62.5 mN (prices not assigned to Mini45/Nano25; Hendrich Table 1 quotes USD 5,000 for ATI Nano17 and USD 4,000 for Sunrise M3207, Ruiz Fig. 2-1 quotes USD 4,300 for an unnamed commercial unit)",
        },
        {
            "key": "robotiqFT300S",
            "citation": "Robotiq FT 300-S (2021 Manual, Table 5-1)",
            "category": "Commercial monolithic metal capacitive wrist sensor",
            "daq_hardware": "Integrated capacitive front-end + RS-485 / USB digital output",
            "sampling_rate_hz": 100.0,
            "sampling_rate_detail": "100 Hz fixed digital data output rate",
            "range_force_N": "±300 / ±300 / ±300",
            "range_moment_Nm": "±30 / ±30 / ±30",
            "reported_error_conventions": ["Signal noise SD (N, N*m) and recommended robot contact thresholds"],
            "headline_accuracy": "0.1 N force noise SD, 5 / 3 mN*m (Mxy/Mz) noise SD at 100 Hz; recommended robot thresholds 1.0 N (F), 20 mN*m (Mx, My), 10 mN*m (Mz)",
        },
        {
            "key": "schulzeFisher2021tal220",
            "citation": "Schulze & Fisher (2021), IEEE Sensors Letters 5(6), 2500404",
            "category": "2-axis sensor using exact commodity 10 kg TAL220 + HX711",
            "daq_hardware": "2x HX711 24-bit ADCs + Arduino Nano -> PC offline MLP neural network",
            "sampling_rate_hz": None,
            "sampling_rate_detail": "HX711 sampling rate unreported in paper (~2,000 raw samples logged per static hanging-weight condition)",
            "range_force_N": "2D force only (0 to 3,895 g [~38.2 N] principal hanging-weight schedule across ±90 deg)",
            "range_moment_Nm": "None (2-DOF force only)",
            "reported_error_conventions": ["Per-axis Absolute RMSE (N) under full 73-condition training; % FS max RMSE under 9-condition subset training"],
            "headline_accuracy": "Table 2: 0.0735 N vertical / 0.1096 N horizontal RMSE when all 73 load-angle conditions are in training; 1.1149% FS worst-axis (Fx) and 0.89% FS (Fz) RMSE when trained on a 9-condition subset",
        },
        {
            "key": "poyatosBakker2026forcePlate",
            "citation": "Poyatos-Bakker et al. (2026), Measurement 271, 120933",
            "category": "Open-source 4+4 CNC aluminum force platform with 8 commercial Zemic L6P bending beams",
            "daq_hardware": "2x PhidgetBridge 1046 4-input 24-bit USB bridge ADCs + internal USB hub",
            "sampling_rate_hz": 100.0,
            "sampling_rate_detail": "100 Hz maximum reading frequency via Phidget22 Python logger",
            "range_force_N": "400 kg vertical gait platform (4x 150 kg vertical + 4x 110 kg horizontal cells)",
            "range_moment_Nm": "Inferred from force x center-of-pressure across 600x400 mm plate",
            "reported_error_conventions": ["Per-axis MAE (N, N*m) and Mean Relative Error MRE (% of applied load)"],
            "headline_accuracy": "Table 4 MAE: 1.67 / 1.12 / 1.27 N (Fx/Fy/Fz) and 0.16 / 0.16 / 0.36 N*m (Mx/My/Mz); cross-validated yaw MRE 16.73% ± 14.85%",
        },
        {
            "key": "ruiz2017stewart",
            "citation": "Ruiz (2017), MIT S.B. Thesis",
            "category": "Stewart platform converting 6x 1 kg bending-beam load cells into axial legs",
            "daq_hardware": "PhidgetBridge 4-input USB bridge amplifier/ADC",
            "sampling_rate_hz": 125.0,
            "sampling_rate_detail": "125 Hz (8 ms sample period; Nyquist 62.5 Hz power spectrum in §4 of local MIT thesis PDF)",
            "range_force_N": "6x 1 kg (~9.8 N/leg) benchtop hexapod",
            "range_moment_Nm": "Benchtop small-moment hexapod",
            "reported_error_conventions": ["Per-axis slope regression, noise (±0.03 kg at 125 Hz), qualitative adapter/joint cross-talk"],
            "headline_accuracy": "±0.3 N noise at 125 Hz; assembled errors orders of magnitude above 0.05% FS cell repeatability due to S-adapter & joint compliance",
        },
        {
            "key": "noh2025premade",
            "citation": "Noh et al. (2025), MATEC Web of Conferences 413, 01008",
            "category": "3D-printed PLA Stewart frame with 6 premade HT Sensor TAL221 cells",
            "daq_hardware": "6x TI INA121 instrumentation amps + Microchip MCP3208 12-bit SPI ADC + Arduino Uno",
            "sampling_rate_hz": None,
            "sampling_rate_detail": "Sampling rate unreported (static deadweights incremented every 30 s over USB serial)",
            "range_force_N": "Table 1 max applied |Fz| = 1.78 N (6x ~1 N TAL221 cells; only Fz evaluated)",
            "range_moment_Nm": "Table 1 max applied |Mx|, |My| = 0.0467 N*m (Fx, Fy, Mz untested)",
            "reported_error_conventions": ["Maximum % error and % cross-talk (3 axes only: Fz, Mx, My)"],
            "headline_accuracy": "Table 2 max error: 6.83% (Fz), 5.33% (Mx), 11.33% (My); crosstalk up to 9.06% (9.0584%, Mx -> My); 30 s mass step interval",
        },
        {
            "key": "noh2019printedStewart",
            "citation": "Noh et al. (2019), IEEE/RSJ IROS, pp. 7976–7981",
            "category": "2-piece 3D-printed PLA 8-cantilever optical Stewart sensor",
            "daq_hardware": "8x optoelectronic reflectance pickups + multiplexer/amp PCB + Arduino Uno",
            "sampling_rate_hz": 100.0,
            "sampling_rate_detail": "100 Hz synchronized against ATI Mini40 reference sensor (100 Hz)",
            "range_force_N": "±10 / ±10 / ±10",
            "range_moment_Nm": "±0.5 / ±0.5 / ±1.0",
            "reported_error_conventions": ["Per-axis Absolute RMSE (N, N*m) and Maximum Error (% of range) vs ATI Mini40"],
            "headline_accuracy": "Table III RMSE: 0.45 / 0.44 / 0.51 N and 17.7 / 18.4 / 13.1 mN*m; max errors 14.94–27.51% attributed to PLA hysteresis",
        },
        {
            "key": "hendrich2020printed",
            "citation": "Hendrich, Wasserfall & Zhang (2020), IEEE Access 8, 140569–140585",
            "category": "3D-printed PLA spiral/lever springs with 6–8 optical photointerrupters/reflectors",
            "daq_hardware": "8x optical analog channels sequentially multiplexed on single Arduino Pro Mini / Nano ADC -> ROS serial",
            "sampling_rate_hz": 200.0,
            "sampling_rate_detail": "~200 Hz raw 8-channel sequential publishing rate on 8 MHz Arduino Pro Mini (sequential single-ADC inter-channel skew under rapid load changes)",
            "range_force_N": "±11 to ±20",
            "range_moment_Nm": "±0.25 to ±0.50",
            "reported_error_conventions": ["Error histograms normalized to reference sensor maxima (Sunrise M3207; Figs. 23–24)"],
            "headline_accuracy": "Normalized histogram errors mostly <2% of full range on active-PLA spiral prototype, with outliers up to 10% (not directly convertible to per-axis RMSE)",
        },
        {
            "key": "yuan2015serial",
            "citation": "Yuan et al. (2015), Measurement 70, 110–122",
            "category": "Serial 4+4 CNC 17-4PH steel structure with branch-local radial release and 24 foil gauges",
            "daq_hardware": "NI CompactRIO + NI 9206 16-bit isolated differential analog input module",
            "sampling_rate_hz": None,
            "sampling_rate_detail": "Sampling rate unreported (quasi-static pulley/deadweight calibration averaging 10 static repeats per load)",
            "range_force_N": "±400 / ±400 / ±1000",
            "range_moment_Nm": "±20 / ±20 / ±10",
            "reported_error_conventions": ["Nonlinearity (% FS), Hysteresis (% FS), Repeatability (% FS), and Eq. (28) off-diagonal matrix interference (% FS)"],
            "headline_accuracy": "Nonlinearity 0.20–0.62% FS, hysteresis 0.26–0.73% FS, repeatability 0.89–1.88% FS, Eq. (28) cross-axis interference 2.23–3.00% FS",
        },
        {
            "key": "wang2024compliantBridges",
            "citation": "Wang et al. (2024), Measurement 226, 114151",
            "category": "Planar 120 deg H-bridge compliant Al 7075 disc with 24 top/bottom foil gauges (6 full bridges)",
            "daq_hardware": "6 full Wheatstone bridges on 6-axis calibration machine",
            "sampling_rate_hz": None,
            "sampling_rate_detail": "Sampling rate unreported (calibration + 300 randomly selected 6-axis F/T test sets)",
            "range_force_N": "±100 / ±100 / ±100",
            "range_moment_Nm": "±6 / ±6 / ±6",
            "reported_error_conventions": ["Mean percentage error |estimated - reference| / |reference| across 300 random 6-axis test sets (Fig. 24); thermal signal variation over 30 degC"],
            "headline_accuracy": "1.06% mean percentage error (divided by reference F/T values) across 300 random 6-axis test sets with 18x6 cubic polynomial matrix; <0.07% thermal signal variation over 30 degC",
        },
        {
            "key": "frigola2008wrenchPad",
            "citation": "Frigola et al. (2008), IEEE ICRA, pp. 3449–3454",
            "category": "Stewart tactile pad with 6 commercial Utilcell Model 105 load cells + 12 spherical ball joints",
            "daq_hardware": "6x Utilcell Model 105 (±20 N) strain-gauge load cells",
            "sampling_rate_hz": None,
            "sampling_rate_detail": "Acquisition sampling rate unreported (~23.6 Hz structural mechanical resonance mode identified from 0–70 Hz spectrum)",
            "range_force_N": "±20 N per leg ([-2.4, 13.6] N operating leg interval)",
            "range_moment_Nm": "Tactile pad center-of-pressure / wrench pad",
            "reported_error_conventions": ["Post-release leg force zero shift (N) and ellipsoidal CoP uncertainty"],
            "headline_accuracy": "Up to ~0.25 N/leg dry-friction zero-return shift from 12 spherical rod-end joints; 23.57 Hz mechanical resonance",
        },
        {
            "key": "ouyangHowe2020fiducial",
            "citation": "Rui Ouyang & Robert D. Howe (2020), IEEE ICRA, pp. 2677–2683",
            "category": "Low-cost (<$50) 3D-printed platform on 4 steel compression springs with USB webcam fiducial tracking",
            "daq_hardware": "Low-cost USB webcam (640x480) tracking 2 fiducial targets",
            "sampling_rate_hz": 25.0,
            "sampling_rate_detail": "25 Hz demonstrated bandwidth (25 fps measured camera rate; 15–33 fps across 3 tested webcams vs 125 Hz OptoForce HEX-58-RE-400N 6-axis reference)",
            "range_force_N": "Demonstrated low-force prototype (~±1 N range)",
            "range_moment_Nm": "Demonstrated low-moment compliant spring prototype",
            "reported_error_conventions": ["Compound-loading R^2 against OptoForce HEX-58-RE-400N 6-axis reference sensor"],
            "headline_accuracy": "R^2 > 0.99 on Fx, Fy, Mx, My; R^2 > 0.87 on Fz; R^2 > 0.90 on Mz under compound loading; camera frame rate limits bandwidth to 25 Hz",
        },
    ]

    cal_profile_audit: dict[str, Any] = {
        "C_fit_raw_delta_r_SI_per_cnt": [[float(v) for v in row] for row in C_fit_sc],
        "C_fit_sign_aligned_q_SI_per_cnt": [[float(v) for v in row] for row in (-C_fit_sc)],
        "C_level1_fem_raw_delta_r_SI_per_cnt": [[float(v) for v in row] for row in D_reinf],
        "K_beam_a7_cnt_per_N": [float(v) for v in gains_p0],
        "strict_causal_profile_relpath": "webapp/profiles/seat_reinforced_610g_calibration.json",
        "legacy_block_id_profile_relpath": "webapp/profiles/seat_reinforced_610g_blockid_legacy.json",
        "expected_strict_causal_sha256": "634bfa1aa3eb41ed5cbd190eec1a4032ebe43ffe57a812cf513a11e2ab63ba6e",
        "expected_legacy_block_id_sha256": "255289d675e4b89598fd0d3e2aa374cee8682ef851955f98d1c4e51228c759dc",
    }
    prof_sc_p = Path(paths["root"]) / "webapp/profiles/seat_reinforced_610g_calibration.json"
    prof_leg_p = Path(paths["root"]) / "webapp/profiles/seat_reinforced_610g_blockid_legacy.json"
    if prof_sc_p.is_file() and prof_leg_p.is_file():
        sha_sc = hashlib.sha256(prof_sc_p.read_bytes()).hexdigest()
        assert sha_sc == cal_profile_audit["expected_strict_causal_sha256"], f"Unexpected strict profile SHA256: {sha_sc}"
        if paths["layout"] == "release_repository":
            prof_sc_b = Path(paths["root"]) / "bench/data/seat_reinforced_610g_a10/seat_reinforced_610g_calibration.json"
            assert prof_sc_b.is_file(), f"Missing bench copy of strict-causal calibration profile: {prof_sc_b}"
            assert hashlib.sha256(prof_sc_b.read_bytes()).hexdigest() == sha_sc, "Bench copy SHA256 mismatch!"
        prof_obj = json.loads(prof_sc_p.read_text())
        max_mat_diff = float(np.max(np.abs(np.array(prof_obj["solution"]["matrix"], dtype=float) - C_fit_sc)))
        assert max_mat_diff < 1e-13, f"Release profile matrix mismatch: {max_mat_diff}"
        sha_leg = hashlib.sha256(prof_leg_p.read_bytes()).hexdigest()
        assert sha_leg == cal_profile_audit["expected_legacy_block_id_sha256"], f"Unexpected legacy profile SHA256: {sha_leg}"
        cal_profile_audit["verified_strict_causal_sha256"] = sha_sc
        cal_profile_audit["max_profile_vs_C_fit_diff"] = max_mat_diff
        cal_profile_audit["verified_legacy_block_id_sha256"] = sha_leg
    elif paths["layout"] == "release_repository":
        raise FileNotFoundError(f"Missing release calibration profiles: {prof_sc_p} / {prof_leg_p}")

    # =========================================================================
    # SECTION 5: Extended Metrology, FEM, Firmware & Protocol Verifications
    # =========================================================================
    infill_pareto = json.loads(paths["infill_pareto"].read_text())
    spider_contact = json.loads(paths["spider_contact"].read_text())
    fw_src = paths["firmware_main_cpp"].read_text()

    # --- 5.1: 15-Station Grouped LOO (strict-causal vs block-ID & tested-max denominators) & Cardinal Fit MAE ---
    P_fit_loo_blk = np.zeros_like(W_fit)
    for st in fit_station_order:
        tr_i = [i for i, a in enumerate(fit_rows) if a["stationId"] != st]
        te_i = [i for i, a in enumerate(fit_rows) if a["stationId"] == st]
        C_tr_b = np.linalg.lstsq(X_fit_blk[tr_i], W_fit[tr_i], rcond=None)[0].T
        P_fit_loo_blk[te_i] = (C_tr_b @ X_fit_blk[te_i].T).T
    loo_blk_metrics = compute_multi_metrics(P_fit_loo_blk, W_fit, FS_MODELED, fs_tested)

    loo_sc_rmse = np.array(loo_pooled_metrics["per_axis_physical"]["rmse"], dtype=float)
    fs_tested_alt_raw = np.array([2.47849, 3.09198, 2.50352, 31.34, 42.42, 38.67], dtype=float)
    fs_tested_caption_3sig = np.array([2.48, 3.09, 2.50, 31.3, 42.4, 38.7], dtype=float)
    assert np.allclose(np.round(loo_sc_rmse, 3), [0.227, 0.246, 0.069, 0.847, 1.249, 1.068])
    assert abs(loo_pooled_metrics["pct_modeled_fs"]["rmse"]["mean_6axis_pct"] - 3.951710) < 1e-4
    assert abs(loo_pooled_metrics["pct_tested_max"]["rmse"]["mean_6axis_pct"] - 4.714882) < 1e-4
    assert abs(loo_pooled_metrics["normalized_wrench_rms_pct"]["e_rms_6axis_pct"] - 16.035460) < 1e-4

    loo_and_fit_mae_verification = {
        "cardinal_fit_45push_lvl2_mae_SI": [float(v) for v in card_fit_mae],
        "cardinal_fit_45push_lvl2_mae_rounded_3dp": [round(float(v), 3) for v in card_fit_mae],
        "strict_causal_pooled_45push_rmse_SI": [float(v) for v in loo_sc_rmse],
        "strict_causal_pooled_45push_rmse_rounded_3dp": [round(float(v), 3) for v in loo_sc_rmse],
        "strict_causal_per_axis_pct_modeled_fs": loo_pooled_metrics["pct_modeled_fs"]["rmse"]["per_axis_pct"],
        "strict_causal_mean_pct_modeled_fs": loo_pooled_metrics["pct_modeled_fs"]["rmse"]["mean_6axis_pct"],
        "strict_causal_mean_pct_tested_unrounded_a10": float(np.mean(loo_sc_rmse / fs_tested * 100.0)),
        "strict_causal_mean_pct_tested_alt_raw_max": float(np.mean(loo_sc_rmse / fs_tested_alt_raw * 100.0)),
        "strict_causal_mean_pct_tested_caption_3sig": float(np.mean(loo_sc_rmse / fs_tested_caption_3sig * 100.0)),
        "strict_causal_e_rms_6axis_pct": loo_pooled_metrics["normalized_wrench_rms_pct"]["e_rms_6axis_pct"],
        "legacy_block_id_pooled_45push_rmse_SI": loo_blk_metrics["per_axis_physical"]["rmse"],
        "legacy_block_id_mean_pct_modeled_fs": loo_blk_metrics["pct_modeled_fs"]["rmse"]["mean_6axis_pct"],
        "legacy_block_id_e_rms_6axis_pct": loo_blk_metrics["normalized_wrench_rms_pct"]["e_rms_6axis_pct"],
    }

    # --- 5.2: 3-Arm Tangential Yaw LOO (Table S6, Table 2 & Unloaded Fold-Axis Ranges) ---
    all_9_unloaded_fold_fs = [
        val
        for f in arm_holdout_folds
        for val in f["unloaded_axes_leakage_pct_modeled_fs"].values()
    ]
    unloaded_horiz_force_fold_fs = [
        val
        for f in arm_holdout_folds
        for ax_k, val in f["unloaded_axes_leakage_pct_modeled_fs"].items()
        if ax_k in ("Fx", "Fy")
    ]
    assert len(all_9_unloaded_fold_fs) == 9 and len(unloaded_horiz_force_fold_fs) == 3
    assert abs(min(all_9_unloaded_fold_fs) - 1.018223) < 1e-4
    assert abs(max(all_9_unloaded_fold_fs) - 5.291284) < 1e-4
    assert abs(pooled_mz_reg_ho["rmse"] - 0.05621239) < 1e-5
    assert abs(pooled_mz_reg_ho["rmse"] / fs_tested[2] * 100.0 - 2.245334) < 1e-4

    yaw_arm_loo_verification = {
        "table2_row_pooled_18push_6axis_rmse_rounded_3dp": [
            round(float(v), 3) for v in pooled_all6_ho["per_axis_physical"]["rmse"]
        ],
        "table2_row_mean_pct_modeled_fs": pooled_all6_ho["pct_modeled_fs"]["rmse"]["mean_6axis_pct"],
        "table2_row_mean_pct_tested": pooled_all6_ho["pct_tested_max"]["rmse"]["mean_6axis_pct"],
        "table2_row_e_rms_6axis_pct": pooled_all6_ho["normalized_wrench_rms_pct"]["e_rms_6axis_pct"],
        "pooled_Mz_rmse_Nm": pooled_mz_reg_ho["rmse"],
        "pooled_Mz_pct_modeled_fs_5Nm": float(pooled_mz_reg_ho["rmse"] / FS_MODELED[2] * 100.0),
        "pooled_Mz_pct_tested_2p50352Nm": float(pooled_mz_reg_ho["rmse"] / fs_tested[2] * 100.0),
        "pooled_always_unloaded_Fz_pct_modeled_fs": pooled_unloaded_by_axis["Fz"]["rmse_pct_modeled_fs"],
        "all_9_genuinely_unloaded_fold_axes_min_max_pct_fs": [
            float(min(all_9_unloaded_fold_fs)),
            float(max(all_9_unloaded_fold_fs)),
        ],
        "unloaded_horizontal_forces_only_min_max_pct_fs": [
            float(min(unloaded_horiz_force_fold_fs)),
            float(max(unloaded_horiz_force_fold_fs)),
        ],
        "per_arm_exact_table_s6": [
            {
                "arm": f["held_out_arm"],
                "train_cond_Ds_inv_Wtr": f["train_cond_Ds_inv_Wtr"],
                "Mz_range_Nm": [f["tested_Mz_min_Nm"], f["tested_Mz_max_Nm"]],
                "slope_ols": f["held_out_Mz_regression_lvl2"]["slope_ols"],
                "intercept_ols_Nm": f["held_out_Mz_regression_lvl2"]["intercept_ols"],
                "r2_vs_identity": f["held_out_Mz_regression_lvl2"]["r2_vs_identity"],
                "r2_ordinary_ols": f["held_out_Mz_regression_lvl2"]["r2_ordinary_ols"],
                "rmse_Mz_Nm": f["held_out_Mz_regression_lvl2"]["rmse"],
                "rmse_Mz_pct_fs_5Nm": f["held_out_Mz_regression_lvl2"]["rmse_pct_modeled_fs_5Nm"],
                "rmse_Mz_pct_tested_2p50352Nm": f["held_out_Mz_regression_lvl2"]["rmse_pct_tested_max_2p50Nm"],
                "genuinely_unloaded_axes_pct_fs": f["unloaded_axes_leakage_pct_modeled_fs"],
            }
            for f in arm_holdout_folds
        ],
    }

    # --- 5.3: Coordinate-Twist Estimator Definition, Sensitivity & Spacer Effect ---
    def polar_rot_2x2_deg(B22: np.ndarray) -> float:
        return float(math.degrees(math.atan2(B22[1, 0] - B22[0, 1], B22[0, 0] + B22[1, 1])))

    def evaluate_twist_variants(P_mat: np.ndarray, W_mat: np.ndarray) -> dict[str, Any]:
        B3 = np.linalg.lstsq(W_mat[:, [0, 1, 5]], P_mat[:, :2], rcond=None)[0].T
        B2 = np.linalg.lstsq(W_mat[:, [0, 1]], P_mat[:, :2], rcond=None)[0].T
        B3i = np.linalg.lstsq(np.column_stack([W_mat[:, [0, 1, 5]], np.ones(len(W_mat))]), P_mat[:, :2], rcond=None)[0].T
        B2i = np.linalg.lstsq(np.column_stack([W_mat[:, [0, 1]], np.ones(len(W_mat))]), P_mat[:, :2], rcond=None)[0].T
        return {
            "3pred_Mx_My_Fz_no_intercept_deg": polar_rot_2x2_deg(B3[:, :2]),
            "2pred_Mx_My_no_intercept_deg": polar_rot_2x2_deg(B2[:, :2]),
            "3pred_Mx_My_Fz_with_intercept_deg": polar_rot_2x2_deg(B3i[:, :2]),
            "2pred_Mx_My_with_intercept_deg": polar_rot_2x2_deg(B2i[:, :2]),
            "B3_leading_2x2": [[float(v) for v in r] for r in B3[:, :2]],
            "B3_Fz_leakage_mNm_per_N": [float(v * 1000.0) for v in B3[:, 2]],
        }

    dw_st_reinf = [a["stationId"] for a in dw_rows]
    reinf_loo_ecc = {}
    for st_omit in sorted(set(s for s in dw_st_reinf if s != "C0_dn")):
        keep_i = [i for i, s in enumerate(dw_st_reinf) if s != st_omit]
        reinf_loo_ecc[st_omit] = {
            "n_retained_trials": len(keep_i),
            **evaluate_twist_variants((D_reinf @ X_dw_sc[keep_i].T).T, W_dw[keep_i]),
        }

    sp_arms = [str(sp_by_id_tus[sid]["fixture"].get("arm")) for sid in sp_ids]
    sparse_loo_ecc = {}
    for arm_omit in sorted(set(s for s in sp_arms if s != "C0")):
        keep_i = [i for i, s in enumerate(sp_arms) if s != arm_omit]
        sparse_loo_ecc[arm_omit] = {
            "n_retained_trials": len(keep_i),
            **evaluate_twist_variants((D_sparse @ X_sp_tus[keep_i].T).T, W_sp_tus[keep_i]),
        }

    tw_reinf_matched = evaluate_twist_variants((D_reinf @ X_dw_sc.T).T, W_dw)
    tw_reinf_rigid = evaluate_twist_variants((D_ideal @ X_dw_sc.T).T, W_dw)
    tw_sparse_matched = evaluate_twist_variants((D_sparse @ X_sp_tus.T).T, W_sp_tus)
    tw_sparse_rigid = evaluate_twist_variants((D_ideal @ X_sp_tus.T).T, W_sp_tus)
    assert abs(tw_reinf_rigid["3pred_Mx_My_Fz_no_intercept_deg"] - (-19.5215)) < 1e-3
    assert abs(tw_reinf_matched["3pred_Mx_My_Fz_no_intercept_deg"] - (-0.4733)) < 1e-3
    assert abs(tw_reinf_matched["2pred_Mx_My_no_intercept_deg"] - (-0.5428)) < 1e-3
    assert abs(tw_reinf_matched["3pred_Mx_My_Fz_with_intercept_deg"] - (-0.4482)) < 1e-3
    assert abs(tw_sparse_rigid["3pred_Mx_My_Fz_no_intercept_deg"] - (-25.2333)) < 1e-3
    assert abs(tw_sparse_matched["3pred_Mx_My_Fz_no_intercept_deg"] - (-0.122461)) < 1e-4

    opt2_sp = spider_contact["mechanism_d"]["opt2_4w20_flush_unilat"]
    opt4_sp = spider_contact["mechanism_d"]["opt4_4w20_hub_spacer"]

    # Coarse 152,557-tet M2 midpoint decoder vs refined 430,241-tet M2 midpoint decoder (I-30)
    m2_pareto_H = {c["law"]: np.array(c["H"], dtype=float) for c in infill_pareto["cases"] if c["id"] == "M2"}
    H_reinf_coarse152k = 0.5 * (m2_pareto_H["linear"] + m2_pareto_H["power"])
    C_reinf_coarse152k = np.diag([L_STAR, L_STAR, L_STAR, 1.0, 1.0, 1.0]) @ np.linalg.inv(H_reinf_coarse152k)
    D_reinf_coarse152k = C_reinf_coarse152k @ np.diag(signs / gains_p0)
    tw_reinf_coarse152k = evaluate_twist_variants((D_reinf_coarse152k @ X_dw_sc.T).T, W_dw)

    # Equal-pair-weighted 10-station-mass-mean sensitivity check across both logs (I-21, I-26)
    reinf_pair_keys = [(a["stationId"], round(float(a["wrench"][5]), 3)) for a in dw_rows]
    uniq_reinf_pairs = sorted(set(reinf_pair_keys))
    assert len(uniq_reinf_pairs) == 10
    X_dw_10 = np.array([X_dw_sc[[i for i, k in enumerate(reinf_pair_keys) if k == u]].mean(axis=0) for u in uniq_reinf_pairs])
    W_dw_10 = np.array([W_dw[[i for i, k in enumerate(reinf_pair_keys) if k == u]].mean(axis=0) for u in uniq_reinf_pairs])

    sp_pair_keys = [(str(sp_by_id_tus[sid]["fixture"].get("arm")), round(float(sp_by_id_tus[sid]["wt"][5]), 3)) for sid in sp_ids]
    uniq_sp_pairs = sorted(set(sp_pair_keys))
    assert len(uniq_sp_pairs) == 10
    X_sp_10 = np.array([X_sp_tus[[i for i, k in enumerate(sp_pair_keys) if k == u]].mean(axis=0) for u in uniq_sp_pairs])
    W_sp_10 = np.array([W_sp_tus[[i for i, k in enumerate(sp_pair_keys) if k == u]].mean(axis=0) for u in uniq_sp_pairs])

    tw_reinf_matched_10 = evaluate_twist_variants((D_reinf @ X_dw_10.T).T, W_dw_10)
    tw_reinf_coarse_10 = evaluate_twist_variants((D_reinf_coarse152k @ X_dw_10.T).T, W_dw_10)
    tw_reinf_rigid_10 = evaluate_twist_variants((D_ideal @ X_dw_10.T).T, W_dw_10)
    tw_reinf_crossed_10 = evaluate_twist_variants((D_sparse @ X_dw_10.T).T, W_dw_10)
    tw_sparse_matched_10 = evaluate_twist_variants((D_sparse @ X_sp_10.T).T, W_sp_10)
    tw_sparse_rigid_10 = evaluate_twist_variants((D_ideal @ X_sp_10.T).T, W_sp_10)
    tw_sparse_crossed_10 = evaluate_twist_variants((D_reinf @ X_sp_10.T).T, W_sp_10)

    assert abs(tw_reinf_matched_10["3pred_Mx_My_Fz_no_intercept_deg"] - 0.4220) < 1e-3
    assert abs(tw_sparse_matched_10["3pred_Mx_My_Fz_no_intercept_deg"] - 0.4564) < 1e-3
    assert abs(tw_reinf_coarse152k["3pred_Mx_My_Fz_no_intercept_deg"] - (-2.5631)) < 1e-3

    tw_reinf_crossed = evaluate_twist_variants((D_sparse @ X_dw_sc.T).T, W_dw)
    tw_sparse_crossed = evaluate_twist_variants((D_reinf @ X_sp_tus.T).T, W_sp_tus)
    fem_cross_sp_by_re = polar_rot_2x2_deg((np.linalg.inv(H_reinf) @ H_sparse)[:2, :2])
    fem_cross_re_by_sp = polar_rot_2x2_deg((np.linalg.inv(H_sparse) @ H_reinf)[:2, :2])

    twist_verification = {
        "primary_estimator_definition": (
            "Joint ordinary-least-squares regression of predicted tipping moments [M_hat_x, M_hat_y] on "
            "reference [M_x, M_y, F_z] without intercept across all N=15 deadweight trials (B = ([M_hat_x, M_hat_y]^T "
            "[M_x, M_y, F_z]) ([M_x, M_y, F_z]^T [M_x, M_y, F_z])^-1 in R^{2x3}), followed by the 2D polar-decomposition "
            "rotation angle theta_twist = atan2(B_21 - B_12, B_11 + B_22) of the leading 2x2 tipping block."
        ),
        "pure_fem_to_fem_leading_2x2_polar_rotation_deg": {
            "definition": "Polar rotation angle of leading 2x2 tipping block of C_other @ inv(C_source) (= D_s H_other^-1 H_source D_s^-1).",
            "sparse_plant_decoded_by_reinf_fem_deg": fem_cross_sp_by_re,
            "reinf_plant_decoded_by_sparse_fem_deg": fem_cross_re_by_sp,
            "direct_crossed_angle_vs_pure_fem_discrepancy_deg": {
                "reinf_data_with_sparse_fem_direct_deg": tw_reinf_crossed["3pred_Mx_My_Fz_no_intercept_deg"],
                "reinf_vs_modeled_abs_diff_deg": abs(tw_reinf_crossed["3pred_Mx_My_Fz_no_intercept_deg"] - fem_cross_re_by_sp),
                "sparse_data_with_reinf_fem_direct_deg": tw_sparse_crossed["3pred_Mx_My_Fz_no_intercept_deg"],
                "sparse_vs_modeled_abs_diff_deg": abs(tw_sparse_crossed["3pred_Mx_My_Fz_no_intercept_deg"] - fem_cross_sp_by_re),
            },
            "matched_subtracted_observed_shift_deg": {
                "reinf_crossed_minus_matched_deg": tw_reinf_crossed["3pred_Mx_My_Fz_no_intercept_deg"] - tw_reinf_matched["3pred_Mx_My_Fz_no_intercept_deg"],
                "sparse_crossed_minus_matched_deg": tw_sparse_crossed["3pred_Mx_My_Fz_no_intercept_deg"] - tw_sparse_matched["3pred_Mx_My_Fz_no_intercept_deg"],
            },
        },
        "schedule_weighting_10pair_means_sensitivity": {
            "station_mass_pair_counts_reinf": {f"{u[0]}:{u[1]}N": reinf_pair_keys.count(u) for u in uniq_reinf_pairs},
            "station_mass_pair_counts_sparse": {f"{u[0]}:{u[1]}N": sp_pair_keys.count(u) for u in uniq_sp_pairs},
            "reinforced_10means": {
                "rigid_deg": tw_reinf_rigid_10["3pred_Mx_My_Fz_no_intercept_deg"],
                "coarse_152k_fem_deg": tw_reinf_coarse_10["3pred_Mx_My_Fz_no_intercept_deg"],
                "matched_refined_430k_fem_deg": tw_reinf_matched_10["3pred_Mx_My_Fz_no_intercept_deg"],
                "crossed_sparse_fem_deg": tw_reinf_crossed_10["3pred_Mx_My_Fz_no_intercept_deg"],
                "level1_e_rms_pct": scaled_rms((D_reinf @ X_dw_10.T).T, W_dw_10),
                "level2_e_rms_pct": scaled_rms((C_fit_sc @ X_dw_10.T).T, W_dw_10),
            },
            "sparse_10means": {
                "rigid_deg": tw_sparse_rigid_10["3pred_Mx_My_Fz_no_intercept_deg"],
                "matched_sparse_430k_fem_deg": tw_sparse_matched_10["3pred_Mx_My_Fz_no_intercept_deg"],
                "crossed_reinf_fem_deg": tw_sparse_crossed_10["3pred_Mx_My_Fz_no_intercept_deg"],
                "level1_e_rms_pct": scaled_rms((D_sparse @ X_sp_10.T).T, W_sp_10),
            },
            "note": (
                "Both 15-trial logs cover 10 distinct (station, mass) pairs with 6 of 15 observations on +x (2 at 486.1 g, 4 at 972.2 g). "
                "Averaging within each pair before refitting changes matched FEM twist sign on both builds (-0.473 -> +0.422 deg reinforced; "
                "-0.122 -> +0.456 deg sparse) while remaining <0.5 deg in magnitude."
            ),
        },
        "mesh_refinement_tipping_angle_check_I30": {
            "coarse_152557_vs_refined_430241_pure_fem_polar_angle_deg": polar_rot_2x2_deg((C_reinf_coarse152k @ np.linalg.inv(C_reinf))[:2, :2]),
            "reinforced_15trial_coarse_152557_deg": tw_reinf_coarse152k["3pred_Mx_My_Fz_no_intercept_deg"],
            "reinforced_15trial_coarse_152557_e_rms_pct": scaled_rms((D_reinf_coarse152k @ X_dw_sc.T).T, W_dw),
            "reinforced_15trial_refined_430241_deg": tw_reinf_matched["3pred_Mx_My_Fz_no_intercept_deg"],
            "reinforced_15trial_refined_430241_e_rms_pct": scaled_rms((D_reinf @ X_dw_sc.T).T, W_dw),
            "sparse_persisted_mesh_note": (
                "For the 373.3 g sparse build, persisted decoder matrices C_SI are archived at the 430,241-tet level alongside "
                "scalar Frobenius decoder convergence (3.14% at 152,557 tets -> 0.66% at 263,674 tets vs 430,241 tets)."
            ),
        },
        "reinforced_610g_deadweight_N15": {
            "analytical_rigid": tw_reinf_rigid,
            "coarse_152k_reinf_fem": tw_reinf_coarse152k,
            "matched_reinf_fem": tw_reinf_matched,
            "crossed_sparse_fem": tw_reinf_crossed,
            "level2_C_fit": evaluate_twist_variants((C_fit_sc @ X_dw_sc.T).T, W_dw),
            "leave_one_eccentric_station_out_matched_fem": reinf_loo_ecc,
            "loo_3pred_no_icpt_min_max_deg": [
                min(v["3pred_Mx_My_Fz_no_intercept_deg"] for v in reinf_loo_ecc.values()),
                max(v["3pred_Mx_My_Fz_no_intercept_deg"] for v in reinf_loo_ecc.values()),
            ],
        },
        "sparse_373g_deadweight_N15": {
            "analytical_rigid": tw_sparse_rigid,
            "matched_sparse_fem": tw_sparse_matched,
            "matched_sparse_fem_rounded_3dp_deg": round(tw_sparse_matched["3pred_Mx_My_Fz_no_intercept_deg"], 3),
            "matched_sparse_fem_rounded_2dp_deg": round(tw_sparse_matched["3pred_Mx_My_Fz_no_intercept_deg"], 2),
            "crossed_reinf_fem": tw_sparse_crossed,
            "level2_C_a3": evaluate_twist_variants((C_sp_fit @ X_sp_tus.T).T, W_sp_tus),
            "leave_one_eccentric_station_out_matched_fem": sparse_loo_ecc,
            "loo_3pred_no_icpt_min_max_deg": [
                min(v["3pred_Mx_My_Fz_no_intercept_deg"] for v in sparse_loo_ecc.values()),
                max(v["3pred_Mx_My_Fz_no_intercept_deg"] for v in sparse_loo_ecc.values()),
            ],
        },
        "fixture_and_registration_confounders": {
            "fem_modeled_flush_spider_dw_azimuth_rot_deg": float(opt2_sp["dw_mx_my_azimuth_rot_deg"]),
            "fem_modeled_hub_spacer_dw_azimuth_rot_deg": float(opt4_sp["dw_mx_my_azimuth_rot_deg"]),
            "fem_modeled_spacer_only_twist_shift_deg": float(
                opt4_sp["dw_mx_my_azimuth_rot_deg"] - opt2_sp["dw_mx_my_azimuth_rot_deg"]
            ),
            "spider_contact_angle_definition_note_I31": (
                "In analyze_spider_contact.py (lines 1074-1136), modeled +2.43 deg (flush) and +2.70 deg (hub-only) "
                "decode 60,136-tet coupled deck+spider signals with the bare rigid-flange reference decoder C_ref_SI across "
                "four equal 68 mm eccentric arms at 13.41 N using a two-predictor [Mx, My] polar SVD (evaluating centered C0_dw separately), "
                "whereas the experimental 15-trial fit uses the 430,241-tet bare-flange decoder across an unequal 15-trial schedule with three predictors [Mx, My, Fz]."
            ),
            "m6_bolt_clearance_registration_bounds": spider_contact["mechanism_c"]["m6_bolt_clearance_twist"],
            "scope_note": (
                "The two physical builds differed simultaneously in internal slicer geometry, spider interface "
                "(flush on 373.3 g vs 2.09 mm central hub spacer on 610 g, modeled spacer-only twist difference +0.272 deg), "
                "beam remounting, and unpinned M6 clearance holes (+/-0.43 deg centered to +/-0.86 deg opposed play)."
            ),
        },
    }

    # --- 5.4: Dynamic Spider Contact FEM 17-st vs 15-st & Explicit g0 = 2.09 mm Gap Audit ---
    cfs_opt4 = opt4_sp["interface_audit"]["contact_forces_by_station"]
    max_pen_st4, max_pen_v4 = max(cfs_opt4.items(), key=lambda kv: float(kv[1]["max_free_penetration_um"]))
    sp_supp = spider_contact["station_response_and_explicit_gap_supplement"]
    H_r52_supp = np.array(sp_supp["H_rigid_r52"], dtype=float)
    sp_sts = sp_supp["stations"]
    B_fl_supp = np.array(sp_supp["B_opt2_4w20_flush_unilat_N"], dtype=float)
    B_hb_supp = np.array(sp_supp["B_opt4_4w20_hub_r47_unilat_N"], dtype=float)
    B_g0_supp = np.array(sp_supp["B_opt4_4w20_explicit_g0_2p09mm_unilat_N"], dtype=float)
    max_g0_vs_r47_diff_N = float(np.max(np.abs(B_hb_supp - B_g0_supp)))
    max_g0_outer_lobe_force_N = max(
        float(v) for v in sp_supp["explicit_g0_2p09mm_outer_lobe_forces_by_station_N"].values()
    )
    assert max_g0_vs_r47_diff_N < 1e-13
    assert max_g0_outer_lobe_force_N == 0.0

    sp_box_scaled = (D_L @ corners.T)  # 6x64
    sp_idx_17 = [i for i, s in enumerate(sp_sts) if s["kind"] in ("sf50_z", "sf50_r", "sf50_t")]
    sp_idx_15 = [i for i in sp_idx_17 if sp_sts[i]["id"] not in ("T_pY_ccw", "T_pY_cw")]
    assert len(sp_idx_17) == 17 and len(sp_idx_15) == 15

    def _spider_64corner_transfer(B_mat: np.ndarray, cols: list[int]) -> tuple[float, float]:
        W_sc_sub = np.column_stack([np.array(sp_sts[i]["w_scaled"], dtype=float) for i in cols])
        B_sub = B_mat[:, cols]
        C_inv = W_sc_sub @ np.linalg.pinv(B_sub)
        C_fwd = np.linalg.inv(B_sub @ np.linalg.pinv(W_sc_sub))
        norm_box = float(np.linalg.norm(sp_box_scaled))
        err_inv = float(100.0 * np.linalg.norm((C_inv @ H_r52_supp - np.eye(6)) @ sp_box_scaled) / norm_box)
        err_fwd = float(100.0 * np.linalg.norm((C_fwd @ H_r52_supp - np.eye(6)) @ sp_box_scaled) / norm_box)
        return err_inv, err_fwd

    fl17_inv, fl17_fwd = _spider_64corner_transfer(B_fl_supp, sp_idx_17)
    fl15_inv, fl15_fwd = _spider_64corner_transfer(B_fl_supp, sp_idx_15)
    hb17_inv, hb17_fwd = _spider_64corner_transfer(B_hb_supp, sp_idx_17)
    hb15_inv, hb15_fwd = _spider_64corner_transfer(B_hb_supp, sp_idx_15)
    max_15st_vs_17st_shift_pp = float(
        max(abs(fl15_inv - fl17_inv), abs(fl15_fwd - fl17_fwd), abs(hb15_inv - hb17_inv), abs(hb15_fwd - hb17_fwd))
    )
    assert max_15st_vs_17st_shift_pp < 0.006, f"Unexpected 15-vs-17 station shift: {max_15st_vs_17st_shift_pp}"

    spider_contact_verification = {
        "protocol_summary": (
            "Coupled ~60,136-tet Top Deck + Calibration Spider Signorini contact solves are evaluated at the "
            "modeled cardinal spider calibration stations (17 modeled stations: C0 + 4 vertical + 4 radial + 8 tangential), "
            "fitted via direct inverse OLS C_inv = W @ pinv(B) (and forward inverse H_eff^-1), and evaluated across the "
            "64 full-scale load-box corners against the bare rigid-flange sensor reference H_rigid(r < 52 mm)."
        ),
        "flush_4w20_opt2_17station_principal": {
            "route2_invols_64corner_rms_pct": float(opt2_sp["spider_invols_to_rigid_flange_rms_pct"]),
            "fwd_inv_64corner_rms_pct": float(opt2_sp["spider_cal_to_rigid_flange_rms_pct"]),
            "nominal_64corner_rms_pct": float(opt2_sp["nominal_64corner_rms_pct"]),
        },
        "hub_spacer_4w20_opt4_17station_principal": {
            "route2_invols_64corner_rms_pct": float(opt4_sp["spider_invols_to_rigid_flange_rms_pct"]),
            "fwd_inv_64corner_rms_pct": float(opt4_sp["spider_cal_to_rigid_flange_rms_pct"]),
            "nominal_64corner_rms_pct": float(opt4_sp["nominal_64corner_rms_pct"]),
        },
        "bench_15station_vs_17station_same_mesh_dynamic_check": {
            "omitted_bench_stations": ["T_pY_ccw", "T_pY_cw"],
            "flush_4w20_17st_vs_15st_invols_pct": [fl17_inv, fl15_inv],
            "flush_4w20_17st_vs_15st_fwd_inv_pct": [fl17_fwd, fl15_fwd],
            "hub_spacer_4w20_17st_vs_15st_invols_pct": [hb17_inv, hb15_inv],
            "hub_spacer_4w20_17st_vs_15st_fwd_inv_pct": [hb17_fwd, hb15_fwd],
            "flush_invols_shift_pp": float(fl15_inv - fl17_inv),
            "hub_spacer_invols_shift_pp": float(hb15_inv - hb17_inv),
            "max_15st_vs_17st_shift_pp": max_15st_vs_17st_shift_pp,
            "gmsh_multithreaded_remesh_note": (
                "Multi-threaded Gmsh 3D Delaunay meshing (General.NumThreads=4) introduces ~0.004-0.006 pp realization "
                "variation between independent mesh builds (e.g., archived mechanism_d 8.108% / 2.893% vs persisted "
                "22-station supplement mesh 8.1124% / 2.8930%); evaluating 17-station and 15-station refits dynamically "
                "on the identical persisted 22-station mesh isolates the exact station-omission effect to 0.0050 pp (< 0.006 pp)."
            ),
        },
        "hub_spacer_contact_radius_and_gap_audit": {
            "modeled_active_contact_restriction": "6 M6 bolt pads (r_bolt <= 7.5 mm, 216 tied pairs) + unilateral Signorini non-penetration within central hub r <= 47.05 mm (458 pairs); outer lobe pairs (r > 47.05 mm, 436 pairs) unconstrained",
            "max_modeled_outer_lobe_downward_closure_um": float(max_pen_v4["max_free_penetration_um"]),
            "worst_closure_station": max_pen_st4,
            "physical_spacer_thickness_um": 2090.0,
            "explicit_g0_2p09mm_signorini_outer_lobe_force_N": max_g0_outer_lobe_force_N,
            "explicit_g0_2p09mm_vs_r47_max_bridge_diff_N": max_g0_vs_r47_diff_N,
            "flat_cad_min_loaded_clearance_mm": round(2.090 - float(max_pen_v4["max_free_penetration_um"]) / 1000.0, 4),
            "physical_caveat": (
                "Positive loaded clearance (2.050 mm on flat CAD under 25 N station loads) is a nominal continuum "
                "prediction; physical outer-lobe air gap under load was not feeler-gauged against FFF warpage."
            ),
        },
    }

    # --- 5.5: Coarse-Mesh Stress Envelope & 62.6 Hz Modal Assumptions ---
    m2_cases_pareto = {c["law"]: c for c in infill_pareto["cases"] if c["id"] == "M2"}
    stress_and_modal_verification = {
        "infill_sweep_coarse_mesh": {
            "total_nodes": 42284,
            "total_tetrahedra": 152557,
            "part_meshes": {
                k: {"nodes": infill_pareto["mesh"][k]["nodes"], "tetrahedra": infill_pareto["mesh"][k]["tetrahedra"]}
                for k in ("base", "mid_plate", "deck")
            },
            "quadrature_subcells_per_tet": int(infill_pareto["assumptions"]["quadrature_subcells_per_tet"]),
            "rated_single_cell_10kg_neck_vm_MPa": float(infill_pareto["assumptions"]["ligament_rated_MPa"]),
            "M2_linear_gamma_1p00": {
                "travel_um": float(m2_cases_pareto["linear"]["travel_um"]),
                "f1_Hz": float(m2_cases_pareto["linear"]["f1_Hz"]),
                "ligament_pct_rated": float(m2_cases_pareto["linear"]["ligament_pct_rated"]),
                "ligament_vm_MPa": float(m2_cases_pareto["linear"]["ligament_vm_MPa"]),
                "shell_P1_MPa": {
                    k: float(m2_cases_pareto["linear"]["shell_P1"][k]["MPa"]) for k in ("base", "mid_plate", "deck")
                },
            },
            "M2_power_gamma_1p33": {
                "travel_um": float(m2_cases_pareto["power"]["travel_um"]),
                "f1_Hz": float(m2_cases_pareto["power"]["f1_Hz"]),
                "ligament_pct_rated": float(m2_cases_pareto["power"]["ligament_pct_rated"]),
                "ligament_vm_MPa": float(m2_cases_pareto["power"]["ligament_vm_MPa"]),
                "shell_P1_MPa": {
                    k: float(m2_cases_pareto["power"]["shell_P1"][k]["MPa"]) for k in ("base", "mid_plate", "deck")
                },
            },
            "mesh_refinement_scope_note": (
                "66.7% rated neck stress (27.10 / 40.65 MPa at gamma=1.33) and 9.9 MPa peak unsmoothed Base shell "
                "first-principal tension are coarse-mesh (152,557-tet) homogenized subcell predictions across the "
                "64 corners + 2.49 kg preload; the 152,557 -> 263,674 -> 430,241-tet refinement study verified "
                "flange travel and decoder convergence (shifting seat-reinforced midpoint travel from 167.0 to 176.8 um) "
                "rather than local stress-singularity convergence."
            ),
        },
        "modal_62p6Hz_assumptions": {
            "refined_midpoint_mesh_tetrahedra": 430241,
            "refined_midpoint_mesh_nodes": 107532,
            "f1_Hz": float(m1["models"]["pla_m2_mid"]["f1_Hz"]),
            "all_6_rigid_payload_modes_Hz": [float(v) for v in m1["models"]["pla_m2_mid"]["frequencies_Hz"]],
            "payload_mass_kg": float(infill_pareto["assumptions"]["payload_kg"]),
            "gravity_preload_Fz_N": float(infill_pareto["assumptions"]["gravity_N"]),
            "payload_com_position_in_flange_frame_m": [0.0, 0.0, 0.0],
            "payload_com_world_z_mm": 104.7,
            "payload_principal_inertias_about_O_kg_m2": [float(v) for v in infill_pareto["assumptions"]["inertia_kg_m2"]],
            "radii_of_gyration_about_O_mm": [
                round(math.sqrt(0.004) * 1000.0, 3),
                round(math.sqrt(0.004) * 1000.0, 3),
                round(math.sqrt(0.007) * 1000.0, 3),
            ],
            "equivalent_uniform_cylinder_interpretation": "Uniform rigid cylinder of mass 2.4917 kg, radius R = sqrt(0.014) = 118.3 mm, height h = sqrt(0.006) = 77.5 mm with CoM centered at top-flange origin O = (0, 0, 104.7 mm); sensor housing self-mass is neglected in condensed static compliance S_f.",
            "generalized_mass_matrix_diag_scaled_Lstar_0p08m_kg": [
                float(infill_pareto["assumptions"]["generalized_mass"][i][i]) for i in range(6)
            ],
            "boundary_restraints": {
                "base_bottom_z0": "All mesh nodes on z = 0 within the central mounting circle r < 52 mm and the six r < 8.5 mm M6 rim bolt pads at R_rim = 82 mm are clamped in 3D displacement (u = 0; 2,226 fixed DOFs on the 152,557-tet mesh), matching the bench clamp footprint.",
                "intermediate_plate": "Unconstrained floating 6-DOF body condensed isostatically between 3 lower and 3 upper bolted cell seats.",
                "top_deck_flange": "Nodes on z = 104.7 mm within r < 52 mm kinematically tied to the 6-DOF rigid payload reference point O.",
            },
        },
    }

    # --- 5.6: Firmware Source Timing/Order & Endurance Archive Scope ---
    assert "dtUs >= kTenSpsDetectUs && dtUs <= 150000" in fw_src
    assert "dtUs >= 8000 && dtUs < kTenSpsDetectUs" in fw_src
    idx_timer = fw_src.index("const int64_t nowUs = esp_timer_get_time();")
    idx_gpio = fw_src.index("const uint64_t levels = readDataLevels();", idx_timer)
    assert idx_timer < idx_gpio
    assert "esp_rom_delay_us(1);" in fw_src

    firmware_and_archive_verification = {
        "firmware_source_timing_verification": {
            "verified_source_file": "firmware/esp32-hx711/src/main.cpp",
            "fast_80sps_inter_fall_band_us": "[8000, 60000) us ([8, 60) ms) -> minPeriodUs = 10500 us (10.5 ms)",
            "slow_10sps_inter_fall_band_us": "[60000, 150000] us ([60, 150] ms) -> minPeriodUs = 85000 us (85.0 ms)",
            "outside_bands_behavior": (
                "Hysteresis hold: minPeriodUs retains its previous setting (initialized to 10.5 ms on reset). "
                "Recovery scenario (I-33): if a multi-period polling stall on a fast 80 SPS (~11.6 ms) channel caused an observed "
                "inter-fall interval l_i - l_{i,prev} to land inside [60, 150] ms, minPeriodUs would temporarily switch to 85.0 ms "
                "(relaxing that channel's refresh deadline for one cycle) before the next normal ~11.6 ms interval in [8, 60) ms "
                "restores 10.5 ms; deadline protection therefore assumes continuous Core-0 polling without 60-150 ms stalls "
                "(0 sequence gaps and 0 0xFFFFFF words observed across 5,200,788 endurance frames)."
            ),
            "timestamp_vs_gpio_read_order": (
                "In waitForQualifiedWindow (main.cpp:236-238), nowUs = esp_timer_get_time() is sampled immediately "
                "before levels = readDataLevels(). Consequently, on the poll iteration that first observes DOUT low, "
                "readyUpperUs equals nowUs and the test nowUs >= readyUpperUs + 1 evaluates false, forcing at least "
                "one subsequent poll iteration (>= 20 us delay) before admission; inside captureBits (main.cpp:293-304), "
                "Core 0 then enters portENTER_CRITICAL(&clockLock), executes an explicit physical esp_rom_delay_us(1) "
                "(>= 1 us vs 0.1 us HX711 T1 min), and re-reads readDataLevels() before pulse 1."
            ),
            "recorded_stream_evidence": (
                "Both the 16.79 h endurance log (5,200,788 frames at 86.02 Hz, 64 us median read_us, polarity 0x00) "
                "and the a10 guided bench run (22,918 frames at 86.16 Hz, 64 us median read_us, polarity 0x00) match "
                "the released Core 0 shared-clock acquisition parameters; binary firmware images from individual bench "
                "sessions were not separately hash-logged."
            ),
        },
        "endurance_archive_contents_and_checks": {
            "released_files_in_bench_data_m2_creep_16h": [
                "creep_1hz.csv (60,053 1-Hz data rows [60,054 lines with header] summing to 5,200,760 frames up to 60,454.380 s; remaining 28 frames up to 5,200,788 frames / 60,454.7043 s form an unemitted partial <1 s final host-time bin at logger stop)",
                "creep_events.log (authentic 0-byte event log confirming zero serial/parse events during the 16.79 h run)",
                "raw_slices_cache.npz (86.024 Hz device-time raw boundary slices covering initial loading [0..180 s] and final unloading [59,940..60,450 s] plus stored 5,200,788-frame streaming audit)",
                "creep_metrics.json (summary metrics, analysis windows [28.0..33.5 s, 59,995.0..60,003.5 s, 60,008.85..60,009.75 s spacer-retained], and viscoelastic fit parameters)",
                "metadata.json (session zero, timestamps, and mass metadata)",
            ],
            "full_5p20M_raw_csv_note": (
                "The 5,200,788-row (31,204,728-word) full raw CSV was audited by streaming (analyze_creep.py) and is "
                "summarized in raw_slices_cache.npz + creep_1hz.csv rather than bundled verbatim in the lightweight Git repository."
            ),
            "verified_stream_invariants": {
                "n_rows": int(creep_meta["reliability_audit"]["n_rows"]),
                "sequence_gaps": int(creep_meta["reliability_audit"]["n_seq_gaps"]),
                "raw_all_ones_0xFFFFFF_words": int(creep_meta["reliability_audit"]["n_neg1"]),
                "firmware_fault_comment_lines": int(creep_meta["reliability_audit"]["firmware_fault_lines"]),
            },
        },
    }

    # --- 5.7: Dynamic Acceptance Warnings (17/61), Band Counts, Strict SD Gate & 6 Confirmed F_ref Values ---
    unwarned_fit_rows = [a for a in fit_rows if not a.get("warnings")]
    assert len(warned_pushes) == 17
    assert len(unwarned_fit_rows) == 30

    warned_fit_by_band: dict[str, int] = {"b1_light": 0, "b2_med": 0, "b3_firm": 0}
    for a in sf50_accepted:
        max_sd_cnt = max(float(v) for v in a["capture"]["sd"])
        if a.get("warnings"):
            assert 8000.0 < max_sd_cnt <= 18000.0, f"Warned push outside (8000, 18000]: {a['stepId']} -> {max_sd_cnt}"
            if a["role"] == "fit":
                matched_bands = [bk for bk in warned_fit_by_band if bk in a["stepId"]]
                assert len(matched_bands) == 1, f"Unclassified fit band in {a['stepId']}"
                warned_fit_by_band[matched_bands[0]] += 1
        else:
            assert max_sd_cnt <= 8000.0, f"Unwarned push exceeded 8000: {a['stepId']} -> {max_sd_cnt}"
    assert warned_fit_by_band == {"b1_light": 0, "b2_med": 5, "b3_firm": 10}

    fref_vs_ocr_diffs = []
    for a in sf50_accepted:
        f_ref = float(a["referenceForceN"])
        f_ocr = float(a["ocrSummary"]["meanN"])
        if abs(f_ref - f_ocr) > 1e-9:
            fref_vs_ocr_diffs.append({
                "attemptId": a["attemptId"],
                "stepId": a["stepId"],
                "role": a["role"],
                "referenceForceN": f_ref,
                "ocrSummary_meanN": f_ocr,
                "signed_diff_N": round(f_ref - f_ocr, 6),
            })
    assert len(fref_vs_ocr_diffs) == 6
    max_fref_vs_ocr_abs_diff_N = float(max(abs(d["signed_diff_N"]) for d in fref_vs_ocr_diffs))
    assert max_fref_vs_ocr_abs_diff_N <= 0.004 + 1e-9

    f_hat_diag_mag = np.linalg.norm(P_diag_sc[:, 3:], axis=1)
    f_ref_diag_mag = np.linalg.norm(W_diag[:, 3:], axis=1)
    diag_force_mag_rel_rms_pct = float(100.0 * np.sqrt(np.mean(((f_hat_diag_mag - f_ref_diag_mag) / f_ref_diag_mag) ** 2)))
    assert abs(diag_force_mag_rel_rms_pct - 2.41831) < 1e-3

    X_uf_sc, W_uf = build_XY(unwarned_fit_rows, "strict_causal")
    assert matrix_rank_scaled(W_uf) == 6
    C_fit_unwarned30 = np.linalg.lstsq(X_uf_sc, W_uf, rcond=None)[0].T
    dw_erms_unwarned30 = scaled_rms((C_fit_unwarned30 @ X_dw_sc.T).T, W_dw)
    diag_erms_unwarned30 = scaled_rms((C_fit_unwarned30 @ X_diag_sc.T).T, W_diag)
    assert abs(dw_erms_unwarned30 - 9.5544) < 1e-3
    assert abs(diag_erms_unwarned30 - 14.5364) < 1e-3
    assert abs(float(np.median(ocr_signed_mean_minus_med)) - 0.002) < 1e-6
    assert abs(float(np.median(ocr_mean_minus_med)) - 0.049) < 1e-6

    ocr_and_warnings_verification = {
        "accepted_pushes_total": 61,
        "warned_accepted_pushes_total": len(warned_pushes),
        "warned_fit_pushes": sum(1 for w in warned_pushes if w["role"] == "fit"),
        "warned_fit_pushes_by_force_band": warned_fit_by_band,
        "warned_check_pushes": sum(1 for w in warned_pushes if w["role"] == "check"),
        "warning_rule": (
            "Non-fatal tremor advisory emitted when 8,000 < max_i SD(r_i) <= 18,000 counts during the 1.5 s hold "
            "(strict lower inequality matching webapp/guided-protocol.mjs:755-756; distinct from the >18,000-count "
            "rejection gate and distinct from the 17 rejected/superseded session attempts)."
        ),
        "signed_ocr_mean_minus_median_N": quantiles_dict(ocr_signed_mean_minus_med),
        "abs_ocr_mean_minus_median_N": quantiles_dict(ocr_mean_minus_med),
        "referenceForceN_vs_ocrMeanN_audit": {
            "exact_match_count": int(len(sf50_accepted) - len(fref_vs_ocr_diffs)),
            "differing_push_count": len(fref_vs_ocr_diffs),
            "max_abs_diff_N": max_fref_vs_ocr_abs_diff_N,
            "differing_pushes": fref_vs_ocr_diffs,
            "explanation": (
                "On 55 of 61 accepted pushes, referenceForceN equals the 3-d.p. MAD-filtered ocrSummary.meanN identically; "
                "on 6 pushes, the operator-confirmed 2-d.p. SF-50 LCD reading (0.01 N display resolution) differs by "
                "0.001-0.004 N from the 3-d.p. OCR mean."
            ),
        },
        "diagonal_16push_same_gauge_force_magnitude_rel_rms_pct": diag_force_mag_rel_rms_pct,
        "sensitivity_excluding_15_warned_fit_pushes": {
            "n_retained_fit_pushes": len(unwarned_fit_rows),
            "n_retained_fit_stations": len(set(a["stationId"] for a in unwarned_fit_rows)),
            "retained_fit_rank": matrix_rank_scaled(W_uf),
            "dw_holdout_e_rms_all45_pct": scaled_rms((C_fit_sc @ X_dw_sc.T).T, W_dw),
            "dw_holdout_e_rms_unwarned30_pct": dw_erms_unwarned30,
            "diag_pooled_e_rms_all45_pct": scaled_rms((C_fit_sc @ X_diag_sc.T).T, W_diag),
            "diag_pooled_e_rms_unwarned30_pct": diag_erms_unwarned30,
            "interpretation": (
                "Excluding the 15 warned fit pushes (10 firm-band + 5 medium-band, 0 light-band) removes 10 of 15 "
                "high-force calibration holds, reducing leverage and sample size and increasing deadweight E_RMS "
                "from 7.10% to 9.55% and pooled diagonal E_RMS from 13.55% to 14.54%."
            ),
        },
    }

    # --- 5.8: Dynamic Mechanics, Centered b6 Coupling, Matrix G Extrema & Phase-0 30-Pair Audit ---
    p0_ct = p0_sum["phase0_isolated_beam_audit"]["crosstalk_summary"]
    g_insample = crosstalk_section["response_matrix_6x6_on_45_rank6_stations"]["level2_in_sample"]
    g_loo45 = crosstalk_section["response_matrix_6x6_on_45_rank6_stations"]["level2_15station_loo_cross_validated"]
    assert abs(g_insample["yuan_eq28_row_interference_FS_min_max_pct"][0] - 0.445054) < 1e-5
    assert abs(g_insample["yuan_eq28_row_interference_FS_min_max_pct"][1] - 1.784588) < 1e-5
    assert abs(g_loo45["yuan_eq28_row_interference_FS_min_max_pct"][0] - 0.989291) < 1e-5
    assert abs(g_loo45["yuan_eq28_row_interference_FS_min_max_pct"][1] - 12.227317) < 1e-5

    # Dynamic centered deadweight d(b6)/d(Fz) under strict-causal AND time-bracketed zeroing
    c0_bid = c0_dw_rows[0]["blockId"]
    c0_zpre = [a for a in atts if a["blockId"] == c0_bid and a["kind"] == "zero_pre"][-1]
    c0_zpost = [a for a in atts if a["blockId"] == c0_bid and a["kind"] == "zero_post"][-1]
    t0_c0, t1_c0 = float(c0_zpre["deviceMidMs"]), float(c0_zpost["deviceMidMs"])
    mu0_c0 = np.array(c0_zpre["capture"]["mean"], dtype=float)
    mu1_c0 = np.array(c0_zpost["capture"]["mean"], dtype=float)
    X_c0_br = np.array([
        np.array(a["capture"]["mean"], dtype=float)
        - (mu0_c0 + ((float(a["deviceMidMs"]) - t0_c0) / (t1_c0 - t0_c0)) * (mu1_c0 - mu0_c0))
        for a in c0_dw_rows
    ])
    B_c0_sc = X_c0_dw * (signs / gains_p0)[None, :]
    B_c0_br = X_c0_br * (signs / gains_p0)[None, :]
    db6_dFz_strict_causal = float(np.dot(B_c0_sc[:, 5], W_c0_dw[:, 5]) / np.dot(W_c0_dw[:, 5], W_c0_dw[:, 5]))
    db6_dFz_time_bracketed = float(np.dot(B_c0_br[:, 5], W_c0_dw[:, 5]) / np.dot(W_c0_dw[:, 5], W_c0_dw[:, 5]))
    assert abs(db6_dFz_strict_causal - (-0.071034)) < 1e-5
    assert abs(db6_dFz_time_bracketed - (-0.070909)) < 1e-5

    # Dynamic Phase-0 30-pair inactive-channel coupling reconstruction directly from a7 JSON (`C-01`)
    a7_accepted = [a for a in a7["attempts"] if a["accepted"]]
    assert len(a7_accepted) == 30
    a7_total_frames = int(sum(int(a["capture"]["samples"]) for a in a7_accepted))
    a7_loaded_atts = [a for a in a7_accepted if not str(a["kind"]).startswith("zero_")]
    a7_zero_atts = [a for a in a7_accepted if str(a["kind"]).startswith("zero_")]
    assert len(a7_loaded_atts) == 18 and len(a7_zero_atts) == 12
    assert a7_total_frames == 5956
    a7_loaded_samples_min_max = [
        int(min(a["capture"]["samples"] for a in a7_loaded_atts)),
        int(max(a["capture"]["samples"] for a in a7_loaded_atts)),
    ]
    a7_zero_samples_min_max = [
        int(min(a["capture"]["samples"] for a in a7_zero_atts)),
        int(max(a["capture"]["samples"] for a in a7_zero_atts)),
    ]
    a7_loaded_dur_median_s = float(np.median([float(a["capture"]["stats"]["durationS"]) for a in a7_loaded_atts]))
    a7_zero_dur_median_s = float(np.median([float(a["capture"]["stats"]["durationS"]) for a in a7_zero_atts]))
    assert a7_loaded_samples_min_max == [215, 216] and a7_zero_samples_min_max == [172, 173]

    a7_by_block: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in a7_accepted:
        a7_by_block[str(a["blockId"])].append(a)
    assert len(a7_by_block) == 6

    a7_pair_records = []
    a7_active_spans_cnt = []
    for blk_id, blk_seq in a7_by_block.items():
        blk_seq.sort(key=lambda x: float(x["deviceMidMs"]))
        assert len(blk_seq) == 5
        means_5x6 = np.array([x["capture"]["mean"] for x in blk_seq], dtype=float)
        ts_5 = np.array([float(x["deviceMidMs"]) for x in blk_seq], dtype=float)
        alpha_5 = ((ts_5 - ts_5[0]) / (ts_5[-1] - ts_5[0]))[:, None]
        z_br_5x6 = means_5x6[0][None, :] + alpha_5 * (means_5x6[-1] - means_5x6[0])[None, :]
        dr_br_5x6 = means_5x6 - z_br_5x6
        dr_ca_5x6 = means_5x6 - means_5x6[0][None, :]
        act_ch = int(np.argmax(np.max(np.abs(dr_br_5x6), axis=0)))
        x_act = dr_br_5x6[:, act_ch]
        pk_step = int(np.argmax(np.abs(x_act)))
        act_span_cnt = float(abs(x_act[pk_step]))
        a7_active_spans_cnt.append(act_span_cnt)
        for inact_ch in range(6):
            if inact_ch == act_ch:
                continue
            y_inact = dr_br_5x6[:, inact_ch]
            slope_ppm = float(np.dot(y_inact, x_act) / np.dot(x_act, x_act) * 1e6)
            pk_br_cnt = float(y_inact[pk_step])
            pk_ca_cnt = float(dr_ca_5x6[pk_step, inact_ch])
            a7_pair_records.append({
                "block_id": blk_id,
                "active_beam_number": act_ch + 1,
                "active_channel": CH_NAMES[act_ch],
                "inactive_beam_number": inact_ch + 1,
                "inactive_channel": CH_NAMES[inact_ch],
                "signed_slope_ppm": slope_ppm,
                "abs_slope_ppm": abs(slope_ppm),
                "active_peak_span_cnt": act_span_cnt,
                "peak_bracketed_cnt": pk_br_cnt,
                "peak_bracketed_ppm_of_active_span": float(pk_br_cnt / act_span_cnt * 1e6),
                "peak_unbracketed_causal_cnt": pk_ca_cnt,
            })

    assert len(a7_pair_records) == 30
    a7_pair_records.sort(key=lambda r: r["abs_slope_ppm"], reverse=True)
    a7_worst_pair = a7_pair_records[0]
    a7_rms_30_ppm = float(np.sqrt(np.mean([r["signed_slope_ppm"] ** 2 for r in a7_pair_records])))
    a7_max_br_pk = max(a7_pair_records, key=lambda r: abs(r["peak_bracketed_cnt"]))
    a7_max_ca_pk = max(a7_pair_records, key=lambda r: abs(r["peak_unbracketed_causal_cnt"]))
    a7_t12_to_t21 = [
        r for r in a7_pair_records if r["active_channel"] == "T1_2" and r["inactive_channel"] == "T2_1"
    ][0]

    assert a7_worst_pair["active_channel"] == "T2_3" and a7_worst_pair["inactive_channel"] == "T2_2"
    assert abs(a7_worst_pair["signed_slope_ppm"] - 205.9706) < 1e-2
    assert abs(a7_worst_pair["abs_slope_ppm"] - float(p0_ct["max_abs_slope_ppm"])) < 1e-2
    assert abs(a7_rms_30_ppm - 87.7549) < 1e-2
    assert abs(a7_rms_30_ppm - float(p0_ct["rms_slope_ppm"])) < 1e-2
    assert abs(a7_t12_to_t21["signed_slope_ppm"] - 61.3422) < 1e-2
    assert abs(abs(a7_max_br_pk["peak_bracketed_cnt"]) - float(p0_ct["max_abs_peak_bracketed_cnt"])) < 1e-2
    assert abs(abs(a7_max_ca_pk["peak_unbracketed_causal_cnt"]) - float(p0_ct["max_abs_peak_causal_cnt"])) < 1e-2

    mechanics_and_phase0_minor = {
        "ideal_equilibrium_and_raw_polarity": {
            "equivalent_plane_offset_d_mm": 10.0,
            "cad_geometric_origin_of_10mm": (
                "Physical Top Deck thickness DECK_Z1 - T1_Z1 = 104.7 - 94.7 = 10.0 mm separating the upper Tier-1 "
                "live clamping plane (z = 94.7 mm) from the flange reference origin O (z = 104.7 mm); in the pin-joint "
                "idealization A_bar_d, placing the effective tangential lower reaction transfer at z = -d below O "
                "captures the nominal Deck tipping lever arm while keeping the symbolic baseline closed-form."
            ),
            "passive_constraint_load_path": (
                "In the pin-joint baseline, each upper horizontal cell senses vertical shear (+z) while passive "
                "in-plane bolted stiffness of the three upper cells transfers horizontal forces (F_x, F_y) and yaw "
                "torque M_z from the Top Deck onto the Intermediate Plate; between the Intermediate Plate and Base, "
                "each paired radial leaf flexure (k_tan / k_rad ~ 170) releases radial force while guiding tangential/yaw "
                "force (+u_j) into its lower vertical cell, whose axial (+z) stiffness passively transfers vertical load "
                "F_z and overturning moments M_x, M_y into the Base lugs."
            ),
            "inverted_lower_beam_and_raw_count_polarity": (
                "Lower beams are mounted vertically and inverted (M4 live end clamped to Base lug at z = 0..26.5 mm; "
                "M5 dead end + cable exit at top clamped to Mid-Plate leaf shuttle at z = 55..80 mm). With unreversed "
                "firmware polarity 0x00 and uniform software sign P_s = diag(-1,-1,-1,-1,-1,-1) (q = -Delta r, b_i = q_i / k_i), "
                "downward vertical load (F_z < 0) produces negative upper-beam reaction coordinates b_1..3 < 0 and positive "
                "raw count changes Delta r_1..3 > 0, whereas positive external yaw/tangential load along +u_j produces "
                "positive lower-beam reaction coordinates b_4..6 > 0 and negative raw count changes Delta r_4..6 < 0."
            ),
        },
        "centered_deadweight_b6_coupling": {
            "measured_db6_dFz_strict_causal_N_per_N": db6_dFz_strict_causal,
            "measured_db6_dFz_time_bracketed_N_per_N": db6_dFz_time_bracketed,
            "note": (
                "Computed dynamically on centered deadweight holdout C0_dn (N=3: -4.77, -9.53, -4.77 N); "
                "strict-causal pre-zeroing gives -0.07103 N/N and pre/post linear time bracketing gives -0.07091 N/N. "
                "A single-beam arcsin tilt angle is not inferred because vertical load is shared across multiple load paths."
            ),
        },
        "table3_G_matrix_definition": {
            "formula": "G = W_hat @ pinv(W_ref) in R^{6x6}, where W_hat, W_ref in R^{6x45} stack predicted and reference wrenches as columns across all 45 cardinal fit pushes (in-sample) or all 45 pooled 15-station LOO out-of-fold predictions.",
            "fs_interference_formula": "I_i = 100 * sum_{j != i} |G_ij| * W_{FS,j} / (|G_ii| * W_{FS,i})",
            "in_sample_45push_I_i_pct_FS": g_insample["yuan_eq28_row_interference_FS_pct"],
            "in_sample_min_max_pct_FS": g_insample["yuan_eq28_row_interference_FS_min_max_pct"],
            "pooled_15station_loo_45push_I_i_pct_FS": g_loo45["yuan_eq28_row_interference_FS_pct"],
            "pooled_15station_loo_min_max_pct_FS": g_loo45["yuan_eq28_row_interference_FS_min_max_pct"],
        },
        "phase0_inactive_channel_coupling_dynamic_audit": {
            "source_json": "guided_bench_v2_run_2026-12-10T09-28-40-745Z.json",
            "raw_csv_availability": (
                "No *_raw.csv file was exported for isolated-beam run a7; guided_bench_v2_run_2026-12-10T09-28-40-745Z.json "
                "archives capture-level mean, sd, samples, stats, deviceMidMs, and bootEpoch across all 30 accepted windows."
            ),
            "n_accepted_captures": len(a7_accepted),
            "total_captured_frames": a7_total_frames,
            "loaded_captures_count": len(a7_loaded_atts),
            "loaded_capture_frames_min_max": a7_loaded_samples_min_max,
            "loaded_capture_median_duration_s": a7_loaded_dur_median_s,
            "unloaded_zero_captures_count": len(a7_zero_atts),
            "unloaded_zero_capture_frames_min_max": a7_zero_samples_min_max,
            "unloaded_zero_capture_median_duration_s": a7_zero_dur_median_s,
            "max_abs_slope_ppm": a7_worst_pair["abs_slope_ppm"],
            "worst_pair_signed_slope_ppm": a7_worst_pair["signed_slope_ppm"],
            "worst_pair": (
                f"Loaded {a7_worst_pair['active_channel']} (Beam {a7_worst_pair['active_beam_number']}) -> "
                f"unloaded {a7_worst_pair['inactive_channel']} (Beam {a7_worst_pair['inactive_beam_number']}): "
                f"{a7_worst_pair['signed_slope_ppm']:+.2f} ppm"
            ),
            "T1_2_to_T2_1_signed_slope_ppm": a7_t12_to_t21["signed_slope_ppm"],
            "rms_across_30_off_target_pairs_ppm": a7_rms_30_ppm,
            "top5_pairs_by_abs_slope_ppm": a7_pair_records[:5],
            "all_30_off_diagonal_pairs": a7_pair_records,
            "averaging_windows": (
                f"30 accepted stationary windows ({a7_total_frames} frames total): per beam, 2 unloaded zero captures "
                f"of ~{a7_zero_dur_median_s:.2f} s ({a7_zero_samples_min_max[0]}-{a7_zero_samples_min_max[1]} frames) "
                f"bracketing 3 loaded captures of ~{a7_loaded_dur_median_s:.2f} s "
                f"({a7_loaded_samples_min_max[0]}-{a7_loaded_samples_min_max[1]} frames at 4.767 N -> 9.534 N -> 4.767 N)."
            ),
            "estimator_formula": (
                "Through-zero ordinary-least-squares regression slope of linearly time-bracketed inactive-channel count "
                "excursion Delta r_j^(br)[m] against active-channel bracketed count excursion Delta r_i^(br)[m] across "
                "m = 0..4: slope_{j|i} = (sum_m Delta r_j^(br)[m] Delta r_i^(br)[m]) / (sum_m (Delta r_i^(br)[m])^2), "
                "expressed in ppm (10^6 * slope_{j|i})."
            ),
            "peak_excursion_comparison_at_9p53N": {
                "active_span_counts_mean": float(np.mean(a7_active_spans_cnt)),
                "active_span_counts_min_max": [float(min(a7_active_spans_cnt)), float(max(a7_active_spans_cnt))],
                "max_abs_bracketed_peak_pair": f"{a7_max_br_pk['active_channel']} -> {a7_max_br_pk['inactive_channel']}",
                "max_abs_bracketed_peak_signed_counts": a7_max_br_pk["peak_bracketed_cnt"],
                "max_abs_bracketed_peak_ppm_of_active_span": abs(a7_max_br_pk["peak_bracketed_ppm_of_active_span"]),
                "max_abs_unbracketed_causal_peak_pair": f"{a7_max_ca_pk['active_channel']} -> {a7_max_ca_pk['inactive_channel']}",
                "max_abs_unbracketed_causal_peak_signed_counts": a7_max_ca_pk["peak_unbracketed_causal_cnt"],
            },
            "physical_isolation_scope": (
                "Each beam was mounted individually in the single-beam cantilever deadweight stand while the other five "
                "beams sat mechanically unloaded on the bench wired to the same 3.3 V rail, ground return, and shared "
                "GPIO 13 SCK line; linear pre/post zero bracketing removes slow ambient thermal drift across the ~50 s "
                "5-step sequence, bounding combined shared-supply/clock electrical cross-talk and residual bench vibration, "
                "without separately isolating electrical from table-transmitted mechanical coupling."
            ),
        },
        "excitation_and_gain_chain": {
            "catalog_load_cell_rating": "1.0 +/- 0.15 mV/V nominal sensitivity, 5-10 V recommended bridge excitation (TAL220 / YZC-131 10 kg)",
            "tested_bench_supply": (
                "Direct 3.3 V single-supply connection from ESP32 DevKit 3V3 rail (VCC = VSUP = DVDD = 3.3 V on 4-pin "
                "HX711 breakout boards, operating the on-board AVDD regulator in ratiometric dropout V_exc = V_AVDD < 3.3 V "
                "with safe 3.3 V CMOS digital levels)."
            ),
            "optional_buffered_5V_circuit": (
                "Documented in KiCad / Figure S1 (VCC = 5.0 V enabling regulated V_AVDD ~ 4.30 V excitation via "
                "SN74AHCT125 + SN74LVC244A level shifting), provided as an optional lower-noise hardware design and "
                "not used in the 3.3 V bench recordings."
            ),
            "gain_attribution": (
                "Because the HX711 ADC reference and bridge share V_AVDD ratiometrically, first-order V_exc cancels, "
                "and measured sensitivities k_i = 22,503.5..23,168.7 counts/N (S_i^eff = 1.028..1.058 mV/V assuming "
                "nominal Gain 128) characterize the complete end-to-end beam + breakout-board + HX711 channel chain."
            ),
        },
    }

    extended_v16_verifications = {
        "loo_15station_and_cardinal_fit_mae": loo_and_fit_mae_verification,
        "tangential_3arm_yaw_loo_table_s6": yaw_arm_loo_verification,
        "coordinate_twist_and_cross_housing": twist_verification,
        "spider_contact_fem_17_vs_15_and_gap_audit": spider_contact_verification,
        "coarse_stress_and_modal_62p6Hz": stress_and_modal_verification,
        "firmware_timing_and_endurance_archive": firmware_and_archive_verification,
        "acceptance_warnings_and_ocr_statistics": ocr_and_warnings_verification,
        "mechanics_coupling_and_phase0_audit": mechanics_and_phase0_minor,
    }

    out_payload = {
        "schema": "belki-t-paper-v1.7-metrology",
        "generated_by": "compute_v17_metrology.py",
        "detected_layout": str(paths["layout"]),
        "conventions": {
            "wrench_order": ["Mx (N*m)", "My (N*m)", "Mz (N*m)", "Fx (N)", "Fy (N)", "Fz (N)"],
            "L_star_m": L_STAR,
            "modeled_full_scale_half_widths_SI": [float(v) for v in FS_MODELED],
            "a10_tested_max_abs_SI": [float(v) for v in fs_tested],
            "reference_subspace_ranks": {
                "dw_holdout": 3,
                "diag_vert": 3,
                "diag_rad": 2,
                "diag_pooled": 5,
                "combined_external_holdouts": 5,
                "cardinal_fit": 6,
                "sparse_dw_holdout": 3,
            },
            "raw_vs_sign_aligned_decoder_relation": "C_{Delta_r} = C_fit @ P_s, where q = P_s (r - r_0) and P_s = diag(-1,-1,-1,-1,-1,-1) for polarityMask=0x00.",
            "zero_policy": "strictly_causal_same_block_pre_zero (latest accepted block zero_pre with t_zero <= t_load in same bootEpoch, falling back to preceding superseded block zero_pre if a later redo occurred after the push)",
            "strict_causal_zero_sources_a10": dict(zero_source_counts),
            "calibration_profiles": cal_profile_audit,
        },
        "section1_literature_synchronized_performance": {
            "evaluation_sets": multi_metric_table,
            "strict_causal_vs_block_id_reconciliation": strict_causal_reconciliation,
        },
        "section2_crosstalk_and_interference": crosstalk_section,
        "section3_loo_and_yaw_validation": loo_and_yaw_section,
        "section4_forensic_and_literature_audits": {
            "a10_rejected_attempts_and_minus_one_audit": rejected_summary,
            "a10_unloaded_noise_estimators": unloaded_noise_audit,
            "a10_webcam_ocr_statistics": ocr_audit,
            "fixture_bench_252_vs_253_trim_audit": fixture_trim_audit,
            "firmware_timing_and_release_manifest": firmware_and_manifest_audit,
            "literature_sampling_rate_and_metric_survey": literature_survey,
        },
        "section5_v16_extended_verifications": extended_v16_verifications,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_payload, indent=2) + "\n")

    print(f"Wrote {out_json} ({out_json.stat().st_size:,} bytes) [layout={paths['layout']}]")
    print("\n=== 15-STATION GROUPED LOO & CARDINAL FIT MAE (STRICT-CAUSAL) ===")
    print(
        f"  Cardinal Fit MAE (N=45): {[round(float(v), 3) for v in card_fit_mae]}\n"
        f"  15-Station LOO RMSE    : {[round(v, 3) for v in loo_sc_rmse]} | "
        f"Mean %FS = {loo_and_fit_mae_verification['strict_causal_mean_pct_modeled_fs']:.2f}% | "
        f"Mean %Tested = {loo_and_fit_mae_verification['strict_causal_mean_pct_tested_unrounded_a10']:.2f}% | "
        f"E_RMS = {loo_and_fit_mae_verification['strict_causal_e_rms_6axis_pct']:.5f}%"
    )
    print("\n=== 3-ARM TANGENTIAL YAW HOLDOUT (TABLE S6 & TABLE 2) ===")
    for r6 in yaw_arm_loo_verification["per_arm_exact_table_s6"]:
        u_str = ", ".join(f"{k}={v:.2f}%" for k, v in r6["genuinely_unloaded_axes_pct_fs"].items())
        print(
            f"  {r6['arm']:11s}: cond={r6['train_cond_Ds_inv_Wtr']:.2f} | Mz in [{r6['Mz_range_Nm'][0]:+.2f}, {r6['Mz_range_Nm'][1]:+.2f}] | "
            f"slope={r6['slope_ols']:.3f}, icpt={r6['intercept_ols_Nm']:+.3f} (R2_id={r6['r2_vs_identity']:.4f}, R2_ols={r6['r2_ordinary_ols']:.4f}) | "
            f"RMSE_Mz={r6['rmse_Mz_Nm']:.4f} ({r6['rmse_Mz_pct_fs_5Nm']:.2f}% FS / {r6['rmse_Mz_pct_tested_2p50352Nm']:.2f}% Test) | "
            f"unloaded: {u_str}"
        )
    print(
        f"  Pooled (N=18): RMSE_Mz={yaw_arm_loo_verification['pooled_Mz_rmse_Nm']:.4f} N*m "
        f"({yaw_arm_loo_verification['pooled_Mz_pct_modeled_fs_5Nm']:.2f}% FS / {yaw_arm_loo_verification['pooled_Mz_pct_tested_2p50352Nm']:.2f}% Test) | "
        f"always-unloaded Fz={yaw_arm_loo_verification['pooled_always_unloaded_Fz_pct_modeled_fs']:.2f}% FS | "
        f"all 9 unloaded fold-axes range={yaw_arm_loo_verification['all_9_genuinely_unloaded_fold_axes_min_max_pct_fs'][0]:.2f}–"
        f"{yaw_arm_loo_verification['all_9_genuinely_unloaded_fold_axes_min_max_pct_fs'][1]:.2f}% FS | "
        f"6D RMSE={yaw_arm_loo_verification['table2_row_pooled_18push_6axis_rmse_rounded_3dp']} "
        f"({yaw_arm_loo_verification['table2_row_mean_pct_modeled_fs']:.2f}% FS, {yaw_arm_loo_verification['table2_row_mean_pct_tested']:.2f}% Test, "
        f"{yaw_arm_loo_verification['table2_row_e_rms_6axis_pct']:.2f}% E_RMS)"
    )
    print("\n=== PHASE-0 COUPLING, SPIDER 17-vs-15, TWIST & OCR WARNINGS ===")
    print(
        f"  Phase-0 a7 (5,956 frames): worst={a7_worst_pair['active_channel']}->{a7_worst_pair['inactive_channel']} "
        f"({a7_worst_pair['signed_slope_ppm']:+.2f} ppm; T1_2->T2_1={a7_t12_to_t21['signed_slope_ppm']:+.2f} ppm), "
        f"30-pair RMS={a7_rms_30_ppm:.2f} ppm"
    )
    print(
        f"  Spider 17->15 st same-mesh: Flush Inv-OLS {fl17_inv:.4f}%->{fl15_inv:.4f}%, "
        f"Hub Inv-OLS {hb17_inv:.4f}%->{hb15_inv:.4f}% (max shift {max_15st_vs_17st_shift_pp:.4f} pp < 0.006 pp; "
        f"g0=2.09mm diff={max_g0_vs_r47_diff_N:.2e} N)"
    )
    print(
        f"  610 g Twist={tw_reinf_matched['3pred_Mx_My_Fz_no_intercept_deg']:+.3f}°, "
        f"373.3 g Twist={tw_sparse_matched['3pred_Mx_My_Fz_no_intercept_deg']:+.3f}° | "
        f"Centered db6/dFz: strict-causal={db6_dFz_strict_causal:+.5f}, bracketed={db6_dFz_time_bracketed:+.5f} N/N"
    )
    print(
        f"  Warnings: {ocr_and_warnings_verification['warned_accepted_pushes_total']}/61 "
        f"(fit bands={warned_fit_by_band}, check={ocr_and_warnings_verification['warned_check_pushes']}) | "
        f"F_ref!=OCR_mean on {len(fref_vs_ocr_diffs)}/61 pushes (max |diff|={max_fref_vs_ocr_abs_diff_N:.3f} N) | "
        f"Diag |F| rel RMS={diag_force_mag_rel_rms_pct:.3f}%"
    )


if __name__ == "__main__":
    main()
