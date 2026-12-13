#!/usr/bin/env python3
"""Reproducible M2 hardware bench analysis suite (Paper v1.3).

Audits all M2 bench datasets against the Dec 4 2w/15% pilot, the frozen a3 6x6
calibration matrix, and the 430k-tet M2 continuum FEM model (pla_m2_mid):
  1. Raw Spider CSV stream audit (0xFFFFFF / -1 glitches, seq gaps, read_us)
  2. Spider 6x6 calibration progression (Dec 4 pilot, M2 a1/a2/a3): conditioning,
     unloaded noise, in-sample fit RMS, grouped station-LOO, untouched V_Q check,
     opposing reversal angles, Route-1 FEM RMS, and Tier-1 overturning shunt.
  3. Gravity deadweight holdout a4 (1367.1 g stacked on Spider, R = 67.865 mm).
  4. Level-cord horizontal gravity holdout a5 (895.3 g at R = 80 mm, dz = 12 mm).
  5. Centered deadweight fixture tests a6 (Step 1 C0 linearity/hysteresis/zero-return
     + any Steps 2-5 arm_dw_cradle JSONs added in results/recordings/a6/).

Outputs a clean terminal report and writes machine-readable metrics to:
  bench/data/m2_bench_summary.json
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
L_STAR = 0.08
G_STD = 9.80665
S_SCALE = np.array([1.0 / L_STAR, 1.0 / L_STAR, 1.0 / L_STAR, 1.0, 1.0, 1.0])
D_L = np.diag(S_SCALE)
D_L_INV = np.diag([L_STAR, L_STAR, L_STAR, 1.0, 1.0, 1.0])
CH_NAMES = ["T1_1", "T1_2", "T1_3", "T2_1", "T2_2", "T2_3"]


def scaled_rms(W_pred: np.ndarray, W_true: np.ndarray) -> tuple[float, np.ndarray]:
    E = (W_pred - W_true) * S_SCALE
    T = W_true * S_SCALE
    rel = float(np.sqrt(np.mean(np.sum(E**2, axis=1))) / np.sqrt(np.mean(np.sum(T**2, axis=1))) * 100.0)
    per_axis = np.sqrt(np.mean((W_pred - W_true) ** 2, axis=0))
    return rel, per_axis


def fit_C(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, W, rcond=None)[0].T


def audit_raw_csvs(folders: list[Path]) -> dict[str, Any]:
    files = []
    for folder in folders:
        if folder.exists():
            files.extend(sorted(folder.glob("*.csv")))
    tot_bridge = 0
    tot_neg1 = 0
    tot_gaps = 0
    read_us_all: list[float] = []
    per_file = []
    for path in files:
        bridge = []
        prev_seq = None
        gaps = 0
        station = None
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if not station and row.get("station"):
                    station = row["station"]
                if row.get("stream") == "bridge":
                    bridge.append([float(row[c]) for c in CH_NAMES])
                    seq = int(row["seq"])
                    if prev_seq is not None and seq != prev_seq + 1:
                        gaps += seq - prev_seq - 1
                    prev_seq = seq
                    if row.get("read_us"):
                        read_us_all.append(float(row["read_us"]))
        arr = np.array(bridge, dtype=float)
        neg1 = int(np.sum(arr == -1))
        tot_bridge += len(arr)
        tot_neg1 += neg1
        tot_gaps += gaps
        per_file.append({"file": path.name, "station": station, "bridge_frames": len(arr), "raw_neg1": neg1, "seq_gaps": gaps})
    ru = np.array(read_us_all) if read_us_all else np.array([0.0])
    return {
        "n_files": len(files),
        "total_bridge_frames": tot_bridge,
        "total_raw_neg1": tot_neg1,
        "total_seq_gaps": tot_gaps,
        "read_us_median": float(np.median(ru)),
        "read_us_max": float(np.max(ru)),
        "files": per_file,
    }


def analyze_spider_dataset(path: Path, C_fem_SI: np.ndarray, H_fem: np.ndarray) -> dict[str, Any]:
    with open(path) as f:
        d = json.load(f)
    z = np.array(d["session"]["zero"]["mean"], dtype=float)
    z_sd = np.array(d["session"]["zero"]["sd"], dtype=float)
    trials = d["session"]["trials"]

    recs = []
    for t in trials:
        x = np.array(t["capture"]["mean"], dtype=float) - z
        w = np.array(t["wrench"], dtype=float)
        st = (t.get("spider") or {}).get("point") or t.get("label", "").split("·")[0].strip()
        recs.append({"station": st, "role": t.get("role", "fit"), "x": x, "w": w})

    fit = [r for r in recs if r["role"] == "fit"]
    chk = [r for r in recs if r["role"] != "fit"]
    X_fit, W_fit = np.array([r["x"] for r in fit]), np.array([r["w"] for r in fit])
    C_fit = fit_C(X_fit, W_fit)
    fit_pct, fit_ax = scaled_rms(X_fit @ C_fit.T, W_fit)

    sv_W = np.linalg.svd(W_fit @ D_L, compute_uv=False)
    cond_W = float(sv_W[0] / sv_W[-1])
    cond_C = float(np.linalg.cond(D_L @ C_fit))
    w_sd = np.sqrt((C_fit**2) @ (z_sd**2))

    # Grouped station-LOO on fit stations
    fit_sts = sorted(set(r["station"] for r in fit))
    loo_p = np.zeros_like(W_fit)
    loo_ok = np.zeros(len(fit), dtype=bool)
    for st in fit_sts:
        tr = [i for i, r in enumerate(fit) if r["station"] != st]
        te = [i for i, r in enumerate(fit) if r["station"] == st]
        sv_tr = np.linalg.svd(W_fit[tr] @ D_L, compute_uv=False)
        if int(np.sum(sv_tr > 1e-6 * sv_tr[0])) < 6:
            continue
        C_tr = fit_C(X_fit[tr], W_fit[tr])
        loo_p[te] = X_fit[te] @ C_tr.T
        loo_ok[te] = True
    loo_pct, loo_ax = scaled_rms(loo_p[loo_ok], W_fit[loo_ok]) if np.any(loo_ok) else (float("nan"), np.full(6, np.nan))

    chk_res = None
    if chk:
        X_chk, W_chk = np.array([r["x"] for r in chk]), np.array([r["w"] for r in chk])
        chk_pct, chk_ax = scaled_rms(X_chk @ C_fit.T, W_chk)
        chk_res = {"n_trials": len(chk), "n_stations": len(set(r["station"] for r in chk)), "rms_pct": round(chk_pct, 4), "per_axis_rms": np.round(chk_ax, 5).tolist()}

    # Route-1 single-gain FEM from C0_dn
    X_all = np.array([r["x"] for r in recs])
    W_all = np.array([r["w"] for r in recs])
    c0 = [r for r in fit if r["station"] == "C0_dn"]
    k_c0 = float(np.median([-(C_fem_SI @ r["x"])[5] / r["w"][5] for r in c0]))
    r1_pct, r1_ax = scaled_rms((-X_all / k_c0) @ C_fem_SI.T, W_all)

    # Effective experimental H_exp vs H_fem
    H_exp = np.linalg.lstsq(W_fit @ D_L, -X_fit / k_c0, rcond=None)[0].T
    G_diag = np.diag(np.linalg.inv(H_fem) @ H_exp)
    C_t1 = np.linalg.inv(H_exp[:3, [0, 1, 5]])
    r1_eff_mm = [round(math.hypot(-C_t1[1, c] * 80.0, C_t1[0, c] * 80.0), 2) for c in range(3)]

    return {
        "file": str(path.relative_to(ROOT)),
        "n_fit": len(fit),
        "n_check": len(chk),
        "n_fit_stations": len(fit_sts),
        "zero_sd_mean_counts": round(float(np.mean(z_sd)), 2),
        "unloaded_noise_F_norm_mN": round(float(np.linalg.norm(w_sd[3:6]) * 1e3), 3),
        "unloaded_noise_M_norm_mNm": round(float(np.linalg.norm(w_sd[0:3]) * 1e3), 4),
        "cond_design_WDL": round(cond_W, 3),
        "cond_cal_DLC": round(cond_C, 3),
        "fit_rms_pct": round(fit_pct, 4),
        "fit_per_axis_rms": np.round(fit_ax, 5).tolist(),
        "loo_valid_trials": int(np.sum(loo_ok)),
        "loo_rms_pct": round(loo_pct, 4) if not math.isnan(loo_pct) else None,
        "loo_per_axis_rms": np.round(loo_ax, 5).tolist() if not math.isnan(loo_pct) else None,
        "check_validation": chk_res,
        "route1_k_c0_cnt_per_N": round(k_c0, 2),
        "route1_rms_pct": round(r1_pct, 4),
        "route1_per_axis_rms": np.round(r1_ax, 5).tolist(),
        "G_diag_vs_FEM": np.round(G_diag, 4).tolist(),
        "tier1_eff_radii_mm": r1_eff_mm,
        "C_fit": C_fit,
    }


def analyze_a4_deadweights(path: Path, C_a3: np.ndarray, C_m2_SI: np.ndarray) -> dict[str, Any]:
    with open(path) as f:
        d = json.load(f)
    z = np.array(d["session"]["zero"]["mean"], dtype=float)
    trials = d["session"]["trials"]
    X = np.array([np.array(t["capture"]["mean"], dtype=float) - z for t in trials])
    W_true = np.array([np.array(t["wrench"], dtype=float) for t in trials])
    W_a3 = X @ C_a3.T
    k_dw = float(-(C_m2_SI @ X[0])[5] / W_true[0, 5])
    W_r1 = (-X / k_dw) @ C_m2_SI.T

    a3_pct, a3_ax = scaled_rms(W_a3, W_true)
    r1_pct, r1_ax = scaled_rms(W_r1, W_true)
    per_trial_a3 = [
        round(float(np.linalg.norm((W_a3[i] - W_true[i]) * S_SCALE) / np.linalg.norm(W_true[i] * S_SCALE) * 100.0), 3)
        for i in range(len(trials))
    ]
    cops_r1 = [((-W_r1[i, 1] / W_r1[i, 5]) * 1000.0, (W_r1[i, 0] / W_r1[i, 5]) * 1000.0) for i in range(len(trials))]
    span_x_ratio = (cops_r1[1][0] - cops_r1[2][0]) / (2.0 * 67.865)
    span_y_ratio = (cops_r1[3][1] - cops_r1[4][1]) / (2.0 * 67.865)
    return {
        "file": str(path.relative_to(ROOT)),
        "n_trials": len(trials),
        "k_deadweight_cnt_per_N": round(k_dw, 2),
        "frozen_a3_rms_pct": round(a3_pct, 4),
        "frozen_a3_per_axis_rms": np.round(a3_ax, 5).tolist(),
        "frozen_a3_per_trial_pct": per_trial_a3,
        "route1_rms_pct": round(r1_pct, 4),
        "route1_per_axis_rms": np.round(r1_ax, 5).tolist(),
        "route1_opposing_span_ratios_XY": [round(span_x_ratio, 4), round(span_y_ratio, 4)],
    }


def analyze_a5_level_cord(path: Path, C_a3: np.ndarray, C_m2_SI: np.ndarray, k_dw: float) -> dict[str, Any]:
    with open(path) as f:
        d = json.load(f)
    z0 = np.array(d["session"]["zero"]["mean"], dtype=float)
    trials = d["session"]["trials"]

    # Clean pulls 1-2 (+X vs z0), 4-5 (+Y vs Load 3), 7-8 (-X with Fy->Fx typo fixed vs Load 6), 10-11 (T_mX_ccw vs Load 9)
    specs = [
        ("Load 1 (+X)", 0, z0, np.array([0.0, +0.105, 0.0, +8.780, 0.0, 0.0])),
        ("Load 2 (+X)", 1, z0, np.array([0.0, +0.105, 0.0, +8.780, 0.0, 0.0])),
        ("Load 4 (+Y)", 3, np.array(trials[2]["capture"]["mean"]), np.array([-0.105, 0.0, 0.0, 0.0, +8.780, 0.0])),
        ("Load 5 (+Y)", 4, np.array(trials[2]["capture"]["mean"]), np.array([-0.105, 0.0, 0.0, 0.0, +8.780, 0.0])),
        ("Load 7 (-X, typo-fixed)", 6, np.array(trials[5]["capture"]["mean"]), np.array([0.0, -0.105, 0.0, -8.780, 0.0, 0.0])),
        ("Load 8 (-X, typo-fixed)", 7, np.array(trials[5]["capture"]["mean"]), np.array([0.0, -0.105, 0.0, -8.780, 0.0, 0.0])),
        ("Load 10 (T_mX_ccw)", 9, np.array(trials[8]["capture"]["mean"]), np.array([+0.105, 0.0, +0.702, 0.0, -8.780, 0.0])),
        ("Load 11 (T_mX_ccw)", 10, np.array(trials[8]["capture"]["mean"]), np.array([+0.105, 0.0, +0.702, 0.0, -8.780, 0.0])),
    ]
    W_t, W_a3, W_r1 = [], [], []
    clamp_shifts = {}
    for z_idx in [2, 5, 8]:
        if z_idx < len(trials):
            sh = C_a3 @ (np.array(trials[z_idx]["capture"]["mean"]) - z0)
            clamp_shifts[trials[z_idx]["label"]] = np.round(sh, 4).tolist()
    for _lbl, idx, zref, wt in specs:
        x = np.array(trials[idx]["capture"]["mean"], dtype=float) - zref
        W_t.append(wt)
        W_a3.append(C_a3 @ x)
        W_r1.append(C_m2_SI @ (-x / k_dw))
    W_t, W_a3, W_r1 = np.array(W_t), np.array(W_a3), np.array(W_r1)
    a3_pct, a3_ax = scaled_rms(W_a3, W_t)
    r1_pct, r1_ax = scaled_rms(W_r1, W_t)
    return {
        "file": str(path.relative_to(ROOT)),
        "note": "Loads 7-8 entered -8.78 in Fy instead of Fx (My=-0.105 confirmed -X); local pre-pull zeros subtract Base C-clamp shift.",
        "n_clean_pulls": len(specs),
        "base_reclamp_zero_shifts_a3": clamp_shifts,
        "frozen_a3_rms_pct": round(a3_pct, 4),
        "frozen_a3_per_axis_rms": np.round(a3_ax, 5).tolist(),
        "route1_rms_pct": round(r1_pct, 4),
        "route1_per_axis_rms": np.round(r1_ax, 5).tolist(),
    }


def analyze_a6_c0_loop(path: Path, C_a3: np.ndarray, C_m2_SI: np.ndarray, k_dw: float) -> dict[str, Any]:
    with open(path) as f:
        d = json.load(f)
    z = np.array(d["session"]["zero"]["mean"], dtype=float)
    trials = d["session"]["trials"]
    # True 5-step C0 loop with 2x 486.1 g weights (0 -> 486.1 -> 972.2 -> 486.1 -> 0 g)
    f1 = -0.4861 * G_STD
    f2 = -0.9722 * G_STD
    W_true = np.array([
        [0, 0, 0, 0, 0, 0.0],
        [0, 0, 0, 0, 0, f1],
        [0, 0, 0, 0, 0, f2],
        [0, 0, 0, 0, 0, f1],
        [0, 0, 0, 0, 0, 0.0],
    ])
    X = np.array([np.array(t["capture"]["mean"], dtype=float) - z for t in trials[:5]])
    span = abs(f2)
    out: dict[str, Any] = {
        "file": str(path.relative_to(ROOT)),
        "note": "Entered wrench had -4.767/-9.534 in Fy instead of Fz; scored against exact 2x486.1 g C0 Fz targets.",
        "span_N": round(span, 5),
    }
    for key, Wp in [("frozen_a3", X @ C_a3.T), ("route1_m2_fem", (-X / k_dw) @ C_m2_SI.T)]:
        fz_t, fz_m = W_true[:, 5], Wp[:, 5]
        slope, intercept = np.polyfit(fz_t, fz_m, 1)
        resid = fz_m - (slope * fz_t + intercept)
        nonlin_mN = float(np.max(np.abs(resid)) * 1000.0)
        hyst_mN = float(abs(fz_m[1] - fz_m[3]) * 1000.0)
        zr_mN = float((fz_m[4] - fz_m[0]) * 1000.0)
        nz = np.array([False, True, True, True, False])
        rms6, ax_rms = scaled_rms(Wp[nz], W_true[nz])
        out[key] = {
            "fz_measured_N": [round(float(v), 5) for v in fz_m],
            "slope": round(float(slope), 6),
            "scale_err_pct": round(float((slope - 1.0) * 100.0), 4),
            "nonlinearity_mN": round(nonlin_mN, 3),
            "nonlinearity_pct_span": round(nonlin_mN / (span * 1000.0) * 100.0, 5),
            "hysteresis_mN": round(hyst_mN, 3),
            "hysteresis_pct_span": round(hyst_mN / (span * 1000.0) * 100.0, 5),
            "zero_return_mN": round(zr_mN, 3),
            "zero_return_pct_span": round(abs(zr_mN) / (span * 1000.0) * 100.0, 5),
            "loaded_6axis_rms_pct": round(rms6, 4),
            "loaded_per_axis_rms": np.round(ax_rms, 5).tolist(),
        }
    return out


def load_clean_raw_steps(csv_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Read fixture_bench_raw.csv and discard stale USB-FIFO frames preceding any seq gap."""
    grouped: dict[str, list[tuple[int, float, list[float]]]] = defaultdict(list)
    neg1 = 0
    n_rows = 0
    read_us = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            n_rows += 1
            sid = row["step_id"]
            seq = int(row["seq"])
            ru = float(row["read_us"])
            vals = [float(row[c]) for c in CH_NAMES]
            neg1 += sum(1 for v in vals if v == -1)
            read_us.append(ru)
            grouped[sid].append((seq, ru, vals))

    clean: dict[str, dict[str, Any]] = {}
    total_trimmed = 0
    for sid, rows in grouped.items():
        # Find the LAST contiguous sequence jump (> 5 frames) caused by stale USB-UART FIFO
        cut = 0
        for i in range(1, len(rows)):
            if rows[i][0] - rows[i - 1][0] > 5:
                cut = i
        # Also trim 2 extra settle frames after the jump if a cut occurred
        if cut > 0:
            cut = min(cut + 2, len(rows) - 10)
            total_trimmed += cut
        arr = np.array([r[2] for r in rows[cut:]], dtype=float)
        clean[sid] = {
            "mean": arr.mean(axis=0),
            "sd": arr.std(axis=0),
            "n_clean": len(arr),
            "n_trimmed": cut,
        }
    ru_arr = np.array(read_us) if read_us else np.array([0.0])
    stats = {
        "total_frames": n_rows,
        "raw_neg1": neg1,
        "stale_fifo_frames_trimmed": total_trimmed,
        "read_us_median": float(np.median(ru_arr)),
        "read_us_max": float(np.max(ru_arr)),
    }
    return clean, stats


def analyze_fixture_bench(
    json_path: Path, csv_path: Path | None, C_a3: np.ndarray, C_m2_SI: np.ndarray, k_dw: float
) -> dict[str, Any]:
    with open(json_path) as f:
        d = json.load(f)
    trials = d["session"]["trials"]

    # Prefer cleaned post-FIFO-drain raw frames from CSV when available!
    clean_steps: dict[str, dict[str, Any]] = {}
    raw_stats = None
    if csv_path and csv_path.exists():
        clean_steps, raw_stats = load_clean_raw_steps(csv_path)

    first_id = trials[0]["label"]
    z0 = clean_steps[first_id]["mean"] if first_id in clean_steps else np.array(d["session"]["zero"]["mean"], dtype=float)

    # Walk trials using each arm's local empty-cradle zero
    cur_z = z0.copy()
    by_id: dict[str, dict[str, Any]] = {}
    loaded_recs = []
    for t in trials:
        sid = t["label"]
        mu = clean_steps[sid]["mean"] if sid in clean_steps else np.array(t["capture"]["mean"], dtype=float)
        sd_cnt = clean_steps[sid]["sd"] if sid in clean_steps else np.array(t["capture"]["sd"], dtype=float)
        wt = np.array(t["wrench"], dtype=float)
        fx = t.get("fixture") or {}
        if fx.get("is_local_zero"):
            cur_z = mu.copy()
        dx = mu - cur_z
        wp_a3 = C_a3 @ dx
        wp_r1 = C_m2_SI @ (-dx / k_dw)
        nt = float(np.linalg.norm(wt * S_SCALE))
        ea3 = float(np.linalg.norm((wp_a3 - wt) * S_SCALE) / nt * 100.0) if nt > 0.1 else None
        er1 = float(np.linalg.norm((wp_r1 - wt) * S_SCALE) / nt * 100.0) if nt > 0.1 else None
        rec = {
            "id": sid,
            "arm": fx.get("arm"),
            "group": fx.get("group"),
            "n_weights": fx.get("n_weights"),
            "is_local_zero": bool(fx.get("is_local_zero")),
            "sd_mean_cnt": round(float(np.mean(sd_cnt)), 1),
            "n_clean": int(clean_steps[sid]["n_clean"]) if sid in clean_steps else int(t["capture"]["samples"]),
            "wt": wt,
            "wp_a3": wp_a3,
            "wp_r1": wp_r1,
            "err_a3_pct": round(ea3, 3) if ea3 is not None else None,
            "err_r1_pct": round(er1, 3) if er1 is not None else None,
        }
        by_id[sid] = rec
        if not rec["is_local_zero"] and nt > 0.1:
            loaded_recs.append(rec)

    Wt = np.array([r["wt"] for r in loaded_recs])
    Wa3 = np.array([r["wp_a3"] for r in loaded_recs])
    Wr1 = np.array([r["wp_r1"] for r in loaded_recs])
    a3_pct, a3_ax = scaled_rms(Wa3, Wt)
    r1_pct, r1_ax = scaled_rms(Wr1, Wt)

    # C0 5-step loop (if present!)
    c0_ids = ["C0_0_up", "C0_1w_up", "C0_2w_peak", "C0_1w_dn", "C0_0_dn"]
    c0_loop: dict[str, Any] = {}
    if all(i in by_id for i in c0_ids):
        for model_key, field in [("frozen_a3", "wp_a3"), ("route1_m2_fem", "wp_r1")]:
            t_vals = np.array([by_id[i]["wt"][5] for i in c0_ids])
            m_vals = np.array([by_id[i][field][5] for i in c0_ids])
            span = abs(t_vals[2])
            slope, intercept = np.polyfit(t_vals, m_vals, 1)
            resid = m_vals - (slope * t_vals + intercept)
            nonlin = float(np.max(np.abs(resid)) * 1e3)
            hyst = float(abs(m_vals[1] - m_vals[3]) * 1e3)
            zr = float((m_vals[4] - m_vals[0]) * 1e3)
            c0_loop[model_key] = {
                "values_N": [round(float(v), 5) for v in m_vals],
                "slope": round(float(slope), 6),
                "nonlinearity_mN": round(nonlin, 3),
                "nonlinearity_pct_span": round(nonlin / (span * 1e3) * 100.0, 4),
                "hysteresis_mN": round(hyst, 3),
                "hysteresis_pct_span": round(hyst / (span * 1e3) * 100.0, 4),
                "zero_return_mN": round(zr, 3),
                "zero_return_pct_span": round(abs(zr) / (span * 1e3) * 100.0, 4),
            }

    # +X offset 5-step linearity, hysteresis, and zero-return (both Fz and My!)
    px_ids = ["pX_0_up", "pX_1w_up", "pX_2w_peak", "pX_1w_dn", "pX_0_dn"]
    px_loop: dict[str, Any] = {}
    if all(i in by_id for i in px_ids):
        for model_key, field in [("frozen_a3", "wp_a3"), ("route1_m2_fem", "wp_r1")]:
            px_loop[model_key] = {}
            for ax_name, col, unit, scale_unit in [("Fz", 5, "mN", 1e3), ("My", 1, "mNm", 1e3)]:
                t_vals = np.array([by_id[i]["wt"][col] for i in px_ids])
                m_vals = np.array([by_id[i][field][col] for i in px_ids])
                span = abs(t_vals[2])
                slope, intercept = np.polyfit(t_vals, m_vals, 1)
                resid = m_vals - (slope * t_vals + intercept)
                nonlin = float(np.max(np.abs(resid)) * scale_unit)
                hyst = float(abs(m_vals[1] - m_vals[3]) * scale_unit)
                zr = float((m_vals[4] - m_vals[0]) * scale_unit)
                px_loop[model_key][ax_name] = {
                    "values": [round(float(v), 5) for v in m_vals],
                    "slope": round(float(slope), 5),
                    "nonlinearity": round(nonlin, 3),
                    "nonlinearity_pct_span": round(nonlin / (span * scale_unit) * 100.0, 4),
                    "hysteresis": round(hyst, 3),
                    "hysteresis_pct_span": round(hyst / (span * scale_unit) * 100.0, 4),
                    "zero_return": round(zr, 3),
                    "zero_return_pct_span": round(abs(zr) / (span * scale_unit) * 100.0, 4),
                    "unit": unit,
                }

    # Repeatability on +X 2w (pX_2w_peak + pX_2w_rep1..3)
    rep_ids = [i for i in ["pX_2w_peak", "pX_2w_rep1", "pX_2w_rep2", "pX_2w_rep3"] if i in by_id]
    rep_stats: dict[str, Any] = {"ids": rep_ids}
    if len(rep_ids) >= 2:
        for model_key, field in [("frozen_a3", "wp_a3"), ("route1_m2_fem", "wp_r1")]:
            M = np.array([by_id[i][field] for i in rep_ids])
            sd = np.std(M, axis=0, ddof=1)
            rep_stats[model_key] = {
                "sd_My_mNm": round(float(sd[1] * 1e3), 3),
                "sd_My_pct": round(float(sd[1] / abs(by_id[rep_ids[0]]["wt"][1]) * 100.0), 4),
                "sd_Fz_mN": round(float(sd[5] * 1e3), 3),
                "sd_Fz_pct": round(float(sd[5] / abs(by_id[rep_ids[0]]["wt"][5]) * 100.0), 4),
                "all_My_Nm": [round(float(v), 5) for v in M[:, 1]],
                "all_Fz_N": [round(float(v), 5) for v in M[:, 5]],
            }

    # Opposing arm spans (2w on +X, -X, +Y, -Y) under both a3 and Route-1 FEM
    spans: dict[str, Any] = {}
    if all(i in by_id for i in ["pX_2w_peak", "mX_2w", "pY_2w", "mY_2w"]):
        for model_key, field in [("frozen_a3", "wp_a3"), ("route1_m2_fem", "wp_r1")]:
            cops = {}
            for tag, sid in [("+X", "pX_2w_peak"), ("-X", "mX_2w"), ("+Y", "pY_2w"), ("-Y", "mY_2w")]:
                w = by_id[sid][field]
                cops[tag] = [round(float((-w[1] / w[5]) * 1000.0), 2), round(float((w[0] / w[5]) * 1000.0), 2)]
            rx = (cops["+X"][0] - cops["-X"][0]) / (2.0 * 68.0)
            ry = (cops["+Y"][1] - cops["-Y"][1]) / (2.0 * 68.0)
            spans[model_key] = {"cops_2w_mm": cops, "span_ratio_X": round(rx, 4), "span_ratio_Y": round(ry, 4)}

    per_step = [
        {
            "id": r["id"],
            "arm": r["arm"],
            "n_weights": r["n_weights"],
            "n_clean": r["n_clean"],
            "sd_mean_cnt": r["sd_mean_cnt"],
            "wt": np.round(r["wt"], 4).tolist(),
            "wp_a3": np.round(r["wp_a3"], 4).tolist(),
            "wp_r1": np.round(r["wp_r1"], 4).tolist(),
            "err_a3_pct": r["err_a3_pct"],
            "err_r1_pct": r["err_r1_pct"],
        }
        for r in loaded_recs
    ]
    return {
        "file": str(json_path.relative_to(ROOT)),
        "raw_audit": raw_stats,
        "n_trials_total": len(trials),
        "n_loaded": len(loaded_recs),
        "frozen_a3_rms_pct": round(a3_pct, 4),
        "frozen_a3_per_axis_rms": np.round(a3_ax, 5).tolist(),
        "route1_rms_pct": round(r1_pct, 4),
        "route1_per_axis_rms": np.round(r1_ax, 5).tolist(),
        "C0_loop": c0_loop,
        "pX_offset_loop": px_loop,
        "pX_repeatability_2w": rep_stats,
        "opposing_spans_2w": spans,
        "per_step_loaded": per_step,
    }


def _decode_pre_mask(counts: list[int], polarity_mask: int) -> list[int]:
    return [(-1 - v) if (polarity_mask & (1 << i)) else v for i, v in enumerate(counts)]


def _resolve_v2_block_zero(
    all_attempts: list[dict[str, Any]],
    block_id: str,
    capture_mid_ms: float | None,
    policy: str,
    boot_epoch: int | None = None,
) -> np.ndarray | None:
    def _same_ep(a: dict[str, Any]) -> bool:
        return boot_epoch is None or int(a.get("bootEpoch", 0)) == boot_epoch

    def _causal_ok(a: dict[str, Any]) -> bool:
        return capture_mid_ms is None or float(a.get("deviceMidMs", 0.0)) <= capture_mid_ms

    blk_acc = [a for a in all_attempts if a.get("accepted") and a.get("blockId") == block_id]
    post = [a for a in blk_acc if a.get("kind") == "zero_post" and _same_ep(a)] or [
        a for a in blk_acc if a.get("kind") == "zero_post"
    ]

    if policy == "causal":
        cands = [a for a in blk_acc if a.get("kind") == "zero_pre" and _same_ep(a) and _causal_ok(a)]
        if cands:
            return np.array(cands[-1]["capture"]["mean"], dtype=float)
        sup_cands = [
            a for a in all_attempts
            if a.get("blockId") == block_id
            and a.get("kind") == "zero_pre"
            and _same_ep(a)
            and _causal_ok(a)
            and all("Superseded" in str(r) for r in (a.get("rejectReasons") or ["other"]))
        ]
        if sup_cands:
            return np.array(sup_cands[-1]["capture"]["mean"], dtype=float)
        any_prev = [
            a for a in all_attempts
            if a.get("accepted")
            and str(a.get("kind", "")).startswith("zero_")
            and _same_ep(a)
            and _causal_ok(a)
        ]
        if any_prev:
            any_prev.sort(key=lambda x: float(x.get("deviceMidMs", 0.0)))
            return np.array(any_prev[-1]["capture"]["mean"], dtype=float)
        return None

    pre = [a for a in blk_acc if a.get("kind") == "zero_pre"]
    if not pre:
        return None
    z_pre = np.array(pre[-1]["capture"]["mean"], dtype=float)
    if not post:
        return z_pre
    if int(pre[-1].get("bootEpoch", 0)) != int(post[-1].get("bootEpoch", 0)):
        return z_pre
    z_post = np.array(post[-1]["capture"]["mean"], dtype=float)
    t0 = float(pre[-1].get("deviceMidMs", 0.0))
    t1 = float(post[-1].get("deviceMidMs", 0.0))
    cm = float(capture_mid_ms) if capture_mid_ms is not None else t0
    alpha = float(np.clip((cm - t0) / (t1 - t0), 0.0, 1.0)) if t1 > t0 else 0.0
    return (1.0 - alpha) * z_pre + alpha * z_post


def _reversal_metric(w_plus: np.ndarray, w_minus: np.ndarray) -> dict[str, float]:
    scale = np.array([1.0 / L_STAR, 1.0 / L_STAR, 1.0 / L_STAR, 1.0, 1.0, 1.0])
    a_p = w_plus * scale
    a_m = w_minus * scale
    n_p = float(np.linalg.norm(a_p))
    n_m = float(np.linalg.norm(a_m))
    if n_p <= 1e-12 or n_m <= 1e-12:
        return {"angle_deg": float("nan"), "closure": float("nan")}
    cos_v = float(np.clip(-np.dot(a_p, a_m) / (n_p * n_m), -1.0, 1.0))
    ang = float(np.degrees(np.arccos(cos_v)))
    closure = float(2.0 * np.linalg.norm(a_p + a_m) / (n_p + n_m))
    return {"angle_deg": round(ang, 3), "closure": round(closure, 4)}


def analyze_guided_v2_session(
    session_path: Path, raw_csv_path: Path | None, C_m2_SI: np.ndarray, H_m2: np.ndarray
) -> dict[str, Any]:
    """Single-authority Python analysis for belki-t-guided-bench-v2 JSON + raw CSV exports.
    Evaluates Route 1a (single k), Route 1b (per-beam K), and Route 2 (6x6 C_fit) on
    identical holdouts under both causal (z_pre) and bracketed (z(t)) zero policies.
    """
    with open(session_path) as f:
        sess = json.load(f)
    if sess.get("schema") != "belki-t-guided-bench-v2":
        raise ValueError(f"Unsupported session schema: {sess.get('schema')!r}")

    polarity_mask = int(sess.get("firmwarePolarityMask", 0))
    cfg = sess.get("config", {})
    attempts = sess.get("attempts", [])
    accepted = [a for a in attempts if a.get("accepted")]
    rejected = [a for a in attempts if not a.get("accepted")]

    # 1. Raw CSV verification (if provided)
    raw_audit = None
    if raw_csv_path and raw_csv_path.exists():
        by_att: dict[str, list[tuple[int, int, list[int]]]] = {}
        total_frames = 0
        pre_neg1 = 0
        seq_gaps = 0
        read_us_all: list[int] = []
        with open(raw_csv_path, newline="") as f:
            for row in csv.DictReader(f):
                total_frames += 1
                aid = row["attempt_id"]
                seq = int(row["seq"])
                ru = int(row["read_us"])
                pm = int(row.get("polarity_mask", polarity_mask))
                cnts = [int(row[c]) for c in ("T1_1", "T1_2", "T1_3", "T2_1", "T2_2", "T2_3")]
                pre = _decode_pre_mask(cnts, pm)
                pre_neg1 += sum(1 for v in pre if v == -1)
                read_us_all.append(ru)
                by_att.setdefault(aid, []).append((seq, ru, cnts))
        max_mean_diff = 0.0
        for a in accepted:
            rows = by_att.get(a["attemptId"], [])
            for k in range(1, len(rows)):
                if ((rows[k][0] - rows[k - 1][0]) & 0xFFFFFFFF) != 1:
                    seq_gaps += 1
            if rows and a.get("capture", {}).get("mean"):
                csv_mean = np.mean([r[2] for r in rows], axis=0)
                diff = float(np.max(np.abs(csv_mean - np.array(a["capture"]["mean"], dtype=float))))
                max_mean_diff = max(max_mean_diff, diff)
        raw_audit = {
            "file": str(raw_csv_path),
            "total_frames": total_frames,
            "pre_mask_neg1_glitches": pre_neg1,
            "accepted_attempt_seq_gaps": seq_gaps,
            "read_us_median": round(float(np.median(read_us_all)), 1) if read_us_all else None,
            "read_us_max": int(max(read_us_all)) if read_us_all else None,
            "max_json_vs_csv_mean_diff_cnt": round(max_mean_diff, 6),
        }

    # 2. Phase 0: Per-beam pre-calibration (Route 1b)
    ch_names = ["T1_1", "T1_2", "T1_3", "T2_1", "T2_2", "T2_3"]
    beam_gains: list[float] = []
    beam_signs: list[int] = []
    beam_details: list[dict[str, Any]] = []
    for ch, name in enumerate(ch_names):
        bid = f"P0_{name}"
        loads = [a for a in accepted if a.get("blockId") == bid and a.get("kind") == "beam_load"]
        t_first = float(loads[0].get("deviceMidMs", 0.0)) if loads else None
        ep_first = int(loads[0].get("bootEpoch", 0)) if loads else None
        z_pre = _resolve_v2_block_zero(attempts, bid, t_first, "causal", ep_first)
        z_post_rows = [a for a in accepted if a.get("blockId") == bid and a.get("kind") == "zero_post"]
        if z_pre is None or not loads:
            beam_details.append({"channel": ch, "name": name, "ready": False})
            continue
        dy = np.array([a["capture"]["mean"][ch] - z_pre[ch] for a in loads], dtype=float)
        fs = np.array([a["referenceForceN"] for a in loads], dtype=float)
        signed_k = float(np.dot(dy, fs) / np.dot(fs, fs))
        raw_sgn = 1 if signed_k >= 0 else -1
        k_abs = abs(signed_k)
        beam_gains.append(k_abs)
        beam_signs.append(raw_sgn)
        peak_y = float(np.max(np.abs(dy)))
        up1 = [a for a in loads if a.get("branch") == "up"]
        dn1 = [a for a in loads if a.get("branch") == "down"]
        hyst_pct = (abs(up1[0]["capture"]["mean"][ch] - dn1[0]["capture"]["mean"][ch]) / peak_y * 100.0) if (up1 and dn1 and peak_y > 0) else None
        zr_pct = (abs(z_post_rows[-1]["capture"]["mean"][ch] - z_pre[ch]) / peak_y * 100.0) if (z_post_rows and peak_y > 0) else None
        beam_details.append({
            "channel": ch, "name": name, "ready": True,
            "gain_cnt_per_N": round(k_abs, 2), "raw_sign": raw_sgn,
            "hysteresis_pct_span": round(hyst_pct, 4) if hyst_pct is not None else None,
            "zero_return_pct_span": round(zr_pct, 4) if zr_pct is not None else None,
        })

    r1b_ready = len(beam_gains) == 6
    default_signs = np.array(cfg.get("defaultSigns", [-1, -1, -1, -1, -1, -1]), dtype=float)
    if r1b_ready:
        maj = 1 if sum(beam_signs) >= 0 else -1
        signs = np.array([default_signs[i] if beam_signs[i] == maj else -default_signs[i] for i in range(6)], dtype=float)
    else:
        signs = default_signs

    # 3. Evaluate BOTH zero policies ('causal' primary, 'bracketed' secondary) identically
    policy_reports: dict[str, Any] = {}
    for policy in ("causal", "bracketed"):
        # Dedicated Route-1a scalar gain k_DW from Block 1.0 (strictly excluded from holdouts!)
        kcal_rows = [a for a in accepted if a.get("role") == "route1a_gain" and a.get("kind") == "dw_load"]
        k_r1a = None
        if kcal_rows:
            a_k = kcal_rows[-1]
            z_k = _resolve_v2_block_zero(
                attempts, a_k["blockId"], float(a_k.get("deviceMidMs", 0.0)), policy, int(a_k.get("bootEpoch", 0))
            )
            if z_k is not None:
                dx = np.array(a_k["capture"]["mean"], dtype=float) - z_k
                w_unit = C_m2_SI @ (signs * dx)
                k_r1a = float(abs(w_unit[5] / a_k["wrench"][5]))

        C_r1a = (C_m2_SI * (signs / k_r1a)[None, :]) if k_r1a else None
        C_r1b = (C_m2_SI * (signs / np.array(beam_gains))[None, :]) if r1b_ready else None

        # Fit Route 2 (6x6 C_fit) strictly on Phase 2 role == 'fit' trials
        fit_rows = [a for a in accepted if a.get("phase") == 2 and a.get("role") == "fit" and a.get("kind") == "sf50_push"]
        X_fit_list, W_fit_list, st_fit_list = [], [], []
        for a in fit_rows:
            z = _resolve_v2_block_zero(
                attempts, a["blockId"], float(a.get("deviceMidMs", 0.0)), policy, int(a.get("bootEpoch", 0))
            )
            if z is None or not a.get("wrench"):
                continue
            X_fit_list.append(np.array(a["capture"]["mean"], dtype=float) - z)
            W_fit_list.append(np.array(a["wrench"], dtype=float))
            st_fit_list.append(a.get("stationId", a["stepId"]))

        C_r2 = None
        fit_diag: dict[str, Any] = {"n_fit_trials": len(X_fit_list)}
        if len(X_fit_list) >= 6:
            X_fit = np.array(X_fit_list)
            W_fit = np.array(W_fit_list)
            rank_X = int(np.linalg.matrix_rank(X_fit))
            rank_W = int(np.linalg.matrix_rank(W_fit @ D_L))
            fit_diag["rank_X"] = rank_X
            fit_diag["rank_W_DL"] = rank_W
            if rank_X == 6 and rank_W == 6:
                C_r2 = fit_C(X_fit, W_fit)
                fit_diag["cond_W_DL"] = round(float(np.linalg.cond(W_fit @ D_L)), 3)
                fit_diag["cond_DL_C"] = round(float(np.linalg.cond(D_L @ C_r2)), 3)

                # Grouped station LOO checking BOTH X and W*D_L rank, reporting excluded folds explicitly!
                stations = sorted(set(st_fit_list))
                loo_preds, loo_trues, excluded_folds = [], [], []
                for st in stations:
                    tr = np.array([s != st for s in st_fit_list])
                    te = ~tr
                    if np.linalg.matrix_rank(X_fit[tr]) < 6 or np.linalg.matrix_rank(W_fit[tr] @ D_L) < 6:
                        excluded_folds.append(st)
                        continue
                    C_fold = fit_C(X_fit[tr], W_fit[tr])
                    loo_preds.append(X_fit[te] @ C_fold.T)
                    loo_trues.append(W_fit[te])
                if loo_preds:
                    loo_pct, loo_ax = scaled_rms(np.vstack(loo_preds), np.vstack(loo_trues))
                    fit_diag["grouped_loo_rms_pct"] = round(loo_pct, 4)
                    fit_diag["grouped_loo_per_axis_rms"] = np.round(loo_ax, 5).tolist()
                fit_diag["grouped_loo_excluded_folds"] = excluded_folds

        def _score_subset(rows: list[dict[str, Any]], C_mat: np.ndarray | None) -> dict[str, Any] | None:
            if C_mat is None or not rows:
                return None
            preds, trues = [], []
            for a in rows:
                z = _resolve_v2_block_zero(
                attempts, a["blockId"], float(a.get("deviceMidMs", 0.0)), policy, int(a.get("bootEpoch", 0))
            )
                if z is None or not a.get("wrench"):
                    continue
                dx = np.array(a["capture"]["mean"], dtype=float) - z
                preds.append(C_mat @ dx)
                trues.append(np.array(a["wrench"], dtype=float))
            if not preds:
                return None
            pct, ax = scaled_rms(np.array(preds), np.array(trues))
            return {"n": len(preds), "rms_pct": round(pct, 4), "per_axis_rms": np.round(ax, 5).tolist()}

        flush_ab = [a for a in accepted if a.get("phase") == 1 and a.get("role") == "flush_ab" and a.get("kind") == "dw_load"]
        dw_holdout = [a for a in accepted if a.get("phase") == 1 and a.get("role") == "dw_holdout" and a.get("kind") == "dw_load"]
        diag_holdout = [a for a in accepted if a.get("phase") == 2 and a.get("role") == "check" and a.get("kind") == "sf50_push"]

        def _dw_ab_summary(rows, C_mat):
            if C_mat is None or not rows:
                return None
            preds, trues = [], []
            for a in rows:
                z = _resolve_v2_block_zero(
                attempts, a["blockId"], float(a.get("deviceMidMs", 0.0)), policy, int(a.get("bootEpoch", 0))
            )
                if z is None or a.get("wrench") is None:
                    continue
                preds.append(C_mat @ (np.array(a["capture"]["mean"], dtype=float) - z))
                trues.append(np.array(a["wrench"], dtype=float))
            if not preds:
                return None
            P, T = np.array(preds), np.array(trues)
            pct, _ = scaled_rms(P, T)
            fz_den = float(np.sum(T[:, 5] ** 2))
            gain_fz = float(np.sum(P[:, 5] * T[:, 5]) / fz_den) if fz_den > 1e-9 else None
            gain_mx = gain_my = twist_deg = None
            Mt = T[:, :2]
            if np.linalg.cond(Mt.T @ Mt) < 1e8 and len(P) >= 2:
                A, _, _, _ = np.linalg.lstsq(Mt, P[:, :2], rcond=None)  # Mt @ A ≈ P[:, :2] => A.T maps truth -> pred
                At = A.T
                gain_mx, gain_my = float(At[0, 0]), float(At[1, 1])
                twist_deg = float(np.degrees(np.arctan2(At[1, 0] - At[0, 1], At[0, 0] + At[1, 1])))
            return {
                "n": len(preds),
                "rms_pct": round(pct, 4),
                "gain_mx": round(gain_mx, 4) if gain_mx is not None else None,
                "gain_my": round(gain_my, 4) if gain_my is not None else None,
                "gain_fz": round(gain_fz, 4) if gain_fz is not None else None,
                "twist_deg": round(twist_deg, 2) if twist_deg is not None else None,
            }

        ab_C = C_r1b if C_r1b is not None else C_r1a
        flush_sum = _dw_ab_summary(flush_ab, ab_C)
        spaced_sum = _dw_ab_summary(dw_holdout, ab_C)
        flush_vs_spaced = {
            "flush": flush_sum,
            "spaced": spaced_sum,
            "delta_mx_pp": round((spaced_sum["gain_mx"] - flush_sum["gain_mx"]) * 100.0, 2)
            if (flush_sum and spaced_sum and flush_sum["gain_mx"] is not None and spaced_sum["gain_mx"] is not None) else None,
            "delta_my_pp": round((spaced_sum["gain_my"] - flush_sum["gain_my"]) * 100.0, 2)
            if (flush_sum and spaced_sum and flush_sum["gain_my"] is not None and spaced_sum["gain_my"] is not None) else None,
        }

        # Opposed-pair reversal diagnostics (true 6-vector opposite pairs only!)
        eval_C = C_r2 if C_r2 is not None else (C_r1b if C_r1b is not None else C_r1a)
        reversals = []
        if eval_C is not None:
            for id_a, id_b in [
                ("R_pX_in", "R_mX_in"), ("R_pY_in", "R_mY_in"),
                ("T_pX_ccw", "T_pX_cw"), ("T_mX_ccw", "T_mX_cw"),
                ("T_pY_ccw", "T_pY_cw"), ("T_mY_ccw", "T_mY_cw"),
            ]:
                ra = [a for a in fit_rows if a.get("stationId") == id_a]
                rb = [a for a in fit_rows if a.get("stationId") == id_b]
                if not ra or not rb:
                    continue
                def _mean_unit(rs):
                    us = []
                    for a in rs:
                        z = _resolve_v2_block_zero(
                attempts, a["blockId"], float(a.get("deviceMidMs", 0.0)), policy, int(a.get("bootEpoch", 0))
            )
                        if z is not None and a.get("referenceForceN", 0) > 0:
                            us.append((eval_C @ (np.array(a["capture"]["mean"], dtype=float) - z)) / float(a["referenceForceN"]))
                    return np.mean(us, axis=0) if us else None
                ua, ub = _mean_unit(ra), _mean_unit(rb)
                if ua is not None and ub is not None:
                    reversals.append({"pair": f"{id_a} vs {id_b}", **_reversal_metric(ua, ub)})

        # Structural deconvolution G_struct = H_m2^-1 * K_beam^-1 * H_exp (when both Phase 0 and Route 2 exist!)
        g_struct = None
        if r1b_ready and C_r2 is not None:
            # Since W = C_r2 * dx and Route 1b predicts W_r1b = C_r1b * dx, G_struct = D_L @ C_r2 @ inv(C_r1b) @ D_L^-1
            # Or equivalently in scaled wrench coordinates: W_true = G_struct * W_r1b
            G_mat = D_L @ C_r2 @ np.linalg.inv(C_r1b) @ D_L_INV
            g_struct = {
                "diag_true_over_r1b": np.round(np.diag(G_mat), 4).tolist(),
                "matrix_scaled": np.round(G_mat, 4).tolist(),
            }

        policy_reports[policy] = {
            "k_route1a_cnt_per_N": round(k_r1a, 2) if k_r1a else None,
            "route2_fit_diagnostics": fit_diag,
            "flush_vs_spaced_ab": flush_vs_spaced,
            "scores": {
                "flush_ab": {
                    "route1a": _score_subset(flush_ab, C_r1a),
                    "route1b": _score_subset(flush_ab, C_r1b),
                    "route2": _score_subset(flush_ab, C_r2),
                },
                "dw_holdout": {
                    "route1a": _score_subset(dw_holdout, C_r1a),
                    "route1b": _score_subset(dw_holdout, C_r1b),
                    "route2": _score_subset(dw_holdout, C_r2),
                },
                "unguided_diagonal_holdout": {
                    "route1a": _score_subset(diag_holdout, C_r1a),
                    "route1b": _score_subset(diag_holdout, C_r1b),
                    "route2": _score_subset(diag_holdout, C_r2),
                },
                "spider_cardinal_fit": {
                    "route1a": _score_subset(fit_rows, C_r1a),
                    "route1b": _score_subset(fit_rows, C_r1b),
                    "route2": _score_subset(fit_rows, C_r2),
                },
            },
            "reversals": reversals,
            "structural_deconvolution_G": g_struct,
            "matrices": {
                "route1a": C_r1a.tolist() if C_r1a is not None else None,
                "route1b": C_r1b.tolist() if C_r1b is not None else None,
                "route2": C_r2.tolist() if C_r2 is not None else None,
            },
        }

    return {
        "schema": sess["schema"],
        "run_id": sess.get("runId"),
        "session_file": str(session_path),
        "firmware_polarity_mask": polarity_mask,
        "hardware_metadata": {
            "unit_id": cfg.get("unit_id"),
            "hours_since_assembly": cfg.get("hours_since_assembly"),
            "masses_g": cfg.get("masses_g"),
            "w1_g": cfg.get("w1_g"),
            "w2_g": cfg.get("w2_g"),
            "r_arm_mm": cfg.get("r_arm_mm"),
            "spider_spacer_mm": cfg.get("spider_spacer_mm", 0.0),
        },
        "attempt_counts": {"total": len(attempts), "accepted": len(accepted), "rejected": len(rejected)},
        "raw_csv_audit": raw_audit,
        "phase0_beam_precal": {
            "all_6_ready": r1b_ready,
            "gains_cnt_per_N": [round(g, 2) for g in beam_gains] if r1b_ready else None,
            "p2p_spread_pct": round((max(beam_gains) - min(beam_gains)) / float(np.mean(beam_gains)) * 100.0, 2) if r1b_ready else None,
            "beams": beam_details,
        },
        "policies": policy_reports,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproducible M2 bench analysis (Paper v1.3 + Guided v2 sessions).")
    ap.add_argument("--session", default=None, help="Path to belki-t-guided-bench-v2 JSON export (new single-session mode)")
    ap.add_argument("--raw", default=None, help="Optional paired raw 86 Hz CSV exported by guided-bench.html")
    ap.add_argument("--out", default=str(ROOT / "bench/data/m2_bench_summary.json"))
    args = ap.parse_args()

    with open(ROOT / "simulation/data/m2_midpoint_model.json") as f:
        m2_mod = json.load(f)
    H_m2 = np.array(m2_mod["models"]["pla_m2_mid"]["H"], dtype=float)
    H_2w = np.array(m2_mod["models"]["pla_2w15_mid"]["H"], dtype=float)
    C_m2_SI = D_L_INV @ np.linalg.inv(H_m2)
    C_2w_SI = D_L_INV @ np.linalg.inv(H_2w)

    if args.session:
        rep = analyze_guided_v2_session(
            Path(args.session), Path(args.raw) if args.raw else None, C_m2_SI, H_m2
        )
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rep, indent=2) + "\n")
        pc = rep["policies"]["causal"]
        print(f"=== GUIDED V2 SESSION REPORT ({rep['run_id']}) ===")
        print(f"Attempts: {rep['attempt_counts']['accepted']} accepted / {rep['attempt_counts']['total']} total")
        if rep["raw_csv_audit"]:
            ra = rep["raw_csv_audit"]
            print(f"Raw CSV: {ra['total_frames']} frames | pre-mask -1: {ra['pre_mask_neg1_glitches']} | seq gaps: {ra['accepted_attempt_seq_gaps']} | max JSON-CSV diff: {ra['max_json_vs_csv_mean_diff_cnt']}")
        if rep["phase0_beam_precal"]["all_6_ready"]:
            print(f"Phase 0 Beam Gains: {rep['phase0_beam_precal']['gains_cnt_per_N']} (p2p {rep['phase0_beam_precal']['p2p_spread_pct']}%)")
        for bname, bdict in pc["scores"].items():
            vals = {r: (f"{v['rms_pct']:.2f}%" if v else "--") for r, v in bdict.items()}
            print(f"  {bname:28s} [causal]: R1a={vals['route1a']}  R1b={vals['route1b']}  R2={vals['route2']}")
        print(f"Wrote: {out_path}")
        return 0

    raw_audit = audit_raw_csvs([
        ROOT / "bench/data/m2_spider_a2/raw_recordings",
        ROOT / "bench/data/m2_spider_a3/raw_recordings",
    ])
    pilot = analyze_spider_dataset(
        ROOT / "bench/data/pilot_dec04_2w15/pilot_2w15_fitted.json", C_2w_SI, H_2w
    )
    a2 = analyze_spider_dataset(
        ROOT / "bench/data/m2_spider_a2/m2_spider_a2.json", C_m2_SI, H_m2
    )
    a3 = analyze_spider_dataset(
        ROOT / "bench/data/m2_spider_a3/m2_spider_a3_frozen.json", C_m2_SI, H_m2
    )
    C_a3 = a3.pop("C_fit")
    pilot.pop("C_fit")
    a2.pop("C_fit")

    a4 = analyze_a4_deadweights(
        ROOT / "bench/data/m2_deadweight_a4/m2_deadweight_1367g.json", C_a3, C_m2_SI
    )
    k_dw = a4["k_deadweight_cnt_per_N"]
    a5 = analyze_a5_level_cord(
        ROOT / "bench/data/m2_level_cord_a5/m2_level_cord_895g.json", C_a3, C_m2_SI, k_dw
    )
    a6_step1 = analyze_a6_c0_loop(
        ROOT / "bench/data/m2_fixture_a6/m2_c0_loop_2x486g.json", C_a3, C_m2_SI, k_dw
    )

    fb_dirs = sorted((ROOT / "results/recordings").glob("fixture_bench_*"))
    if not fb_dirs and (ROOT / "bench/data/m2_fixture_a6/fixture_bench.json").is_file():
        fb_dirs = [ROOT / "bench/data/m2_fixture_a6"]
    fb_res = None
    if fb_dirs:
        latest_fb = fb_dirs[-1]
        fb_json = latest_fb / "fixture_bench.json"
        fb_csv = latest_fb / "fixture_bench_raw.csv"
        if fb_json.exists():
            fb_res = analyze_fixture_bench(fb_json, fb_csv, C_a3, C_m2_SI, k_dw)

    summary = {
        "raw_spider_csv_audit": {k: v for k, v in raw_audit.items() if k != "files"},
        "pilot_dec04_2w15": pilot,
        "m2_a2_spider": a2,
        "m2_a3_spider_frozen": a3,
        "m2_a4_deadweights_1367g": a4,
        "m2_a5_level_cord_895g": a5,
        "m2_a6_step1_c0_loop_2x486g": a6_step1,
        "m2_fixture_bench_arms": fb_res,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")

    print("=== REPRODUCIBLE M2 BENCH SUMMARY ===")
    print(f"Raw Spider CSVs ({raw_audit['n_files']} files): {raw_audit['total_bridge_frames']} frames | raw==-1: {raw_audit['total_raw_neg1']} | gaps: {raw_audit['total_seq_gaps']} | read_us med={raw_audit['read_us_median']:.0f} max={raw_audit['read_us_max']:.0f}")
    print(f"Dec 4 Pilot (2w/15%):  fit={pilot['fit_rms_pct']:.2f}%  LOO={pilot['loo_rms_pct']:.2f}%  R1={pilot['route1_rms_pct']:.2f}%  cond_C={pilot['cond_cal_DLC']:.2f}  noise={pilot['unloaded_noise_F_norm_mN']:.2f} mN")
    print(f"M2 a2 (25 st):         fit={a2['fit_rms_pct']:.2f}%  LOO={a2['loo_rms_pct']:.2f}%  chk={a2['check_validation']['rms_pct']:.2f}%  R1={a2['route1_rms_pct']:.2f}%  cond_C={a2['cond_cal_DLC']:.2f}")
    print(f"M2 a3 (frozen 25 st):  fit={a3['fit_rms_pct']:.2f}%  LOO={a3['loo_rms_pct']:.2f}%  chk={a3['check_validation']['rms_pct']:.2f}%  R1={a3['route1_rms_pct']:.2f}%  cond_C={a3['cond_cal_DLC']:.2f}  noise={a3['unloaded_noise_F_norm_mN']:.2f} mN")
    print(f"M2 a4 (1367g DW):      a3={a4['frozen_a3_rms_pct']:.2f}%  R1={a4['route1_rms_pct']:.2f}%  k_dw={k_dw:.1f}  spans={a4['route1_opposing_span_ratios_XY']}")
    print(f"M2 a5 (895g cord):     a3={a5['frozen_a3_rms_pct']:.2f}%  R1={a5['route1_rms_pct']:.2f}%  Fz_rms(a3/R1)={a5['frozen_a3_per_axis_rms'][5]:.3f}/{a5['route1_per_axis_rms'][5]:.3f} N")
    s1_a3 = a6_step1["frozen_a3"]
    s1_r1 = a6_step1["route1_m2_fem"]
    print(f"M2 a6 Step 1 (C0 2x486g): nonlin={s1_r1['nonlinearity_mN']:.2f} mN ({s1_r1['nonlinearity_pct_span']:.4f}%) | hyst={s1_r1['hysteresis_mN']:.2f} mN ({s1_r1['hysteresis_pct_span']:.4f}%) | zero_ret={s1_r1['zero_return_mN']:+.2f} mN | 6ax(a3/R1)={s1_a3['loaded_6axis_rms_pct']:.2f}%/{s1_r1['loaded_6axis_rms_pct']:.2f}%")
    if fb_res:
        print(f"\n=== CENTERED ARM FIXTURE BENCH ({fb_res['file']}, {fb_res['n_loaded']} loaded steps) ===")
        if fb_res["raw_audit"]:
            ra = fb_res["raw_audit"]
            print(f"  Raw CSV: {ra['total_frames']} frames ({ra['stale_fifo_frames_trimmed']} stale FIFO trimmed) | raw==-1: {ra['raw_neg1']} | read_us med={ra['read_us_median']:.0f} max={ra['read_us_max']:.0f}")
        print(f"  Frozen a3 (6x6): RMS={fb_res['frozen_a3_rms_pct']:.2f}% | M=({fb_res['frozen_a3_per_axis_rms'][0]:.4f},{fb_res['frozen_a3_per_axis_rms'][1]:.4f},{fb_res['frozen_a3_per_axis_rms'][2]:.4f}) N·m | F=({fb_res['frozen_a3_per_axis_rms'][3]:.3f},{fb_res['frozen_a3_per_axis_rms'][4]:.3f},{fb_res['frozen_a3_per_axis_rms'][5]:.3f}) N")
        print(f"  Route-1 M2 FEM : RMS={fb_res['route1_rms_pct']:.2f}% | M=({fb_res['route1_per_axis_rms'][0]:.4f},{fb_res['route1_per_axis_rms'][1]:.4f},{fb_res['route1_per_axis_rms'][2]:.4f}) N·m | F=({fb_res['route1_per_axis_rms'][3]:.3f},{fb_res['route1_per_axis_rms'][4]:.3f},{fb_res['route1_per_axis_rms'][5]:.3f}) N")
        if fb_res.get("C0_loop"):
            for mk in ["frozen_a3", "route1_m2_fem"]:
                lc = fb_res["C0_loop"][mk]
                print(f"  C0 5-step loop [{mk:13s}]: Fz nonlin={lc['nonlinearity_mN']:.2f} mN ({lc['nonlinearity_pct_span']:.4f}%), hyst={lc['hysteresis_mN']:.2f} mN ({lc['hysteresis_pct_span']:.4f}%), zr={lc['zero_return_mN']:+.2f} mN")
        if fb_res["pX_offset_loop"]:
            for mk in ["frozen_a3", "route1_m2_fem"]:
                lf, lm = fb_res["pX_offset_loop"][mk]["Fz"], fb_res["pX_offset_loop"][mk]["My"]
                print(f"  +X 5-step loop [{mk:13s}]: Fz nonlin={lf['nonlinearity']:.2f} mN ({lf['nonlinearity_pct_span']:.4f}%), hyst={lf['hysteresis']:.2f} mN ({lf['hysteresis_pct_span']:.4f}%), zr={lf['zero_return']:+.2f} mN | My nonlin={lm['nonlinearity']:.3f} mN·m ({lm['nonlinearity_pct_span']:.4f}%), hyst={lm['hysteresis']:.3f} mN·m ({lm['hysteresis_pct_span']:.4f}%), zr={lm['zero_return']:+.3f} mN·m")
        if "frozen_a3" in fb_res["pX_repeatability_2w"]:
            ra3 = fb_res["pX_repeatability_2w"]["frozen_a3"]
            rr1 = fb_res["pX_repeatability_2w"]["route1_m2_fem"]
            print(f"  +X 2w repeatability (n={len(fb_res['pX_repeatability_2w']['ids'])}): a3 SD(My)={ra3['sd_My_mNm']:.3f} mN·m ({ra3['sd_My_pct']:.4f}%), SD(Fz)={ra3['sd_Fz_mN']:.2f} mN ({ra3['sd_Fz_pct']:.4f}%) | R1 SD(My)={rr1['sd_My_mNm']:.3f} mN·m, SD(Fz)={rr1['sd_Fz_mN']:.2f} mN")
        if fb_res["opposing_spans_2w"]:
            for mk, sp in fb_res["opposing_spans_2w"].items():
                print(f"  Opposing 2w spans [{mk:13s}]: ratio X={sp['span_ratio_X']:.4f}, Y={sp['span_ratio_Y']:.4f} | CoPs={sp['cops_2w_mm']}")
        print("  Per-step breakdown (clean post-FIFO-drain):")
        for r in fb_res["per_step_loaded"]:
            print(f"    {r['id']:12s} ({r['arm']:>2s}, {r['n_weights']}w, n={r['n_clean']:3d}, sd={r['sd_mean_cnt']:5.1f}): a3={r['err_a3_pct']:5.2f}% R1={r['err_r1_pct']:5.2f}% | a3 M=({r['wp_a3'][0]:+.3f},{r['wp_a3'][1]:+.3f},{r['wp_a3'][2]:+.3f}) F=({r['wp_a3'][3]:+.2f},{r['wp_a3'][4]:+.2f},{r['wp_a3'][5]:+.2f})")
    print(f"\nWrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
