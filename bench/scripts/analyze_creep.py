#!/usr/bin/env python3
"""
Rigorous analysis of the overnight multi-hour M2 static creep recording:
  bench/data/m2_creep_16h/

Produces:
  - bench/data/m2_creep_16h/creep_metrics.json
  - (optional --figures) m2_creep_study.{pdf,png} and m2_creep_diagnostics.{pdf,png}

Usage:
  python3 bench/scripts/analyze_creep.py              # uses cached start/end 86 Hz slices + 1 Hz log (~3 s)
  python3 bench/scripts/analyze_creep.py --raw-csv /path/to/creep_raw.csv  # full 5.20M-row streaming audit (~30 s)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
REC_DIR = ROOT / "bench/data/m2_creep_16h"
CAL_A3_PATH = ROOT / "bench/data/m2_spider_a3/m2_spider_a3_frozen.json"
CAL_A4_PATH = ROOT / "bench/data/m2_deadweight_a4/m2_deadweight_1367g.json"
FEM_PATH = ROOT / "simulation/data/m2_midpoint_model.json"
OUT_DIR = ROOT / "bench/data/m2_creep_16h"
PAPER_FIG_DIR = ROOT / "docs/images"
CACHE_PATH = REC_DIR / "raw_slices_cache.npz"

G0 = 9.80665
CH_NAMES = ["T1_1", "T1_2", "T1_3", "T2_1", "T2_2", "T2_3"]
AX_NAMES = ["Mx", "My", "Mz", "Fx", "Fy", "Fz"]
# Nominal M2 box half-widths (SI: N·m, N) from M2_BENCH_PROTOCOL.md / current_print_2w15_model.json
NOM_BOX = {"Mx": 3.0, "My": 3.0, "Mz": 5.0, "Fx": 40.0, "Fy": 40.0, "Fz": 80.0}
FS_50N_3NM = {"Mx": 3.0, "My": 3.0, "Mz": 3.0, "Fx": 50.0, "Fy": 50.0, "Fz": 50.0}

# Okabe-Ito colorblind-safe palette + dark ink
OI = {
    "ink": "#162733",
    "slate": "#4A5D6E",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "grey": "#7F8C8D",
    "light_bg": "#F5F7FA",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "axes.edgecolor": OI["ink"],
    "axes.linewidth": 0.8,
    "grid.color": "#D8E0E8",
    "grid.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ---------------------------------------------------------------------------
# 1. Streaming audit of creep_raw.csv (constant memory)
# ---------------------------------------------------------------------------
def stream_raw_audit(raw_path: Path, cache_path: Path, use_cache: bool = False):
    if (use_cache or not raw_path.exists()) and cache_path.exists():
        npz = np.load(cache_path, allow_pickle=True)
        return npz["start"], npz["end"], json.loads(str(npz["audit"]))
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Neither raw CSV ({raw_path}) nor slice cache ({cache_path}) exists; "
            "pass --raw-csv /path/to/creep_raw.csv"
        )

    n_rows = 0
    n_neg1 = 0
    n_seq_gaps = 0
    total_missing_seq = 0
    prev_seq = None
    prev_tus = None
    first_row = None
    last_row = None

    read_us_hist: dict[int, int] = {}
    dt_us_min = 10**18
    dt_us_max = -10**18
    dt_us_sum = 0.0
    dt_us_cnt = 0
    dt_anomalies_2ms = 0

    start_rows = []
    end_rows = []

    with open(raw_path, "r", newline="") as f:
        _ = f.readline()  # header
        for line in f:
            parts = line.rstrip("\r\n").split(",")
            if len(parts) != 11:
                continue
            n_rows += 1
            iso = parts[0]
            el = float(parts[1])
            seq = int(parts[2])
            tus = int(parts[3])
            rus = int(parts[4])
            c0 = int(parts[5]); c1 = int(parts[6]); c2 = int(parts[7])
            c3 = int(parts[8]); c4 = int(parts[9]); c5 = int(parts[10])

            if first_row is None:
                first_row = [iso, el, seq, tus, rus]
            last_row = [iso, el, seq, tus, rus]

            if c0 == -1 or c1 == -1 or c2 == -1 or c3 == -1 or c4 == -1 or c5 == -1:
                n_neg1 += sum(1 for v in (c0, c1, c2, c3, c4, c5) if v == -1)

            if prev_seq is not None:
                if seq != prev_seq + 1:
                    n_seq_gaps += 1
                    total_missing_seq += (seq - prev_seq - 1) & 0xFFFFFFFF
                dt_v = tus - prev_tus
                dt_us_sum += dt_v
                dt_us_cnt += 1
                if dt_v < dt_us_min:
                    dt_us_min = dt_v
                if dt_v > dt_us_max:
                    dt_us_max = dt_v
                if abs(dt_v - 11625) > 2000:
                    dt_anomalies_2ms += 1
            prev_seq = seq
            prev_tus = tus
            read_us_hist[rus] = read_us_hist.get(rus, 0) + 1

            if el <= 65.0:
                start_rows.append((el, seq, tus, rus, c0, c1, c2, c3, c4, c5))
            elif el >= 59995.0:
                end_rows.append((el, seq, tus, rus, c0, c1, c2, c3, c4, c5))

    keys = sorted(read_us_hist.keys())
    counts = np.array([read_us_hist[k] for k in keys], dtype=np.int64)
    cum = np.cumsum(counts)

    def q_hist(p: float) -> int:
        idx = int(np.searchsorted(cum, p * n_rows))
        return int(keys[min(idx, len(keys) - 1)])

    dt_mean_us = dt_us_sum / dt_us_cnt
    audit = {
        "n_rows": n_rows,
        "n_neg1": n_neg1,
        "n_seq_gaps": n_seq_gaps,
        "total_missing_seq": total_missing_seq,
        "first_row": first_row,
        "last_row": last_row,
        "dt_mean_us": dt_mean_us,
        "dt_min_us": int(dt_us_min),
        "dt_max_us": int(dt_us_max),
        "dt_anomalies_2ms": int(dt_anomalies_2ms),
        "fs_tus_hz": 1e6 / dt_mean_us,
        "fs_wall_hz": (n_rows - 1) / (last_row[1] - first_row[1]),
        "read_us_min": int(keys[0]),
        "read_us_p01": q_hist(0.01),
        "read_us_p50": q_hist(0.50),
        "read_us_p95": q_hist(0.95),
        "read_us_p99": q_hist(0.99),
        "read_us_p999": q_hist(0.999),
        "read_us_max": int(keys[-1]),
        "read_us_hist": {str(k): int(v) for k, v in sorted(read_us_hist.items())},
    }
    start_arr = np.array(start_rows, dtype=np.float64)
    end_arr = np.array(end_rows, dtype=np.float64)
    np.savez_compressed(cache_path, start=start_arr, end=end_arr, audit=json.dumps(audit))
    return start_arr, end_arr, audit


# ---------------------------------------------------------------------------
# 2. Viscoelastic model fitting
# ---------------------------------------------------------------------------
def fit_creep_models(t_sec: np.ndarray, y_mN: np.ndarray, zero_anchored: bool = False) -> dict:
    ss_tot = float(np.sum((y_mN - np.mean(y_mN)) ** 2))
    out = {}

    def score(yhat: np.ndarray):
        res = y_mN - yhat
        r2 = 1.0 - float(np.sum(res ** 2)) / ss_tot if ss_tot > 0 else float("nan")
        rmse = float(np.sqrt(np.mean(res ** 2)))
        return r2, rmse

    if zero_anchored:
        # Logarithmic: b * ln(1 + t/tau)
        p, _ = curve_fit(lambda x, b, tau: b * np.log(1.0 + x / tau),
                         t_sec, y_mN, p0=[15.0, 600.0], bounds=([0.0, 1.0], [5e4, 1e7]), maxfev=50000)
        r2, rmse = score(p[0] * np.log(1.0 + t_sec / p[1]))
        out["logarithmic"] = {"b_mN": float(p[0]), "tau_s": float(p[1]), "R2": r2, "RMSE_mN": rmse}

        # Findley power-law: c * t^n
        p, _ = curve_fit(lambda x, c, n: c * (x ** n),
                         t_sec, y_mN, p0=[0.05, 0.7], bounds=([0.0, 0.05], [1e4, 2.0]), maxfev=50000)
        r2, rmse = score(p[0] * (t_sec ** p[1]))
        out["findley"] = {"c_mN_per_sn": float(p[0]), "n": float(p[1]), "R2": r2, "RMSE_mN": rmse}

        # Kelvin-Voigt: A * (1 - exp(-t/tau))
        p, _ = curve_fit(lambda x, A, tau: A * (1.0 - np.exp(-x / tau)),
                         t_sec, y_mN, p0=[35.0, 1500.0], bounds=([0.0, 10.0], [5e4, 1e7]), maxfev=50000)
        r2, rmse = score(p[0] * (1.0 - np.exp(-t_sec / p[1])))
        out["kelvin_voigt"] = {"A_mN": float(p[0]), "tau_s": float(p[1]), "R2": r2, "RMSE_mN": rmse}
    else:
        # Logarithmic: a + b * ln(1 + t/tau)
        p, _ = curve_fit(lambda x, a, b, tau: a + b * np.log(1.0 + x / tau),
                         t_sec, y_mN, p0=[0.0, 30.0, 1000.0],
                         bounds=([-500.0, 0.0, 1.0], [500.0, 1e5, 1e7]), maxfev=50000)
        r2, rmse = score(p[0] + p[1] * np.log(1.0 + t_sec / p[2]))
        out["logarithmic"] = {"a_mN": float(p[0]), "b_mN": float(p[1]), "tau_s": float(p[2]), "R2": r2, "RMSE_mN": rmse}

        # Findley: c0 + c * t^n
        p, _ = curve_fit(lambda x, c0, c, n: c0 + c * (x ** n),
                         t_sec, y_mN, p0=[0.0, 0.5, 0.6],
                         bounds=([-500.0, 0.0, 0.05], [500.0, 1e4, 2.0]), maxfev=50000)
        r2, rmse = score(p[0] + p[1] * (t_sec ** p[2]))
        out["findley"] = {"c0_mN": float(p[0]), "c_mN_per_sn": float(p[1]), "n": float(p[2]), "R2": r2, "RMSE_mN": rmse}

        # Kelvin-Voigt: a + A * (1 - exp(-t/tau))
        p, _ = curve_fit(lambda x, a, A, tau: a + A * (1.0 - np.exp(-x / tau)),
                         t_sec, y_mN, p0=[0.0, 40.0, 1300.0],
                         bounds=([-500.0, 0.0, 10.0], [500.0, 1e5, 1e7]), maxfev=50000)
        r2, rmse = score(p[0] + p[1] * (1.0 - np.exp(-t_sec / p[2])))
        out["kelvin_voigt"] = {"a_mN": float(p[0]), "A_mN": float(p[1]), "tau_s": float(p[2]), "R2": r2, "RMSE_mN": rmse}

        # Burgers: a + A * (1 - exp(-t/tau)) + v * t
        p, _ = curve_fit(lambda x, a, A, tau, v: a + A * (1.0 - np.exp(-x / tau)) + v * x,
                         t_sec, y_mN, p0=[0.0, 35.0, 1200.0, 0.001],
                         bounds=([-500.0, 0.0, 10.0, -0.5], [500.0, 1e5, 1e7, 0.5]), maxfev=50000)
        r2, rmse = score(p[0] + p[1] * (1.0 - np.exp(-t_sec / p[2])) + p[3] * t_sec)
        out["burgers"] = {
            "a_mN": float(p[0]), "A_mN": float(p[1]), "tau_s": float(p[2]),
            "v_mN_per_h": float(p[3] * 3600.0), "R2": r2, "RMSE_mN": rmse,
        }
    return out


# ---------------------------------------------------------------------------
# 3. Main analysis
# ---------------------------------------------------------------------------
def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-cache", action="store_true", help="Reuse cached raw slices & audit JSON")
    ap.add_argument("--raw-csv", type=Path, default=None, help="Optional path to full 5.20M-row creep_raw.csv")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for creep_metrics.json and figures")
    ap.add_argument("--figures", action="store_true", help="Also render m2_creep_study and m2_creep_diagnostics PDFs/PNGs")
    ap.add_argument("--update-docs-image", action="store_true", help="Copy rendered m2_creep_study.png into docs/images/")
    args = ap.parse_args()
    OUT_DIR = args.out_dir

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.update_docs_image:
        PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Load metadata, calibration matrices, FEM model, 1 Hz data
    meta = json.loads((REC_DIR / "metadata.json").read_text())
    events_path = REC_DIR / "creep_events.log"
    if events_path.is_file():
        events_text = events_path.read_text()
        events_log_status = "present"
    else:
        events_text = None
        events_log_status = "missing_cached_audit"
        print(
            f"[analyze_creep] Notice: {events_path} absent; running in cached-audit mode "
            "(using stored creep_metrics.json audit; missing event log cannot re-establish event history)."
        )
    cal_a3 = json.loads(CAL_A3_PATH.read_text())
    cal_a4 = json.loads(CAL_A4_PATH.read_text())
    fem = json.loads(FEM_PATH.read_text())

    zero = np.array(meta["zero_mean"], dtype=float)
    C_a3 = np.array(cal_a3["solution"]["matrix"], dtype=float)
    C_m2 = np.array(fem["models"]["pla_m2_mid"]["C_SI"], dtype=float)
    signs = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0])

    # Route-1 M2 FEM scalar gain k from a4 Load 1 (same 1367.1 g centered on C0)
    z_a4 = np.array(cal_a4["session"]["zero"]["mean"], dtype=float)
    q_a4_L1 = np.array(cal_a4["session"]["trials"][0]["capture"]["mean"], dtype=float) - z_a4
    fz_m2_a4_cnt = float((C_m2 @ (signs * q_a4_L1))[5])
    expected_fz = float(meta["expected_Fz_N"])  # -13.40667 N
    k_r1_a4 = abs(fz_m2_a4_cnt) / abs(expected_fz)  # 22818.58 counts/N

    # Full 5.20M-row streaming audit (or cached 86 Hz start/end slices when creep_raw.csv is external)
    raw_csv_path = args.raw_csv if args.raw_csv is not None else (REC_DIR / "creep_raw.csv")
    start_raw, end_raw, raw_audit = stream_raw_audit(raw_csv_path, CACHE_PATH, args.use_cache)

    # Load 1 Hz summary CSV
    df1 = pd.read_csv(REC_DIR / "creep_1hz.csv")
    ch_mean_cols = [f"{c}_mean" for c in CH_NAMES]
    ch_sd_cols = [f"{c}_sd" for c in CH_NAMES]
    ax_cols = ["Mx_Nm", "My_Nm", "Mz_Nm", "Fx_N", "Fy_N", "Fz_N"]

    # Decode Route-1 M2 FEM wrench for every 1 Hz row & 86 Hz slices
    Q_1hz = df1[ch_mean_cols].values - zero
    W_r1_1hz = ((Q_1hz * signs) / k_r1_a4) @ C_m2.T
    for i, ax in enumerate(AX_NAMES):
        df1[f"{ax}_r1"] = W_r1_1hz[:, i]

    W_start_a3 = (start_raw[:, 4:10] - zero) @ C_a3.T
    W_end_a3 = (end_raw[:, 4:10] - zero) @ C_a3.T
    W_start_r1 = (((start_raw[:, 4:10] - zero) * signs) / k_r1_a4) @ C_m2.T
    W_end_r1 = (((end_raw[:, 4:10] - zero) * signs) / k_r1_a4) @ C_m2.T

    t_start_local = dt.datetime.fromisoformat(meta["started_local"])

    def wall_str(el_s: float) -> str:
        return (t_start_local + dt.timedelta(seconds=float(el_s))).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    # -----------------------------------------------------------------------
    # 1. Reliability & Noise Audit
    # -----------------------------------------------------------------------
    m_base_raw = start_raw[:, 0] <= 15.0
    W_base_raw = W_start_a3[m_base_raw]
    base_sd_W = W_base_raw.std(axis=0)
    base_sd_cnt = start_raw[m_base_raw, 4:10].std(axis=0)

    # Hourly noise SD stability from 1 Hz CSV (median 1s SD per hour)
    hourly_sd = []
    for h in range(17):
        t_a = max(360.0 if h == 0 else h * 3600.0, 60.0)
        t_b = min((h + 1) * 3600.0, 59990.0)
        sub = df1[(df1["elapsed_s"] >= t_a) & (df1["elapsed_s"] < t_b)]
        if len(sub) > 10:
            hourly_sd.append({
                "hour": h,
                "t_mid_h": 0.5 * (t_a + t_b) / 3600.0,
                "local_mid": wall_str(0.5 * (t_a + t_b))[11:16],
                "median_sd_counts": {c: float(sub[f"{c}_sd"].median()) for c in CH_NAMES},
                "p95_sd_counts": {c: float(sub[f"{c}_sd"].quantile(0.95)) for c in CH_NAMES},
            })

    noise_windows = {}
    for wname, ta, tb in [
        ("baseline_0_15s", 1.0, 15.0),
        ("early_hold_0p1_2h", 360.0, 7200.0),
        ("mid_hold_6_10h", 21600.0, 36000.0),
        ("late_hold_14_16p5h", 50400.0, 59400.0),
        ("full_quiet_hold", 360.0, 59990.0),
    ]:
        sub = df1[(df1["elapsed_s"] >= ta) & (df1["elapsed_s"] <= tb)]
        noise_windows[wname] = {
            "median_sd_counts": {c: float(sub[f"{c}_sd"].median()) for c in CH_NAMES},
            "p95_sd_counts": {c: float(sub[f"{c}_sd"].quantile(0.95)) for c in CH_NAMES},
        }

    # -----------------------------------------------------------------------
    # 2. Exact Event Segmentation (86 Hz)
    # -----------------------------------------------------------------------
    # Loading transient
    m_load_win = (start_raw[:, 0] >= 19.0) & (start_raw[:, 0] <= 26.0)
    t_lw = start_raw[m_load_win, 0]
    fz_lw = W_start_a3[m_load_win, 5]
    idx_load_onset = int(np.where(fz_lw < -0.05)[0][0])
    t_load_onset = float(t_lw[idx_load_onset])
    idx_peak = int(np.argmin(fz_lw))
    t_load_peak = float(t_lw[idx_peak])
    fz_load_peak_a3 = float(fz_lw[idx_peak])
    fz_load_peak_r1 = float(W_start_r1[m_load_win, 5][idx_peak])

    # Intermediate cylinder-1 plateau during loading (20.4..21.0 s)
    m_cyl1_on = (start_raw[:, 0] >= 20.4) & (start_raw[:, 0] <= 21.0)
    fz_cyl1_on_a3 = float(W_start_a3[m_cyl1_on, 5].mean())

    # Settled load start: first time after peak where |Fz - Fz_settled| < 0.03 N continuously for 0.5 s
    m_ref_raw = (start_raw[:, 0] >= 28.0) & (start_raw[:, 0] <= 33.5)
    fz_settled_init_a3 = float(W_start_a3[m_ref_raw, 5].mean())
    fz_settled_init_r1 = float(W_start_r1[m_ref_raw, 5].mean())

    after_peak = np.where((t_lw > t_load_peak) & (np.abs(fz_lw - fz_settled_init_a3) > 0.04))[0]
    t_load_settled = float(t_lw[after_peak[-1] + 1]) if len(after_peak) else 23.2
    settling_time_from_onset_s = t_load_settled - t_load_onset
    settling_time_from_peak_s = t_load_settled - t_load_peak

    # Reference sensitivity check (+5s, +10s, +30s, +60s from t_load_settled)
    ref_sensitivity = {}
    for dt_ref in [5, 10, 30, 60]:
        tc = t_load_settled + dt_ref
        sel = (df1["elapsed_s"] >= tc - 2.5) & (df1["elapsed_s"] <= tc + 2.5)
        ref_sensitivity[f"plus_{dt_ref}s"] = {
            "t_center_s": round(tc, 2),
            "Fz_a3_N": float(df1.loc[sel, "Fz_N"].mean()),
            "Fz_r1_N": float(df1.loc[sel, "Fz_r1"].mean()),
        }

    # Canonical initial hold reference: quiet window [28.0, 33.5] s (~t_load_settled + 5..10s, before t=34s bump)
    m_ref_1hz = (df1["elapsed_s"] >= 28.0) & (df1["elapsed_s"] <= 33.5)
    w_ref_a3 = df1.loc[m_ref_1hz, ax_cols].mean().values
    w_ref_r1 = df1.loc[m_ref_1hz, [f"{a}_r1" for a in AX_NAMES]].mean().values
    q_ref = df1.loc[m_ref_1hz, ch_mean_cols].mean().values

    # Unloading & Spacer events (86 Hz exact windows)
    def seg_stats_end(ta: float, tb: float) -> dict:
        m = (end_raw[:, 0] >= ta) & (end_raw[:, 0] <= tb)
        wa = W_end_a3[m]
        wr = W_end_r1[m]
        return {
            "t_start_s": ta,
            "t_end_s": tb,
            "local_start": wall_str(ta),
            "n_frames": int(m.sum()),
            "Fz_a3_mean": float(wa[:, 5].mean()),
            "Fz_a3_sd": float(wa[:, 5].std()),
            "Fz_r1_mean": float(wr[:, 5].mean()),
            "Fx_a3_mean": float(wa[:, 3].mean()),
            "Fy_a3_mean": float(wa[:, 4].mean()),
            "Mx_a3_mean": float(wa[:, 0].mean()),
            "My_a3_mean": float(wa[:, 1].mean()),
            "Mz_a3_mean": float(wa[:, 2].mean()),
        }

    seg_pre_unload = seg_stats_end(59995.0, 60003.5)
    seg_cyl_mid_off = seg_stats_end(60007.65, 60008.35)       # top cylinder off, bottom cylinder + spacer on
    seg_unloaded_spacer_on_0 = seg_stats_end(60008.85, 60009.75)  # both cylinders off, spacer STILL ON!
    seg_unloaded_no_spacer_0 = seg_stats_end(60010.35, 60012.50)  # spacer JUST removed!
    seg_unloaded_no_spacer_quiet = seg_stats_end(60050.0, 60140.0)  # 90 s rock-steady, no spacer, Fx=+2.015
    seg_pre_spacer_readd = seg_stats_end(60353.0, 60366.0)    # 13 s before spacer re-add, Fx=+2.014
    seg_spacer_readd_1 = seg_stats_end(60367.0, 60371.7)      # 4.7 s spacer re-added, Fx=+2.015
    seg_spacer_lift_brief = seg_stats_end(60372.7, 60374.7)   # 2.0 s spacer briefly lifted, Fx=+2.015
    seg_spacer_readd_2 = seg_stats_end(60375.7, 60377.5)      # 1.8 s spacer re-added again, Fx=+2.014
    seg_spacer_end_final = seg_stats_end(60422.0, 60446.0)    # 24 s final quiet window, spacer on, Fx=+1.672

    # Exact unload onset/completion timestamps (86 Hz)
    m_off_win = (end_raw[:, 0] >= 60006.5) & (end_raw[:, 0] <= 60011.0)
    t_ow = end_raw[m_off_win, 0]
    fz_ow = W_end_a3[m_off_win, 5]
    t_unload_onset = float(t_ow[np.where(fz_ow > seg_pre_unload["Fz_a3_mean"] + 0.1)[0][0]])
    t_cyl2_off = float(t_ow[np.where(fz_ow > -0.2)[0][0]])
    hold_duration_s = t_unload_onset - t_load_settled

    # Four independent spacer step measurements at identical Fx = +2.01 N!
    spacer_steps_a3_N = [
        seg_unloaded_no_spacer_0["Fz_a3_mean"] - seg_unloaded_spacer_on_0["Fz_a3_mean"],  # removal (+)
        -(seg_spacer_readd_1["Fz_a3_mean"] - seg_pre_spacer_readd["Fz_a3_mean"]),         # re-add #1
        seg_spacer_lift_brief["Fz_a3_mean"] - seg_spacer_readd_1["Fz_a3_mean"],           # brief lift
        -(seg_spacer_readd_2["Fz_a3_mean"] - seg_spacer_lift_brief["Fz_a3_mean"]),        # re-add #2
    ]
    spacer_steps_r1_N = [
        seg_unloaded_no_spacer_0["Fz_r1_mean"] - seg_unloaded_spacer_on_0["Fz_r1_mean"],
        -(seg_spacer_readd_1["Fz_r1_mean"] - seg_pre_spacer_readd["Fz_r1_mean"]),
        seg_spacer_lift_brief["Fz_r1_mean"] - seg_spacer_readd_1["Fz_r1_mean"],
        -(seg_spacer_readd_2["Fz_r1_mean"] - seg_spacer_lift_brief["Fz_r1_mean"]),
    ]
    # Gain-corrected mass using the exact known 1367.1 g step scale
    a3_scale_factor = abs(fz_settled_init_a3) / abs(expected_fz)
    spacer_mass_a3_g = [v / G0 * 1000.0 for v in spacer_steps_a3_N]
    spacer_mass_r1_g = [v / G0 * 1000.0 for v in spacer_steps_r1_N]
    spacer_mass_cal_g = [m / a3_scale_factor for m in spacer_mass_a3_g]

    # Step heights (Load-on vs Load-off WITH spacer matched!)
    step_on_a3 = fz_settled_init_a3  # relative to 0 (spacer on)
    step_on_r1 = fz_settled_init_r1
    step_off_matched_a3 = seg_unloaded_spacer_on_0["Fz_a3_mean"] - seg_pre_unload["Fz_a3_mean"]
    step_off_matched_r1 = seg_unloaded_spacer_on_0["Fz_r1_mean"] - seg_pre_unload["Fz_r1_mean"]
    step_off_incl_spacer_a3 = seg_unloaded_no_spacer_0["Fz_a3_mean"] - seg_pre_unload["Fz_a3_mean"]

    # Individual cylinder inferred masses from unload two-step
    cyl_top_a3_N = seg_cyl_mid_off["Fz_a3_mean"] - seg_pre_unload["Fz_a3_mean"]
    cyl_bot_a3_N = seg_unloaded_spacer_on_0["Fz_a3_mean"] - seg_cyl_mid_off["Fz_a3_mean"]

    # -----------------------------------------------------------------------
    # 3. Creep Milestones (all 6 axes + all 6 raw channels)
    # -----------------------------------------------------------------------
    milestones_spec = [
        ("1_min", "1 min", 60.0),
        ("5_min", "5 min", 300.0),
        ("10_min", "10 min", 600.0),
        ("15_min", "15 min", 900.0),
        ("30_min", "30 min", 1800.0),
        ("1_h", "1 h", 3600.0),
        ("2_h", "2 h", 7200.0),
        ("4_h", "4 h", 14400.0),
        ("6_h", "6 h", 21600.0),
        ("8_h", "8 h", 28800.0),
        ("10_h", "10 h", 36000.0),
        ("12_h", "12 h", 43200.0),
        ("14_h", "14 h", 50400.0),
        ("15_h", "15 h", 54000.0),
        ("16_h", "16 h", 57600.0),
        ("end_hold", "End (16.66 h)", 59990.0 - t_load_settled),
    ]
    milestones = {}
    for key, label, dt_h in milestones_spec:
        tc = t_load_settled + dt_h
        hw = 10.0 if dt_h >= 600.0 else 3.0
        sel = (df1["elapsed_s"] >= tc - hw) & (df1["elapsed_s"] <= tc + hw)
        w_a3 = df1.loc[sel, ax_cols].mean().values
        w_r1 = df1.loc[sel, [f"{a}_r1" for a in AX_NAMES]].mean().values
        dw_a3 = w_a3 - w_ref_a3
        dw_r1 = w_r1 - w_ref_r1
        dq = df1.loc[sel, ch_mean_cols].mean().values - q_ref
        db = (signs * dq) / k_r1_a4  # N-eq using M2 FEM sign convention
        milestones[key] = {
            "label": label,
            "hold_s": round(dt_h, 1),
            "elapsed_s": round(tc, 1),
            "local_time": wall_str(tc),
            "Fz_a3_N": float(w_a3[5]),
            "Fz_r1_N": float(w_r1[5]),
            "dFz_a3_N": float(dw_a3[5]),
            "dFz_r1_N": float(dw_r1[5]),
            "dFz_pct_load": float(100.0 * dw_a3[5] / w_ref_a3[5]),  # + means compressive creep
            "dFz_r1_pct_load": float(100.0 * dw_r1[5] / w_ref_r1[5]),
            "dFz_pct_50N": float(100.0 * abs(dw_a3[5]) / 50.0),
            "dFz_pct_80N": float(100.0 * abs(dw_a3[5]) / 80.0),
            "dW_a3": {ax: float(dw_a3[i]) for i, ax in enumerate(AX_NAMES)},
            "dW_pct_box": {ax: float(100.0 * abs(dw_a3[i]) / NOM_BOX[ax]) for i, ax in enumerate(AX_NAMES)},
            "dW_pct_fs50_3": {ax: float(100.0 * abs(dw_a3[i]) / FS_50N_3NM[ax]) for i, ax in enumerate(AX_NAMES)},
            "dq_counts": {c: float(dq[i]) for i, c in enumerate(CH_NAMES)},
            "db_Neq": {c: float(db[i]) for i, c in enumerate(CH_NAMES)},
        }

    # Peak smoothed Fz excursion during hold
    hold_df = df1[(df1["elapsed_s"] >= 28.0) & (df1["elapsed_s"] <= 59995.0)].copy()
    fz_sm60 = hold_df["Fz_N"].rolling(60, center=True).mean()
    i_peak_creep = int(fz_sm60.idxmin())
    peak_fz_a3 = float(fz_sm60.loc[i_peak_creep])
    peak_dfz_a3 = peak_fz_a3 - float(w_ref_a3[5])
    peak_t_s = float(df1.loc[i_peak_creep, "elapsed_s"])

    # -----------------------------------------------------------------------
    # 4. Viscoelastic Fits (Fz 0-30 min, 0-60 min; T2_1/T2_2 0-16.66 h)
    # -----------------------------------------------------------------------
    fits = {}
    for tmax_min in [30, 60]:
        sel = (df1["elapsed_s"] >= 28.0) & (df1["elapsed_s"] <= t_load_settled + tmax_min * 60.0)
        ts = df1.loc[sel, "elapsed_s"].values - t_load_settled
        y_mN = -(df1.loc[sel, "Fz_N"].values - w_ref_a3[5]) * 1e3
        fits[f"Fz_0_{tmax_min}min_free"] = fit_creep_models(ts, y_mN, zero_anchored=False)
        fits[f"Fz_0_{tmax_min}min_zero"] = fit_creep_models(ts, y_mN, zero_anchored=True)

    sel_full = (df1["elapsed_s"] >= 28.0) & (df1["elapsed_s"] <= 59995.0)
    ts_full = df1.loc[sel_full, "elapsed_s"].values[::10] - t_load_settled
    for ch in ["T2_1", "T2_2", "T2_3"]:
        q0_c = float(df1.loc[m_ref_1hz, f"{ch}_mean"].mean())
        y_ch = np.abs((df1.loc[sel_full, f"{ch}_mean"].values[::10] - q0_c) / k_r1_a4 * 1e3)
        fits[f"{ch}_full_16p66h"] = fit_creep_models(ts_full, y_ch, zero_anchored=False)

    # Pre-creep session zero drift (a3 -> a4 -> creep start -> creep end)
    z_a3 = np.array(cal_a3["session"]["zero"]["mean"], dtype=float)
    z_end_unloaded = df1[(df1["elapsed_s"] >= 60050.0) & (df1["elapsed_s"] <= 60140.0)][ch_mean_cols].mean().values
    pre_session_zero = {
        "a3_to_a4_counts": {c: float(z_a4[i] - z_a3[i]) for i, c in enumerate(CH_NAMES)},
        "a3_to_creep_start_counts": {c: float(zero[i] - z_a3[i]) for i, c in enumerate(CH_NAMES)},
        "creep_start_to_end_counts": {c: float(z_end_unloaded[i] - zero[i]) for i, c in enumerate(CH_NAMES)},
        "a3_to_creep_start_Neq": {c: float(-(zero[i] - z_a3[i]) / k_r1_a4) for i, c in enumerate(CH_NAMES)},
        "creep_start_to_end_Neq": {c: float(-(z_end_unloaded[i] - zero[i]) / k_r1_a4) for i, c in enumerate(CH_NAMES)},
    }

    # Post-unload recovery timepoints (relative to t_cyl2_off = 60008.8s)
    # Note: spacer is ON in [60008.85..60009.75] and [60367.0..60371.7] and [60375.7..60454],
    #       spacer is OFF in [60010.35..60366.0] (5 min 56 s).
    # We report BOTH observed no-spacer recovery at +10s, +30s, +60s, +120s, +350s AND spacer-matched recovery!
    spacer_corr_a3 = float(np.mean(spacer_steps_a3_N))  # +0.0241 N (adding spacer shifts Fz by -0.0241 N)
    recovery = {}
    for label, ta, tb, spacer_present in [
        ("t_off_plus_0p5s_spacer_on", 60008.85, 60009.75, True),
        ("t_off_plus_2s_spacer_off", 60010.35, 60012.50, False),
        ("t_off_plus_10s_spacer_off", 60016.5, 60021.5, False),
        ("t_off_plus_30s_spacer_off_FxShift", 60035.5, 60042.5, False),
        ("t_off_plus_60s_spacer_off_quiet", 60064.0, 60074.0, False),
        ("t_off_plus_120s_spacer_off_quiet", 60120.0, 60138.0, False),
        ("t_off_plus_350s_pre_readd_quiet", 60353.0, 60365.5, False),
        ("t_off_plus_360s_spacer_readded_1", 60367.0, 60371.7, True),
        ("t_off_plus_368s_spacer_readded_2", 60375.7, 60377.5, True),
        ("t_off_plus_425s_end_spacer_on", 60422.0, 60446.0, True),
    ]:
        s = seg_stats_end(ta, tb)
        fz_matched = s["Fz_a3_mean"] if spacer_present else (s["Fz_a3_mean"] - spacer_corr_a3)
        recovery[label] = {
            **s,
            "spacer_present": spacer_present,
            "Fz_spacer_matched_a3_N": float(fz_matched),
            "Fz_spacer_matched_pct_load": float(100.0 * abs(fz_matched) / abs(w_ref_a3[5])),
        }

    # Assemble complete metrics JSON
    metrics = {
        "recording_dir": str(REC_DIR),
        "started_local": meta["started_local"],
        "ended_local": meta["ended_local"],
        "applied_mass_g": float(meta["mass_g"]),
        "expected_Fz_N": expected_fz,
        "route1_M2_k_counts_per_N": float(k_r1_a4),
        "a3_Fz_scale_factor_vs_deadweight": float(a3_scale_factor),
        "reliability_audit": {
            **raw_audit,
            "duration_wall_s": float(raw_audit["last_row"][1] - raw_audit["first_row"][1]),
            "duration_wall_h": float((raw_audit["last_row"][1] - raw_audit["first_row"][1]) / 3600.0),
            "duration_esp32_tus_s": float((raw_audit["last_row"][3] - raw_audit["first_row"][3]) * 1e-6),
            "esp32_vs_pc_clock_ppm": float(
                1e6 * (((raw_audit["last_row"][3] - raw_audit["first_row"][3]) * 1e-6)
                       / (raw_audit["last_row"][1] - raw_audit["first_row"][1]) - 1.0)
            ),
            "events_log_status": events_log_status,
            "events_log_bytes": len(events_text.encode("utf-8")) if events_text is not None else None,
            "firmware_fault_lines": (
                (0 if not events_text.strip() else len(events_text.strip().splitlines()))
                if events_text is not None
                else raw_audit.get("firmware_fault_lines")
            ),
            "total_adc_channel_conversions": int(raw_audit["n_rows"] * 6),
        },
        "noise_stability": {
            "baseline_86hz_n_frames": int(m_base_raw.sum()),
            "baseline_86hz_channel_sd_counts": {c: float(base_sd_cnt[i]) for i, c in enumerate(CH_NAMES)},
            "baseline_86hz_wrench_sd_SI": {ax: float(base_sd_W[i]) for i, ax in enumerate(AX_NAMES)},
            "windows_1hz_median_sd_counts": noise_windows,
            "hourly_sd": hourly_sd,
        },
        "event_segmentation": {
            "baseline_tare_s": [0.0, 15.0],
            "baseline_tare_frames": int(meta["zero_frames"]),
            "load_onset_s": round(t_load_onset, 4),
            "load_onset_local": wall_str(t_load_onset),
            "load_cyl1_plateau_Fz_a3_N": round(fz_cyl1_on_a3, 4),
            "load_peak_s": round(t_load_peak, 4),
            "load_peak_Fz_a3_N": round(fz_load_peak_a3, 4),
            "load_peak_Fz_r1_N": round(fz_load_peak_r1, 4),
            "load_overshoot_N": round(fz_load_peak_a3 - fz_settled_init_a3, 4),
            "load_overshoot_pct": round(100.0 * abs(fz_load_peak_a3 - fz_settled_init_a3) / abs(fz_settled_init_a3), 2),
            "load_settled_s": round(t_load_settled, 4),
            "load_settled_local": wall_str(t_load_settled),
            "settling_time_from_onset_s": round(settling_time_from_onset_s, 3),
            "settling_time_from_peak_s": round(settling_time_from_peak_s, 3),
            "unload_onset_s": round(t_unload_onset, 4),
            "unload_onset_local": wall_str(t_unload_onset),
            "unload_cylinders_clear_s": round(t_cyl2_off, 4),
            "hold_duration_s": round(hold_duration_s, 2),
            "hold_duration_h": round(hold_duration_s / 3600.0, 5),
            "initial_settled_Fz_a3_N": float(w_ref_a3[5]),
            "initial_settled_Fz_r1_N": float(w_ref_r1[5]),
            "reference_sensitivity": ref_sensitivity,
            "step_load_on_a3_N": float(step_on_a3),
            "step_load_on_r1_N": float(step_on_r1),
            "step_load_off_matched_spacer_a3_N": float(step_off_matched_a3),
            "step_load_off_matched_spacer_r1_N": float(step_off_matched_r1),
            "step_on_vs_off_diff_a3_N": float(abs(step_off_matched_a3) - abs(step_on_a3)),
            "step_on_vs_off_diff_pct": float(100.0 * (abs(step_off_matched_a3) - abs(step_on_a3)) / abs(step_on_a3)),
            "step_load_off_incl_spacer_a3_N": float(step_off_incl_spacer_a3),
            "inferred_cyl_top_a3_N": float(cyl_top_a3_N),
            "inferred_cyl_bot_a3_N": float(cyl_bot_a3_N),
            "inferred_cyl_top_g_cal": float(cyl_top_a3_N / a3_scale_factor / G0 * 1000.0),
            "inferred_cyl_bot_g_cal": float(cyl_bot_a3_N / a3_scale_factor / G0 * 1000.0),
            "spacer_steps_a3_N": [float(v) for v in spacer_steps_a3_N],
            "spacer_steps_r1_N": [float(v) for v in spacer_steps_r1_N],
            "spacer_mean_N_a3": float(np.mean(spacer_steps_a3_N)),
            "spacer_sd_N_a3": float(np.std(spacer_steps_a3_N, ddof=1)),
            "spacer_mean_g_a3": float(np.mean(spacer_mass_a3_g)),
            "spacer_sd_g_a3": float(np.std(spacer_mass_a3_g, ddof=1)),
            "spacer_mean_g_r1": float(np.mean(spacer_mass_r1_g)),
            "spacer_sd_g_r1": float(np.std(spacer_mass_r1_g, ddof=1)),
            "spacer_mean_g_gain_corrected": float(np.mean(spacer_mass_cal_g)),
            "spacer_sd_g_gain_corrected": float(np.std(spacer_mass_cal_g, ddof=1)),
        },
        "creep_milestones": milestones,
        "peak_smoothed_60s_creep": {
            "Fz_a3_N": peak_fz_a3,
            "dFz_a3_N": float(peak_dfz_a3),
            "dFz_pct_load": float(100.0 * peak_dfz_a3 / w_ref_a3[5]),
            "dFz_pct_50N": float(100.0 * abs(peak_dfz_a3) / 50.0),
            "dFz_pct_80N": float(100.0 * abs(peak_dfz_a3) / 80.0),
            "elapsed_s": peak_t_s,
            "hold_h": (peak_t_s - t_load_settled) / 3600.0,
            "local_time": wall_str(peak_t_s),
        },
        "viscoelastic_fits": fits,
        "pre_session_zero_witness": pre_session_zero,
        "post_unload_recovery": recovery,
    }

    (OUT_DIR / "creep_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Wrote {OUT_DIR / 'creep_metrics.json'}")

    if args.figures:
        # -------------------------------------------------------------------
        # 5. Primary Publication Figure: m2_creep_study.{pdf,png}
        # -------------------------------------------------------------------
        make_primary_figure(df1, start_raw, end_raw, W_start_a3, W_end_a3,
                            t_start_local, t_load_settled, w_ref_a3, q_ref, k_r1_a4, signs, metrics,
                            update_docs_image=args.update_docs_image)

        # -------------------------------------------------------------------
        # 6. Detailed Diagnostic Figure: m2_creep_diagnostics.{pdf,png}
        # -------------------------------------------------------------------
        make_diagnostic_figure(df1, start_raw, end_raw, W_start_a3, W_end_a3,
                               t_start_local, t_load_settled, w_ref_a3, q_ref, k_r1_a4, signs, metrics)

    print("Done.")


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
def make_primary_figure(df1, start_raw, end_raw, W_start_a3, W_end_a3,
                        t_start_local, t_load_settled, w_ref_a3, q_ref, k_r1, signs, metrics,
                        update_docs_image: bool = False):
    ch_mean_cols = [f"{c}_mean" for c in CH_NAMES]
    hold = df1[(df1["elapsed_s"] >= 28.0) & (df1["elapsed_s"] <= 59995.0)].copy()
    t_h = (hold["elapsed_s"].values - t_load_settled) / 3600.0
    # 30 s rolling mean for crisp full-16.66 h plots (decimated every 10 s for compact vector PDF)
    step_dec = 10
    t_h_d = t_h[::step_dec]
    fz_mN = (hold["Fz_N"].rolling(30, center=True, min_periods=1).mean().values - w_ref_a3[5])[::step_dec] * 1e3
    fz_raw_1hz_mN = (hold["Fz_N"].values - w_ref_a3[5]) * 1e3

    fig = plt.figure(figsize=(10.6, 7.1), dpi=300)
    gs = GridSpec(2, 2, figure=fig, left=0.072, right=0.935, top=0.925, bottom=0.075,
                  wspace=0.31, hspace=0.34)

    # ---------------- Panel (a): Fz creep over 16.66 h + 60-min inset ----------------
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axhline(0.0, color=OI["grey"], lw=0.8, ls="--", zorder=1)
    # Lightly plot 1 Hz envelope and crisp 30 s mean
    ax_a.plot(t_h[::5], fz_raw_1hz_mN[::5], color=OI["sky"], lw=0.45, alpha=0.38, rasterized=True, label="_nolegend_")
    ax_a.plot(t_h_d, fz_mN, color=OI["blue"], lw=1.6, zorder=3, label=r"$\Delta F_z$ (30 s mean)")

    # Key milestone markers
    m30 = metrics["creep_milestones"]["30_min"]
    m1h = metrics["creep_milestones"]["1_h"]
    mpk = metrics["peak_smoothed_60s_creep"]
    mend = metrics["creep_milestones"]["end_hold"]
    pts_x = [0.5, 1.0, mpk["hold_h"], mend["hold_s"] / 3600.0]
    pts_y = [m30["dFz_a3_N"] * 1e3, m1h["dFz_a3_N"] * 1e3, mpk["dFz_a3_N"] * 1e3, mend["dFz_a3_N"] * 1e3]
    ax_a.scatter(pts_x, pts_y, s=24, color=OI["vermilion"], edgecolor="white", lw=0.6, zorder=5)

    # Clean non-overlapping callouts
    ax_a.annotate("30 min: −22.9 mN\n(0.17% load)", xy=(0.5, pts_y[0]), xytext=(2.4, -10.0),
                  fontsize=7.0, color=OI["ink"], va="center",
                  arrowprops=dict(arrowstyle="-|>", color=OI["slate"], lw=0.7, shrinkA=1, shrinkB=3))
    ax_a.annotate("Peak (10:32):\n−122 mN (0.90%)", xy=(mpk["hold_h"], pts_y[2]), xytext=(13.6, -140.0),
                  fontsize=6.9, color=OI["ink"], va="center", ha="center",
                  arrowprops=dict(arrowstyle="-|>", color=OI["slate"], lw=0.7, shrinkA=1, shrinkB=3))
    ax_a.annotate("End (16.66 h):\n−104 mN (0.77%)", xy=(pts_x[3], pts_y[3]), xytext=(12.8, -50.0),
                  fontsize=6.9, color=OI["ink"], va="center", ha="center",
                  arrowprops=dict(arrowstyle="-|>", color=OI["slate"], lw=0.7, shrinkA=1, shrinkB=3))

    ax_a.set_xlim(-0.2, 17.1)
    ax_a.set_ylim(-152, 18)
    ax_a.set_xlabel("Elapsed hold time (h)")
    ax_a.set_ylabel(r"Vertical force drift $\Delta F_z$ (mN)", color=OI["blue"])
    ax_a.tick_params(axis="y", colors=OI["blue"])
    ax_a.grid(True, alpha=0.65)
    ax_a.set_title(r"(a) Sustained $F_z$ creep ($1367.1\,\mathrm{g}$, $F_{z,0}=-13.61\,\mathrm{N}$)",
                   fontweight="bold", color=OI["ink"], pad=16)

    # Right y-axis: % of applied load (positive downward = compressive creep)
    ax_a2 = ax_a.twinx()
    fz0_abs_mN = abs(w_ref_a3[5]) * 1e3
    ax_a2.set_ylim(-18.0 / fz0_abs_mN * 100.0, 152.0 / fz0_abs_mN * 100.0)
    ax_a2.invert_yaxis()
    ax_a2.set_ylabel(r"Compressive drift (% of load)", color=OI["slate"], fontsize=7.9)
    ax_a2.tick_params(axis="y", colors=OI["slate"])

    # Top secondary x-axis: local wall-clock time
    ax_at = ax_a.twiny()
    ax_at.set_xlim(ax_a.get_xlim())
    t_zero_hold = t_start_local + dt.timedelta(seconds=t_load_settled)
    clock_targets = [
        dt.datetime(2026, 12, 8, 21, 0),
        dt.datetime(2026, 12, 9, 1, 0),
        dt.datetime(2026, 12, 9, 5, 0),
        dt.datetime(2026, 12, 9, 9, 0),
        dt.datetime(2026, 12, 9, 13, 0),
    ]
    tick_h = [(ct - t_zero_hold).total_seconds() / 3600.0 for ct in clock_targets]
    ax_at.set_xticks(tick_h)
    ax_at.set_xticklabels([ct.strftime("%H:%M") for ct in clock_targets], fontsize=7.2, color=OI["slate"])
    ax_at.tick_params(axis="x", pad=1.5, length=3, colors=OI["slate"])

    # Inset in empty bottom-left: first 60 min + Kelvin-Voigt fit (clear of Peak label & y-ticks)
    ins = ax_a.inset_axes([0.11, 0.16, 0.41, 0.37])
    m60 = (df1["elapsed_s"] >= 28.0) & (df1["elapsed_s"] <= t_load_settled + 3600.0)
    t60_min = (df1.loc[m60, "elapsed_s"].values - t_load_settled) / 60.0
    y60_mN = (df1.loc[m60, "Fz_N"].values - w_ref_a3[5]) * 1e3
    kv = metrics["viscoelastic_fits"]["Fz_0_60min_free"]["kelvin_voigt"]
    t60_s = t60_min * 60.0
    kv_curve = -(kv["a_mN"] + kv["A_mN"] * (1.0 - np.exp(-t60_s / kv["tau_s"])))
    ins.axhline(0.0, color=OI["grey"], lw=0.6, ls="--")
    ins.plot(t60_min[::3], y60_mN[::3], color=OI["blue"], lw=0.75, alpha=0.8)
    ins.plot(t60_min[::10], kv_curve[::10], color=OI["vermilion"], lw=1.25, ls="--")
    ins.set_xlim(0, 60)
    ins.set_ylim(-35, 7)
    ins.set_xticks([0, 30, 60])
    ins.set_yticks([0, -15, -30])
    ins.tick_params(labelsize=6.5, pad=1.5)
    ins.set_xlabel("First 60 min (min)", fontsize=6.6, labelpad=1.5)
    ins.set_ylabel("mN", fontsize=6.6, labelpad=1.0)
    ins.grid(True, alpha=0.5)
    ins.text(0.96, 0.92, f"Kelvin–Voigt\n$R^2={kv['R2']:.3f}$", transform=ins.transAxes,
             ha="right", va="top", fontsize=6.2, color=OI["vermilion"],
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))

    # ---------------- Panel (b): Cross-axis stability (Fx, Fy, Mx, My, Mz) ----------------
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.axhline(0.0, color=OI["grey"], lw=0.8, ls="--", zorder=1)
    dfx = (hold["Fx_N"].rolling(30, center=True, min_periods=1).mean().values - w_ref_a3[3])[::step_dec]
    dfy = (hold["Fy_N"].rolling(30, center=True, min_periods=1).mean().values - w_ref_a3[4])[::step_dec]
    dmx = (hold["Mx_Nm"].rolling(30, center=True, min_periods=1).mean().values - w_ref_a3[0])[::step_dec] * 1e3
    dmy = (hold["My_Nm"].rolling(30, center=True, min_periods=1).mean().values - w_ref_a3[1])[::step_dec] * 1e3
    dmz = (hold["Mz_Nm"].rolling(30, center=True, min_periods=1).mean().values - w_ref_a3[2])[::step_dec] * 1e3

    l1, = ax_b.plot(t_h_d, dfx, color=OI["vermilion"], lw=1.6, label=r"$\Delta F_x$ (N)")
    l2, = ax_b.plot(t_h_d, dfy, color=OI["orange"], lw=1.5, label=r"$\Delta F_y$ (N)")
    ax_b.set_xlim(-0.2, 17.0)
    ax_b.set_ylim(-0.55, 2.35)
    ax_b.set_xlabel("Elapsed hold time (h)")
    ax_b.set_ylabel(r"Lateral force drift $\Delta F_x, \Delta F_y$ (N)", color=OI["vermilion"])
    ax_b.tick_params(axis="y", colors=OI["vermilion"])
    ax_b.grid(True, alpha=0.65)
    ax_b.set_title("(b) Cross-axis drift (unloaded axes, 16.66 h)", fontweight="bold", color=OI["ink"], pad=16)

    ax_b2 = ax_b.twinx()
    l3, = ax_b2.plot(t_h_d, dmx, color=OI["blue"], lw=1.3, ls="--", label=r"$\Delta M_x$ (mN$\cdot$m)")
    l4, = ax_b2.plot(t_h_d, dmy, color=OI["green"], lw=1.3, ls="--", label=r"$\Delta M_y$ (mN$\cdot$m)")
    l5, = ax_b2.plot(t_h_d, dmz, color=OI["purple"], lw=1.5, ls="-.", label=r"$\Delta M_z$ (mN$\cdot$m)")
    ax_b2.set_ylim(-175, 115)
    ax_b2.set_ylabel(r"Moment drift $\Delta M_x, \Delta M_y, \Delta M_z$ (mN$\cdot$m)", color=OI["ink"])

    # Mirror wall clock on top of (b) too
    ax_bt = ax_b.twiny()
    ax_bt.set_xlim(ax_b.get_xlim())
    ax_bt.set_xticks(tick_h)
    ax_bt.set_xticklabels([ct.strftime("%H:%M") for ct in clock_targets], fontsize=7.2, color=OI["slate"])
    ax_bt.tick_params(axis="x", pad=1.5, length=3, colors=OI["slate"])

    lines_b = [l1, l2, l3, l4, l5]
    ax_b.legend(lines_b, [l.get_label() for l in lines_b], loc="upper left",
                ncol=2, frameon=True, framealpha=0.93, edgecolor="#D0D8E0", handlelength=1.8, columnspacing=0.9)

    ax_b2.text(0.025, 0.04,
               "End-of-hold % of M2 box:\n"
               r"$|\Delta F_z|=0.13\%$ (80 N), $|\Delta F_x|=5.1\%$ (40 N)" + "\n"
               r"$|\Delta M_{x,y}|\leq 2.1\%$ (3 N$\cdot$m), $|\Delta M_z|=3.1\%$ (5 N$\cdot$m)",
               transform=ax_b2.transAxes, ha="left", va="bottom", fontsize=6.5, color=OI["ink"], zorder=10,
               bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C5D0DB", lw=0.7, alpha=0.94))

    # ---------------- Panel (c): Loaded Tier-1 vs Unloaded Tier-2 Witness ----------------
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.axhline(0.0, color=OI["grey"], lw=0.8, ls="--", zorder=1)
    Q_hold = hold[ch_mean_cols].rolling(30, center=True, min_periods=1).mean().values - q_ref
    dB = ((Q_hold * signs) / k_r1)[::step_dec]  # N-eq, sign-aligned

    t1_cols = [OI["blue"], OI["green"], OI["sky"]]
    t2_cols = [OI["vermilion"], OI["orange"], OI["purple"]]
    for j in range(3):
        ax_c.plot(t_h_d, dB[:, j], color=t1_cols[j], lw=1.6, ls="-", label=f"T1_{j+1} (loaded)")
    for j in range(3):
        ax_c.plot(t_h_d, dB[:, j + 3], color=t2_cols[j], lw=1.5, ls="--", label=f"T2_{j+1} (unloaded)")

    # Overlay logarithmic relaxation fit on T2_1
    t21_fit = metrics["viscoelastic_fits"]["T2_1_full_16p66h"]["logarithmic"]
    t_s_d = t_h_d * 3600.0
    y_t21_fit = -(t21_fit["a_mN"] + t21_fit["b_mN"] * np.log(1.0 + t_s_d / t21_fit["tau_s"])) * 1e-3
    ax_c.plot(t_h_d, y_t21_fit, color=OI["ink"], lw=1.0, ls=":", zorder=5,
              label=rf"T2$_1$ log fit ($R^2={t21_fit['R2']:.4f}$)")

    ax_c.set_xlim(-0.2, 17.0)
    ax_c.set_ylim(-1.88, 0.86)
    ax_c.set_xlabel("Elapsed hold time (h)")
    ax_c.set_ylabel(r"Channel drift $\Delta b_j$ (N-equivalent)")
    ax_c.grid(True, alpha=0.65)
    ax_c.set_title("(c) Physics decomposition: loaded Tier 1 vs. unloaded Tier 2", fontweight="bold", color=OI["ink"], pad=7)
    ax_c.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.94, edgecolor="#D0D8E0",
                handlelength=1.7, columnspacing=0.8, fontsize=6.8)

    ax_c.text(
        0.025, 0.96,
        "Unloaded T2 witness drifts 3–7× more than loaded T1\n"
        rf"(bolt-seat relaxation, $\tau={t21_fit['tau_s']/3600:.1f}\,\mathrm{{h}}$); T1 signs oppose & cancel in $F_z$",
        transform=ax_c.transAxes, ha="left", va="top",
        fontsize=6.7, color=OI["ink"],
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#C5D0DB", lw=0.7, alpha=0.95),
    )

    # ---------------- Panel (d): Split 86 Hz Loading + Post-Unload & Spacer Recovery ----------------
    sub_gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], width_ratios=[1.0, 1.38], wspace=0.14)
    ax_d1 = fig.add_subplot(sub_gs[0])
    ax_d2 = fig.add_subplot(sub_gs[1])

    # (d1) 86 Hz Loading transient (18.5..26.5 s)
    m_on = (start_raw[:, 0] >= 18.5) & (start_raw[:, 0] <= 26.5)
    ax_d1.plot(start_raw[m_on, 0], W_start_a3[m_on, 5], color=OI["blue"], lw=1.15)
    ax_d1.axhline(w_ref_a3[5], color=OI["slate"], lw=0.8, ls="--")
    ax_d1.axhline(0.0, color=OI["grey"], lw=0.6, ls=":")
    ax_d1.scatter([metrics["event_segmentation"]["load_peak_s"]],
                  [metrics["event_segmentation"]["load_peak_Fz_a3_N"]],
                  s=20, color=OI["vermilion"], zorder=5)
    ax_d1.annotate("Peak\n−15.02 N", xy=(22.30, -15.02), xytext=(23.3, -10.8),
                   fontsize=6.5, color=OI["vermilion"], ha="left",
                   arrowprops=dict(arrowstyle="-|>", color=OI["vermilion"], lw=0.7))
    ax_d1.annotate("Cyl. A\n(−5.2 N)", xy=(20.7, -5.2), xytext=(22.4, -3.3),
                   fontsize=6.4, color=OI["ink"],
                   arrowprops=dict(arrowstyle="-|>", color=OI["slate"], lw=0.6))
    ax_d1.text(24.75, -14.9, "Settled\n−13.61 N", fontsize=6.4, color=OI["ink"], ha="center")
    ax_d1.set_xlim(18.5, 26.5)
    ax_d1.set_ylim(-16.1, 1.2)
    ax_d1.set_xlabel("Elapsed time (s)")
    ax_d1.set_ylabel(r"$F_z$ (N, 86 Hz)")
    ax_d1.grid(True, alpha=0.6)
    ax_d1.set_title("(d1) Loading (86 Hz)", fontweight="bold", color=OI["ink"], pad=7, fontsize=8.8)

    # (d2) Unload & Spacer Re-Addition Recovery Zoom (y-axis on RIGHT to avoid any collision with d1!)
    m_u1 = (end_raw[:, 0] >= 60008.7) & (end_raw[:, 0] <= 60012.5)
    m_u2 = (end_raw[:, 0] >= 60364.0) & (end_raw[:, 0] <= 60377.6)
    x_u1 = end_raw[m_u1, 0] - 60008.7  # 0 .. 3.8
    x_u2 = (end_raw[m_u2, 0] - 60364.0) + 5.2  # 5.2 .. 18.8
    fz_u1 = W_end_a3[m_u1, 5] * 1e3
    fz_u2 = W_end_a3[m_u2, 5] * 1e3
    fz_u1_sm = pd.Series(fz_u1).rolling(13, center=True, min_periods=1).mean().values
    fz_u2_sm = pd.Series(fz_u2).rolling(13, center=True, min_periods=1).mean().values

    ax_d2.plot(x_u1, fz_u1, color=OI["sky"], lw=0.45, alpha=0.45)
    ax_d2.plot(x_u1, fz_u1_sm, color=OI["blue"], lw=1.45)
    ax_d2.plot(x_u2, fz_u2, color=OI["sky"], lw=0.45, alpha=0.45)
    ax_d2.plot(x_u2, fz_u2_sm, color=OI["blue"], lw=1.45)

    # Break indicator between x=3.85 and 5.15
    ax_d2.axvspan(3.88, 5.12, color="#EDF2F7", zorder=2)
    ax_d2.text(4.50, -88.0, "//\n+5.9\nmin", ha="center", va="center", fontsize=6.1,
               color=OI["slate"], fontweight="bold", zorder=4)

    # Reference lines: matched-spacer zero-return (-100.5 mN) & no-spacer (-76.0 mN)
    ax_d2.axhline(-100.5, color=OI["vermilion"], lw=0.85, ls="--", alpha=0.8)
    ax_d2.axhline(-76.0, color=OI["green"], lw=0.85, ls=":", alpha=0.85)

    # Clean, non-overlapping annotations with opaque white backdrops
    bbox_w = dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88)
    ax_d2.annotate("Spacer on\n−99.1 mN", xy=(0.55, -99.1), xytext=(0.2, -125.0),
                   fontsize=6.2, color=OI["vermilion"], ha="left", bbox=bbox_w, zorder=6,
                   arrowprops=dict(arrowstyle="-|>", color=OI["vermilion"], lw=0.65))
    ax_d2.annotate("Spacer off (−75.5 mN)", xy=(6.2, -75.8), xytext=(0.3, -55.0),
                   fontsize=6.2, color=OI["green"], ha="left", bbox=bbox_w, zorder=6,
                   arrowprops=dict(arrowstyle="-|>", color=OI["green"], lw=0.65))
    ax_d2.annotate("Re-added\n−101.0 mN", xy=(10.2, -101.0), xytext=(7.2, -127.0),
                   fontsize=6.2, color=OI["vermilion"], ha="left", bbox=bbox_w, zorder=6,
                   arrowprops=dict(arrowstyle="-|>", color=OI["vermilion"], lw=0.65))
    # Double-headed vertical arrow on spacer step at x=14.4
    ax_d2.annotate("", xy=(14.4, -76.0), xytext=(14.4, -100.5),
                   arrowprops=dict(arrowstyle="<->", color=OI["ink"], lw=0.85), zorder=7)
    ax_d2.text(14.8, -55.5,
               f"Spacer step\n{metrics['event_segmentation']['spacer_mean_N_a3']*1e3:.1f} mN\n"
               f"({metrics['event_segmentation']['spacer_mean_g_gain_corrected']:.2f} g)",
               fontsize=6.1, color=OI["ink"], ha="center", va="top", zorder=7,
               bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#C5D0DB", lw=0.6, alpha=0.94))

    ax_d2.yaxis.tick_right()
    ax_d2.yaxis.set_label_position("right")
    ax_d2.set_xlim(-0.2, 19.0)
    ax_d2.set_ylim(-136, -46)
    ax_d2.set_xticks([0.0, 2.0, 5.2, 10.2, 15.2])
    ax_d2.set_xticklabels(["0 s", "+2 s", "+355 s", "+360 s", "+365 s"], fontsize=6.9)
    ax_d2.set_xlabel("Time after unload (cylinders off)")
    ax_d2.set_ylabel(r"Unloaded $F_z$ offset (mN)")
    ax_d2.grid(True, alpha=0.6)
    ax_d2.set_title("(d2) Zero-return & spacer steps", fontweight="bold", color=OI["ink"], pad=7, fontsize=8.8)

    pdf_out = OUT_DIR / "m2_creep_study.pdf"
    png_out = OUT_DIR / "m2_creep_study.png"
    fig.savefig(pdf_out)
    fig.savefig(png_out, dpi=300)
    if update_docs_image:
        shutil.copy2(png_out, PAPER_FIG_DIR / "m2_creep_study.png")
    plt.close(fig)
    print(f"Wrote {pdf_out} and {png_out}")


def make_diagnostic_figure(df1, start_raw, end_raw, W_start_a3, W_end_a3,
                           t_start_local, t_load_settled, w_ref_a3, q_ref, k_r1, signs, metrics):
    fig = plt.figure(figsize=(10.6, 7.2), dpi=300)
    gs = GridSpec(2, 2, figure=fig, left=0.075, right=0.935, top=0.935, bottom=0.075,
                  wspace=0.29, hspace=0.34)

    # ---------------- Panel (a): Log-time Fz creep (5 s .. 60,000 s) + models ----------------
    ax_a = fig.add_subplot(gs[0, 0])
    hold = df1[(df1["elapsed_s"] >= 28.0) & (df1["elapsed_s"] <= 59995.0)].copy()
    t_s = hold["elapsed_s"].values - t_load_settled
    y_mN = -(hold["Fz_N"].values - w_ref_a3[5]) * 1e3
    # Log-spaced bin means for clean log-time display + raw scatter
    bins = np.logspace(np.log10(5.0), np.log10(59970.0), 140)
    bx, by = [], []
    for i in range(len(bins) - 1):
        m = (t_s >= bins[i]) & (t_s < bins[i + 1])
        if m.any():
            bx.append(np.sqrt(bins[i] * bins[i + 1]))
            by.append(float(np.mean(y_mN[m])))
    ax_a.axhline(0.0, color=OI["grey"], lw=0.7, ls="--")
    ax_a.axvline(1800.0, color=OI["slate"], lw=0.7, ls=":", alpha=0.8)
    ax_a.axvline(3600.0, color=OI["slate"], lw=0.7, ls=":", alpha=0.8)
    ax_a.semilogx(bx, by, color=OI["blue"], lw=1.7, label="Measured compressive drift (log-binned)")

    # Overlay 0-60 min fits extrapolated gently to 2 h
    t_fit = np.logspace(np.log10(5.0), np.log10(3600.0), 200)
    f60 = metrics["viscoelastic_fits"]["Fz_0_60min_free"]
    kv = f60["kelvin_voigt"]
    lg = f60["logarithmic"]
    fn = f60["findley"]
    ax_a.semilogx(t_fit, kv["a_mN"] + kv["A_mN"] * (1.0 - np.exp(-t_fit / kv["tau_s"])),
                  color=OI["vermilion"], lw=1.4, ls="--", label=f"Kelvin–Voigt 0–1 h ($R^2={kv['R2']:.3f}$)")
    ax_a.semilogx(t_fit, lg["a_mN"] + lg["b_mN"] * np.log(1.0 + t_fit / lg["tau_s"]),
                  color=OI["green"], lw=1.25, ls="-.", label=f"Logarithmic 0–1 h ($R^2={lg['R2']:.3f}$)")
    ax_a.semilogx(t_fit, fn["c0_mN"] + fn["c_mN_per_sn"] * (t_fit ** fn["n"]),
                  color=OI["orange"], lw=1.2, ls=":", label=f"Findley 0–1 h ($R^2={fn['R2']:.3f}$)")

    ax_a.text(1800 * 0.92, 118, "30 min", rotation=90, ha="right", va="top", fontsize=6.7, color=OI["slate"])
    ax_a.text(3600 * 1.08, 118, "1 h", rotation=90, ha="left", va="top", fontsize=6.7, color=OI["slate"])
    ax_a.annotate("Overnight room-temp\n& zero-drift regime", xy=(25000, 56), xytext=(2200, 76),
                  fontsize=6.8, color=OI["ink"],
                  arrowprops=dict(arrowstyle="-|>", color=OI["slate"], lw=0.7))
    ax_a.set_xlim(5, 70000)
    ax_a.set_ylim(-12, 132)
    ax_a.set_xlabel("Hold time $t$ (s, log scale)")
    ax_a.set_ylabel(r"Compressive drift $-\Delta F_z$ (mN)")
    ax_a.grid(True, which="both", alpha=0.5)
    ax_a.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#D0D8E0", fontsize=6.8)
    ax_a.set_title("(a) Log-time creep curve & 0–1 h viscoelastic fits", fontweight="bold", color=OI["ink"], pad=7)

    ax_a2 = ax_a.twinx()
    fz0_mN = abs(w_ref_a3[5]) * 1e3
    ax_a2.set_ylim(-12 / fz0_mN * 100.0, 132 / fz0_mN * 100.0)
    ax_a2.set_ylabel("% of applied load", color=OI["slate"], fontsize=7.8)
    ax_a2.tick_params(axis="y", colors=OI["slate"])

    # ---------------- Panel (b): Hourly per-channel noise SD stability ----------------
    ax_b = fig.add_subplot(gs[0, 1])
    hsd = metrics["noise_stability"]["hourly_sd"]
    xh = [d["t_mid_h"] for d in hsd]
    cols6 = [OI["blue"], OI["green"], OI["sky"], OI["vermilion"], OI["orange"], OI["purple"]]
    styles6 = ["-", "-", "-", "--", "--", "--"]
    for i, c in enumerate(CH_NAMES):
        yh = [d["median_sd_counts"][c] for d in hsd]
        ax_b.plot(xh, yh, color=cols6[i], ls=styles6[i], lw=1.4, marker="o", ms=2.8, label=c)

    # Shade overnight quiet window (00:00..07:00 local -> hold hours ~3.2..10.2)
    ax_b.axvspan(3.2, 10.2, color="#EDF4FB", alpha=0.6, zorder=0)
    ax_b.text(6.7, 98.2, "Overnight quiet\n(00:00–07:00)", ha="center", va="top", fontsize=6.8, color=OI["slate"])
    ax_b.text(14.0, 98.2, "Daytime\nfloor vib.", ha="center", va="top", fontsize=6.8, color=OI["blue"])

    ax_b.set_xlim(0, 16.8)
    ax_b.set_ylim(80, 100)
    ax_b.set_xlabel("Elapsed hold time (h)")
    ax_b.set_ylabel("Hourly median 1-s count SD (counts)")
    ax_b.grid(True, alpha=0.6)
    ax_b.legend(loc="lower left", ncol=3, frameon=True, framealpha=0.92, edgecolor="#D0D8E0", fontsize=7.0)
    ax_b.set_title("(b) Multi-hour ADC noise SD stability (5.20M frames, 0 glitches)", fontweight="bold", color=OI["ink"], pad=7)

    # ---------------- Panel (c): Unloaded Tier-2 Logarithmic Bolt-Relaxation Witness ----------------
    ax_c = fig.add_subplot(gs[1, 0])
    step_dec = 15
    t_h_d = ((hold["elapsed_s"].values - t_load_settled) / 3600.0)[::step_dec]
    t_s_d = t_h_d * 3600.0
    for ch, col, lbl in [("T2_1", OI["vermilion"], r"$|\Delta b_{\mathrm{T2\_1}}|$"),
                         ("T2_2", OI["orange"], r"$|\Delta b_{\mathrm{T2\_2}}|$")]:
        q0_c = float(q_ref[CH_NAMES.index(ch)])
        y_N = np.abs((hold[f"{ch}_mean"].values - q0_c) / k_r1)[::step_dec]
        f_lg = metrics["viscoelastic_fits"][f"{ch}_full_16p66h"]["logarithmic"]
        y_hat = (f_lg["a_mN"] + f_lg["b_mN"] * np.log(1.0 + t_s_d / f_lg["tau_s"])) * 1e-3
        ax_c.plot(t_h_d, y_N, color=col, lw=1.7, label=f"{lbl} measured")
        ax_c.plot(t_h_d, y_hat, color=OI["ink"], lw=1.0, ls="--",
                  label=rf"{ch} log fit ($\tau={f_lg['tau_s']/3600:.2f}\,\mathrm{{h}}$, $R^2={f_lg['R2']:.4f}$)")

    # Plot pre-creep unloaded a3 -> creep_start witness increment at t = -1.3 h!
    dz_pre_t21 = abs(metrics["pre_session_zero_witness"]["a3_to_creep_start_Neq"]["T2_1"])
    dz_pre_t22 = abs(metrics["pre_session_zero_witness"]["a3_to_creep_start_Neq"]["T2_2"])
    ax_c.scatter([-1.3, -1.3], [-dz_pre_t21, -dz_pre_t22], s=28, marker="s",
                 color=[OI["vermilion"], OI["orange"]], edgecolor="black", lw=0.6, zorder=6)
    ax_c.axvline(0.0, color=OI["grey"], lw=0.8, ls=":")
    ax_c.annotate("Pre-run unloaded\nzero drift (a3→start,\n−1.3 h, no load!)",
                  xy=(-1.3, -dz_pre_t21), xytext=(1.5, -0.58),
                  fontsize=6.7, color=OI["ink"],
                  bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#C5D0DB", lw=0.65),
                  arrowprops=dict(arrowstyle="-|>", color=OI["vermilion"], lw=0.75))

    ax_c.set_xlim(-2.0, 17.0)
    ax_c.set_ylim(-0.78, 1.85)
    ax_c.set_xlabel("Time relative to load placement (h)")
    ax_c.set_ylabel(r"Unloaded Tier-2 drift relative to $t=0$ (N-eq)")
    ax_c.grid(True, alpha=0.6)
    ax_c.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#D0D8E0", fontsize=6.6)
    ax_c.set_title("(c) Unloaded Tier-2 bolt-seat relaxation witness", fontweight="bold", color=OI["ink"], pad=7)

    # ---------------- Panel (d): Full 7.5-min post-unload forensic timeline (Fz + Fx) ----------------
    sub_gs = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], height_ratios=[1.25, 1.0], hspace=0.14)
    ax_d1 = fig.add_subplot(sub_gs[0])
    ax_d2 = fig.add_subplot(sub_gs[1], sharex=ax_d1)

    post = df1[df1["elapsed_s"] >= 60000.0].copy()
    tp = post["elapsed_s"].values - 60008.8  # seconds since cylinders cleared!

    # Plot Fz zoomed on unloaded band (-130 to -50 mN)
    ax_d1.plot(tp, post["Fz_N"].values * 1e3, color=OI["blue"], lw=1.15)
    ax_d1.axhline(-100.5, color=OI["vermilion"], lw=0.8, ls="--", alpha=0.75)
    ax_d1.axhline(-76.3, color=OI["green"], lw=0.8, ls=":", alpha=0.8)
    ax_d1.axvline(0.0, color=OI["slate"], lw=0.7, ls=":")
    ax_d1.axvline(60366.7 - 60008.8, color=OI["vermilion"], lw=0.8, ls=":")

    bbox_w = dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.9)
    ax_d1.annotate("Unload + spacer off", xy=(1.3, -75.5), xytext=(28, -50),
                   fontsize=6.5, color=OI["green"], bbox=bbox_w,
                   arrowprops=dict(arrowstyle="-|>", color=OI["green"], lw=0.65))
    ax_d1.annotate("Spacer re-added\n(−25.2 mN, 2.5 g)", xy=(358.0, -101.1), xytext=(215, -124),
                   fontsize=6.5, color=OI["vermilion"], bbox=bbox_w,
                   arrowprops=dict(arrowstyle="-|>", color=OI["vermilion"], lw=0.65))
    ax_d1.annotate("No spacer\n(−77 mN @ Fx=2.01 N)", xy=(95, -77.0), xytext=(95, -110),
                   fontsize=6.3, color=OI["ink"], ha="center", bbox=bbox_w,
                   arrowprops=dict(arrowstyle="-|>", color=OI["slate"], lw=0.6))
    ax_d1.set_ylim(-136, -40)
    ax_d1.set_ylabel(r"$F_z$ (mN)")
    ax_d1.grid(True, alpha=0.6)
    ax_d1.tick_params(labelbottom=False)
    ax_d1.set_title("(d) Post-unload forensic timeline (final 7.5 min)", fontweight="bold", color=OI["ink"], pad=7)

    # Bottom: Fx showing bench/cable handling transitions
    ax_d2.plot(tp, post["Fx_N"].values, color=OI["vermilion"], lw=1.15, label=r"$F_x$ (N)")
    ax_d2.axhline(2.014, color=OI["slate"], lw=0.7, ls="--", alpha=0.7)
    ax_d2.axvline(0.0, color=OI["slate"], lw=0.7, ls=":")
    ax_d2.axvline(60366.7 - 60008.8, color=OI["vermilion"], lw=0.8, ls=":")
    ax_d2.text(90, 2.09, "Undisturbed Fx = +2.01 N", fontsize=6.4, color=OI["slate"], ha="center")
    ax_d2.annotate("Desk / cable\ndisturbance", xy=(260, 1.43), xytext=(125, 1.33),
                   fontsize=6.4, color=OI["ink"], ha="center", bbox=bbox_w,
                   arrowprops=dict(arrowstyle="-|>", color=OI["slate"], lw=0.6))
    ax_d2.set_xlim(-12, 450)
    ax_d2.set_ylim(1.22, 2.24)
    ax_d2.set_xlabel("Time after unload (s)")
    ax_d2.set_ylabel(r"$F_x$ (N)")
    ax_d2.grid(True, alpha=0.6)

    pdf_out = OUT_DIR / "m2_creep_diagnostics.pdf"
    png_out = OUT_DIR / "m2_creep_diagnostics.png"
    fig.savefig(pdf_out)
    fig.savefig(png_out, dpi=300)
    plt.close(fig)
    print(f"Wrote {pdf_out} and {png_out}")


if __name__ == "__main__":
    main()
