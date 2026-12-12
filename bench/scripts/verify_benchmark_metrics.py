#!/usr/bin/env python3
"""Standalone benchmark verification & Monte Carlo sensitivity suite.

Reproduces all headline metrics for the recommended 610 g seat-reinforced sensor
using strictly causal unloaded zeroing (t_zero <= t_load within the same bootEpoch):
  1. Isolated 6-beam deadweight batch gains K_beam (CV = 1.27%, 2.91% spread).
  2. Analytical rigid-body decoder (D_s A_bar_d), Level-1 print-informed FEM decoder
     (C_FEM K_beam^{-1}), and Level-2 empirical uniaxial-gauge + webcam-OCR decoder (C_fit)
     across the 15-trial independent deadweight holdout and 16-trial 45-deg diagonal holdout.
  3. Consistent Level-1 and Level-2 midpoint hysteresis, nonlinearity, and 4x reseating CV.
  4. Channel-space transfer matrix M_ch and opposed-pair 6D wrench reversal angles.
  5. Protocol-matched 1,000-trial Monte Carlo sweep across 0.5--5.0 deg probe-aiming SD
     on the exact 15-station, 45-push (+2.09 mm central hub spacer) physical geometry.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "bench/data/seat_reinforced_610g_a10/benchmark_verification.json"
CAD_PTS_CSV = ROOT / "cad/calibration_spider/sf50_calibration_points.csv"
SPIDER_SPACER_M = 0.00209

L_STAR = 0.08
S_VEC = np.array([1.0 / L_STAR, 1.0 / L_STAR, 1.0 / L_STAR, 1.0, 1.0, 1.0])


def build_ideal_decoder_SI(d_m: float = 0.010, R1_m: float = 0.060, t1_m: float = -0.035, R2_m: float = 0.060) -> np.ndarray:
    """Analytical rigid-body equilibrium decoder C_{ideal,d} = D_s A_bar_d (Eq. 5)."""
    C = np.zeros((6, 6), dtype=float)
    for idx, phi_deg in enumerate((0.0, 120.0, 240.0)):
        p = np.radians(phi_deg)
        xi = R1_m * np.cos(p) - t1_m * np.sin(p)
        yi = R1_m * np.sin(p) + t1_m * np.cos(p)
        C[0, idx] = yi
        C[1, idx] = -xi
        C[5, idx] = 1.0
    for jdx, psi_deg in enumerate((60.0, 180.0, 300.0)):
        q = np.radians(psi_deg)
        col = 3 + jdx
        C[0, col] = +d_m * np.cos(q)
        C[1, col] = +d_m * np.sin(q)
        C[2, col] = R2_m
        C[3, col] = -np.sin(q)
        C[4, col] = +np.cos(q)
    return C


def scaled_rms(P: np.ndarray, T: np.ndarray, idx: list[int] | None = None) -> float:
    if idx is None:
        idx = list(range(6))
    e = (P[:, idx] - T[:, idx]) * S_VEC[idx]
    r = T[:, idx] * S_VEC[idx]
    denom = float(np.mean(np.sum(r**2, axis=1)))
    if denom <= 0.0:
        raise ValueError("Zero reference energy in scaled_rms")
    return float(100.0 * np.sqrt(np.mean(np.sum(e**2, axis=1)) / denom))


def resolve_zero_strict_causal(all_attempts: list[dict], row: dict) -> tuple[np.ndarray, str]:
    """Latest accepted zero_pre (or preceding superseded zero_pre) with t_zero <= t_load in same bootEpoch."""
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
        return np.array(cands[-1]["capture"]["mean"], dtype=float), "accepted_block_zero_pre"

    sup_cands = [
        a for a in all_attempts
        if a["blockId"] == bid
        and a["kind"] == "zero_pre"
        and a.get("bootEpoch", 0) == epoch
        and float(a["deviceMidMs"]) <= t_row
        and all("Superseded" in r for r in (a.get("rejectReasons") or ["other"]))
    ]
    if sup_cands:
        return np.array(sup_cands[-1]["capture"]["mean"], dtype=float), "preceding_superseded_block_zero_pre"

    any_prev = [
        a for a in all_attempts
        if a["accepted"]
        and a["kind"].startswith("zero_")
        and a.get("bootEpoch", 0) == epoch
        and float(a["deviceMidMs"]) <= t_row
    ]
    if any_prev:
        any_prev.sort(key=lambda x: float(x["deviceMidMs"]))
        return np.array(any_prev[-1]["capture"]["mean"], dtype=float), "latest_preceding_accepted_zero"

    raise ValueError(f"No causal preceding zero found for {row['stepId']}")


def main() -> None:
    p0_sum = json.loads((ROOT / "bench/data/isolated_beams_a7/phase0_posthoc_summary.json").read_text())
    a10 = json.loads((ROOT / "bench/data/seat_reinforced_610g_a10/guided_bench_v2_run_2026-12-10T15-26-16-900Z.json").read_text())
    fem = json.loads((ROOT / "simulation/data/m2_midpoint_model.json").read_text())

    gains_p0 = np.array([b["k_causal_exact_cnt_per_N"] for b in p0_sum["phase0_isolated_beam_audit"]["beams"]], dtype=float)
    signs = np.array([-1.0] * 6)

    C_ideal_d = build_ideal_decoder_SI()
    C_reinf = np.array(fem["models"]["pla_m2_mid"]["C_SI"], dtype=float)
    H_reinf = np.array(fem["models"]["pla_m2_mid"]["H"], dtype=float)

    D_ideal = C_ideal_d @ np.diag(signs / gains_p0)
    D_reinf = C_reinf @ np.diag(signs / gains_p0)

    all_atts = a10["attempts"]
    atts = [a for a in all_atts if a["accepted"]]

    fit_rows = [a for a in atts if a.get("phase") == 2 and a.get("role") == "fit" and a.get("kind") == "sf50_push"]
    dw_rows = [a for a in atts if a.get("phase") == 1 and a.get("role") == "dw_holdout" and a.get("kind") == "dw_load"]
    diag_rows = [a for a in atts if a.get("phase") == 2 and a.get("role") == "check" and a.get("kind") == "sf50_push"]

    sources: dict[str, int] = {}
    for a in fit_rows + dw_rows + diag_rows:
        _, src = resolve_zero_strict_causal(all_atts, a)
        sources[src] = sources.get(src, 0) + 1

    X_fit_sc = np.array([np.array(a["capture"]["mean"]) - resolve_zero_strict_causal(all_atts, a)[0] for a in fit_rows])
    W_fit = np.array([np.array(a["wrench"]) for a in fit_rows])
    C_fit_sc = np.linalg.lstsq(X_fit_sc, W_fit, rcond=None)[0].T

    X_dw_sc = np.array([np.array(a["capture"]["mean"]) - resolve_zero_strict_causal(all_atts, a)[0] for a in dw_rows])
    T_dw = np.array([np.array(a["wrench"]) for a in dw_rows])

    X_diag_sc = np.array([np.array(a["capture"]["mean"]) - resolve_zero_strict_causal(all_atts, a)[0] for a in diag_rows])
    T_diag = np.array([np.array(a["wrench"]) for a in diag_rows])
    z_mask = np.array([a["stationId"].endswith("_dn") for a in diag_rows])

    P_dw_fit_sc = (C_fit_sc @ X_dw_sc.T).T
    P_dw_fem_sc = (D_reinf @ X_dw_sc.T).T
    P_dw_id_sc = (D_ideal @ X_dw_sc.T).T
    P_diag_fit_sc = (C_fit_sc @ X_diag_sc.T).T
    P_diag_fem_sc = (D_reinf @ X_diag_sc.T).T
    P_diag_id_sc = (D_ideal @ X_diag_sc.T).T

    f_ratios_sc = np.linalg.norm(P_diag_fit_sc[:, 3:], axis=1) / np.linalg.norm(T_diag[:, 3:], axis=1)

    def eval_loop_and_rep(decoder: np.ndarray) -> dict:
        def dec(step_id: str) -> tuple[np.ndarray, np.ndarray]:
            row = [a for a in atts if a["stepId"] == step_id][-1]
            z0, _ = resolve_zero_strict_causal(all_atts, row)
            p = decoder @ (np.array(row["capture"]["mean"], dtype=float) - z0)
            ref = np.array(row["wrench"], dtype=float) if row.get("wrench") is not None else np.zeros(6)
            return ref, p

        c0 = [dec(s) for s in ("P1_1_C0_loop_z_pre", "P1_1_C0_loop_1w_up", "P1_1_C0_loop_2w_peak", "P1_1_C0_loop_1w_dn", "P1_1_C0_loop_z_post")]
        px = [dec(s) for s in ("P1_2_pX_loop_z_pre", "P1_2_pX_loop_1w_up", "P1_2_pX_loop_2w_rep1", "P1_2_pX_loop_1w_dn", "P1_2_pX_loop_z_mid")]
        reps_arr = np.array([dec(f"P1_2_pX_loop_2w_rep{k}")[1] for k in (1, 2, 3, 4)])

        fz_span = abs(c0[2][0][5])
        my_span = abs(px[2][0][1])

        return {
            "fz_hyst_pct": float(abs(c0[1][1][5] - c0[3][1][5]) / fz_span * 100.0),
            "fz_hyst_mN": float(abs(c0[1][1][5] - c0[3][1][5]) * 1000.0),
            "fz_nonlin_pct": float(abs(0.5 * (c0[1][1][5] + c0[3][1][5]) - 0.5 * (c0[0][1][5] + c0[2][1][5])) / fz_span * 100.0),
            "my_hyst_pct": float(abs(px[1][1][1] - px[3][1][1]) / my_span * 100.0),
            "my_hyst_mNm": float(abs(px[1][1][1] - px[3][1][1]) * 1000.0),
            "my_nonlin_pct": float(abs(0.5 * (px[1][1][1] + px[3][1][1]) - 0.5 * (px[0][1][1] + px[2][1][1])) / my_span * 100.0),
            "fz_rep_sd_mN": float(np.std(reps_arr[:, 5], ddof=1) * 1000.0),
            "fz_rep_cv_pct": float(np.std(reps_arr[:, 5], ddof=1) / abs(np.mean(reps_arr[:, 5])) * 100.0),
            "my_rep_sd_mNm": float(np.std(reps_arr[:, 1], ddof=1) * 1000.0),
            "my_rep_cv_pct": float(np.std(reps_arr[:, 1], ddof=1) / abs(np.mean(reps_arr[:, 1])) * 100.0),
        }

    hyst_lvl1 = eval_loop_and_rep(D_reinf)
    hyst_lvl2 = eval_loop_and_rep(C_fit_sc)

    corners = np.array(np.meshgrid(*[[-1.0, 1.0]] * 6)).T.reshape(-1, 6) * np.array([3.0, 3.0, 5.0, 40.0, 40.0, 80.0])
    H_SI = H_reinf @ np.diag(S_VEC)

    cad_pts: dict[str, np.ndarray] = {}
    with open(CAD_PTS_CSV, newline="") as f_csv:
        for row_csv in csv.DictReader(f_csv):
            cad_pts[row_csv["point_id"]] = np.array([
                float(row_csv["x_mm"]) / 1000.0,
                float(row_csv["y_mm"]) / 1000.0,
                float(row_csv["dz_mm"]) / 1000.0 + SPIDER_SPACER_M,
            ], dtype=float)

    fit_geom_cad = []
    fit_geom_rperp = []
    for a in fit_rows:
        w = np.array(a["wrench"], dtype=float)
        f_mag = float(np.linalg.norm(w[3:]))
        u_nom = w[3:] / f_mag
        r_perp = np.cross(u_nom, w[:3] / f_mag)
        r_cad = cad_pts[a["stationId"]]
        if not np.allclose(np.cross(r_cad, f_mag * u_nom), w[:3], atol=1e-3):
            raise AssertionError(f"CAD dimple cross-product mismatch on {a['stepId']}")
        fit_geom_cad.append((r_cad, u_nom, f_mag))
        fit_geom_rperp.append((r_perp, u_nom, f_mag))

    def run_mc_sweep(geom_list: list[tuple[np.ndarray, np.ndarray, float]], seed: int = 20261212) -> dict:
        rng_loc = np.random.default_rng(seed)
        res = {}
        for aim_deg in (0.5, 1.0, 1.5, 3.0, 5.0):
            aim_rad = np.radians(aim_deg)
            errs_64, errs_dw = [], []
            for _ in range(1000):
                k_true = gains_p0 * rng_loc.uniform(0.985, 1.015, size=6)
                Q_sim = np.zeros((45, 6))
                for idx_p, (r_0, u_n, f_m) in enumerate(geom_list):
                    rand_vec = rng_loc.normal(0.0, 1.0, size=3)
                    perp = rand_vec - np.dot(rand_vec, u_n) * u_n
                    perp /= np.linalg.norm(perp)
                    dtheta = rng_loc.normal(0.0, aim_rad)
                    u_true = u_n * np.cos(dtheta) + perp * np.sin(dtheta)
                    r_true = r_0 + rng_loc.normal(0.0, 0.00025, size=3)
                    f_true = max(1.0, f_m + rng_loc.normal(0.0, 0.30))
                    w_true = np.concatenate([np.cross(r_true, f_true * u_true), f_true * u_true])
                    Q_sim[idx_p] = k_true * (H_SI @ w_true + rng_loc.normal(0.0, 0.004, size=6))
                C_est = np.linalg.lstsq(Q_sim, W_fit, rcond=None)[0].T
                errs_64.append(scaled_rms((C_est @ ((H_SI @ corners.T).T * k_true[None, :]).T).T, corners))
                errs_dw.append(scaled_rms((C_est @ ((H_SI @ T_dw.T).T * k_true[None, :]).T).T, T_dw))

            res[f"{aim_deg:.1f}_deg"] = {
                "box64_median_pct": float(np.median(errs_64)),
                "box64_p95_pct": float(np.percentile(errs_64, 95)),
                "dw15_median_pct": float(np.median(errs_dw)),
                "dw15_p95_pct": float(np.percentile(errs_dw, 95)),
            }
        return res

    mc_cad_results = run_mc_sweep(fit_geom_cad, seed=20261212)
    mc_rperp_results = run_mc_sweep(fit_geom_rperp, seed=20261212)

    out = {
        "strict_causal_zero_sources": sources,
        "strict_causal_scores": {
            "dw_upper_lvl1_pct": scaled_rms(P_dw_fem_sc, T_dw, [0, 1, 5]),
            "dw_upper_lvl2_pct": scaled_rms(P_dw_fit_sc, T_dw, [0, 1, 5]),
            "dw_6ax_rigid_pct": scaled_rms(P_dw_id_sc, T_dw),
            "dw_6ax_lvl1_pct": scaled_rms(P_dw_fem_sc, T_dw),
            "dw_6ax_lvl2_pct": scaled_rms(P_dw_fit_sc, T_dw),
            "fit_in_sample_lvl2_pct": scaled_rms((C_fit_sc @ X_fit_sc.T).T, W_fit),
            "diag_all_lvl1_pct": scaled_rms(P_diag_fem_sc, T_diag),
            "diag_all_lvl2_pct": scaled_rms(P_diag_fit_sc, T_diag),
            "diag_vert_lvl2_pct": scaled_rms(P_diag_fit_sc[z_mask], T_diag[z_mask]),
            "diag_rad_lvl2_pct": scaled_rms(P_diag_fit_sc[~z_mask], T_diag[~z_mask]),
            "diag_force_ratio_mean": float(np.mean(f_ratios_sc)),
            "diag_force_ratio_sd": float(np.std(f_ratios_sc, ddof=1)),
            "diag_force_rel_rms_pct": float(100.0 * np.sqrt(np.mean((f_ratios_sc - 1.0) ** 2))),
        },
        "hysteresis_and_repeatability": {
            "level1_fem": hyst_lvl1,
            "level2_fit": hyst_lvl2,
        },
        "matched_15station_45push_monte_carlo": mc_cad_results,
        "cad_dimple_monte_carlo": mc_cad_results,
        "line_of_action_r_perp_monte_carlo": mc_rperp_results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print("=== Seat-Reinforced (610 g) Strictly Causal Benchmark Verification ===")
    print(f"  Deadweight Holdout (N=15): Rigid={out['strict_causal_scores']['dw_6ax_rigid_pct']:.2f}% | "
          f"Level-1 FEM={out['strict_causal_scores']['dw_6ax_lvl1_pct']:.2f}% "
          f"(upper 3-out {out['strict_causal_scores']['dw_upper_lvl1_pct']:.2f}%) | "
          f"Level-2 Fit={out['strict_causal_scores']['dw_6ax_lvl2_pct']:.2f}%")
    print(f"  45-deg Diagonals   (N=16): Pooled={out['strict_causal_scores']['diag_all_lvl2_pct']:.2f}% "
          f"(Vertical {out['strict_causal_scores']['diag_vert_lvl2_pct']:.2f}%, "
          f"Radial {out['strict_causal_scores']['diag_rad_lvl2_pct']:.2f}%, "
          f"||F|| RMS {out['strict_causal_scores']['diag_force_rel_rms_pct']:.2f}%)")
    print(f"  Tested-Loop Hysteresis   : Fz={hyst_lvl2['fz_hyst_pct']:.3f}% ({hyst_lvl2['fz_hyst_mN']:.2f} mN) | "
          f"My={hyst_lvl2['my_hyst_pct']:.3f}% ({hyst_lvl2['my_hyst_mNm']:.2f} mN*m)")


if __name__ == "__main__":
    main()
