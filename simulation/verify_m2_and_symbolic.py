#!/usr/bin/env python3
"""
Symbolic, infill-sweep, and Monte Carlo verification suite:
1. SymPy symbolic derivation of the ideal 3+3 static equilibrium map W = A_ideal * b
   and closed-form singular values of H_ideal = A_ideal^{-1} D_s.
2. Verification of the 29-solve, 15-configuration 64-subcell 3D continuum FEM infill
   optimization sweep (simulation/data/infill_pareto_study.json: travel recovery eta_u,
   Shapley plate attribution, coarse-mesh 66.7% neck stress & 9.9 MPa shell tension).
3. Exact 500-trial Monte Carlo benchmark of Route 1 (single deadweight: 17.17% rigid vs
   2.69% FEM) and Route 2 (bolt-on Dimple Spider) on the 430k-tet midpoint model.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import sympy as sp

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_JSON = DATA_DIR / "m2_verification.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def verify_ideal_3plus3_symbolic():
    R1, t1, R2, Ls = sp.symbols("R_1 t_1 R_2 L_*", positive=True)
    # Upper Tier 1 at phi_k = 0, 120, 240 deg; live port at r_k = R1*e_r(phi_k) + t1*e_t(phi_k)
    # Lower Tier 2 at psi_k = 60, 180, 300 deg; tangential unit vector e_t(psi_k) = (-sin psi_k, cos psi_k, 0)
    upper_angles = [sp.Integer(0), 2 * sp.pi / 3, 4 * sp.pi / 3]
    lower_angles = [sp.pi / 3, sp.pi, 5 * sp.pi / 3]

    # Build A_ideal mapping bridge forces b = [b1, b2, b3, b4, b5, b6]^T to W = [Mx, My, Mz, Fx, Fy, Fz]^T
    # (neglecting the small vertical flange offset d between Tier-1 plane and flange O for pure stage-decoupled ideal check)
    A = sp.zeros(6, 6)
    for k, phi in enumerate(upper_angles):
        xk = sp.simplify(R1 * sp.cos(phi) - t1 * sp.sin(phi))
        yk = sp.simplify(R1 * sp.sin(phi) + t1 * sp.cos(phi))
        # Vertical reaction b_k along +z produces F_z = +b_k, M_x = y_k * b_k, M_y = -x_k * b_k
        A[0, k] = yk
        A[1, k] = -xk
        A[5, k] = 1

    for k, psi in enumerate(lower_angles):
        # Tangential reaction b_{3+k} along e_t(psi) = (-sin psi, cos psi, 0) at radius R2
        # Produces F_x = -sin(psi)*b, F_y = cos(psi)*b, M_z = R2 * b
        A[2, 3 + k] = R2
        A[3, 3 + k] = -sp.sin(psi)
        A[4, 3 + k] = sp.cos(psi)

    Ds = sp.diag(Ls, Ls, Ls, 1, 1, 1)
    # Normalized map: W_bar = D_s^{-1} A b  =>  b = H_ideal * W_bar where H_ideal = A^{-1} D_s
    A_bar = sp.simplify(Ds.inv() * A)
    H_ideal = sp.simplify(A_bar.inv())

    # Check A_bar * A_bar^T (should be purely diagonal!)
    Gram_Abar = sp.simplify(A_bar * A_bar.T)
    Gram_H = sp.simplify(H_ideal.T * H_ideal)

    # Diagonal entries of Gram_H = sigma^2 for each wrench axis [Mx/L*, My/L*, Mz/L*, Fx, Fy, Fz]
    rho1 = sp.sqrt(R1**2 + t1**2)
    expected_sigmas = [
        sp.sqrt(sp.Rational(2, 3)) * Ls / rho1,   # Mx/L*
        sp.sqrt(sp.Rational(2, 3)) * Ls / rho1,   # My/L*
        Ls / (sp.sqrt(3) * R2),                   # Mz/L*
        sp.sqrt(sp.Rational(2, 3)),               # Fx
        sp.sqrt(sp.Rational(2, 3)),               # Fy
        1 / sp.sqrt(3),                           # Fz
    ]

    for i, exp_s in enumerate(expected_sigmas):
        diff = sp.simplify(Gram_H[i, i] - exp_s**2)
        assert diff == 0, f"Mismatch on axis {i}: {Gram_H[i, i]} vs {exp_s**2}"
    # Verify off-diagonals are strictly zero
    for i in range(6):
        for j in range(6):
            if i != j:
                assert sp.simplify(Gram_H[i, j]) == 0, f"Nonzero off-diagonal ({i},{j}): {Gram_H[i, j]}"

    subs = {R1: sp.Rational(60, 1000), t1: sp.Rational(35, 1000), R2: sp.Rational(60, 1000), Ls: sp.Rational(80, 1000)}
    num_sigmas = {
        "Mx_bar": float(expected_sigmas[0].subs(subs)),
        "My_bar": float(expected_sigmas[1].subs(subs)),
        "Mz_bar": float(expected_sigmas[2].subs(subs)),
        "Fx": float(expected_sigmas[3].subs(subs)),
        "Fy": float(expected_sigmas[4].subs(subs)),
        "Fz": float(expected_sigmas[5].subs(subs)),
    }
    kappa_ideal = max(num_sigmas.values()) / min(num_sigmas.values())

    return {
        "Gram_Abar_diagonal": [str(Gram_Abar[i, i]) for i in range(6)],
        "Gram_H_diagonal": [str(Gram_H[i, i]) for i in range(6)],
        "singular_values_numeric": num_sigmas,
        "sigma_min_ideal": min(num_sigmas.values()),
        "sigma_max_ideal": max(num_sigmas.values()),
        "kappa_ideal": kappa_ideal,
    }


def make_spider_stations(mode: str = "17_push"):
    """Return list of (r_m, u_unit, nominal_F_N) for the bolt-on Dimple Spider."""
    Rz = 0.080
    Rt = 0.080
    Rh = 0.088
    dz = 0.006
    stations = []
    # 5 top vertical downward pushes (-z)
    stations.append((np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), 35.0))
    for rx, ry in [(Rz, 0), (-Rz, 0), (0, Rz), (0, -Rz)]:
        stations.append((np.array([rx, ry, 0.0]), np.array([0.0, 0.0, -1.0]), 30.0))
    # 4 radial inward pushes at z = +6 mm
    for rx, ry, ux, uy in [
        (Rh, 0, -1, 0), (-Rh, 0, 1, 0), (0, Rh, 0, -1), (0, -Rh, 0, 1)
    ]:
        stations.append((np.array([rx, ry, dz]), np.array([ux, uy, 0.0]), 30.0))
    # 8 tangential pushes (CCW and CW on 4 cardinal arms at Rt=80 mm, z=+6 mm)
    for rx, ry, ux_ccw, uy_ccw in [
        (Rt, 0, 0, 1), (-Rt, 0, 0, -1), (0, Rt, -1, 0), (0, -Rt, 1, 0)
    ]:
        stations.append((np.array([rx, ry, dz]), np.array([ux_ccw, uy_ccw, 0.0]), 25.0))
        stations.append((np.array([rx, ry, dz]), np.array([-ux_ccw, -uy_ccw, 0.0]), 25.0))
    if mode == "22_pushpull":
        # Add 5 upward pulls (+z) at the 5 top vertical bores
        stations.append((np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 35.0))
        for rx, ry in [(Rz, 0), (-Rz, 0), (0, Rz), (0, -Rz)]:
            stations.append((np.array([rx, ry, 0.0]), np.array([0.0, 0.0, 1.0]), 30.0))
    return stations


def perturb_unit_vec(u: np.ndarray, angle_sd_deg: float, rng: np.random.Generator) -> np.ndarray:
    """Perturb unit vector u by isotropic angular error with RMS angle_sd_deg."""
    if angle_sd_deg <= 0:
        return u.copy()
    # Pick orthonormal basis perpendicular to u
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    # 2D Gaussian tangent angles so RMS total angle = angle_sd_deg
    rad_per_axis = np.deg2rad(angle_sd_deg) / np.sqrt(2.0)
    a1, a2 = rng.normal(0.0, rad_per_axis, size=2)
    theta = np.hypot(a1, a2)
    if theta < 1e-12:
        return u.copy()
    dir_perp = (a1 * e1 + a2 * e2) / theta
    return np.cos(theta) * u + np.sin(theta) * dir_perp


def run_m2_monte_carlo(trials: int = 500, seed: int = 20261208):
    """Run paired 500-trial MC directly on the 430k-tet M2 midpoint model."""
    d = json.loads((DATA_DIR / "m2_midpoint_model.json").read_text())
    m2 = d["models"]["pla_m2_mid"]
    C_m2 = np.array(m2["C_SI"], dtype=float)
    Ls = 0.080
    Ds = np.diag([Ls, Ls, Ls, 1.0, 1.0, 1.0])
    Ds_inv = np.diag([1.0 / Ls, 1.0 / Ls, 1.0 / Ls, 1.0, 1.0, 1.0])
    # H_m2 maps W_bar -> b, and C_m2 = Ds * H_m2^{-1} => H_m2 = C_m2^{-1} * Ds
    H_m2 = np.linalg.solve(C_m2, Ds)

    # Also compute rigid line-force decoder C_rigid (matching webapp/README.md)
    upper_angles = np.deg2rad([0.0, 120.0, 240.0])
    lower_angles = np.deg2rad([60.0, 180.0, 300.0])
    R1, t1, R2, d_flange = 0.060, -0.035, 0.060, 0.010
    C_rigid = np.zeros((6, 6))
    for i, phi in enumerate(upper_angles):
        xi = R1 * np.cos(phi) - t1 * np.sin(phi)
        yi = R1 * np.sin(phi) + t1 * np.cos(phi)
        C_rigid[0, i] = yi
        C_rigid[1, i] = -xi
        C_rigid[5, i] = 1.0
    for i, psi in enumerate(lower_angles):
        C_rigid[2, 3 + i] = R2
        C_rigid[3, 3 + i] = -np.sin(psi)
        C_rigid[4, 3 + i] = np.cos(psi)
        # Shift tipping moments by d_flange = 0.010 m: Mx += d*Fy, My -= d*Fx
        C_rigid[0, 3 + i] = d_flange * np.cos(psi)
        C_rigid[1, 3 + i] = d_flange * np.sin(psi)

    # Build 64 nominal load-box corners
    half = np.array([3.0, 3.0, 5.0, 40.0, 40.0, 80.0])
    corners_W = np.array([
        half * np.array([(1 if (idx >> bit) & 1 else -1) for bit in range(6)])
        for idx in range(64)
    ])  # (64, 6)
    corners_Wbar = (Ds_inv @ corners_W.T).T  # (64, 6)
    norm_Wbar = np.linalg.norm(corners_Wbar, "fro")

    rng = np.random.default_rng(seed)
    gain_hw = 0.05       # +/-5% per-cell gain scatter
    noise_sd = 0.02      # 0.02 N-eq per-channel averaged 80 SPS noise
    m_cal = 0.5          # 500 g single deadweight
    Fz_cal = -m_cal * 9.80665
    Wbar_cal = np.array([0.0, 0.0, 0.0, 0.0, 0.0, Fz_cal])

    results = {}
    r1_m2_rms = []
    r1_rigid_rms = []

    spider_cfgs = [
        ("spider_17_1p5deg", "17_push", 1.5),
        ("spider_17_1p0deg", "17_push", 1.0),
        ("spider_22_0p5deg", "22_pushpull", 0.5),
    ]
    spider_rms = {name: [] for name, _, _ in spider_cfgs}
    spider_kappas = {}

    for name, mode, _ in spider_cfgs:
        sts = make_spider_stations(mode)
        W_nom = np.array([
            np.concatenate([np.cross(r, F * u), F * u]) for r, u, F in sts
        ])
        B_nom = (H_m2 @ (Ds_inv @ W_nom.T)).T
        # Column-scaled condition number matching paper/webapp
        col_norms = np.linalg.norm(B_nom, axis=0)
        spider_kappas[name] = float(np.linalg.cond(B_nom / col_norms))

    for _ in range(trials):
        g = rng.uniform(1.0 - gain_hw, 1.0 + gain_hw, size=6)
        # True 64-corner readings with cell gain scatter + measurement noise
        B_test = (corners_Wbar @ H_m2.T) * g[None, :] + rng.normal(0.0, noise_sd, size=(64, 6))

        # Route 1: single 500 g deadweight
        b_wt = (H_m2 @ Wbar_cal) * g + rng.normal(0.0, noise_sd, size=6)
        k_m2 = abs((C_m2 @ b_wt)[5]) / abs(Fz_cal)
        W_hat_m2 = (B_test @ C_m2.T) / k_m2
        Wbar_hat_m2 = (Ds_inv @ W_hat_m2.T).T
        r1_m2_rms.append(100.0 * np.linalg.norm(Wbar_hat_m2 - corners_Wbar, "fro") / norm_Wbar)

        k_rig = abs((C_rigid @ b_wt)[5]) / abs(Fz_cal)
        W_hat_rig = (B_test @ C_rigid.T) / k_rig
        Wbar_hat_rig = (Ds_inv @ W_hat_rig.T).T
        r1_rigid_rms.append(100.0 * np.linalg.norm(Wbar_hat_rig - corners_Wbar, "fro") / norm_Wbar)

        # Route 2: Bolt-on Dimple Spider (3 aiming regimes)
        for name, mode, ang_deg in spider_cfgs:
            sts = make_spider_stations(mode)
            W_nom_list = []
            B_meas_list = []
            for r_pos, u_nom, F_nom in sts:
                W_nom_list.append(np.concatenate([np.cross(r_pos, F_nom * u_nom), F_nom * u_nom]))
                u_true = perturb_unit_vec(u_nom, ang_deg, rng)
                # Force magnitude error 0.3% SD (SF-50 / deadweight level)
                F_true = F_nom * (1.0 + rng.normal(0.0, 0.003))
                # Contact position jitter 0.25 mm SD (depth-invariant along u_true)
                r_true = r_pos + rng.normal(0.0, 0.00025, size=3)
                W_true = np.concatenate([np.cross(r_true, F_true * u_true), F_true * u_true])
                b_meas = (H_m2 @ (Ds_inv @ W_true)) * g + rng.normal(0.0, noise_sd, size=6)
                B_meas_list.append(b_meas)
            W_nom_mat = np.array(W_nom_list)   # (n, 6)
            B_meas_mat = np.array(B_meas_list) # (n, 6)
            # Column-scaled OLS: W_nom ≈ B_meas @ C^T
            col_s = np.linalg.norm(B_meas_mat, axis=0)
            C_scaled_T, *_ = np.linalg.lstsq(B_meas_mat / col_s[None, :], W_nom_mat, rcond=None)
            C_fit = (C_scaled_T / col_s[:, None]).T
            W_hat = B_test @ C_fit.T
            Wbar_hat = (Ds_inv @ W_hat.T).T
            spider_rms[name].append(100.0 * np.linalg.norm(Wbar_hat - corners_Wbar, "fro") / norm_Wbar)

    def summarize(arr):
        a = np.array(arr)
        return {
            "median_pct": float(np.median(a)),
            "mean_pct": float(np.mean(a)),
            "p95_pct": float(np.percentile(a, 95)),
            "pooled_rms_pct": float(np.sqrt(np.mean(a**2))),
        }

    S_m2 = np.array(m2["S_m_per_N"], dtype=float)
    results = {
        "m2_model_430k": {
            "filament_g_fem": float(m2["filament_g"]),
            "filament_g_sliced": 609.53,
            "print_time_h": 12.18,
            "sigma_min_H": float(m2["sigma_min_H"]),
            "kappa2_H": float(m2["condition_H"]),
            "travel_um": float(m2["travel_um"]),
            "frequencies_Hz": [float(f) for f in m2["frequencies_Hz"]],
            "direct_stiffness_MN_per_m": {
                "Fx": float(1.0 / S_m2[3, 3] / 1e6),
                "Fy": float(1.0 / S_m2[4, 4] / 1e6),
                "Fz": float(1.0 / S_m2[5, 5] / 1e6),
            },
        },
        "route1_m2_decoder": summarize(r1_m2_rms),
        "route1_rigid_decoder": summarize(r1_rigid_rms),
        "route2_spider": {
            name: {**summarize(vals), "kappa2_B": spider_kappas[name]}
            for name, vals in spider_rms.items()
        },
    }
    return results


def verify_infill_pareto_sweep():
    """Verify the persisted 29-solve (15 configs) 64-subcell continuum FEM infill optimization sweep."""
    inf = json.loads((DATA_DIR / "infill_pareto_study.json").read_text())
    cases = inf["cases"]
    assert len(cases) == 29, f"Expected 29 FEM solves (solid + 14 configs x 2 laws), got {len(cases)}"
    solid = next(c for c in cases if c["id"] == "solid")
    m2_lin = next(c for c in cases if c["id"] == "M2" and c["law"] == "linear")
    m2_pow = next(c for c in cases if c["id"] == "M2" and c["law"] == "power")
    u60_lin = next(c for c in cases if c["id"] == "4w60" and c["law"] == "linear")
    u60_pow = next(c for c in cases if c["id"] == "4w60" and c["law"] == "power")

    u_solid = float(solid["travel_um"])
    eta_m2_lin = 100.0 * u_solid / float(m2_lin["travel_um"])
    eta_m2_pow = 100.0 * u_solid / float(m2_pow["travel_um"])
    mass_saved_vs_4w60_g = float(u60_lin["mass_g"]) - float(m2_lin["mass_g"])

    assert 80.5 < eta_m2_pow < 81.0 and 84.0 < eta_m2_lin < 84.5
    assert abs(float(m2_pow["ligament_pct_rated"]) - 66.6607) < 0.01
    assert abs(float(m2_pow["shell_P1"]["base"]["MPa"]) - 9.9155) < 0.01
    assert abs(mass_saved_vs_4w60_g - 198.8) < 0.2

    return {
        "n_fem_solves": len(cases),
        "n_unique_configs": len({c["id"] for c in cases}),
        "sweep_mesh_tetrahedra": sum(inf["mesh"][k]["tetrahedra"] for k in ("base", "mid_plate", "deck")),
        "solid_travel_um": u_solid,
        "m2_mass_fem_g": float(m2_lin["mass_g"]),
        "m2_travel_linear_power_um": [float(m2_lin["travel_um"]), float(m2_pow["travel_um"])],
        "m2_eta_u_recovery_pct_range": [round(eta_m2_pow, 2), round(eta_m2_lin, 2)],
        "m2_mass_saved_vs_4w60_g": round(mass_saved_vs_4w60_g, 2),
        "m2_coarse_ligament_pct_rated_gamma133": round(float(m2_pow["ligament_pct_rated"]), 4),
        "m2_coarse_base_shell_P1_MPa_gamma133": round(float(m2_pow["shell_P1"]["base"]["MPa"]), 4),
    }


def main():
    sym = verify_ideal_3plus3_symbolic()
    pareto_chk = verify_infill_pareto_sweep()
    mc = run_m2_monte_carlo()
    out = {
        "ideal_3plus3_symbolic": sym,
        "infill_pareto_29solve_check": pareto_chk,
        "m2_monte_carlo_500": mc,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
