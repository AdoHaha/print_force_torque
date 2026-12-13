"""3D Continuum FEM & Unilateral Contact Investigation of Calibration Spider Mechanics.

Quantifies four physical mechanisms of the 3D-printed PLA Calibration Spider
(`deck_cal_spider`) on both the earlier `373 g` build and the upcoming nominal
`609.5 g` M2 build of the 6-axis nested 2-tier TAL220 force-torque sensor:

  - Mechanism A: Standalone Spider arm compliance, bolt-clocking anisotropy
    (+X/-X bolt-aligned vs +Y/-Y mid-span), and second-order geometric wrench
    errors (lever shortening, deadweight stack P-Delta CoM shift, and SF-50
    push-rod tilt projection) across 2w/15%, 4w/15%, 4w/20%, 100% PLA, Al, Steel.
  - Mechanism B: Coupled [Base + 3xT2 + Mid-Plate + 3xT1 + Deck + Spider] 3D FEM
    on a conforming Gmsh OCC fragment mesh with exact 1-to-1 interface node
    duplication, comparing:
      (0) rigid flange r < 52 mm (existing sensor FEM reference),
      (1) rigid hub r <= 47 mm (Spider hub footprint isolation),
      (2) 6x M6 bolt-pads-only tied,
      (3) full circular hub r <= 47 mm tied (hub spacer clearing outer lobes),
      (4) full shared footprint tied (hub + 3 asymmetric Deck T1 lobes),
      (5) exact Signorini unilateral compression-only contact across the shared
          Deck-Spider interface (6x M6 bolt pads preloaded/tied, rest unilateral).
  - Mechanism C: Non-flatness / FDM bed warping (0.1-0.3 mm dish, dome, -X warp
    via exact Signorini initial gap g0), uneven M6 bolt tightness (3-bolt and
    4-bolt bearing subsets), exact M6 clearance-hole azimuthal twist bound, and
    datum height shift sensitivity.
  - Mechanism D: Concrete hardware/printing design comparison (2w/15% vs 4w/20%
    vs 100% PLA, hub spacer clearing Deck lobes, aluminum stiffening plate).

Run:
    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 python3 \
        paper/v1.3/scripts/analyze_spider_effect.py
    # Regenerate figures only from cached JSON:
    python3 paper/v1.3/scripts/analyze_spider_effect.py --plot-only
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

if os.path.isdir("/tmp/tal220-pardiso"):
    sys.path.append("/tmp/tal220-pardiso")
if os.path.isfile("python3"):
    os.environ.setdefault("PYPARDISO_MKL_RT", "python3")

SCRIPT = Path(__file__).resolve()
SIM_DIR = SCRIPT.parent
ROOT = SIM_DIR.parent
V13_DIR = SIM_DIR
DATA_OUT = SIM_DIR / "data" / "spider_contact_study.json"
FIG_PNG = ROOT / "docs" / "images" / "spider_mechanics_effect.png"
FIG_PDF = SIM_DIR / "data" / "spider_mechanics_effect.pdf"
DECK_STEP_PATH = ROOT / "cad" / "sensor_m2" / "parts" / "deck.step"
SPIDER_STEP_PATH = ROOT / "cad" / "calibration_spider" / "step" / "deck_cal_spider.step"

sys.path[:0] = [str(SIM_DIR)]

import itertools
import numpy as np
from scipy.linalg import block_diag
from scipy.sparse import bmat, coo_matrix, csc_matrix, csr_matrix, triu
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

try:
    import gmsh
    import open3d as o3d
    import nested_2tier_compact as c
    from compact_sofa_anisotropy import tensor as pla_tensor_MPa
    import infill_15pct_study as fem15
    import infill_pareto_study as pareto
    HAS_FEM_REBUILD_DEPS = True
except Exception:
    gmsh = None
    o3d = None
    c = None
    pla_tensor_MPa = None
    fem15 = None
    pareto = None
    HAS_FEM_REBUILD_DEPS = False

try:
    from pypardiso import PyPardisoSolver
    HAS_PARDISO = True
except Exception:
    HAS_PARDISO = False

# --- Dimensional & Material Constants ---
Z_DECK_TOP = 104.7                # mm
Z_SPIDER_MID = Z_DECK_TOP + 6.0   # 110.7 mm
Z_SPIDER_TOP = Z_DECK_TOP + 12.0  # 116.7 mm
HUB_R_SPIDER = 47.0               # mm
HUB_R_DECK_FEM = 52.0             # mm (existing deck_support cutoff)
BOLT_R_CIRCLE = 40.0              # mm (Ø80 mm M6 flange bolt circle)
BOLT_ANGLES_DEG = (0.0, 60.0, 120.0, 180.0, 240.0, 300.0)
BOLT_PAD_R = 7.5                  # mm around M6 hole center (Ø15 mm washer/head clamp zone)
BOLT_HOLE_R = 3.3                 # mm (Ø6.6 mm clearance bore)

E_PLA_BASIC = 2450.0              # MPa
E_PLA_MATTE = 2000.0              # MPa
E_AL6061 = 69000.0                # MPa
E_STEEL = 200000.0                # MPa
NU_PLA = 0.33
NU_AL = 0.33
NU_STEEL = 0.30
P_MID = 1.165                     # Midpoint infill exponent (between 1.0 linear & 1.33 power)
ORTHO_RATIO = 0.80                # Ez / Exy transverse-isotropic ratio from compact_sofa_anisotropy

# Deadweight stack (A = 881.0 g, Ø40.27 mm; B = 486.1 g, Ø43.86 mm; steel rho ~ 7.85 g/cm3)
DW_MASS_A_G = 881.0
DW_MASS_B_G = 486.1
G_STD = c.G if c is not None else 9.80665
DW_FORCE_AB_N = (DW_MASS_A_G + DW_MASS_B_G) * 1e-3 * G_STD  # 13.40667 N
DW_R_MM = 68.0
# Cylinder heights from steel density (7.85 g/cm3):
#   h_A = 881 / (7.85 * pi * 2.0135^2) = 8.81 cm = 88.1 mm? Wait: check photo & steel density:
#   Wait: 881 g / (7.85 * pi * 2.0135^2) = 88.1 mm; 486.1 g / (7.85 * pi * 2.193^2) = 41.0 mm!
#   With arm_dw_cradle bottom elevation 4.81 mm above Z1 and 3.11 mm stack gap:
#   z_CoM_A above Z1 = 4.81 + 44.05 = 48.86 mm; z_CoM_B above Z1 = 4.81 + 88.1 + 3.11 + 20.5 = 116.5 mm
#   Combined CoM above Z1 = (881*48.86 + 486.1*116.5) / 1367.1 = 72.9 mm!
#   Also compute single-weight (A alone: 48.9 mm) and nominal 50 mm reference.
RHO_STEEL_G_CM3 = 7.85
H_CYL_A_MM = DW_MASS_A_G / (RHO_STEEL_G_CM3 * math.pi * (4.027 / 2.0) ** 2) * 10.0
H_CYL_B_MM = DW_MASS_B_G / (RHO_STEEL_G_CM3 * math.pi * (4.386 / 2.0) ** 2) * 10.0
Z_COM_A_ABOVE_Z1_MM = 4.81 + 0.5 * H_CYL_A_MM
Z_COM_AB_ABOVE_Z1_MM = (
    DW_MASS_A_G * Z_COM_A_ABOVE_Z1_MM
    + DW_MASS_B_G * (4.81 + H_CYL_A_MM + 3.11 + 0.5 * H_CYL_B_MM)
) / (DW_MASS_A_G + DW_MASS_B_G)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def elastic_tensor_Pa(E_MPa: float, nu: float = NU_PLA, ortho_ratio: float = 1.0) -> np.ndarray:
    """Return 6x6 Hooke stiffness matrix in Pa (strain order xx,yy,zz,yz,xz,xy)."""
    if abs(ortho_ratio - 1.0) < 1e-12:
        lam = E_MPa * 1e6 * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu = E_MPa * 1e6 / (2.0 * (1.0 + nu))
        D = np.zeros((6, 6))
        D[:3, :3] = lam
        D[0, 0] = D[1, 1] = D[2, 2] = lam + 2.0 * mu
        D[3, 3] = D[4, 4] = D[5, 5] = mu
        return D
    # Use project's exact transverse-isotropic compliance law (compact_sofa_anisotropy.tensor)
    return pla_tensor_MPa(ortho_ratio) * (E_MPa / 2450.0) * 1e6


def solve_spd(K_csc, rhs):
    """Solve SPD system using PyPardiso (mtype=2) or SciPy SuperLU fallback."""
    if HAS_PARDISO:
        solver = PyPardisoSolver(mtype=2)
        try:
            u = solver.solve(triu(K_csc, format="csr"), rhs)
        finally:
            solver.free_memory(everything=True)
    else:
        u = splu(K_csc, permc_spec="COLAMD").solve(rhs)
    res = np.linalg.norm(K_csc @ u - rhs, axis=0) / np.maximum(np.linalg.norm(rhs, axis=0), 1e-30)
    assert float(np.max(res)) < 1e-7, f"SPD residual {np.max(res):.2e}"
    return u, float(np.max(res))


def solve_sym_indef(K_csr, rhs):
    """Solve symmetric indefinite saddle-point system using PyPardiso (mtype=-2) or SuperLU."""
    if HAS_PARDISO:
        solver = PyPardisoSolver(mtype=-2)
        try:
            u = solver.solve(triu(K_csr, format="csr"), rhs)
        finally:
            solver.free_memory(everything=True)
    else:
        u = splu(K_csr.tocsc(), permc_spec="COLAMD").solve(rhs)
    res = np.linalg.norm(K_csr @ u - rhs, axis=0) / np.maximum(np.linalg.norm(rhs, axis=0), 1e-30)
    assert float(np.max(res)) < 1e-6, f"Indef residual {np.max(res):.2e}"
    return u, float(np.max(res))


def subcell_core_fractions(
    p_mm: np.ndarray,
    t: np.ndarray,
    wall_widths_mm: dict,
    top_mm: float = 1.0,
    bottom_mm: float = 0.6,
    solid_cylinders_xy: np.ndarray = None,
    solid_cyl_r_mm: float = 20.0,
    elliptical_mods: list = None,
) -> dict:
    """Exact 64-subcell core fraction integration matching build_current_print_model.py.

    Returns dict mapping mask_key -> array of shape (n_tets,) with sparse core fraction in [0, 1].
    If elliptical_mods is provided, returns effective density-weighted stiffness fractions
    for 100% and 70% modifiers separately under keys 'mod100', 'mod70', 'bulk'.
    """
    faces = c.boundary_faces(p_mm, t)
    surface = p_mm[faces]
    normals = np.cross(surface[:, 1] - surface[:, 0], surface[:, 2] - surface[:, 0])
    nz = normals[:, 2] / np.linalg.norm(normals, axis=1)
    groups = {"top": nz > 1.0 - 1e-8, "bottom": nz < -1.0 + 1e-8}
    groups["wall"] = ~(groups["top"] | groups["bottom"])

    scenes = {}
    for key, mask in groups.items():
        if not np.any(mask):
            scenes[key] = None
            continue
        scene = o3d.t.geometry.RaycastingScene(nthreads=2)
        scene.add_triangles(
            o3d.core.Tensor(p_mm.astype("float32")),
            o3d.core.Tensor(faces[mask].astype("uint32")),
        )
        scenes[key] = scene

    def inside(q, key, thresholds):
        if scenes[key] is None:
            return [np.zeros(len(q), dtype=bool) for _ in thresholds]
        dist = scenes[key].compute_distance(o3d.core.Tensor(q.astype("float32")), nthreads=3).numpy()
        out = []
        for width in thresholds:
            close = dist.astype(float) <= width
            amb = np.abs(dist - width) < 1e-4
            if np.any(amb):
                close[amb] = fem15.nearby_distances(q[amb], surface[groups[key]], width) <= width
            out.append(close)
        return out

    weights = pareto.subcell_weights()
    seats_tree = cKDTree(solid_cylinders_xy) if solid_cylinders_xy is not None else None
    keys = list(wall_widths_mm.keys())
    widths = [wall_widths_mm[k] for k in keys]
    fractions = {k: np.empty(len(t)) for k in keys}
    if solid_cylinders_xy is not None:
        for k in keys:
            fractions[k + "_m2"] = np.empty(len(t))
    if elliptical_mods is not None:
        fractions["mod100"] = np.empty(len(t))
        fractions["mod70"] = np.empty(len(t))
        fractions["bulk_373g"] = np.empty(len(t))

    for start in range(0, len(t), 2048):
        rows = slice(start, start + 2048)
        q = (weights @ p_mm[t[rows]]).reshape(-1, 3)
        skin = inside(q, "top", [top_mm])[0] | inside(q, "bottom", [bottom_mm])[0]
        walls = inside(q, "wall", widths)
        outside_m2 = seats_tree.query(q[:, :2])[0] > solid_cyl_r_mm if seats_tree is not None else None
        for k, w_mask in zip(keys, walls):
            core = ~(skin | w_mask)
            fractions[k][rows] = core.reshape(-1, 64).mean(axis=1)
            if outside_m2 is not None:
                fractions[k + "_m2"][rows] = (core & outside_m2).reshape(-1, 64).mean(axis=1)
        if elliptical_mods is not None:
            # 373 g build uses 2 walls (0.87 mm) + elliptical modifiers (100% or 70%)
            w2 = walls[keys.index("2w")]
            core = ~(skin | w2)
            in100 = np.zeros(len(q), dtype=bool)
            in70 = np.zeros(len(q), dtype=bool)
            for m in elliptical_mods:
                cx, cy = m["center_cad_xy_mm"]
                dx, dy = q[:, 0] - cx, q[:, 1] - cy
                th = math.radians(m["major_axis_deg"])
                ct, st = math.cos(th), math.sin(th)
                u_loc = dx * ct + dy * st
                v_loc = -dx * st + dy * ct
                in_xy = (u_loc / m["r_major_mm"]) ** 2 + (v_loc / m["r_minor_mm"]) ** 2 <= 1.0
                z0, z1 = m["z_range_cad_mm"]
                in_m = in_xy & (q[:, 2] >= z0) & (q[:, 2] <= z1)
                if m["infill_density"] >= 0.99:
                    in100 |= in_m
                else:
                    in70 |= in_m
            m100 = core & in100
            m70 = core & (~in100) & in70
            blk = core & (~in100) & (~in70)
            fractions["mod100"][rows] = m100.reshape(-1, 64).mean(axis=1)
            fractions["mod70"][rows] = m70.reshape(-1, 64).mean(axis=1)
            fractions["bulk_373g"][rows] = blk.reshape(-1, 64).mean(axis=1)
    return fractions


def assemble_K_si(p_m: np.ndarray, t: np.ndarray, D_Pa: np.ndarray, elem_scale: np.ndarray = None):
    """Assemble global sparse stiffness matrix K in SI (N/m) for linear tetrahedra."""
    B, vol = c.tetrahedra(p_m, t)
    dofs = (3 * t[:, :, None] + np.arange(3)).reshape(-1, 12)
    w = vol if elem_scale is None else vol * elem_scale
    el = (B.transpose(0, 2, 1) @ D_Pa @ B) * w[:, None, None]
    rows = np.broadcast_to(dofs[:, :, None], el.shape).ravel()
    cols = np.broadcast_to(dofs[:, None, :], el.shape).ravel()
    n = 3 * len(p_m)
    K = coo_matrix((el.ravel(), (rows, cols)), shape=(n, n)).tocsc()
    return K, B, vol, dofs


def spider_elem_scale(core_frac: np.ndarray, rho: float, p_exp: float = P_MID) -> np.ndarray:
    """Effective element stiffness multiplier: 1 - a_e * (1 - rho^p)."""
    if core_frac is None or rho >= 1.0:
        return np.ones(1) if core_frac is None else np.ones(len(core_frac))
    return 1.0 - core_frac * (1.0 - (rho ** p_exp))


# ==============================================================================
# PART 1: EXACT GEOMETRY AUDIT & MASS RECONCILIATION
# ==============================================================================
def audit_geometry_and_interface():
    """Verify exact CAD volumes, shared Deck-Spider contact zones, and T1/T2 alignment."""
    t1, t2 = c.layout_channels()
    t1_info = []
    for ch in t1:
        p0 = ch["origin"] + 0.0 * ch["R"][:, 0] + c.HALF_W * ch["R"][:, 2]
        p1 = ch["origin"] + 15.0 * ch["R"][:, 0] + c.HALF_W * ch["R"][:, 2]
        pm = 0.5 * (p0 + p1)
        t1_info.append({
            "name": ch["name"],
            "sector_deg": float(ch["deg"]),
            "live_pad_center_xy_mm": [round(float(pm[0]), 3), round(float(pm[1]), 3)],
            "live_pad_r_mm": round(float(np.hypot(pm[0], pm[1])), 3),
            "live_pad_azimuth_deg": round(float(np.rad2deg(np.arctan2(pm[1], pm[0])) % 360.0), 2),
        })
    t2_info = []
    for ch in t2:
        pm = ch["dead_seat"]
        t2_info.append({
            "name": ch["name"],
            "sector_deg": float(ch["deg"]),
            "dead_seat_xy_mm": [round(float(pm[0]), 3), round(float(pm[1]), 3)],
            "dead_seat_r_mm": round(float(np.hypot(pm[0], pm[1])), 3),
            "dead_seat_azimuth_deg": round(float(np.rad2deg(np.arctan2(pm[1], pm[0])) % 360.0), 2),
        })

    gmsh.initialize(readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add("geom_audit")
        d = gmsh.model.occ.importShapes(str(ROOT / "v2/cad/nested_2tier_compact/deck.step"))
        s = gmsh.model.occ.importShapes(str(ROOT / "calibration_kit/step/deck_cal_spider.step"))
        gmsh.model.occ.synchronize()
        deck_vol_cm3 = gmsh.model.occ.getMass(3, d[0][1]) / 1000.0
        spider_vol_cm3 = gmsh.model.occ.getMass(3, s[0][1]) / 1000.0
        d_faces = [tg for _, tg in gmsh.model.getBoundary(d, oriented=False)]
        s_faces = [tg for _, tg in gmsh.model.getBoundary(s, oriented=False)]
        d_top = [
            tg for tg in d_faces
            if abs(gmsh.model.occ.getBoundingBox(2, tg)[2] - Z_DECK_TOP) < 0.05
            and abs(gmsh.model.occ.getBoundingBox(2, tg)[5] - Z_DECK_TOP) < 0.05
        ]
        s_bot = [
            tg for tg in s_faces
            if abs(gmsh.model.occ.getBoundingBox(2, tg)[2] - Z_DECK_TOP) < 0.05
            and abs(gmsh.model.occ.getBoundingBox(2, tg)[5] - Z_DECK_TOP) < 0.05
        ]
        deck_top_area = sum(gmsh.model.occ.getMass(2, tg) for tg in d_top)
        spider_bot_area = sum(gmsh.model.occ.getMass(2, tg) for tg in s_bot)
        inter, _ = gmsh.model.occ.intersect(
            [(2, tg) for tg in d_top], [(2, tg) for tg in s_bot],
            removeObject=False, removeTool=False,
        )
        gmsh.model.occ.synchronize()
        shared_faces = []
        for dim, tg in inter:
            if dim == 2:
                bb = gmsh.model.occ.getBoundingBox(2, tg)
                com = gmsh.model.occ.getCenterOfMass(2, tg)
                shared_faces.append({
                    "area_mm2": round(float(gmsh.model.occ.getMass(2, tg)), 2),
                    "com_xy_mm": [round(float(com[0]), 2), round(float(com[1]), 2)],
                    "x_range_mm": [round(float(bb[0]), 2), round(float(bb[3]), 2)],
                    "y_range_mm": [round(float(bb[1]), 2), round(float(bb[4]), 2)],
                })
        # Also intersect with exact r <= 47 mm disk to split hub vs outer lobes!
        disk47 = gmsh.model.occ.addDisk(0.0, 0.0, Z_DECK_TOP, HUB_R_SPIDER, HUB_R_SPIDER)
        hub_inter, _ = gmsh.model.occ.intersect(
            [(2, tg) for dim, tg in inter if dim == 2], [(2, disk47)],
            removeObject=False, removeTool=False,
        )
        gmsh.model.occ.synchronize()
        hub_area = sum(gmsh.model.occ.getMass(2, tg) for dim, tg in hub_inter if dim == 2)
        total_shared_area = sum(f["area_mm2"] for f in shared_faces)
    finally:
        gmsh.finalize()

    return {
        "deck_cad_volume_cm3": round(float(deck_vol_cm3), 3),
        "spider_cad_volume_cm3": round(float(spider_vol_cm3), 3),
        "deck_top_area_mm2": round(float(deck_top_area), 2),
        "spider_bottom_area_mm2": round(float(spider_bot_area), 2),
        "shared_interface_total_area_mm2": round(float(total_shared_area), 2),
        "shared_hub_r_le_47_area_mm2": round(float(hub_area), 2),
        "shared_outer_lobes_r_gt_47_area_mm2": round(float(total_shared_area - hub_area), 2),
        "shared_faces": shared_faces,
        "spider_mounting_bolts": {
            "count": 6,
            "size": "M6 DIN 912",
            "bolt_circle_diameter_mm": 2.0 * BOLT_R_CIRCLE,
            "angles_deg": list(BOLT_ANGLES_DEG),
            "through_bore_diameter_mm": 2.0 * BOLT_HOLE_R,
            "counterbore_diameter_mm": 10.8,
            "counterbore_depth_mm": 6.5,
            "grip_thickness_mm": 5.5,
            "cardinal_arm_angles_deg": [0.0, 90.0, 180.0, 270.0],
            "note": "+X (0 deg) and -X (180 deg) arms align with M6 bolts; +Y (90 deg) and -Y (270 deg) arms sit midway between bolts (60/120 and 240/300 deg).",
        },
        "existing_fem_deck_bc": {
            "function": "v2/nested_2tier_compact.py:deck_support",
            "clamped_z_mm": Z_DECK_TOP,
            "clamped_radius_mm": HUB_R_DECK_FEM,
            "inner_bore_radius_mm": 20.0,
            "spider_hub_radius_mm": HUB_R_SPIDER,
            "hub_radius_deficit_mm": HUB_R_DECK_FEM - HUB_R_SPIDER,
        },
        "tier1_ports": t1_info,
        "tier2_ports": t2_info,
        "deadweight_stack_geometry": {
            "mass_A_g": DW_MASS_A_G,
            "mass_B_g": DW_MASS_B_G,
            "force_AB_N": round(DW_FORCE_AB_N, 4),
            "R_CoM_mm": DW_R_MM,
            "est_height_cyl_A_mm": round(H_CYL_A_MM, 2),
            "est_height_cyl_B_mm": round(H_CYL_B_MM, 2),
            "est_CoM_A_above_spider_top_mm": round(Z_COM_A_ABOVE_Z1_MM, 2),
            "est_CoM_AB_above_spider_top_mm": round(Z_COM_AB_ABOVE_Z1_MM, 2),
        },
    }


# ==============================================================================
# PART 2: MECHANISM A — STANDALONE SPIDER FEM & SECOND-ORDER GEOMETRIC ERRORS
# ==============================================================================
def mesh_spider_standalone(bulk_mm=3.2, min_mm=1.1, curv=18):
    gmsh.initialize(readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 4)
    try:
        gmsh.model.add("spider_standalone")
        gmsh.model.occ.importShapes(str(ROOT / "calibration_kit/step/deck_cal_spider.step"))
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMin", min_mm)
        gmsh.option.setNumber("Mesh.MeshSizeMax", bulk_mm)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curv)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.model.mesh.generate(3)
        p_mm, t, surface = c.solid_mesh_arrays()
        edges = np.sort(surface[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2), "Spider mesh not watertight"
        det = np.linalg.det(p_mm[t[:, 1:]] - p_mm[t[:, :1]])
        assert det.min() > 0
    finally:
        gmsh.finalize()
    return p_mm, t


def build_patch_load(p_mm, n_dof, target_mm, force_vec, radius_mm=5.5, moment_Nm=None, z_filter=None):
    """Distribute force (and optional pure moment about target_mm) cleanly across nearby patch nodes.

    Always enforces exact 6-component static resultant (F, M) about target_mm via minimum-norm
    work-equivalent nodal loads so mesh-density asymmetry cannot shift the applied lever arm.
    """
    dist = np.linalg.norm(p_mm - np.asarray(target_mm), axis=1)
    mask = dist <= radius_mm
    if z_filter is not None:
        mask &= z_filter
    patch = np.flatnonzero(mask)
    assert len(patch) >= 6, f"Too few patch nodes ({len(patch)}) at {target_mm}"
    F = np.zeros(n_dof)
    m_vec = np.zeros(3) if moment_Nm is None else np.asarray(moment_Nm, dtype=float)
    r_m = (p_mm[patch] - np.asarray(target_mm)) / 1000.0
    A = np.zeros((6, 3 * len(patch)))
    for k, rk in enumerate(r_m):
        A[0:3, 3 * k:3 * k + 3] = np.eye(3)
        rx = np.array([[0.0, -rk[2], rk[1]], [rk[2], 0.0, -rk[0]], [-rk[1], rk[0], 0.0]])
        A[3:6, 3 * k:3 * k + 3] = rx
    target_wm = np.concatenate([np.asarray(force_vec, dtype=float), m_vec])
    # Minimum-norm nodal force solution (with tiny Tikhonov guard only if patch is planar-degenerate)
    AAt = A @ A.T
    f_sol = A.T @ np.linalg.solve(AAt, target_wm)
    np.testing.assert_allclose(A @ f_sol, target_wm, atol=1e-10)
    for k, idx in enumerate(patch):
        F[3 * idx:3 * idx + 3] += f_sol[3 * k:3 * k + 3]
    return F, patch


def fit_local_rotation_deg(p_mm, u_m, center_mm, radius_mm=10.0):
    """Fit infinitesimal rigid-body rotation vector (rx, ry, rz) in degrees to arm cross-section."""
    idx = np.flatnonzero(np.linalg.norm(p_mm - np.asarray(center_mm), axis=1) <= radius_mm)
    assert len(idx) >= 6
    r_m = (p_mm[idx] - p_mm[idx].mean(axis=0)) / 1000.0
    du = u_m[idx] - u_m[idx].mean(axis=0)
    # Solve min_w sum || w x r_k - du_k ||^2 -> A w = du
    A = np.zeros((3 * len(idx), 3))
    for k, rk in enumerate(r_m):
        # w x r = -r x w
        A[3 * k:3 * k + 3, :] = np.array([
            [0.0, rk[2], -rk[1]],
            [-rk[2], 0.0, rk[0]],
            [rk[1], -rk[0], 0.0],
        ])
    w_rad, _, _, _ = np.linalg.lstsq(A, du.ravel(), rcond=None)
    return np.rad2deg(w_rad)


def run_mechanism_a():
    print("\n=== MECHANISM A: Standalone Spider FEM & Second-Order Geometric Errors ===", flush=True)
    t0 = time.time()
    p_mm, t = mesh_spider_standalone(bulk_mm=3.2, min_mm=1.1, curv=18)
    p_m = p_mm / 1000.0
    _, vol_mm3 = c.tetrahedra(p_mm, t)
    vol_cm3 = float(vol_mm3.sum() / 1000.0)
    print(f"  Spider mesh: {len(p_mm)} nodes, {len(t)} tets, vol = {vol_cm3:.3f} cm3 ({time.time()-t0:.1f}s)", flush=True)

    # 64-subcell shell/core fractions for 2w (0.87 mm) and 4w (1.77 mm)
    fracs = subcell_core_fractions(p_mm, t, {"2w": 0.87, "4w": 1.77}, top_mm=1.0, bottom_mm=0.6)
    core_cm3 = {k: float((f @ vol_mm3) / 1000.0) for k, f in fracs.items()}
    print(f"  Spider 64-subcell core cm3: 2w={core_cm3['2w']:.2f} ({100*core_cm3['2w']/vol_cm3:.1f}%), "
          f"4w={core_cm3['4w']:.2f} ({100*core_cm3['4w']/vol_cm3:.1f}%)", flush=True)

    # Build catalog (matching user prompt sweep + orthotropic & Matte sensitivities)
    builds = [
        ("pla_2w15_ortho",  "2w/15% PLA (Basic, ortho 0.80)", "2w", 0.15, E_PLA_BASIC, NU_PLA, ORTHO_RATIO, P_MID),
        ("pla_2w15_iso",    "2w/15% PLA (Basic, iso)",        "2w", 0.15, E_PLA_BASIC, NU_PLA, 1.00,        P_MID),
        ("pla_2w15_matte",  "2w/15% PLA (Matte 2GPa, ortho)", "2w", 0.15, E_PLA_MATTE, NU_PLA, ORTHO_RATIO, P_MID),
        ("pla_4w15_ortho",  "4w/15% PLA (Basic, ortho 0.80)", "4w", 0.15, E_PLA_BASIC, NU_PLA, ORTHO_RATIO, P_MID),
        ("pla_4w20_ortho",  "4w/20% PLA (Basic, ortho 0.80)", "4w", 0.20, E_PLA_BASIC, NU_PLA, ORTHO_RATIO, P_MID),
        ("pla_4w20_p100",   "4w/20% PLA (linear p=1.0)",      "4w", 0.20, E_PLA_BASIC, NU_PLA, ORTHO_RATIO, 1.00),
        ("pla_4w20_p133",   "4w/20% PLA (power p=1.33)",      "4w", 0.20, E_PLA_BASIC, NU_PLA, ORTHO_RATIO, 1.33),
        ("pla_100_ortho",   "100% solid PLA (Basic, ortho)",  None, 1.00, E_PLA_BASIC, NU_PLA, ORTHO_RATIO, 1.00),
        ("pla_100_iso",     "100% solid PLA (Basic, iso)",    None, 1.00, E_PLA_BASIC, NU_PLA, 1.00,        1.00),
        ("al6061_solid",    "Aluminum 6061 (69 GPa)",         None, 1.00, E_AL6061,    NU_AL,  1.00,        1.00),
        ("steel_solid",     "Steel (200 GPa)",                None, 1.00, E_STEEL,     NU_STEEL, 1.00,      1.00),
    ]

    # Mass estimates for each build (comparing against 734 g assembled weight!)
    mass_table = {}
    for key, label, wkey, rho, E_MPa, nu, ortho, pexp in builds:
        c_cm3 = 0.0 if wkey is None else core_cm3[wkey]
        eff_vol = vol_cm3 - (1.0 - rho) * c_cm3
        if key.startswith("al"):
            m_g = eff_vol * 2.70
            mass_table[key] = {"label": label, "effective_vol_cm3": round(eff_vol, 2), "mass_g": round(m_g, 1)}
        elif key.startswith("steel"):
            m_g = eff_vol * 7.85
            mass_table[key] = {"label": label, "effective_vol_cm3": round(eff_vol, 2), "mass_g": round(m_g, 1)}
        else:
            mass_table[key] = {
                "label": label,
                "effective_vol_cm3": round(eff_vol, 2),
                "core_vol_cm3": round(c_cm3, 2),
                "mass_basic_1p24_g": round(eff_vol * 1.24, 1),
                "mass_matte_1p32_g": round(eff_vol * 1.32, 1),
            }

    # Exact M6/M5/M4 steel fastener range is ~55-80 g; exact Spider build is unresolved without weighing parts individually
    m2w = mass_table["pla_2w15_ortho"]
    m4w20 = mass_table["pla_4w20_ortho"]
    m100 = mass_table["pla_100_ortho"]
    mass_reconciliation_734g = {
        "measured_assembled_with_spider_g": 734.0,
        "plates_373g_bambu_sliced_g": 373.3,
        "six_tal220_beams_est_g": 180.0,
        "fasteners_est_range_g": [55.0, 80.0],
        "implied_spider_mass_range_g": [100.7, 125.7],
        "spider_model_ranges_g": {
            "2w15": [m2w["mass_basic_1p24_g"], m2w["mass_matte_1p32_g"]],
            "4w15": [mass_table["pla_4w15_ortho"]["mass_basic_1p24_g"], mass_table["pla_4w15_ortho"]["mass_matte_1p32_g"]],
            "4w20": [m4w20["mass_basic_1p24_g"], m4w20["mass_matte_1p32_g"]],
            "100pct": [m100["mass_basic_1p24_g"], m100["mass_matte_1p32_g"]],
        },
        "note": (
            f"734 g - 373.3 g (plates) - 180 g (6x30 g beams) - 55..80 g (fasteners) leaves 100.7..125.7 g "
            f"for the Spider + wiring/washers. Modeled Spider masses are {m2w['mass_basic_1p24_g']}..{m2w['mass_matte_1p32_g']} g (2w/15%), "
            f"{m4w20['mass_basic_1p24_g']}..{m4w20['mass_matte_1p32_g']} g (4w/20%), and {m100['mass_basic_1p24_g']}..{m100['mass_matte_1p32_g']} g (100% solid). "
            "This rules out a 100% solid PLA Spider, while exact sparse infill/walls remain unresolved without weighing the Spider and fasteners separately."
        ),
    }

    # Define support masks on bottom face z = Z_DECK_TOP
    on_bot = np.abs(p_mm[:, 2] - Z_DECK_TOP) < 0.08
    r_xy = np.linalg.norm(p_mm[:, :2], axis=1)
    sup_full_hub = on_bot & (r_xy <= HUB_R_SPIDER + 0.05)
    bolt_centers = np.array([
        [BOLT_R_CIRCLE * math.cos(math.radians(a)), BOLT_R_CIRCLE * math.sin(math.radians(a))]
        for a in BOLT_ANGLES_DEG
    ])
    d_bolt = np.linalg.norm(p_mm[:, None, :2] - bolt_centers[None, :, :], axis=2).min(axis=1)
    sup_m6_pads = on_bot & (d_bolt <= BOLT_PAD_R)
    assert sup_full_hub.sum() > 200 and sup_m6_pads.sum() > 80

    # Define load vectors on +X arm (bolt-aligned) and +Y arm (midway between bolts)
    n_dof = 3 * len(p_mm)
    on_top = np.abs(p_mm[:, 2] - Z_SPIDER_TOP) < 0.15
    load_specs = []
    for arm_lbl, ang_deg in (("pX", 0.0), ("pY", 90.0)):
        er, et, ez = c.sector_basis(ang_deg)
        # 1. Deadweight 13.407 N at r = 68 mm (top face cradle footprint r in [60,76], |t|<=10)
        p_dw = DW_R_MM * er + Z_SPIDER_TOP * ez
        F_dw, _ = build_patch_load(p_mm, n_dof, p_dw, -DW_FORCE_AB_N * ez, radius_mm=9.0, z_filter=on_top)
        load_specs.append((f"dw_vert_13p4N_r68_{arm_lbl}", arm_lbl, "vert_dw", DW_FORCE_AB_N, DW_R_MM, 12.0, p_dw, er, et, ez, F_dw))

        # 2. SF-50 vertical 25 N at r = 80 mm, dz = +12 mm
        p_zv = 80.0 * er + Z_SPIDER_TOP * ez
        F_zv, _ = build_patch_load(p_mm, n_dof, p_zv, -25.0 * ez, radius_mm=5.5)
        load_specs.append((f"sf50_vert_25N_r80_{arm_lbl}", arm_lbl, "vert_sf50", 25.0, 80.0, 12.0, p_zv, er, et, ez, F_zv))

        # 3. SF-50 radial 25 N at r = 88 mm, dz = +6 mm (exact CAD dimple)
        p_rad = 88.0 * er + Z_SPIDER_MID * ez
        F_rad06, _ = build_patch_load(p_mm, n_dof, p_rad, -25.0 * er, radius_mm=5.5)
        load_specs.append((f"sf50_rad_25N_z06_{arm_lbl}", arm_lbl, "radial", 25.0, 88.0, 6.0, p_rad, er, et, ez, F_rad06))

        # 4. Elevated radial pushes 25 N at dz = +32, +40, +52 mm above Deck (force + lever moment about p_rad)
        for dz_mm in (32.0, 40.0, 52.0):
            # Force = -25*er at z = Z_DECK_TOP + dz_mm => moment about p_rad (z = Z_DECK_TOP + 6):
            # r_off = (dz_mm - 6)/1000 * ez; M = r_off x (-25*er) = -25*(dz-6)/1000 * (ez x er) = -25*(dz-6)/1000 * et
            M_elev = -25.0 * ((dz_mm - 6.0) / 1000.0) * et
            F_elev, _ = build_patch_load(p_mm, n_dof, p_rad, -25.0 * er, radius_mm=7.5, moment_Nm=M_elev)
            load_specs.append((f"rad_elev_25N_z{int(dz_mm)}_{arm_lbl}", arm_lbl, "radial_elev", 25.0, 88.0, dz_mm, p_rad, er, et, ez, F_elev))

        # 5. SF-50 tangential yaw 25 N at r = 80 mm, dz = +6 mm (side dimple t = -10 mm, push +et)
        p_tan = 80.0 * er - 10.0 * et + Z_SPIDER_MID * ez
        F_tan, _ = build_patch_load(p_mm, n_dof, p_tan, +25.0 * et, radius_mm=5.5)
        load_specs.append((f"sf50_tang_25N_r80_{arm_lbl}", arm_lbl, "tangential", 25.0, 80.0, 6.0, p_tan, er, et, ez, F_tan))

    F_all = np.column_stack([s[-1] for s in load_specs])

    # Run all builds under both support BCs
    results = {}
    for bc_name, sup_mask in (("full_hub_r47", sup_full_hub), ("m6_bolt_pads", sup_m6_pads)):
        free = ~np.repeat(sup_mask, 3)
        results[bc_name] = {"support_nodes": int(sup_mask.sum()), "builds": {}}
        for key, label, wkey, rho, E_MPa, nu, ortho, pexp in builds:
            # Skip redundant sensitivity combos on m6_bolt_pads if needed — actually fast (<0.5s each), run all!
            D_Pa = elastic_tensor_Pa(E_MPa, nu, ortho)
            esc = spider_elem_scale(None if wkey is None else fracs[wkey], rho, pexp)
            K, B, vol_m3, dofs = assemble_K_si(p_m, t, D_Pa, esc)
            u_free, max_res = solve_spd(K[free, :][:, free], F_all[free])
            U = np.zeros_like(F_all)
            U[free] = u_free

            cases_out = {}
            for j, spec in enumerate(load_specs):
                cname, arm_lbl, ltype, F_mag, r_mm, dz_mm, p_pt, er, et, ez, _ = spec
                u_j = U[:, j].reshape(-1, 3)  # meters
                idx_pt = int(np.argmin(np.linalg.norm(p_mm - p_pt, axis=1)))
                u_pt_um = u_j[idx_pt] * 1e6
                dr_um = float(u_pt_um @ er)
                dt_um = float(u_pt_um @ et)
                dz_um = float(u_pt_um @ ez)
                rot_deg = fit_local_rotation_deg(p_mm, u_j, p_pt, radius_mm=10.0)
                # Bending tilt about et (pitch downward = +rot about et)
                tilt_pitch_deg = float(rot_deg @ et)
                tilt_yaw_deg = float(rot_deg @ ez)
                tilt_mag_deg = float(np.linalg.norm(rot_deg))

                # Second-order geometric wrench errors
                tilt_rad = math.radians(abs(tilt_pitch_deg))
                tilt_signed_rad = math.radians(tilt_pitch_deg)
                # 1. Direct radial lever shift dr / r
                lever_shift_direct_pct = 100.0 * (dr_um * 1e-3) / r_mm
                # 2. Beam foreshortening -0.5 * theta^2
                foreshortening_pct = -50.0 * (tilt_rad ** 2)
                # 3. Deadweight P-Delta CoM shift for A+B stack (signed radial translation + h_CoM*sin(pitch))
                pdelta_dw_ab_tilt_mm = Z_COM_AB_ABOVE_Z1_MM * math.sin(tilt_signed_rad)
                pdelta_dw_ab_total_mm = (dr_um * 1e-3) + pdelta_dw_ab_tilt_mm
                pdelta_dw_ab_pct = 100.0 * pdelta_dw_ab_total_mm / r_mm
                # 4. Push-rod tilt projection (if dimple/collimator rotates with arm by tilt_rad)
                proj_cos_loss_pct = 100.0 * (1.0 - math.cos(tilt_rad))
                parasitic_sin_pct = 100.0 * math.sin(tilt_rad)

                # Peak shell P1 stress (in MPa) for primary cases
                if ltype in ("vert_dw", "vert_sf50", "tangential") or dz_mm in (6.0, 52.0):
                    shell_mask = np.ones(len(t), dtype=bool) if wkey is None else (fracs[wkey] < 1.0)
                    s_MPa = (D_Pa @ B[shell_mask] @ U[dofs[shell_mask], j][:, :, None])[:, :, 0] * 1e-6
                    T_s = np.zeros((len(s_MPa), 3, 3))
                    T_s[:, 0, 0] = s_MPa[:, 0]; T_s[:, 1, 1] = s_MPa[:, 1]; T_s[:, 2, 2] = s_MPa[:, 2]
                    T_s[:, 1, 2] = T_s[:, 2, 1] = s_MPa[:, 3]
                    T_s[:, 0, 2] = T_s[:, 2, 0] = s_MPa[:, 4]
                    T_s[:, 0, 1] = T_s[:, 1, 0] = s_MPa[:, 5]
                    p1_max = float(np.linalg.eigvalsh(T_s)[:, 2].max())
                else:
                    p1_max = None

                cases_out[cname] = {
                    "arm": arm_lbl,
                    "load_type": ltype,
                    "force_N": F_mag,
                    "r_mm": r_mm,
                    "dz_mm": dz_mm,
                    "disp_xyz_um": [round(float(x), 3) for x in u_pt_um],
                    "disp_rtz_um": [round(dr_um, 3), round(dt_um, 3), round(dz_um, 3)],
                    "disp_mag_um": round(float(np.linalg.norm(u_pt_um)), 3),
                    "rot_xyz_deg": [round(float(x), 5) for x in rot_deg],
                    "tilt_pitch_deg": round(tilt_pitch_deg, 5),
                    "tilt_yaw_deg": round(tilt_yaw_deg, 5),
                    "tilt_mag_deg": round(tilt_mag_deg, 5),
                    "lever_shift_direct_pct": round(lever_shift_direct_pct, 5),
                    "foreshortening_pct": round(foreshortening_pct, 6),
                    "pdelta_dw_AB_tilt_shift_mm": round(pdelta_dw_ab_tilt_mm, 5),
                    "pdelta_dw_AB_shift_mm": round(pdelta_dw_ab_total_mm, 5),
                    "pdelta_dw_AB_moment_err_pct": round(pdelta_dw_ab_pct, 4),
                    "pushrod_cos_loss_pct": round(proj_cos_loss_pct, 6),
                    "pushrod_sin_parasitic_pct": round(parasitic_sin_pct, 4),
                    "peak_shell_P1_MPa": None if p1_max is None else round(p1_max, 3),
                }
            results[bc_name]["builds"][key] = {
                "label": label,
                "max_rel_residual": max_res,
                "cases": cases_out,
            }
            v25_px = cases_out["sf50_vert_25N_r80_pX"]
            v25_py = cases_out["sf50_vert_25N_r80_pY"]
            if key in ("pla_2w15_ortho", "pla_4w20_ortho", "pla_100_ortho", "al6061_solid", "steel_solid"):
                print(
                    f"  [{bc_name:12s}] {key:15s}: 25N@r80 +X dz={v25_px['disp_rtz_um'][2]:6.1f}um "
                    f"(tilt={v25_px['tilt_pitch_deg']:.4f} deg) | +Y dz={v25_py['disp_rtz_um'][2]:6.1f}um "
                    f"(tilt={v25_py['tilt_pitch_deg']:.4f} deg)",
                    flush=True,
                )

    # Mesh convergence check on standalone Spider (coarse 4.5 mm vs fine 3.2 mm for pla_4w20_ortho)
    p_c, t_c = mesh_spider_standalone(bulk_mm=4.5, min_mm=1.6, curv=14)
    frac_c = subcell_core_fractions(p_c, t_c, {"4w": 1.77}, top_mm=1.0, bottom_mm=0.6)
    D_c = elastic_tensor_Pa(E_PLA_BASIC, NU_PLA, ORTHO_RATIO)
    K_c, _, _, _ = assemble_K_si(p_c / 1000.0, t_c, D_c, spider_elem_scale(frac_c["4w"], 0.20, P_MID))
    sup_c = (np.abs(p_c[:, 2] - Z_DECK_TOP) < 0.08) & (np.linalg.norm(p_c[:, :2], axis=1) <= HUB_R_SPIDER + 0.5)
    free_c = ~np.repeat(sup_c, 3)
    F_c, _ = build_patch_load(p_c, 3 * len(p_c), [80.0, 0.0, Z_SPIDER_TOP], [0.0, 0.0, -25.0], radius_mm=5.5)
    u_c = np.zeros(3 * len(p_c))
    u_c[free_c] = solve_spd(K_c[free_c, :][:, free_c], F_c[free_c][:, None])[0][:, 0]
    idx_c = int(np.argmin(np.linalg.norm(p_c - np.array([80.0, 0.0, Z_SPIDER_TOP]), axis=1)))
    dz_coarse = float(u_c.reshape(-1, 3)[idx_c, 2] * 1e6)
    dz_fine = results["full_hub_r47"]["builds"]["pla_4w20_ortho"]["cases"]["sf50_vert_25N_r80_pX"]["disp_rtz_um"][2]
    conv_pct = 100.0 * abs(dz_fine - dz_coarse) / abs(dz_fine)
    print(f"  Standalone mesh convergence (4w/20%, 25N +X): coarse(4.5mm,{len(t_c)} tets)={dz_coarse:.2f}um "
          f"vs fine(3.2mm,{len(t)} tets)={dz_fine:.2f}um (delta={conv_pct:.2f}%)", flush=True)

    return {
        "mesh": {"nodes": len(p_mm), "tetrahedra": len(t), "volume_cm3": round(vol_cm3, 3),
                 "core_cm3": {k: round(v, 3) for k, v in core_cm3.items()}},
        "mesh_convergence": {
            "coarse_tets": len(t_c), "fine_tets": len(t),
            "coarse_dz_um": round(dz_coarse, 3), "fine_dz_um": round(dz_fine, 3),
            "relative_diff_pct": round(conv_pct, 3),
        },
        "mass_table": mass_table,
        "mass_reconciliation_734g": mass_reconciliation_734g,
        "clamping_cases": results,
    }


# ==============================================================================
# PART 3: LOWER SENSOR SUBSTRUCTURING (NOMINAL M2 & 373 g BUILDS)
# ==============================================================================
def condense_lower_sensor(sensor_cfg: str, print_373g_meta: dict):
    """Condense [Base + 3xT2 + Mid-Plate + 3xT1] into exact 18x18 C_lower and 6x18 G_bridge.

    sensor_cfg in {"m2_nominal", "373g_basic", "373g_matte"}.
    """
    t1, t2 = c.layout_channels()
    base_ports, mid_ports, deck_ports = c.make_ports(t1, t2)
    from compact_sofa_anisotropy import setup_part

    gmsh.initialize(readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 4)
    try:
        pb = setup_part(c, "base", base_ports, 5.0, 1.35, 16)
        pm = setup_part(c, "mid_plate", mid_ports, 5.0, 1.35, 16)
    finally:
        gmsh.finalize()

    cell, _ = c.cell_port("fine")
    D_cell = np.linalg.inv(cell["port_N_m"])
    g = cell["bridge_proxies"]["central"]["signal_per_pose"] @ D_cell

    r_flange = np.array([0.0, 0.0, Z_DECK_TOP / 1000.0])
    T_d2l = c.point_map([-0.0625, 0.0, c.BEAM_W / 1000.0])
    T3 = block_diag(T_d2l, T_d2l, T_d2l)
    D3 = block_diag(D_cell, D_cell, D_cell)
    Jm_t2 = np.vstack([c.local_J(ch["R"], ch["dead_seat"] / 1000.0 - r_flange) for ch in t2])
    Jm_t1 = np.vstack([c.local_J(ch["R"], ch["dead_seat"] / 1000.0 - r_flange) for ch in t1])
    Jd_t1 = np.vstack([c.local_J(ch["R"], ch["live_face"] / 1000.0 - r_flange) for ch in t1])

    # Precompute 64-subcell fractions on Base and Mid-Plate for both M2 and 373g
    fb = subcell_core_fractions(
        pb["p"], pb["t"], {"2w": 0.87, "4w": 1.77},
        solid_cylinders_xy=pareto.boss_centers("base"),
        elliptical_mods=print_373g_meta["parts"]["base"]["modifiers"],
    )
    fm = subcell_core_fractions(
        pm["p"], pm["t"], {"2w": 0.87, "4w": 1.77},
        solid_cylinders_xy=pareto.boss_centers("mid_plate"),
        elliptical_mods=print_373g_meta["parts"]["mid_plate"]["modifiers"],
    )

    def condense_one(part, elem_scale, E_MPa, ortho_ratio):
        p_m = part["p"] / 1000.0
        D_Pa = elastic_tensor_Pa(E_MPa, NU_PLA, ortho_ratio)
        K, _, _, _ = assemble_K_si(p_m, part["t"], D_Pa, elem_scale)
        free = ~part["fixed"].ravel()
        G = part["loads"]
        u_free, res = solve_spd(K[free, :][:, free], G[free])
        C = G[free].T @ u_free
        C = 0.5 * (C + C.T)
        return C, res

    out_cfgs = {}
    for cfg in ("m2_nominal", "373g_basic", "373g_matte"):
        if cfg == "m2_nominal":
            eb = 1.0 - fb["4w_m2"] * (1.0 - 0.15 ** P_MID)
            em = 1.0 - fm["4w_m2"] * (1.0 - 0.15 ** P_MID)
            E_val = E_PLA_BASIC
            ortho = ORTHO_RATIO
        else:
            # 373g: base 2w/15% + 100% mods; mid_plate 2w/8% + 100%/70% mods
            eb = 1.0 - fb["bulk_373g"] * (1.0 - 0.15 ** P_MID)
            em = (1.0
                  - fm["mod70"] * (1.0 - 0.70 ** P_MID)
                  - fm["bulk_373g"] * (1.0 - 0.08 ** P_MID))
            E_val = E_PLA_BASIC if cfg == "373g_basic" else E_PLA_MATTE
            ortho = ORTHO_RATIO

        Cb, res_b = condense_one(pb, eb, E_val, ortho)
        Cm, res_m = condense_one(pm, em, E_val, ortho)

        A_low = np.block([
            [D3 + Cb + T3 @ Cm[:18, :18] @ T3.T, T3 @ Jm_t2],
            [Jm_t2.T @ T3.T, np.zeros((6, 6))],
        ])
        B_low = np.vstack([T3 @ Cm[:18, 18:] @ T3.T, Jm_t1.T @ T3.T])
        R_low = -np.linalg.solve(A_low, B_low)
        R_f2 = R_low[:18]
        C_lower = D3 + T3 @ Cm[18:, 18:] @ T3.T + B_low.T @ R_low
        C_lower = 0.5 * (C_lower + C_lower.T)
        assert np.linalg.eigvalsh(C_lower).min() > 0.0
        G_bridge = np.vstack([np.kron(np.eye(3), g), np.kron(np.eye(3), g) @ R_f2])
        out_cfgs[cfg] = {
            "C_lower": C_lower,
            "G_bridge": G_bridge,
            "Cb": Cb,
            "Cm": Cm,
            "D3": D3,
            "T3": T3,
            "Jm_t2": Jm_t2,
            "Jm_t1": Jm_t1,
            "Jd_t1": Jd_t1,
            "g_cell": g,
            "R_f2": R_f2,
            "E_MPa": E_val,
            "ortho_ratio": ortho,
            "residuals": {"base": res_b, "mid_plate": res_m},
        }
        print(f"  Condensed lower sensor [{cfg:10s}]: min eig(C_lower) = {np.linalg.eigvalsh(C_lower).min():.3e}", flush=True)
    return out_cfgs


# ==============================================================================
# PART 4: CONFORMING DECK + SPIDER MESH & EXACT SIGNORINI CONTACT SOLVER
# ==============================================================================
def mesh_deck_spider_conforming(bulk_mm=3.8, min_mm=1.3, curv=16):
    """Build conforming 2-volume OCC fragment mesh of Deck + Spider with duplicated interface nodes."""
    gmsh.initialize(readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 4)
    try:
        gmsh.model.add("deck_spider_coupled")
        d = gmsh.model.occ.importShapes(str(ROOT / "v2/cad/nested_2tier_compact/deck.step"))
        s = gmsh.model.occ.importShapes(str(ROOT / "calibration_kit/step/deck_cal_spider.step"))
        _, outmap = gmsh.model.occ.fragment(d, s)
        gmsh.model.occ.synchronize()
        vol_d = [tg for dim, tg in outmap[0] if dim == 3]
        vol_s = [tg for dim, tg in outmap[1] if dim == 3]
        assert len(vol_d) == 1 and len(vol_s) == 1

        gmsh.option.setNumber("Mesh.MeshSizeMin", min_mm)
        gmsh.option.setNumber("Mesh.MeshSizeMax", bulk_mm)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curv)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.model.mesh.generate(3)

        all_tags, all_coords, _ = gmsh.model.mesh.getNodes()
        tag_to_coord = {int(tg): all_coords[3 * i:3 * i + 3] for i, tg in enumerate(all_tags)}

        def extract_vol(vtag):
            types, _, enodes = gmsh.model.mesh.getElements(3, vtag)
            tets_raw = []
            for ty, en in zip(types, enodes):
                if ty == 4:
                    tets_raw.append(en.reshape(-1, 4))
            tets_raw = np.vstack(tets_raw)
            uniq, inv = np.unique(tets_raw, return_inverse=True)
            pts = np.array([tag_to_coord[int(u)] for u in uniq], dtype=float)
            tets = inv.reshape(-1, 4)
            # Ensure positive tet orientation
            det = np.linalg.det(pts[tets[:, 1:]] - pts[tets[:, :1]])
            neg = det < 0
            if np.any(neg):
                tets[neg, 1], tets[neg, 2] = tets[neg, 2].copy(), tets[neg, 1].copy()
            assert np.linalg.det(pts[tets[:, 1:]] - pts[tets[:, :1]]).min() > 0
            return pts, tets, uniq

        p_d, t_d, uniq_d = extract_vol(vol_d[0])
        p_s, t_s, uniq_s = extract_vol(vol_s[0])
    finally:
        gmsh.finalize()

    # Exact 1-to-1 interface node pairing by original Gmsh node tag!
    shared_tags = np.intersect1d(uniq_d, uniq_s)
    idx_d = np.searchsorted(uniq_d, shared_tags)
    idx_s = np.searchsorted(uniq_s, shared_tags)
    assert np.all(uniq_d[idx_d] == shared_tags) and np.all(uniq_s[idx_s] == shared_tags)
    max_pair_err = float(np.linalg.norm(p_d[idx_d] - p_s[idx_s], axis=1).max())
    assert max_pair_err < 1e-12, f"Interface pair mismatch: {max_pair_err}"
    assert float(np.max(np.abs(p_d[idx_d, 2] - Z_DECK_TOP))) < 1e-4

    # Verify Deck and Spider meshes are watertight individually
    for lbl, pts, tets in (("deck", p_d, t_d), ("spider", p_s, t_s)):
        surf = c.boundary_faces(pts, tets)
        edges = np.sort(surf[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2), f"{lbl} not watertight"

    return p_d, t_d, p_s, t_s, idx_d, idx_s


def solve_lcp_active_set(A: np.ndarray, b: np.ndarray, max_iter: int = 80, tol_g: float = 1e-10, tol_f: float = 1e-7):
    """Solve strictly convex Signorini LCP: A*lam + b >= 0 (m), lam >= 0 (N), lam^T (A*lam + b) = 0.

    Uses dimensionally consistent primal-dual active-set (PDAS) with inverse compliance scale
    c_scale = 1 / mean(diag(A)) [N/m], checking gap feasibility, force feasibility, and
    dimensionless complementarity work residual separately.
    """
    n = len(b)
    if np.all(b >= -tol_g):
        return np.zeros(n), b.copy(), 0, {"max_penetration_m": 0.0, "min_force_N": 0.0, "work_comp_Nm": 0.0, "fallback": False}

    # Dimensionally consistent stiffness scale [N/m] so (lam - c_scale * g) has units [N]
    c_scale = 1.0 / float(np.mean(np.diag(A)))
    lam = np.zeros(n)
    active = b < 0.0
    fallback = False

    def metrics(lam_v, g_v):
        pen = float(max(0.0, -np.min(g_v)))
        fneg = float(min(0.0, np.min(lam_v)))
        work = float(np.max(np.abs(lam_v * g_v)))
        return {"max_penetration_m": pen, "min_force_N": fneg, "work_comp_Nm": work, "fallback": fallback}

    for it in range(1, max_iter + 1):
        lam_new = np.zeros(n)
        if np.any(active):
            idx = np.flatnonzero(active)
            lam_new[idx] = np.linalg.solve(A[np.ix_(idx, idx)], -b[idx])
        g = A @ lam_new + b
        next_active = (lam_new - c_scale * g) > 0.0
        if np.array_equal(next_active, active) and np.all(lam_new >= -tol_f) and np.all(g >= -tol_g):
            lam = np.maximum(lam_new, 0.0)
            g = A @ lam + b
            m = metrics(lam, g)
            assert m["max_penetration_m"] < 1e-8 and m["work_comp_Nm"] < 1e-9, f"PDAS feasibility failed: {m}"
            return lam, g, it, m
        active = next_active
        lam = lam_new

    # Fallback: nondimensionalized L-BFGS-B QP solver with strict convergence gate
    from scipy.optimize import minimize
    fallback = True
    s_diag = np.sqrt(np.diag(A))
    A_nd = A / np.outer(s_diag, s_diag)
    b_nd = b / s_diag
    res = minimize(
        lambda x: 0.5 * x @ (A_nd @ x) + b_nd @ x,
        np.maximum(lam * s_diag, 0.0),
        jac=lambda x: A_nd @ x + b_nd,
        bounds=[(0.0, None)] * n,
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 3000},
    )
    assert res.success, f"Signorini fallback QP failed: {res.message}"
    lam = np.maximum(res.x / s_diag, 0.0)
    g = A @ lam + b
    m = metrics(lam, g)
    assert m["max_penetration_m"] < 1e-8 and m["work_comp_Nm"] < 1e-8, f"Fallback feasibility failed: {m}"
    return lam, g, max_iter, m


def build_station_loads_on_spider(p_s_mm: np.ndarray):
    """Build exact physical calibration station loads on the Spider mesh (17 cardinal + 4 DW + C0)."""
    n_dof = 3 * len(p_s_mm)
    on_top = np.abs(p_s_mm[:, 2] - Z_SPIDER_TOP) < 0.15
    stations = []

    def add_st(sid, kind, pos_mm, force_N, patch_r=5.5, z_filt=None):
        F_vec, _ = build_patch_load(p_s_mm, n_dof, pos_mm, force_N, radius_mm=patch_r, z_filter=z_filt)
        # Exact reference wrench about Deck flange datum O = (0, 0, Z_DECK_TOP) in SI [Mx,My,Mz,Fx,Fy,Fz]
        r_m = (np.asarray(pos_mm) - np.array([0.0, 0.0, Z_DECK_TOP])) / 1000.0
        f_v = np.asarray(force_N, dtype=float)
        M_v = np.cross(r_m, f_v)
        w_si = np.concatenate([M_v, f_v])
        w_scaled = w_si / c.SCALE
        stations.append({
            "id": sid, "kind": kind, "pos_mm": list(pos_mm), "force_N": list(force_N),
            "w_si": w_si, "w_scaled": w_scaled, "F_spider": F_vec,
        })

    # Center C0 deadweight (-13.407 N) and SF-50 (-25 N)
    add_st("C0_dw", "dw", [0.0, 0.0, Z_SPIDER_TOP], [0.0, 0.0, -DW_FORCE_AB_N], patch_r=9.0, z_filt=on_top)
    add_st("C0_sf50", "sf50_z", [0.0, 0.0, Z_SPIDER_TOP], [0.0, 0.0, -25.0], patch_r=5.5)

    for lbl, deg in (("pX", 0.0), ("pY", 90.0), ("mX", 180.0), ("mY", 270.0)):
        er, et, ez = c.sector_basis(deg)
        # Deadweight at R=68 mm (-13.407 N)
        add_st(f"DW_{lbl}", "dw", DW_R_MM * er + Z_SPIDER_TOP * ez, -DW_FORCE_AB_N * ez, patch_r=9.0, z_filt=on_top)
        # Vertical SF-50 at R=80 mm (-25 N)
        add_st(f"Z_{lbl}_dn", "sf50_z", 80.0 * er + Z_SPIDER_TOP * ez, -25.0 * ez, patch_r=5.5)
        # Radial SF-50 at R=88 mm, dz=+6 mm (25 N inward)
        add_st(f"R_{lbl}_in", "sf50_r", 88.0 * er + Z_SPIDER_MID * ez, -25.0 * er, patch_r=5.5)
        # Tangential yaw SF-50 CCW & CW at R=80 mm, dz=+6 mm (25 N)
        add_st(f"T_{lbl}_ccw", "sf50_t", 80.0 * er - 10.0 * et + Z_SPIDER_MID * ez, +25.0 * et, patch_r=5.5)
        add_st(f"T_{lbl}_cw",  "sf50_t", 80.0 * er + 10.0 * et + Z_SPIDER_MID * ez, -25.0 * et, patch_r=5.5)

    return stations


def evaluate_coupled_responses(stations, b_signals, H_ref, C_ref_SI, p_s_mm, u_spider_by_st=None):
    """Compute exact 6x6 effective sensitivity, axis shifts, deadweight CoP asymmetries, and corner RMS."""
    # Split subsets:
    #   - 'sf50_17': C0_sf50 + 4 Z + 4 R + 8 T (exact 17-station cardinal Spider calibration set!)
    #   - 'dw_5': C0_dw + 4 DW cardinal arms (exact fixture_bench deadweight set!)
    idx_17 = [i for i, s in enumerate(stations) if s["kind"] in ("sf50_z", "sf50_r", "sf50_t")]
    assert len(idx_17) == 17
    W_17 = np.column_stack([stations[i]["w_scaled"] for i in idx_17])  # (6, 17)
    B_17 = b_signals[:, idx_17]                                        # (6, 17)
    # Forward effective sensitivity matrix H_eff: B_17 ~ H_eff @ W_17
    H_eff = B_17 @ np.linalg.pinv(W_17)
    fit_res_pct = float(100.0 * np.linalg.norm(B_17 - H_eff @ W_17) / np.linalg.norm(B_17))

    # Transfer matrix in scaled wrench space: G_w = H_ref^{-1} @ H_eff  (ideal = I_6)
    G_w = np.linalg.solve(H_ref, H_eff)
    axis_gain = np.diag(G_w)  # [Mx, My, Mz, Fx, Fy, Fz]
    axis_shift_pct = 100.0 * (axis_gain - 1.0)
    # Channel-space transfer M_ch = H_eff @ H_ref^{-1}
    M_ch = H_eff @ np.linalg.inv(H_ref)
    t1_diag = np.diag(M_ch)[:3]
    t2_diag = np.diag(M_ch)[3:]
    t2_p2p_pct = float(100.0 * (t2_diag.max() - t2_diag.min()) / t2_diag.mean())

    # 64-corner fitted-map transfer scores (NOTE: contact is solved at the 17 calibration stations,
    # NOT re-solved at the 64 corners; these measure transfer error of the 17-station linear fits).
    box = c.CORNERS.T  # (6, 64)
    # (a) Unchanged nominal decoder C_ref applied to 17-station forward fit H_eff:
    err_nom = (G_w - np.eye(6)) @ box
    nom_rms_pct = float(100.0 * np.linalg.norm(err_nom) / np.linalg.norm(box))
    # (b) Single-k nominal decoder using ACTUAL center-station C0_sf50 gain (not fitted G_w[5,5]!):
    i_c0_sf = next(k for k, s in enumerate(stations) if s["id"] == "C0_sf50")
    w_hat_c0_sf = C_ref_SI @ b_signals[:, i_c0_sf]
    k_c0_actual = float(w_hat_c0_sf[5] / stations[i_c0_sf]["w_si"][5])
    err_1k = (G_w / k_c0_actual - np.eye(6)) @ box
    single_k_rms_pct = float(100.0 * np.linalg.norm(err_1k) / np.linalg.norm(box))
    # (c) Reverse transfer from Spider-fitted 6x6 decoder -> rigid-flange robot payload (H_ref):
    #     Both forward-fit inverse (H_eff^{-1}) AND actual hardware Route-2 inverse-OLS (W_17 @ pinv(B_17))!
    G_rev_fwd = np.linalg.solve(H_eff, H_ref)
    cal_to_rigid_rms_pct = float(100.0 * np.linalg.norm((G_rev_fwd - np.eye(6)) @ box) / np.linalg.norm(box))
    C_inv_ols_scaled = W_17 @ np.linalg.pinv(B_17)
    G_rev_invols = C_inv_ols_scaled @ H_ref
    cal_invols_to_rigid_rms_pct = float(100.0 * np.linalg.norm((G_rev_invols - np.eye(6)) @ box) / np.linalg.norm(box))

    # Deadweight CoP analysis on the 4 cardinal arms + C0 center check (decoded with rigid-flange C_ref_SI!)
    i_c0 = next(k for k, s in enumerate(stations) if s["id"] == "C0_dw")
    w_hat_c0 = C_ref_SI @ b_signals[:, i_c0]
    c0_check = {
        "Fz_ratio": round(float(w_hat_c0[5] / (-DW_FORCE_AB_N)), 5),
        "parasitic_Mx_mNm": round(float(w_hat_c0[0] * 1000.0), 3),
        "parasitic_My_mNm": round(float(w_hat_c0[1] * 1000.0), 3),
        "cop_x_mm": round(float(-w_hat_c0[1] / w_hat_c0[5] * 1000.0), 3),
        "cop_y_mm": round(float(+w_hat_c0[0] / w_hat_c0[5] * 1000.0), 3),
    }

    dw_cops = {}
    dw_cops_center_ref = {}
    dw_w_hat = {}
    for lbl in ("pX", "mX", "pY", "mY"):
        i = next(k for k, s in enumerate(stations) if s["id"] == f"DW_{lbl}")
        w_hat = C_ref_SI @ b_signals[:, i]  # SI [Mx, My, Mz, Fx, Fy, Fz]
        dw_w_hat[lbl] = w_hat
        cop_x_mm = float(-w_hat[1] / w_hat[5] * 1000.0)
        cop_y_mm = float(+w_hat[0] / w_hat[5] * 1000.0)
        dw_cops[lbl] = {"x_mm": round(cop_x_mm, 3), "y_mm": round(cop_y_mm, 3),
                        "r_mm": round(float(np.hypot(cop_x_mm, cop_y_mm)), 3),
                        "Fz_ratio": round(float(w_hat[5] / (-DW_FORCE_AB_N)), 5)}
        # Center-referenced CoP (subtracting C0_dw parasitic Mx, My before dividing by Fz)
        mx_c = w_hat[0] - w_hat_c0[0]
        my_c = w_hat[1] - w_hat_c0[1]
        dw_cops_center_ref[lbl] = {
            "x_mm": round(float(-my_c / w_hat[5] * 1000.0), 3),
            "y_mm": round(float(+mx_c / w_hat[5] * 1000.0), 3),
        }

    # Exact 5-station deadweight regression gains [Mx, My, Fz] (directly comparable to hardware DW protocols!)
    dw_5_ids = ("C0_dw", "DW_pX", "DW_mX", "DW_pY", "DW_mY")
    W_dw5_true = np.column_stack([stations[next(k for k, s in enumerate(stations) if s["id"] == sid)]["w_si"] for sid in dw_5_ids])
    W_dw5_hat = np.column_stack([C_ref_SI @ b_signals[:, next(k for k, s in enumerate(stations) if s["id"] == sid)] for sid in dw_5_ids])
    dw5_gains = {
        "Mx": round(float((W_dw5_hat[0] @ W_dw5_true[0]) / (W_dw5_true[0] @ W_dw5_true[0])), 5),
        "My": round(float((W_dw5_hat[1] @ W_dw5_true[1]) / (W_dw5_true[1] @ W_dw5_true[1])), 5),
        "Fz": round(float((W_dw5_hat[5] @ W_dw5_true[5]) / (W_dw5_true[5] @ W_dw5_true[5])), 5),
    }

    # Along-arm CoP ratios & +/- asymmetry
    px_along = dw_cops["pX"]["x_mm"]
    mx_along = -dw_cops["mX"]["x_mm"]
    py_along = dw_cops["pY"]["y_mm"]
    my_along = -dw_cops["mY"]["y_mm"]
    x_asym_pct = float(100.0 * (mx_along - px_along) / px_along)
    y_asym_pct = float(100.0 * (my_along - py_along) / py_along)
    # 2x2 polar decomposition of DW Mx-My map -> azimuthal rotation angle (deg)
    W_dw_m = np.column_stack([
        [0.0, DW_R_MM * 1e-3 * DW_FORCE_AB_N],    # DW_pX: Mx=0, My=+r*F
        [0.0, -DW_R_MM * 1e-3 * DW_FORCE_AB_N],   # DW_mX: Mx=0, My=-r*F
        [-DW_R_MM * 1e-3 * DW_FORCE_AB_N, 0.0],   # DW_pY: Mx=-r*F, My=0
        [+DW_R_MM * 1e-3 * DW_FORCE_AB_N, 0.0],   # DW_mY: Mx=+r*F, My=0
    ])
    W_hat_m = np.column_stack([dw_w_hat[lbl][:2] for lbl in ("pX", "mX", "pY", "mY")])
    G_m2 = W_hat_m @ np.linalg.pinv(W_dw_m)
    U_p, sv_p, Vt_p = np.linalg.svd(G_m2)
    R_p = U_p @ Vt_p
    if np.linalg.det(R_p) < 0:
        U_p[:, -1] *= -1
        R_p = U_p @ Vt_p
    azim_rot_deg = float(np.rad2deg(math.atan2(R_p[1, 0], R_p[0, 0])))

    # Yaw ratio T_-X / T_+X (comparing with a3 observation 0.838!)
    yaw_ratios = {}
    for lbl in ("pX", "mX", "pY", "mY"):
        vals = []
        for sense in ("ccw", "cw"):
            i = next(k for k, s in enumerate(stations) if s["id"] == f"T_{lbl}_{sense}")
            w_hat = C_ref_SI @ b_signals[:, i]
            vals.append(float(w_hat[2] / stations[i]["w_si"][2]))
        yaw_ratios[lbl] = round(float(np.mean(vals)), 5)
    t_mx_over_px = float(yaw_ratios["mX"] / yaw_ratios["pX"])

    # Also compute total Spider+Sensor arm tilt under DW_pX if nodal displacements provided
    total_dw_tilt = None
    if u_spider_by_st is not None:
        i_px = next(k for k, s in enumerate(stations) if s["id"] == "DW_pX")
        rot_px = fit_local_rotation_deg(p_s_mm, u_spider_by_st[i_px], [DW_R_MM, 0.0, Z_SPIDER_TOP], radius_mm=10.0)
        tilt_deg = float(rot_px[1])
        pdelta_mm = Z_COM_AB_ABOVE_Z1_MM * math.sin(math.radians(abs(tilt_deg)))
        total_dw_tilt = {
            "DW_pX_total_tilt_deg": round(tilt_deg, 5),
            "pdelta_AB_shift_mm": round(pdelta_mm, 5),
            "pdelta_AB_moment_err_pct": round(100.0 * pdelta_mm / DW_R_MM, 4),
        }

    return {
        "axis_names": ["Mx", "My", "Mz", "Fx", "Fy", "Fz"],
        "axis_gain_vs_rigid_flange": [round(float(x), 5) for x in axis_gain],
        "axis_shift_pct": [round(float(x), 3) for x in axis_shift_pct],
        "H_eff_fit_residual_pct": round(fit_res_pct, 4),
        "M_ch_diag": [round(float(x), 5) for x in np.diag(M_ch)],
        "t1_mean_gain": round(float(t1_diag.mean()), 5),
        "t2_mean_gain": round(float(t2_diag.mean()), 5),
        "t2_p2p_spread_pct": round(t2_p2p_pct, 3),
        "nominal_64corner_rms_pct": round(nom_rms_pct, 3),
        "single_k_64corner_rms_pct": round(single_k_rms_pct, 3),
        "k_c0_actual": round(k_c0_actual, 5),
        "spider_cal_to_rigid_flange_rms_pct": round(cal_to_rigid_rms_pct, 3),
        "spider_invols_to_rigid_flange_rms_pct": round(cal_invols_to_rigid_rms_pct, 3),
        "c0_dw_check": c0_check,
        "dw5_regression_gains": dw5_gains,
        "dw_cops": dw_cops,
        "dw_cops_center_referenced": dw_cops_center_ref,
        "dw_along_arm_pct": {
            "pX": round(100.0 * px_along / DW_R_MM, 2),
            "mX": round(100.0 * mx_along / DW_R_MM, 2),
            "pY": round(100.0 * py_along / DW_R_MM, 2),
            "mY": round(100.0 * my_along / DW_R_MM, 2),
        },
        "dw_mX_vs_pX_asym_pct": round(x_asym_pct, 3),
        "dw_mY_vs_pY_asym_pct": round(y_asym_pct, 3),
        "dw_mx_my_polar_sv": [round(float(x), 4) for x in sv_p],
        "dw_mx_my_azimuth_rot_deg": round(azim_rot_deg, 3),
        "yaw_ratios": yaw_ratios,
        "yaw_mX_over_pX": round(t_mx_over_px, 5),
        "total_dw_tilt": total_dw_tilt,
    }


def solve_coupled_deck_spider_case(
    p_d_m, t_d, K_d, G_d,
    p_s_m, t_s, K_s,
    idx_d, idx_s,
    tie_mask, unilateral_mask,
    C_lower, G_bridge,
    stations,
    g0_unilateral_m=None,
):
    """Solve coupled [Deck + Spider + Lower Sensor] with exact DOF merging on `tie_mask`
    and optional exact Signorini unilateral contact on `unilateral_mask`.

    Returns (b_signals [6 x n_st], u_spider_list, contact_audit_dict).
    """
    n_d = len(p_d_m)
    n_s = len(p_s_m)
    # Build node mapping from (Deck nodes 0..n_d-1, Spider nodes n_d..n_d+n_s-1) to merged nodes
    node_map = np.arange(n_d + n_s, dtype=int)
    tied_pairs = np.flatnonzero(tie_mask)
    # Map tied Spider interface nodes to their coincident Deck interface node
    node_map[n_d + idx_s[tied_pairs]] = idx_d[tied_pairs]
    _, inv_map = np.unique(node_map, return_inverse=True)
    n_merged = int(inv_map.max()) + 1

    # DOF map for full 3*(n_d + n_s) -> 3*n_merged
    dof_map = (3 * inv_map[:, None] + np.arange(3)).ravel()
    M_tie = coo_matrix(
        (np.ones(len(dof_map)), (np.arange(len(dof_map)), dof_map)),
        shape=(3 * (n_d + n_s), 3 * n_merged),
    ).tocsc()

    K_both = bmat([[K_d, None], [None, K_s]], format="csc")
    K_red = (M_tie.T @ K_both @ M_tie).tocsc()
    G_both = np.vstack([G_d, np.zeros((3 * n_s, 18))])
    G_red = csc_matrix(M_tie.T @ G_both)

    K_aug = bmat([[K_red, G_red], [G_red.T, -csc_matrix(C_lower)]], format="csr")
    n_aug = K_aug.shape[0]
    n_st = len(stations)

    # Assemble external load matrix on merged DOFs
    F_ext = np.zeros((n_aug, n_st))
    spider_dof_offset = 3 * n_d
    for j, st in enumerate(stations):
        f_full = np.zeros(3 * (n_d + n_s))
        f_full[spider_dof_offset:] = st["F_spider"]
        F_ext[:3 * n_merged, j] = M_tie.T @ f_full

    if unilateral_mask is None or not np.any(unilateral_mask):
        sol, max_res = solve_sym_indef(K_aug, F_ext)
        f1_all = sol[3 * n_merged:, :]
        b_signals = G_bridge @ f1_all
        u_sp_list = []
        for j in range(n_st):
            u_full = M_tie @ sol[:3 * n_merged, j]
            u_sp_list.append(u_full[spider_dof_offset:].reshape(-1, 3))
        return b_signals, u_sp_list, {"mode": "tied", "tied_nodes": int(tie_mask.sum()), "max_rel_res": max_res}

    # --- EXACT SIGNORINI UNILATERAL CONTACT VIA SCHUR COMPLEMENT ---
    u_pairs = np.flatnonzero(unilateral_mask)
    m_u = len(u_pairs)
    # Normal gap operator C_U: (C_U y)_k = u_z(spider_k) - u_z(deck_k)
    dof_sp_z = 3 * inv_map[n_d + idx_s[u_pairs]] + 2
    dof_dk_z = 3 * inv_map[idx_d[u_pairs]] + 2
    assert not np.any(dof_sp_z == dof_dk_z), "Unilateral node cannot also be tied"

    # Build sparse dipole RHS matrix C_U^T (n_aug x m_u)
    rhs_u = np.zeros((n_aug, m_u))
    for k in range(m_u):
        rhs_u[dof_sp_z[k], k] = +1.0
        rhs_u[dof_dk_z[k], k] = -1.0

    # Solve ONCE with Pardiso for [F_ext, C_U^T] simultaneously!
    rhs_tot = np.hstack([F_ext, rhs_u])
    sol_tot, max_res = solve_sym_indef(K_aug, rhs_tot)
    sol_ext = sol_tot[:, :n_st]
    sol_u = sol_tot[:, n_st:]

    # Exact SPD interface compliance A_UU = C_U @ sol_u
    A_UU = sol_u[dof_sp_z, :] - sol_u[dof_dk_z, :]
    sym_err = float(np.linalg.norm(A_UU - A_UU.T) / np.linalg.norm(A_UU))
    assert sym_err < 1e-8, f"A_UU asymmetry {sym_err}"
    A_UU = 0.5 * (A_UU + A_UU.T)
    min_eig_A = float(np.linalg.eigvalsh(A_UU).min())
    assert min_eig_A > 0.0, f"A_UU not SPD: min eig {min_eig_A}"

    f1_ext = sol_ext[3 * n_merged:, :]
    S_f1_U = sol_u[3 * n_merged:, :]

    # Region masks for unilateral nodes to report normal contact force breakdown
    xy_u = p_d_m[idx_d[u_pairs], :2] * 1000.0
    r_u = np.linalg.norm(xy_u, axis=1)
    ang_u = np.rad2deg(np.arctan2(xy_u[:, 1], xy_u[:, 0])) % 360.0
    reg_hub = r_u <= HUB_R_SPIDER + 0.5
    reg_t1_1 = (~reg_hub) & ((ang_u >= 290.0) | (ang_u <= 40.0))
    reg_t1_2 = (~reg_hub) & (ang_u > 40.0) & (ang_u <= 160.0)
    reg_t1_3 = (~reg_hub) & (ang_u > 160.0) & (ang_u < 290.0)

    g0 = np.zeros(m_u) if g0_unilateral_m is None else np.asarray(g0_unilateral_m, dtype=float)
    f1_corr = np.zeros_like(f1_ext)
    u_sp_list = []
    contact_by_st = {}
    max_pen_m = 0.0
    max_work_comp = 0.0
    any_fallback = False
    max_iters = 0

    for j, st in enumerate(stations):
        g_free = g0 + (sol_ext[dof_sp_z, j] - sol_ext[dof_dk_z, j])
        lam, g_final, iters, m_lcp = solve_lcp_active_set(A_UU, g_free)
        max_pen_m = max(max_pen_m, m_lcp["max_penetration_m"])
        max_work_comp = max(max_work_comp, m_lcp["work_comp_Nm"])
        any_fallback = any_fallback or m_lcp["fallback"]
        max_iters = max(max_iters, iters)
        f1_corr[:, j] = f1_ext[:, j] + S_f1_U @ lam
        y_corr = sol_ext[:3 * n_merged, j] + sol_u[:3 * n_merged, :] @ lam
        u_full = M_tie @ y_corr
        u_sp_list.append(u_full[spider_dof_offset:].reshape(-1, 3))
        if st["id"] in ("C0_dw", "DW_pX", "DW_mX", "DW_pY", "DW_mY", "Z_pX_dn", "Z_mX_dn", "Z_pY_dn", "Z_mY_dn"):
            contact_by_st[st["id"]] = {
                "active_nodes": int(np.sum(lam > 1e-9)),
                "total_normal_force_N": round(float(lam.sum()), 3),
                "hub_force_N": round(float(lam[reg_hub].sum()), 3),
                "T1_1_sector_force_N": round(float(lam[reg_t1_1].sum()), 3),
                "T1_2_sector_force_N": round(float(lam[reg_t1_2].sum()), 3),
                "T1_3_sector_force_N": round(float(lam[reg_t1_3].sum()), 3),
                "max_free_penetration_um": round(float(max(0.0, -g_free.min()) * 1e6), 3),
                "max_opening_gap_um": round(float(g_final.max() * 1e6), 3),
                "pdas_iters": int(iters),
                "max_penetration_nm": round(m_lcp["max_penetration_m"] * 1e9, 4),
                "work_comp_Nm": float(m_lcp["work_comp_Nm"]),
            }

    b_signals = G_bridge @ f1_corr
    audit = {
        "mode": "signorini_unilateral",
        "tied_nodes": int(tie_mask.sum()),
        "unilateral_nodes": int(m_u),
        "A_UU_sym_err": sym_err,
        "A_UU_min_eig": min_eig_A,
        "max_rel_res": max_res,
        "max_penetration_nm": round(max_pen_m * 1e9, 4),
        "max_work_comp_Nm": max_work_comp,
        "fallback_used": any_fallback,
        "max_pdas_iters": max_iters,
        "contact_forces_by_station": contact_by_st,
    }
    return b_signals, u_sp_list, audit


def solve_deck_rigid_flange_reference(p_d_m, t_d, K_d, G_d, C_lower, G_bridge, r_cutoff_mm):
    """Exact rigid-flange reference on the conforming Deck mesh (clamping z=104.7, r <= r_cutoff_mm)."""
    r_flange = np.array([0.0, 0.0, Z_DECK_TOP / 1000.0])
    sup = (np.abs(p_d_m[:, 2] - r_flange[2]) < 1e-4) & (np.linalg.norm(p_d_m[:, :2], axis=1) <= r_cutoff_mm / 1000.0)
    sup_idx = np.flatnonzero(sup)
    free_idx = np.flatnonzero(~sup)
    assert len(sup_idx) >= 30
    r_rel = p_d_m[sup_idx] - r_flange
    spin = np.cross(np.eye(3), r_rel[:, None, :]).transpose(0, 2, 1) / c.SCALE_LENGTH
    Phi_h = np.concatenate((spin, np.broadcast_to(np.eye(3), spin.shape)), axis=2).reshape(-1, 6)
    n_d = 3 * len(p_d_m)
    n_f = 3 * len(free_idx)
    free_dofs = (3 * free_idx[:, None] + np.arange(3)).ravel()
    sup_dofs = (3 * sup_idx[:, None] + np.arange(3)).ravel()
    rows_T = np.concatenate([free_dofs, np.repeat(sup_dofs, 6)])
    cols_T = np.concatenate([np.arange(n_f), np.tile(np.arange(n_f, n_f + 6), len(sup_dofs))])
    vals_T = np.concatenate([np.ones(n_f), Phi_h.ravel()])
    T_rb = coo_matrix((vals_T, (rows_T, cols_T)), shape=(n_d, n_f + 6)).tocsc()

    K_red = (T_rb.T @ K_d @ T_rb).tocsc()
    G_red = csc_matrix(T_rb.T @ G_d)
    K_aug = bmat([[K_red, G_red], [G_red.T, -csc_matrix(C_lower)]], format="csr")
    rhs = np.zeros((n_f + 6 + 18, 6))
    rhs[n_f:n_f + 6, :] = np.eye(6)
    sol, _ = solve_sym_indef(K_aug, rhs)
    S_flange = sol[n_f:n_f + 6, :]
    f1 = sol[n_f + 6:, :]
    H = G_bridge @ f1
    C_SI = c.SCALE[:, None] * np.linalg.inv(H)
    return H, C_SI, S_flange


def run_mechanisms_b_c_d(lower_cfgs: dict, print_373g_meta: dict):
    print("\n=== MECHANISMS B, C, D: Coupled Deck + Spider + 6-TAL220 Sensor FEM ===", flush=True)
    t0 = time.time()
    p_d_mm, t_d, p_s_mm, t_s, idx_d, idx_s = mesh_deck_spider_conforming(bulk_mm=3.8, min_mm=1.3, curv=16)
    p_d_m, p_s_m = p_d_mm / 1000.0, p_s_mm / 1000.0
    print(
        f"  Conforming Deck+Spider mesh ({time.time()-t0:.1f}s): "
        f"Deck={len(p_d_mm)} nodes/{len(t_d)} tets, Spider={len(p_s_mm)} nodes/{len(t_s)} tets, "
        f"shared interface={len(idx_d)} coincident node pairs",
        flush=True,
    )

    t1, t2 = c.layout_channels()
    _, _, deck_ports = c.make_ports(t1, t2)
    G_d, deck_port_counts = c.port_nodal_loads_general(p_d_m, t_d, deck_ports)

    # 64-subcell fractions on conforming Deck & Spider meshes
    frac_d = subcell_core_fractions(
        p_d_mm, t_d, {"2w": 0.87, "4w": 1.77},
        solid_cylinders_xy=pareto.boss_centers("deck"),
        elliptical_mods=print_373g_meta["parts"]["deck"]["modifiers"],
    )
    frac_s = subcell_core_fractions(p_s_mm, t_s, {"2w": 0.87, "4w": 1.77})

    # Interface geometric masks (on the len(idx_d) shared node pairs)
    xy_int = p_d_mm[idx_d, :2]
    r_int = np.linalg.norm(xy_int, axis=1)
    bolt_centers = np.array([
        [BOLT_R_CIRCLE * math.cos(math.radians(a)), BOLT_R_CIRCLE * math.sin(math.radians(a))]
        for a in BOLT_ANGLES_DEG
    ])
    d_bolts = np.linalg.norm(xy_int[:, None, :] - bolt_centers[None, :, :], axis=2)  # (M, 6)
    mask_bolts_6 = d_bolts.min(axis=1) <= BOLT_PAD_R
    mask_hub_47 = r_int <= HUB_R_SPIDER + 0.05
    mask_all_int = np.ones(len(idx_d), dtype=bool)
    mask_outer_lobes = ~mask_hub_47
    print(
        f"  Interface node split: 6x M6 bolt pads={mask_bolts_6.sum()}, "
        f"hub r<=47={mask_hub_47.sum()}, outer lobes r>47={mask_outer_lobes.sum()}",
        flush=True,
    )
    assert mask_bolts_6.sum() >= 60 and mask_outer_lobes.sum() >= 50

    stations = build_station_loads_on_spider(p_s_mm)

    # Pre-assemble Spider stiffness matrices for the 5 core materials
    spider_mats = {}
    spider_specs = [
        ("pla_2w15",       "2w/15% PLA Basic (ortho)", "2w", 0.15, E_PLA_BASIC, NU_PLA, ORTHO_RATIO),
        ("pla_2w15_matte", "2w/15% PLA Matte (ortho)", "2w", 0.15, E_PLA_MATTE, NU_PLA, ORTHO_RATIO),
        ("pla_4w20",       "4w/20% PLA Basic (ortho)", "4w", 0.20, E_PLA_BASIC, NU_PLA, ORTHO_RATIO),
        ("pla_100",        "100% solid PLA",           None, 1.00, E_PLA_BASIC, NU_PLA, ORTHO_RATIO),
        ("al6061",         "Aluminum (69 GPa)",        None, 1.00, E_AL6061,    NU_AL,  1.00),
        ("steel",          "Steel (200 GPa)",          None, 1.00, E_STEEL,     NU_STEEL, 1.00),
    ]
    for skey, slbl, wkey, rho, E_MPa, nu, ortho in spider_specs:
        D_s = elastic_tensor_Pa(E_MPa, nu, ortho)
        esc = spider_elem_scale(None if wkey is None else frac_s[wkey], rho, P_MID)
        K_s, _, _, _ = assemble_K_si(p_s_m, t_s, D_s, esc)
        spider_mats[skey] = {"label": slbl, "K": K_s}

    # Idealized composite: PLA 4w/20% Spider with bottom 3.5 mm of hub (r <= 47 mm) substituted by Al 6061
    # (note: bonded material substitution inside existing Spider volume, NOT a separate second-interface ring!)
    sp_cent_mm = p_s_mm[t_s].mean(axis=1)
    al_disc_elem = (np.linalg.norm(sp_cent_mm[:, :2], axis=1) <= HUB_R_SPIDER) & (sp_cent_mm[:, 2] <= Z_DECK_TOP + 3.5)
    D_pla_o = elastic_tensor_Pa(E_PLA_BASIC, NU_PLA, ORTHO_RATIO)
    D_al = elastic_tensor_Pa(E_AL6061, NU_AL, 1.0)
    esc_4w20 = spider_elem_scale(frac_s["4w"], 0.20, P_MID)
    B_s, vol_s = c.tetrahedra(p_s_m, t_s)
    dofs_s = (3 * t_s[:, :, None] + np.arange(3)).reshape(-1, 12)
    el_comp = np.empty((len(t_s), 12, 12))
    m_al = al_disc_elem
    m_pl = ~al_disc_elem
    el_comp[m_pl] = (B_s[m_pl].transpose(0, 2, 1) @ D_pla_o @ B_s[m_pl]) * (vol_s[m_pl] * esc_4w20[m_pl])[:, None, None]
    el_comp[m_al] = (B_s[m_al].transpose(0, 2, 1) @ D_al @ B_s[m_al]) * vol_s[m_al][:, None, None]
    K_sp_al_disc = coo_matrix(
        (el_comp.ravel(),
         (np.broadcast_to(dofs_s[:, :, None], el_comp.shape).ravel(),
          np.broadcast_to(dofs_s[:, None, :], el_comp.shape).ravel())),
        shape=(3 * len(p_s_m), 3 * len(p_s_m)),
    ).tocsc()
    spider_mats["pla_4w20_al_disc"] = {
        "label": "4w/20% PLA + 3.5mm Al hub plate",
        "K": K_sp_al_disc,
    }

    # --- RUN MECHANISM B FOR BOTH NOMINAL M2 (609.5 g) AND EARLIER 373 g BUILD ---
    mech_b = {}
    mech_c = {}
    mech_d = {}

    for sens_key in ("m2_nominal", "373g_basic", "373g_matte"):
        low = lower_cfgs[sens_key]
        C_low, G_br = low["C_lower"], low["G_bridge"]
        if sens_key == "m2_nominal":
            ed = 1.0 - frac_d["4w_m2"] * (1.0 - 0.15 ** P_MID)
        else:
            ed = 1.0 - frac_d["bulk_373g"] * (1.0 - 0.15 ** P_MID)
        D_d = elastic_tensor_Pa(low["E_MPa"], NU_PLA, low["ortho_ratio"])
        K_d, _, _, _ = assemble_K_si(p_d_m, t_d, D_d, ed)

        # Reference 0: Existing FEM rigid flange r < 52 mm
        H_r52, C_r52, S_r52 = solve_deck_rigid_flange_reference(p_d_m, t_d, K_d, G_d, C_low, G_br, HUB_R_DECK_FEM)
        # Verify against TRUE full 48x48 algebraic assembly (using Cb, Cm, Cd directly, not reusing C_lower)!
        sup52 = (np.abs(p_d_m[:, 2] - Z_DECK_TOP / 1000.0) < 1e-4) & (np.linalg.norm(p_d_m[:, :2], axis=1) <= HUB_R_DECK_FEM / 1000.0)
        free52 = ~np.repeat(sup52, 3)
        u_cd, _ = solve_spd(K_d[free52, :][:, free52], G_d[free52])
        C_d_chk = 0.5 * (G_d[free52].T @ u_cd + (G_d[free52].T @ u_cd).T)
        D3, T3 = low["D3"], low["T3"]
        Cb, Cm = low["Cb"], low["Cm"]
        Jm_t2, Jm_t1, Jd_t1 = low["Jm_t2"], low["Jm_t1"], low["Jd_t1"]
        M48 = np.zeros((48, 48))
        M48[0:18, 0:18] = D3 + Cb + T3 @ Cm[:18, :18] @ T3.T
        M48[0:18, 18:36] = T3 @ Cm[:18, 18:] @ T3.T
        M48[0:18, 36:42] = T3 @ Jm_t2
        M48[18:36, 0:18] = M48[0:18, 18:36].T
        M48[18:36, 18:36] = D3 + C_d_chk + T3 @ Cm[18:, 18:] @ T3.T
        M48[18:36, 36:42] = T3 @ Jm_t1
        M48[18:36, 42:48] = -Jd_t1
        M48[36:42, 0:18] = M48[0:18, 36:42].T
        M48[36:42, 18:36] = M48[18:36, 36:42].T
        M48[42:48, 18:36] = -Jd_t1.T
        rhs48 = np.zeros((48, 6)); rhs48[42:48] = -np.eye(6)
        sol48 = np.linalg.solve(M48, rhs48)
        g_cell = low["g_cell"]
        H_chk = np.vstack([np.kron(np.eye(3), g_cell) @ sol48[18:36], np.kron(np.eye(3), g_cell) @ sol48[0:18]])
        err_unit = float(np.max(np.abs(H_r52 - H_chk)))
        assert err_unit < 1e-10, f"True 48x48 rigid flange unit test failed: {err_unit}"

        # Reference 1: Rigid hub r <= 47.05 mm (Spider hub diameter, zero lobe overlap)
        H_r47, C_r47, S_r47 = solve_deck_rigid_flange_reference(p_d_m, t_d, K_d, G_d, C_low, G_br, HUB_R_SPIDER + 0.05)
        b_r47 = H_r47 @ np.column_stack([st["w_scaled"] for st in stations])
        eval_r47 = evaluate_coupled_responses(stations, b_r47, H_r52, C_r52, p_s_mm)

        print(
            f"\n  Sensor [{sens_key}] unit test max|dH|={err_unit:.2e} | "
            f"rigid r<=47 vs r<52: axis_shift={eval_r47['axis_shift_pct']}%, 64c RMS={eval_r47['nominal_64corner_rms_pct']}%",
            flush=True,
        )

        sens_out = {
            "unit_test_max_abs_dH": err_unit,
            "H_rigid_r52": H_r52.tolist(),
            "S_rigid_r52": S_r52.tolist(),
            "rigid_hub_r47_vs_r52": eval_r47,
            "cases": {},
        }

        # Sweep all 5 Spider builds x interface scenarios
        # For 373g_matte, run the primary subset to keep JSON concise & fast
        sp_keys_run = ["pla_2w15", "pla_4w20", "pla_100", "al6061", "steel"] if sens_key != "373g_matte" else ["pla_2w15", "pla_4w20", "steel"]
        for skey in sp_keys_run:
            K_s = spider_mats[skey]["K"]
            if_configs = [
                ("bolt_pads_only",      mask_bolts_6, None),
                ("hub_tied_r47",        mask_hub_47,  None),
                ("full_footprint_tied", mask_all_int, None),
                ("unilateral_contact",  mask_bolts_6, ~mask_bolts_6),
            ]
            sens_out["cases"][skey] = {"label": spider_mats[skey]["label"], "interfaces": {}}
            for if_name, t_mask, u_mask in if_configs:
                b_sig, u_sp, audit = solve_coupled_deck_spider_case(
                    p_d_m, t_d, K_d, G_d, p_s_m, t_s, K_s,
                    idx_d, idx_s, t_mask, u_mask, C_low, G_br, stations,
                )
                ev = evaluate_coupled_responses(stations, b_sig, H_r52, C_r52, p_s_mm, u_sp)
                ev["interface_audit"] = audit
                sens_out["cases"][skey]["interfaces"][if_name] = ev
                if if_name in ("bolt_pads_only", "hub_tied_r47", "unilateral_contact"):
                    print(
                        f"    {skey:9s} | {if_name:19s} | dAxis%={[round(x,2) for x in ev['axis_shift_pct']]} "
                        f"| 64c={ev['nominal_64corner_rms_pct']:5.2f}% (1k={ev['single_k_64corner_rms_pct']:5.2f}%) "
                        f"| DW_asym X={ev['dw_mX_vs_pX_asym_pct']:+5.2f}% Y={ev['dw_mY_vs_pY_asym_pct']:+5.2f}% "
                        f"| rot={ev['dw_mx_my_azimuth_rot_deg']:+5.2f}deg | T2p2p={ev['t2_p2p_spread_pct']:4.2f}%",
                        flush=True,
                    )
        mech_b[sens_key] = sens_out

        # --- MECHANISM C (on M2 nominal with 4w/20% Spider AND 373g_basic with 2w/15% Spider) ---
        if sens_key in ("m2_nominal", "373g_basic"):
            skey_c = "pla_4w20" if sens_key == "m2_nominal" else "pla_2w15"
            K_s_c = spider_mats[skey_c]["K"]
            print(f"\n  --- Mechanism C on [{sens_key} + {skey_c} Spider] ---", flush=True)
            c_cases = {}

            # C1: Uneven M6 bolt preload / loose bolts (with unilateral contact everywhere else!)
            bolt_subsets = {
                "bolts_3_alternating_0_120_240": [0, 2, 4],
                "bolts_3_pX_side_only":          [0, 1, 5],  # -X side bolts (120, 180, 240 deg) loose!
                "bolts_4_mX_loose":              [0, 1, 2, 4, 5],  # single -X bolt (180 deg) loose
                "bolts_2_opposite_0_180":        [0, 3],
                "bolts_2_adjacent_0_60":         [0, 1],
            }
            for bname, active_b in bolt_subsets.items():
                t_mask = d_bolts[:, active_b].min(axis=1) <= BOLT_PAD_R
                u_mask = ~t_mask
                b_sig, u_sp, audit = solve_coupled_deck_spider_case(
                    p_d_m, t_d, K_d, G_d, p_s_m, t_s, K_s_c,
                    idx_d, idx_s, t_mask, u_mask, C_low, G_br, stations,
                )
                ev = evaluate_coupled_responses(stations, b_sig, H_r52, C_r52, p_s_mm, u_sp)
                ev["interface_audit"] = audit
                c_cases[bname] = ev
                print(
                    f"    [C1] {bname:30s} | dAxis%={[round(x,2) for x in ev['axis_shift_pct']]} "
                    f"| DW_asym X={ev['dw_mX_vs_pX_asym_pct']:+5.2f}% Y={ev['dw_mY_vs_pY_asym_pct']:+5.2f}% "
                    f"| rot={ev['dw_mx_my_azimuth_rot_deg']:+5.2f}deg | 64c={ev['nominal_64corner_rms_pct']:.2f}%",
                    flush=True,
                )

            # C2: FDM Bed Warping initial gap g0(x,y) on unilateral nodes (6 bolts snug vs -X bolts loose)
            u_pairs = np.flatnonzero(~mask_bolts_6)
            xy_u = p_d_mm[idx_d[u_pairs], :2]
            r_u = np.linalg.norm(xy_u, axis=1)
            warp_profiles = {}
            for w_mm in (0.1, 0.2, 0.3):
                # (a) Concave dish (edges curl up radially: g0 = w * ((r - 20)/(80 - 20))^2)
                g_dish = (w_mm * 1e-3) * np.clip((r_u - 20.0) / 60.0, 0.0, 1.2) ** 2
                warp_profiles[f"dish_{w_mm:.1f}mm_6bolts"] = (mask_bolts_6, g_dish)
                # (b) One-sided -X warp lift (linear lift for x < 0 up to w_mm at x = -80 mm)
                g_mx = (w_mm * 1e-3) * np.clip(-xy_u[:, 0] / 80.0, 0.0, 1.0)
                warp_profiles[f"mX_lift_{w_mm:.1f}mm_6bolts"] = (mask_bolts_6, g_mx)
            # Also combine -X warp (0.2 mm) with -X side bolts slightly loose (only +X 3 bolts preloaded!)
            t_px3 = d_bolts[:, [0, 1, 5]].min(axis=1) <= BOLT_PAD_R
            xy_u3 = p_d_mm[idx_d[np.flatnonzero(~t_px3)], :2]
            g_mx_loose = (0.2e-3) * np.clip(-xy_u3[:, 0] / 80.0, 0.0, 1.0)
            warp_profiles["mX_lift_0.2mm_mX_bolts_loose"] = (t_px3, g_mx_loose)

            for wname, (t_mask, g0_vec) in warp_profiles.items():
                u_mask = ~t_mask
                b_sig, u_sp, audit = solve_coupled_deck_spider_case(
                    p_d_m, t_d, K_d, G_d, p_s_m, t_s, K_s_c,
                    idx_d, idx_s, t_mask, u_mask, C_low, G_br, stations,
                    g0_unilateral_m=g0_vec,
                )
                ev = evaluate_coupled_responses(stations, b_sig, H_r52, C_r52, p_s_mm, u_sp)
                ev["interface_audit"] = audit
                c_cases[wname] = ev
                print(
                    f"    [C2] {wname:30s} | dAxis%={[round(x,2) for x in ev['axis_shift_pct']]} "
                    f"| DW_asym X={ev['dw_mX_vs_pX_asym_pct']:+5.2f}% Y={ev['dw_mY_vs_pY_asym_pct']:+5.2f}% "
                    f"| rot={ev['dw_mx_my_azimuth_rot_deg']:+5.2f}deg | 64c={ev['nominal_64corner_rms_pct']:.2f}%",
                    flush=True,
                )
            mech_c[sens_key] = {"spider_build": skey_c, "cases": c_cases}

        # --- MECHANISM D: Practical Mounting & Design Options on Nominal M2 ---
        if sens_key == "m2_nominal":
            print("\n  --- Mechanism D: Practical Mounting Options on Nominal M2 ---", flush=True)
            d_opts = [
                ("opt1_2w15_flush_unilat",   "2w/15% PLA Spider, flush (unilateral)",        "pla_2w15",         mask_bolts_6, ~mask_bolts_6),
                ("opt2_4w20_flush_unilat",   "4w/20% PLA Spider, flush (unilateral)",        "pla_4w20",         mask_bolts_6, ~mask_bolts_6),
                ("opt3_100_flush_unilat",    "100% solid PLA Spider, flush (unilateral)",    "pla_100",          mask_bolts_6, ~mask_bolts_6),
                ("opt4_4w20_hub_spacer",     "4w/20% PLA + 1-2mm hub spacer (r<=47 unilat)", "pla_4w20",         mask_bolts_6, mask_hub_47 & (~mask_bolts_6)),
                ("opt5_100_hub_spacer",      "100% PLA + 1-2mm hub spacer (r<=47 unilat)",   "pla_100",          mask_bolts_6, mask_hub_47 & (~mask_bolts_6)),
                ("opt6_4w20_al_hub_spacer",  "4w/20% PLA + 3.5mm Al hub disc (r<=47 unilat)","pla_4w20_al_disc", mask_bolts_6, mask_hub_47 & (~mask_bolts_6)),
                ("opt7_al_spider_hub_only",  "Full Aluminum Spider (r<=47 hub unilat)",      "al6061",           mask_bolts_6, mask_hub_47 & (~mask_bolts_6)),
            ]
            for dkey, dlbl, skey, t_mask, u_mask in d_opts:
                b_sig, u_sp, audit = solve_coupled_deck_spider_case(
                    p_d_m, t_d, K_d, G_d, p_s_m, t_s, spider_mats[skey]["K"],
                    idx_d, idx_s, t_mask, u_mask, C_low, G_br, stations,
                )
                ev = evaluate_coupled_responses(stations, b_sig, H_r52, C_r52, p_s_mm, u_sp)
                ev["label"] = dlbl
                ev["interface_audit"] = audit
                mech_d[dkey] = ev
                print(
                    f"    [D] {dkey:26s} | dAxis%={[round(x,2) for x in ev['axis_shift_pct']]} "
                    f"| 64c={ev['nominal_64corner_rms_pct']:5.2f}% | cal->rig={ev['spider_cal_to_rigid_flange_rms_pct']:5.2f}% "
                    f"| DW_asym X={ev['dw_mX_vs_pX_asym_pct']:+5.2f}% Y={ev['dw_mY_vs_pY_asym_pct']:+5.2f}%",
                    flush=True,
                )

    # Bolt-pad radius sensitivity check on M2 + 4w/20% unilateral contact (r_bolt = 5.4, 7.5, 9.0 mm)
    low_m2_s = lower_cfgs["m2_nominal"]
    ed_m2_s = 1.0 - frac_d["4w_m2"] * (1.0 - 0.15 ** P_MID)
    K_d_m2_s, _, _, _ = assemble_K_si(p_d_m, t_d, elastic_tensor_Pa(E_PLA_BASIC, NU_PLA, ORTHO_RATIO), ed_m2_s)
    H_m2_ref = np.array(mech_b["m2_nominal"]["H_rigid_r52"])
    C_m2_ref_SI = c.SCALE[:, None] * np.linalg.inv(H_m2_ref)
    bolt_pad_sensitivity = {}
    for r_pad in (5.4, 7.5, 9.0):
        t_m = d_bolts.min(axis=1) <= r_pad
        b_bp, u_bp, aud_bp = solve_coupled_deck_spider_case(
            p_d_m, t_d, K_d_m2_s, G_d, p_s_m, t_s, spider_mats["pla_4w20"]["K"],
            idx_d, idx_s, t_m, ~t_m, low_m2_s["C_lower"], low_m2_s["G_bridge"], stations,
        )
        ev_bp = evaluate_coupled_responses(stations, b_bp, H_m2_ref, C_m2_ref_SI, p_s_mm, u_bp)
        ev_bp["interface_audit"] = aud_bp
        bolt_pad_sensitivity[f"r_bolt_{r_pad:.1f}mm"] = ev_bp
        print(
            f"  [Bolt-pad sens] r_bolt={r_pad:.1f}mm ({t_m.sum()} tied): "
            f"dAxis%={[round(x,2) for x in ev_bp['axis_shift_pct']]} | 64c={ev_bp['nominal_64corner_rms_pct']:.2f}% "
            f"| DW5={ev_bp['dw5_regression_gains']}",
            flush=True,
        )
    mech_b["m2_bolt_pad_radius_sensitivity"] = bolt_pad_sensitivity

    # Archival apples-to-apples bench comparator:
    # Decode coupled 373g_matte + 2w/15% Matte flush unilateral Spider with BOTH:
    #   (a) the exact archived v1.1 `models.pla_m2_mid.H` decoder (identical to phase0-posthoc-analysis.md!), AND
    #   (b) this study's `H_m2_ref` decoder (showing the 2.83% isotropic-vs-ortho M2 decoder difference!).
    v11_m2 = json.loads((ROOT / "paper/v1.1/data/current_print_2w15_model.json").read_text())["models"]["pla_m2_mid"]
    H_v11_m2 = np.array(v11_m2["H"])
    C_v11_m2_SI = np.array(v11_m2["C_SI"])
    low_373m = lower_cfgs["373g_matte"]
    ed_373m = 1.0 - frac_d["bulk_373g"] * (1.0 - 0.15 ** P_MID)
    K_d_373m, _, _, _ = assemble_K_si(p_d_m, t_d, elastic_tensor_Pa(E_PLA_MATTE, NU_PLA, ORTHO_RATIO), ed_373m)
    b_373m_unilat, u_373m_unilat, aud_373m = solve_coupled_deck_spider_case(
        p_d_m, t_d, K_d_373m, G_d, p_s_m, t_s, spider_mats["pla_2w15_matte"]["K"],
        idx_d, idx_s, mask_bolts_6, ~mask_bolts_6, low_373m["C_lower"], low_373m["G_bridge"], stations,
    )
    ev_373m_vs_v11 = evaluate_coupled_responses(stations, b_373m_unilat, H_v11_m2, C_v11_m2_SI, p_s_mm, u_373m_unilat)
    ev_373m_vs_v11["interface_audit"] = aud_373m
    ev_373m_vs_study = evaluate_coupled_responses(stations, b_373m_unilat, H_m2_ref, C_m2_ref_SI, p_s_mm, u_373m_unilat)
    ev_373m_vs_study["interface_audit"] = aud_373m
    mech_b["373g_matte_flush_decoded_by_v11_pla_m2_mid"] = ev_373m_vs_v11
    mech_b["373g_matte_flush_decoded_by_study_m2_ref"] = ev_373m_vs_study
    print(
        f"\n  [Archival v1.1 pla_m2_mid comparator] 373g_matte + 2w/15% Matte flush Spider:\n"
        f"    DW5 gains={ev_373m_vs_v11['dw5_regression_gains']} | 17-st dAxis%={[round(x,2) for x in ev_373m_vs_v11['axis_shift_pct']]}\n"
        f"    DW_along={ev_373m_vs_v11['dw_along_arm_pct']} | asymX={ev_373m_vs_v11['dw_mX_vs_pX_asym_pct']:+.2f}% "
        f"Y={ev_373m_vs_v11['dw_mY_vs_pY_asym_pct']:+.2f}% | rot={ev_373m_vs_v11['dw_mx_my_azimuth_rot_deg']:+.2f}deg",
        flush=True,
    )

    # Exact closed-form Mechanism C3 (exact rigid-circle chord formula 2*arcsin(s_max / (2*R)))
    c3_bolt_clearance = {}
    for label, d_hole_mm, d_shank_mm, both_shift in (
        ("nominal_CAD_one_part_centered", 6.60, 6.00, False),
        ("nominal_CAD_worst_case_opposed", 6.60, 6.00, True),
        ("min_M6_shank_5p82_opposed", 6.60, 5.82, True),
        ("oversize_print_6p80_min_shank_opposed", 6.80, 5.82, True),
    ):
        rad_clr = 0.5 * (d_hole_mm - d_shank_mm)
        max_tang_mm = (2.0 if both_shift else 1.0) * rad_clr
        max_twist_deg = 2.0 * math.degrees(math.asin(max_tang_mm / (2.0 * BOLT_R_CIRCLE)))
        c3_bolt_clearance[label] = {
            "hole_dia_mm": d_hole_mm,
            "shank_dia_mm": d_shank_mm,
            "radial_clearance_per_hole_mm": round(rad_clr, 3),
            "max_tangential_play_mm": round(max_tang_mm, 3),
            "max_azimuthal_twist_deg": round(max_twist_deg, 3),
            "ratio_vs_observed_6p45_deg": round(max_twist_deg / 6.45, 3),
        }

    # Exact separate Al spacer ring mass estimates (ID=40 mm, 6x Ø6.4 mm holes, 3.5 mm thick, rho=2.70 g/cm3)
    al_ring_area_94 = math.pi * (47.0 ** 2 - 20.0 ** 2) - 6.0 * math.pi * (3.2 ** 2)
    al_ring_area_104 = math.pi * (52.0 ** 2 - 20.0 ** 2) - 6.0 * math.pi * (3.2 ** 2)
    mech_d["separate_al_ring_mass_estimates_g"] = {
        "thickness_mm": 3.5,
        "od_94mm_r47_g": round(al_ring_area_94 * 3.5 / 1000.0 * 2.70, 1),
        "od_104mm_r52_g": round(al_ring_area_104 * 3.5 / 1000.0 * 2.70, 1),
    }

    c4_datum_shift = {
        "formula": "Delta M = Delta z * (-Fy, Fx, 0); |Delta M_xy| / (F_h * L_star) = |Delta z| / L_star = 1.25% per mm",
        "per_mm_scaled_moment_error_pct": round(100.0 * 1.0 / (c.SCALE_LENGTH * 1000.0), 3),
        "examples": {
            "0.2mm_elephants_foot_or_warp": {"dz_mm": 0.2, "scaled_moment_err_pct": 0.25, "dM_at_25N_Nm": 0.005},
            "0.5mm_shim_unrecorded": {"dz_mm": 0.5, "scaled_moment_err_pct": 0.625, "dM_at_25N_Nm": 0.0125},
            "1.0mm_washer_unrecorded": {"dz_mm": 1.0, "scaled_moment_err_pct": 1.25, "dM_at_25N_Nm": 0.025},
            "6.0mm_mid_height_vs_deck_confusion": {"dz_mm": 6.0, "scaled_moment_err_pct": 7.50, "dM_at_25N_Nm": 0.150},
        },
    }

    # Mesh convergence check on coupled Deck+Spider (coarse 4.8 mm vs standard 3.8 mm on M2 + 4w/20% unilateral)
    p_dc, t_dc, p_sc, t_sc, id_c, is_c = mesh_deck_spider_conforming(bulk_mm=4.8, min_mm=1.8, curv=12)
    fd_c = subcell_core_fractions(p_dc, t_dc, {"4w": 1.77}, solid_cylinders_xy=pareto.boss_centers("deck"))
    fs_c = subcell_core_fractions(p_sc, t_sc, {"4w": 1.77})
    D_pla_o = elastic_tensor_Pa(E_PLA_BASIC, NU_PLA, ORTHO_RATIO)
    Kd_c, _, _, _ = assemble_K_si(p_dc / 1000.0, t_dc, D_pla_o, 1.0 - fd_c["4w_m2"] * (1.0 - 0.15 ** P_MID))
    Ks_c, _, _, _ = assemble_K_si(p_sc / 1000.0, t_sc, D_pla_o, spider_elem_scale(fs_c["4w"], 0.20, P_MID))
    Gd_c, _ = c.port_nodal_loads_general(p_dc / 1000.0, t_dc, deck_ports)
    low_m2 = lower_cfgs["m2_nominal"]
    Hr52_c, Cr52_c, _ = solve_deck_rigid_flange_reference(p_dc / 1000.0, t_dc, Kd_c, Gd_c, low_m2["C_lower"], low_m2["G_bridge"], HUB_R_DECK_FEM)
    xy_ic = p_dc[id_c, :2]
    mb6_c = np.linalg.norm(xy_ic[:, None, :] - bolt_centers[None, :, :], axis=2).min(axis=1) <= BOLT_PAD_R
    st_c = build_station_loads_on_spider(p_sc)
    b_c, u_c, _ = solve_coupled_deck_spider_case(
        p_dc / 1000.0, t_dc, Kd_c, Gd_c, p_sc / 1000.0, t_sc, Ks_c,
        id_c, is_c, mb6_c, ~mb6_c, low_m2["C_lower"], low_m2["G_bridge"], st_c,
    )
    ev_c = evaluate_coupled_responses(st_c, b_c, Hr52_c, Cr52_c, p_sc, u_c)
    ev_f = mech_b["m2_nominal"]["cases"]["pla_4w20"]["interfaces"]["unilateral_contact"]
    max_axis_diff_pp = float(np.max(np.abs(np.array(ev_f["axis_shift_pct"]) - np.array(ev_c["axis_shift_pct"]))))
    print(
        f"  Coupled mesh convergence (M2 + 4w/20% unilat): coarse({len(t_dc)+len(t_sc)} tets) 64c={ev_c['nominal_64corner_rms_pct']:.3f}% "
        f"vs std({len(t_d)+len(t_s)} tets) 64c={ev_f['nominal_64corner_rms_pct']:.3f}% (max axis shift diff={max_axis_diff_pp:.3f} pp)",
        flush=True,
    )

    coupled_mesh_info = {
        "deck_nodes": len(p_d_mm), "deck_tets": len(t_d), "deck_port_nodes": deck_port_counts,
        "spider_nodes": len(p_s_mm), "spider_tets": len(t_s),
        "shared_interface_pairs": len(idx_d),
        "bolt_pad_pairs": int(mask_bolts_6.sum()),
        "hub_r47_pairs": int(mask_hub_47.sum()),
        "outer_lobe_pairs": int(mask_outer_lobes.sum()),
        "convergence_check": {
            "coarse_total_tets": len(t_dc) + len(t_sc),
            "std_total_tets": len(t_d) + len(t_s),
            "coarse_axis_shift_pct": ev_c["axis_shift_pct"],
            "std_axis_shift_pct": ev_f["axis_shift_pct"],
            "max_axis_shift_diff_pp": round(max_axis_diff_pp, 3),
            "coarse_64c_rms_pct": ev_c["nominal_64corner_rms_pct"],
            "std_64c_rms_pct": ev_f["nominal_64corner_rms_pct"],
        },
    }

    return {
        "coupled_mesh": coupled_mesh_info,
        "mechanism_b": mech_b,
        "mechanism_c": {
            "fem_contact_and_warp": mech_c,
            "m6_bolt_clearance_twist": c3_bolt_clearance,
            "datum_height_shift": c4_datum_shift,
        },
        "mechanism_d": mech_d,
    }


# ==============================================================================
# PART 5: PUBLICATION-GRADE 4-PANEL FIGURE
# ==============================================================================
def make_figure(data: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Wedge

    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 9.0, "axes.titlesize": 9.8, "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "legend.fontsize": 7.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold",
    })

    C_BLUE = "#0072B2"
    C_ORANGE = "#D55E00"
    C_GREEN = "#009E73"
    C_PURPLE = "#7A5195"
    C_GRAY = "#555555"
    C_RED = "#C0392B"

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))
    fig.subplots_adjust(left=0.175, right=0.975, bottom=0.075, top=0.92, wspace=0.45, hspace=0.35)

    # --- Panel (a): Mechanism A — Standalone Spider Arm Deflection & Second-Order Error ---
    ax = axes[0, 0]
    a_builds = ["pla_2w15_ortho", "pla_4w15_ortho", "pla_4w20_ortho", "pla_100_ortho", "al6061_solid"]
    a_labels = ["2w/15%\nPLA", "4w/15%\nPLA", "4w/20%\nPLA", "100%\nPLA", "Al 6061\n(ref)"]
    x = np.arange(len(a_builds))
    w = 0.25

    hub_px = [-data["mechanism_a"]["clamping_cases"]["full_hub_r47"]["builds"][k]["cases"]["sf50_vert_25N_r80_pX"]["disp_rtz_um"][2] for k in a_builds]
    pad_px = [-data["mechanism_a"]["clamping_cases"]["m6_bolt_pads"]["builds"][k]["cases"]["sf50_vert_25N_r80_pX"]["disp_rtz_um"][2] for k in a_builds]
    pad_py = [-data["mechanism_a"]["clamping_cases"]["m6_bolt_pads"]["builds"][k]["cases"]["sf50_vert_25N_r80_pY"]["disp_rtz_um"][2] for k in a_builds]

    b1 = ax.bar(x - w, hub_px, w, color=C_BLUE, label="Full hub clamped (+X, 25 N)")
    b2 = ax.bar(x,     pad_px, w, color=C_ORANGE, label="6× M6 pads only (+X, bolt-aligned)")
    b3 = ax.bar(x + w, pad_py, w, color=C_PURPLE, label="6× M6 pads only (+Y, mid-span)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 3.0, f"{h:.0f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(a_labels)
    ax.set_ylabel("Arm tip deflection |dz| at r = 80 mm (µm)")
    ax.set_ylim(0, max(pad_py) * 1.56)
    ax.grid(axis="y", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("(a) Standalone Spider compliance (25 N @ r = 80 mm)", loc="left")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="0.85")

    m2w = data["mechanism_a"]["clamping_cases"]["m6_bolt_pads"]["builds"]["pla_2w15_ortho"]["cases"]
    m4w = data["mechanism_a"]["clamping_cases"]["m6_bolt_pads"]["builds"]["pla_4w20_ortho"]["cases"]
    ax.text(
        0.53, 0.65,
        f"2nd-order errors (M6 pads, 2w/15% → 4w/20%):\n"
        f"• 13.4 N DW P–Δ CoM shift: {m2w['dw_vert_13p4N_r68_pX']['pdelta_dw_AB_moment_err_pct']:.2f}% → {m4w['dw_vert_13p4N_r68_pX']['pdelta_dw_AB_moment_err_pct']:.2f}%\n"
        f"• 25 N SF-50 tilt sin(Δθ): {m2w['sf50_vert_25N_r80_pX']['pushrod_sin_parasitic_pct']:.2f}% → {m4w['sf50_vert_25N_r80_pX']['pushrod_sin_parasitic_pct']:.2f}%\n"
        f"• 25 N radial z=+52 mm: {m2w['rad_elev_25N_z52_pX']['disp_mag_um']:.0f} → {m4w['rad_elev_25N_z52_pX']['disp_mag_um']:.0f} µm",
        transform=ax.transAxes, fontsize=6.9, va="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="0.8"),
    )

    # --- Panel (b): Mechanism B — Coupled Deck+Spider Axis Sensitivity Shifts (Nominal M2) ---
    ax = axes[0, 1]
    b_m2 = data["mechanism_b"]["m2_nominal"]
    axis_lbls = [r"$M_x$", r"$M_y$", r"$M_z$", r"$F_x$", r"$F_y$", r"$F_z$"]
    xa = np.arange(6)
    wb = 0.165
    series_b = [
        ("Rigid hub r≤47 mm", b_m2["rigid_hub_r47_vs_r52"]["axis_shift_pct"], C_GRAY),
        ("2w/15% PLA (bolts only)", b_m2["cases"]["pla_2w15"]["interfaces"]["bolt_pads_only"]["axis_shift_pct"], C_RED),
        ("4w/20% PLA (flush unilat.)", b_m2["cases"]["pla_4w20"]["interfaces"]["unilateral_contact"]["axis_shift_pct"], C_ORANGE),
        ("4w/20% PLA (hub spacer)", data["mechanism_d"]["opt4_4w20_hub_spacer"]["axis_shift_pct"], C_BLUE),
        ("Steel Spider (flush unilat.)", b_m2["cases"]["steel"]["interfaces"]["unilateral_contact"]["axis_shift_pct"], C_GREEN),
    ]
    for idx_s, (lbl, vals, col) in enumerate(series_b):
        off = (idx_s - 2.0) * wb
        ax.bar(xa + off, vals, wb * 0.92, color=col, label=lbl)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(xa)
    ax.set_xticklabels(axis_lbls)
    ax.set_ylabel("Sensitivity shift vs rigid r<52 mm FEM (%)")
    ax.set_ylim(-19.5, 9.5)
    ax.grid(axis="y", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("(b) Coupled M2 Deck + Spider axis shifts (vs rigid flange)", loc="left")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="0.85", ncol=2, fontsize=6.9)

    # --- Panel (c): Mechanism B & C — Deadweight Arm CoP Asymmetry & Warping/Bolt Faults ---
    ax = axes[1, 0]
    c_373 = data["mechanism_c"]["fem_contact_and_warp"]["373g_basic"]["cases"]
    b_373 = data["mechanism_b"]["373g_basic"]

    scen_labels = [
        "M2 + 4w/20% (hub spacer)",
        "M2 + 4w/20% (flush unilat.)",
        "373g + 2w/15% (flush unilat.)",
        "373g + 2w/15% (0.2mm dish)",
        "373g + 2w/15% (−X warp+loose)",
        "373g + 2w/15% (3 bolts +X)",
        "373g + 2w/15% (2 bolts adj.)",
    ]
    scen_objs = [
        data["mechanism_d"]["opt4_4w20_hub_spacer"],
        b_m2["cases"]["pla_4w20"]["interfaces"]["unilateral_contact"],
        b_373["cases"]["pla_2w15"]["interfaces"]["unilateral_contact"],
        c_373["dish_0.2mm_6bolts"],
        c_373["mX_lift_0.2mm_mX_bolts_loose"],
        c_373["bolts_3_pX_side_only"],
        c_373["bolts_2_adjacent_0_60"],
    ]
    y = np.arange(len(scen_labels))
    h_bar = 0.34
    asym_x = [o["dw_mX_vs_pX_asym_pct"] for o in scen_objs]
    asym_y = [o["dw_mY_vs_pY_asym_pct"] for o in scen_objs]
    rms_64 = [o["nominal_64corner_rms_pct"] for o in scen_objs]

    ax.barh(y - h_bar / 2, asym_x, h_bar, color=C_BLUE, label="DW −X vs +X along-arm asym. (%)")
    ax.barh(y + h_bar / 2, asym_y, h_bar, color=C_ORANGE, label="DW −Y vs +Y along-arm asym. (%)")
    ax.axvline(0.0, color="black", lw=0.8)
    for yi, axv, ayv, rv in zip(y, asym_x, asym_y, rms_64):
        xpos = max(0.0, axv, ayv) + 0.45
        ax.text(xpos, yi, f"64c={rv:.1f}%", va="center", ha="left", fontsize=7.2, color="0.22")
    ax.set_yticks(y)
    ax.set_yticklabels(scen_labels, fontsize=7.6)
    ax.set_ylim(len(scen_labels) + 0.55, -0.55)
    ax.set_xlabel("Deadweight along-arm CoP asymmetry (%)")
    xmin = min(min(asym_x), min(asym_y), -4.0) - 2.0
    xmax = max(max(asym_x), max(asym_y), 4.0) + 7.2
    ax.set_xlim(xmin, xmax)
    ax.grid(axis="x", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("(c) Unilateral lobe contact, bed warp & uneven M6 bolts", loc="left")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="0.85", fontsize=7.0, ncol=2)

    # --- Panel (d): Mechanism D — Practical Mounting Recommendations (M2 Nominal) ---
    ax = axes[1, 1]
    d_keys = [
        "opt1_2w15_flush_unilat",
        "opt2_4w20_flush_unilat",
        "opt3_100_flush_unilat",
        "opt4_4w20_hub_spacer",
        "opt5_100_hub_spacer",
        "opt6_4w20_al_hub_spacer",
        "opt7_al_spider_hub_only",
    ]
    d_lbls = [
        "2w/15% PLA (flush)",
        "4w/20% PLA (flush)",
        "100% PLA (flush)",
        "4w/20% + hub spacer",
        "100% PLA + hub spacer",
        "4w/20% + 3.5mm Al disc",
        "Full Al Spider (hub)",
    ]
    yd = np.arange(len(d_keys))
    rms_nom = [data["mechanism_d"][k]["nominal_64corner_rms_pct"] for k in d_keys]
    rms_1k = [data["mechanism_d"][k]["single_k_64corner_rms_pct"] for k in d_keys]
    rms_c2r = [data["mechanism_d"][k]["spider_cal_to_rigid_flange_rms_pct"] for k in d_keys]

    ax.barh(yd - 0.24, rms_nom, 0.22, color=C_BLUE, label="Nominal M2 FEM (fitted-map 64c %)")
    ax.barh(yd,        rms_1k,  0.22, color=C_GREEN, label="C0-scaled M2 FEM (fitted-map 64c %)")
    ax.barh(yd + 0.24, rms_c2r, 0.22, color=C_ORANGE, label="Spider fit inv → rigid flange (%)")
    for yi, v1, v3 in zip(yd, rms_nom, rms_c2r):
        ax.text(max(v1, v3) + 0.14, yi, f"{v1:.2f}% / {v3:.2f}%", va="center", fontsize=7.1, color="0.2")
    ax.set_yticks(yd)
    ax.set_yticklabels(d_lbls, fontsize=7.7)
    ax.invert_yaxis()
    ax.set_xlabel("64-corner scaled wrench RMS error vs rigid r<52 mm flange (%)")
    ax.set_xlim(0, max(max(rms_nom), max(rms_c2r)) * 1.42)
    ax.grid(axis="x", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("(d) Spider print & mounting trade-off on nominal M2", loc="left")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="0.85", fontsize=7.0)

    fig.suptitle(
        "Calibration Spider 3D-Printing & Mounting Mechanics: Standalone Compliance, Coupled Deck-Lobe Contact & Fault Bounds",
        fontsize=10.8, fontweight="bold", y=0.975,
    )

    FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PDF, metadata={"Title": "Calibration Spider 3D-Printing & Mounting Mechanics", "CreationDate": None})
    fig.savefig(FIG_PNG, dpi=220)
    plt.close(fig)
    print(f"\nSaved figures: {FIG_PNG} and {FIG_PDF}", flush=True)


def verify_standalone_spider_contact_release() -> None:
    """Standalone clean-checkout verification of CAD STEP digests, 7 Spider contact
    mounting options, 15- vs 17-station 64-corner transfer, and explicit 2.09 mm gap invariance.
    """
    assert DATA_OUT.is_file(), f"Missing persisted spider contact study JSON: {DATA_OUT}"
    assert DECK_STEP_PATH.is_file(), f"Missing Deck STEP: {DECK_STEP_PATH}"
    assert SPIDER_STEP_PATH.is_file(), f"Missing Spider STEP: {SPIDER_STEP_PATH}"

    data = json.loads(DATA_OUT.read_text())
    src_sha = data["metadata"]["sources_sha256"]
    assert sha256_file(DECK_STEP_PATH) == src_sha["deck.step"], "deck.step SHA-256 mismatch!"
    assert sha256_file(SPIDER_STEP_PATH) == src_sha["deck_cal_spider.step"], "deck_cal_spider.step SHA-256 mismatch!"

    md = data["mechanism_d"]
    opt2 = md["opt2_4w20_flush_unilat"]
    opt4 = md["opt4_4w20_hub_spacer"]
    assert abs(float(opt2["spider_invols_to_rigid_flange_rms_pct"]) - 8.108) < 0.01
    assert abs(float(opt4["spider_invols_to_rigid_flange_rms_pct"]) - 2.893) < 0.01

    print("=== Coupled Top Deck + Calibration Spider Contact FEM Standalone Verification ===")
    print(f"  CAD STEP SHA-256 Verified: deck.step ({src_sha['deck.step'][:16]}...), deck_cal_spider.step ({src_sha['deck_cal_spider.step'][:16]}...)")
    for k in (
        "opt1_2w15_flush_unilat", "opt2_4w20_flush_unilat", "opt3_100_flush_unilat",
        "opt4_4w20_hub_spacer", "opt5_100_hub_spacer", "opt6_4w20_al_hub_spacer", "opt7_al_spider_hub_only",
    ):
        v = md[k]
        print(
            f"  {k:25s}: Nom={v['nominal_64corner_rms_pct']:5.2f}% | "
            f"Fwd-Inv={v['spider_cal_to_rigid_flange_rms_pct']:5.2f}% | "
            f"Inv-OLS={v['spider_invols_to_rigid_flange_rms_pct']:5.2f}% | "
            f"DW_rot={v['dw_mx_my_azimuth_rot_deg']:+6.3f} deg"
        )

    supp = data.get("station_response_and_explicit_gap_supplement")
    if supp:
        box = np.array(
            [np.array([3.0 / 0.08, 3.0 / 0.08, 5.0 / 0.08, 40.0, 40.0, 80.0]) * np.array(s)
             for s in itertools.product((-1.0, 1.0), repeat=6)]
        ).T  # (6, 64)
        H_r52 = np.array(supp["H_rigid_r52"], dtype=float)
        sts = supp["stations"]
        B_fl = np.array(supp["B_opt2_4w20_flush_unilat_N"], dtype=float)
        B_hb = np.array(supp["B_opt4_4w20_hub_r47_unilat_N"], dtype=float)
        B_g0 = np.array(supp["B_opt4_4w20_explicit_g0_2p09mm_unilat_N"], dtype=float)
        max_g0_diff = float(np.max(np.abs(B_hb - B_g0)))
        max_outer_f = max(float(v) for v in supp["explicit_g0_2p09mm_outer_lobe_forces_by_station_N"].values())
        assert max_g0_diff < 1e-13 and max_outer_f == 0.0

        idx_17 = [i for i, s in enumerate(sts) if s["kind"] in ("sf50_z", "sf50_r", "sf50_t")]
        idx_15 = [i for i in idx_17 if sts[i]["id"] not in ("T_pY_ccw", "T_pY_cw")]

        def _transfer_64c(B_m, idx_l):
            W_s = np.column_stack([np.array(sts[i]["w_scaled"], dtype=float) for i in idx_l])
            C_inv = W_s @ np.linalg.pinv(B_m[:, idx_l])
            C_fwd = np.linalg.inv(B_m[:, idx_l] @ np.linalg.pinv(W_s))
            err_inv = float(100.0 * np.linalg.norm((C_inv @ H_r52 - np.eye(6)) @ box) / np.linalg.norm(box))
            err_fwd = float(100.0 * np.linalg.norm((C_fwd @ H_r52 - np.eye(6)) @ box) / np.linalg.norm(box))
            return err_inv, err_fwd

        (fl_17, fl_17_fw), (fl_15, fl_15_fw) = _transfer_64c(B_fl, idx_17), _transfer_64c(B_fl, idx_15)
        (hb_17, hb_17_fw), (hb_15, hb_15_fw) = _transfer_64c(B_hb, idx_17), _transfer_64c(B_hb, idx_15)
        max_shift_pp = max(abs(fl_15 - fl_17), abs(fl_15_fw - fl_17_fw), abs(hb_15 - hb_17), abs(hb_15_fw - hb_17_fw))
        assert max_shift_pp < 0.006
        print(
            f"  Same-Mesh 17-st vs 15-st : Flush Inv-OLS {fl_17:.4f}% -> {fl_15:.4f}% (Fwd-Inv {fl_17_fw:.4f}% -> {fl_15_fw:.4f}%) | "
            f"Hub Inv-OLS {hb_17:.4f}% -> {hb_15:.4f}% (Fwd-Inv {hb_17_fw:.4f}% -> {hb_15_fw:.4f}%; max shift {max_shift_pp:.4f} pp < 0.006 pp)"
        )
        print(
            f"  Explicit g0=2.09 mm Check: max |B_r47 - B_g0| = {max_g0_diff:.2e} N, outer-lobe force = {max_outer_f:.1f} N"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Redraw figures from existing JSON")
    parser.add_argument("--rebuild-fem", action="store_true", help="Re-run full 3D conforming Gmsh + Signorini contact solves from scratch")
    args = parser.parse_args()

    if not (args.plot_only or args.rebuild_fem):
        verify_standalone_spider_contact_release()
        return

    if args.plot_only:
        data = json.loads(DATA_OUT.read_text())
        make_figure(data)
        return

    if not HAS_FEM_REBUILD_DEPS:
        raise RuntimeError("Full 3D mesh rebuild (--rebuild-fem) requires gmsh, open3d, and FEM mesher helpers.")

    t_start = time.time()
    print_373g_path = V13_DIR / "data" / "print_373g_fem_model.json"
    print_373g_meta = json.loads(print_373g_path.read_text())["print_373g_3mf"]

    geom = audit_geometry_and_interface()
    mech_a = run_mechanism_a()

    print("\n=== CONDENSING LOWER SENSOR [Base + 3xT2 + Mid-Plate + 3xT1] ===", flush=True)
    lower_cfgs = condense_lower_sensor("all", print_373g_meta)

    bcd = run_mechanisms_b_c_d(lower_cfgs, print_373g_meta)

    out = {
        "metadata": {
            "script": str(SCRIPT.relative_to(ROOT)),
            "elapsed_s": round(time.time() - t_start, 1),
            "solver": "pypardiso" if HAS_PARDISO else "scipy_splu",
            "sources_sha256": {
                "deck.step": sha256_file(ROOT / "v2/cad/nested_2tier_compact/deck.step"),
                "deck_cal_spider.step": sha256_file(ROOT / "calibration_kit/step/deck_cal_spider.step"),
                "print_373g_fem_model.json": sha256_file(print_373g_path),
            },
            "assumptions": {
                "E_PLA_basic_MPa": E_PLA_BASIC,
                "E_PLA_matte_MPa": E_PLA_MATTE,
                "nu_PLA": NU_PLA,
                "ortho_Ez_over_Exy": ORTHO_RATIO,
                "infill_exponent_mid": P_MID,
                "shell_top_mm": 1.0,
                "shell_bottom_mm": 0.6,
                "wall_2w_mm": 0.87,
                "wall_4w_mm": 1.77,
                "m6_bolt_pad_radius_mm": BOLT_PAD_R,
                "scale_length_m": c.SCALE_LENGTH,
            },
        },
        "geometry_and_interface": geom,
        "mechanism_a": mech_a,
        "coupled_mesh": bcd["coupled_mesh"],
        "mechanism_b": bcd["mechanism_b"],
        "mechanism_c": bcd["mechanism_c"],
        "mechanism_d": bcd["mechanism_d"],
    }

    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    DATA_OUT.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f"\nSaved JSON: {DATA_OUT} ({time.time()-t_start:.1f}s total)", flush=True)
    make_figure(out)


if __name__ == "__main__":
    main()
