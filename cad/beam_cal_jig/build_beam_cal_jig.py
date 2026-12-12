"""Parametric 2-piece zero-support 3D-printable Pre-Assembly Single-Beam Load Cell
Calibration Jig for commodity 10 kg parallel-beam (TAL220) load cells.

Load-cell dimensional contract (from `v2/cad_model.py` & `v2/layout.py`):
  - Body:             80.0 x 12.7 x 12.7 mm  (x in [-5.0, +75.0], y,z in [-6.35, +6.35])
  - Live (free) end:  2x M4 tapped holes at x = 0.0, 15.0 mm (midpoint x_c = 7.5 mm)
  - Dead (fixed) end: 2x M5 tapped holes at x = 55.0, 70.0 mm (midpoint x = 62.5 mm)
  - Binocular cutout: 2x Ø9.7 mm bores at x = 32.0, 38.0 mm (x in [27.15, 42.85] mm)
  - RTV potting zone: conservative envelope x in [22.0, 48.0] mm, up to 3.0 mm proud on ±z
  - Cable exit:       from dead-end face x = +75.0 mm, conservative 5x5 mm box along +x

Deadweight cylinders (from `calibration_kit/deadweight_fixture/build_deadweight_fixtures.py`):
  - Cylinder B (primary, 2x): Ø43.86 mm, 486.1 g (1w = 4.767 N, 2w = 9.534 N stacked)
  - Cylinder A (secondary):   Ø40.27 mm, 881.0 g (8.640 N)

Generated zero-support parts in `calibration_kit/beam_cal_jig/`:
  1. beam_cal_stand (.stl / .step):
       Prints ON ITS SIDE (y = -18.0 mm flat on bed -> 100% continuous XY fibers along
       the cantilever load path, zero overhangs, 45-deg teardrop horizontal bolt holes).
       Bolts to the beam's 2x M5 fixed-end holes with M5x25 screws + washers entering
       through a 10 mm tall open underside pocket (12.0 mm solid grip), holding the beam
       horizontally 22.0 mm above the bench, completely clear of RTV potting and +x cable.
       Flat 37.5 x 36.0 x 10.0 mm rear flange clamps to a desk with one C-clamp (or M6
       bolt hole at x = 96 mm), and flat parallel y = ±18.0 mm sides also fit a bench vise.
  2. beam_cal_pan (.stl / .step):
       Prints UPRIGHT (flat 25 x 15 mm foot pad on bed, 45.0-deg circular flared pedestal
       clearing the beam potting by >= 11.0 mm, all internal counterbores & pockets widening
       strictly upward -> zero supports, zero bridges).
       Bolts to the beam's 2x M4 free-end holes (arrow pointing DOWN) with M4x20 or M4x25
       screws recessed >= 7.5 mm below the weight floor. Dual stepped top cradle centers
       both Cylinder B (Ø44.25 mm upper bore) and Cylinder A (Ø40.70 mm inner recess)
       directly over the M4 midpoint x = 7.5 mm, plus a front string-hook eye at x = -9.5 mm
       for optional hanging weights.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent
KIT_DIR = OUT_DIR.parent
ROOT = KIT_DIR.parent
V2_DIR = ROOT / "v2"
PAPER_V11_SCRIPTS = ROOT / "paper" / "v1.1" / "scripts"
sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(PAPER_V11_SCRIPTS))

PY_MJ_DEFAULT = Path(sys.executable)

gmsh = None
c = None
L = None
box = cut = cylinder = cad_cell = mesh_arrays = occ = print_stl = union = None


def _load_cad_deps():
    global gmsh, c, L, box, cut, cylinder, cad_cell, mesh_arrays, occ, print_stl, union
    import gmsh as _gmsh
    import layout as _L
    import nested_2tier_compact as _c
    from cad_model import (
        box as _box,
        cell as _cell,
        cut as _cut,
        cylinder as _cyl,
        mesh_arrays as _ma,
        occ as _occ,
        print_stl as _pstl,
        union as _u,
    )

    gmsh, c, L = _gmsh, _c, _L
    box, cut, cylinder, cad_cell, mesh_arrays, occ, print_stl, union = (
        _box,
        _cut,
        _cyl,
        _cell,
        _ma,
        _occ,
        _pstl,
        _u,
    )


# --- Beam & Deadweight Dimensional Contract (mm) ---
BEAM_W = 12.70
HALF_W = BEAM_W / 2.0        # 6.35 mm
LIVE_X = (0.0, 15.0)         # M4 holes (midpoint x_c = 7.5 mm)
DEAD_X = (55.0, 70.0)        # M5 holes (midpoint x = 62.5 mm)
X_PAN_CTR = 7.50

CYL_B_OD = 43.86             # 486.1 g primary calibration cylinder
CYL_B_MASS_G = 486.1
CYL_A_OD = 40.27             # 881.0 g secondary calibration cylinder
CYL_A_MASS_G = 881.0
STEEL_RHO_G_MM3 = 7.85e-3
CYL_B_H_EST = CYL_B_MASS_G / (STEEL_RHO_G_MM3 * np.pi * (CYL_B_OD / 2.0) ** 2)  # ~41.0 mm
CYL_A_H_EST = CYL_A_MASS_G / (STEEL_RHO_G_MM3 * np.pi * (CYL_A_OD / 2.0) ** 2)  # ~88.1 mm

# --- Part 1: beam_cal_stand (world/beam-aligned coords: bench z = 0, beam bottom z = Z_STEP) ---
STAND_HALF_Y = 18.0          # 36.0 mm total width (clean vise & C-clamp footprint)
STAND_X_FRONT = 34.0         # Front stabilizing foot edge (14 mm before beam potting edge)
STAND_X_POCK0 = 48.5         # Open underside M5 bolt arch start (6.5 mm before x=55 hole)
STAND_X_STEP0 = 50.0         # Raised beam mounting pad start (2 mm clear of potting at x=48)
STAND_X_STEP1 = 76.5         # Raised beam mounting pad end (clears x=75 dead face + cable!)
STAND_X_BUTT = 86.5          # Rear buttress toe on 10 mm C-clamp flange
STAND_X_BACK = 114.0         # Rear C-clamp flange end (37.5 mm clamp pad!)
STAND_Z_FLANGE = 10.0        # Flange & underside bolt arch height
STAND_Z_STEP = 22.0          # Raised beam dead-end seat (12.0 mm solid M5 grip!)
STAND_M5_R = 2.75            # Ø5.50 mm M5 clearance bore
STAND_M6_X = 99.0            # Optional Ø6.60 mm M6 optical-breadboard / bench bolt hole
STAND_M6_R = 3.30

# World beam centerline elevation
Z_BEAM_CTR = STAND_Z_STEP + HALF_W   # 28.35 mm
Z_BEAM_TOP = STAND_Z_STEP + BEAM_W   # 34.70 mm

# --- Part 2: beam_cal_pan (upright local coords: z_p = 0 sits flat on beam top Z_BEAM_TOP) ---
PAN_FOOT_X0 = -5.0           # Flush with beam free tip
PAN_FOOT_X1 = 20.0           # Stops 2.0 mm before potting (x=22) & 7.15 mm before cutout!
PAN_FOOT_HY = 7.50           # 15.0 mm wide foot pad
PAN_FOOT_H = 10.0            # Merges smoothly inside 45-deg cone (reaches r=12.5 at z=9.0!)

PAN_CONE_Z0 = 4.0            # 45-deg flare starts from r = 7.5 mm at z_p = 4.0 mm
PAN_CONE_R0 = 7.50
PAN_CUP_R_OUT = 25.00        # Ø50.00 mm outer cup diameter
PAN_CONE_Z1 = PAN_CONE_Z0 + (PAN_CUP_R_OUT - PAN_CONE_R0)  # 21.50 mm (exact 45.0 deg!)
PAN_Z_FLOOR_A = 21.50        # Flat inner pocket floor for Cyl A (Ø40.70 mm)
PAN_Z_FLOOR_B = 23.50        # Flat annular shelf for Cyl B (Ø44.25 mm) -> 2.0 mm A recess
PAN_Z_TOP = 29.00            # Top rim (5.50 mm vertical wall for Cyl B!)

PAN_POCK_B_ID = 44.25        # +0.39 mm over Cyl B Ø43.86 mm (matches deadweight_fixture!)
PAN_POCK_A_ID = 40.70        # +0.43 mm over Cyl A Ø40.27 mm
PAN_POCK_B_R = PAN_POCK_B_ID / 2.0   # 22.125 mm
PAN_POCK_A_R = PAN_POCK_A_ID / 2.0   # 20.350 mm

PAN_M4_GRIP = 10.0           # 10.0 mm solid grip -> M4x20 (10 mm thread) or M4x25 works!
PAN_M4_R = 2.25              # Ø4.50 mm M4 clearance bore
PAN_M4_CB_R = 4.30           # Ø8.60 mm counterbore (DIN 912 Ø7.0 head + Ø8.0 driver!)

# Front string-hook eye extending forward in -X past beam tip (x = -5.0)
HOOK_X0 = -14.0
HOOK_HY = 5.0
HOOK_H = 9.0
HOOK_HOLE_X = -9.5
HOOK_HOLE_Z = 4.2
HOOK_HOLE_R = 2.25           # Ø4.50 mm cross-hole (45-deg teardrop roof along +z_p)

PLA_RHO_G_CM3 = 1.24


def teardrop_cyl_along_z(x0: float, y0: float, z0: float, dz: float, rad: float, apex_dir: str = "+y"):
    """Cylinder along Z with a 45-degree teardrop gable along apex_dir ('+y' for side-print stand)."""
    core = cylinder((x0, y0, z0), (0.0, 0.0, dz), rad)
    a = rad / np.sqrt(2.0)
    if apex_dir == "+y":
        pts = [(x0 - a, y0 + a, z0), (x0 + a, y0 + a, z0), (x0, y0 + 2.0 * a, z0)]
    else:
        raise ValueError(apex_dir)
    roof = c.extrude_polygon(pts, [0.0, 0.0, dz])
    return union(core, roof)


def teardrop_cyl_along_y(x0: float, y0: float, z0: float, dy: float, rad: float):
    """Horizontal cylinder along Y with a 45-degree teardrop gable along +Z (for upright pan)."""
    core = cylinder((x0, y0, z0), (0.0, dy, 0.0), rad)
    a = rad / np.sqrt(2.0)
    pts = [(x0 - a, y0, z0 + a), (x0 + a, y0, z0 + a), (x0, y0, z0 + 2.0 * a)]
    roof = c.extrude_polygon(pts, [0.0, dy, 0.0])
    return union(core, roof)


def build_beam_cal_stand(print_oriented: bool = False):
    """Part 1: Fixed-end cantilever mounting block + C-clamp / vise base.

    Built in world/beam coords:
      - Bench plane: z = 0.0 mm
      - Beam dead-end seat: z = STAND_Z_STEP = 22.0 mm, x in [50.0, 76.5] mm
      - Open underside M5 bolt pocket: x in [48.5, 76.5], z in [0.0, 10.0] mm
      - Rear C-clamp flange: x in [76.5, 114.0], z in [0.0, 10.0] mm
      - Width: y in [-18.0, +18.0] mm (36.0 mm)

    When `print_oriented=True`, rotates so the flat y = -18.0 side sits on z_print = 0
    (print-UP = +y world -> all XZ profile edges are vertical, and horizontal bolt holes
    have 45-deg teardrop peaks pointing straight up along +z_print!).
    """
    # Monolithic 2D profile in XZ plane (CCW order), extruded along Y in [-18, +18]
    # Note: underside pocket arch has 2 mm 45-deg bottom chamfers for smooth stress flow
    profile_xz = [
        (STAND_X_FRONT, 0.0),
        (STAND_X_POCK0, 0.0),
        (STAND_X_POCK0, STAND_Z_FLANGE),
        (STAND_X_STEP1, STAND_Z_FLANGE),
        (STAND_X_STEP1, 0.0),
        (STAND_X_BACK, 0.0),
        (STAND_X_BACK, STAND_Z_FLANGE),
        (STAND_X_BUTT, STAND_Z_FLANGE),
        (STAND_X_STEP1, STAND_Z_STEP),
        (STAND_X_STEP0, STAND_Z_STEP),
        (STAND_X_POCK0, STAND_Z_FLANGE + 2.0),
        (STAND_X_FRONT + 2.0, STAND_Z_FLANGE),
        (STAND_X_FRONT, STAND_Z_FLANGE - 2.0),
    ]
    pts_3d = [(x, -STAND_HALF_Y, z) for x, z in profile_xz]
    body = c.extrude_polygon(pts_3d, [0.0, 2.0 * STAND_HALF_Y, 0.0])

    # 2x M5 clearance bores (with +y 45-deg teardrop peaks for zero-support side-printing!)
    cuts = []
    for hx in DEAD_X:
        cuts.append(
            teardrop_cyl_along_z(
                hx,
                0.0,
                STAND_Z_FLANGE - 1.0,
                (STAND_Z_STEP - STAND_Z_FLANGE) + 2.0,
                STAND_M5_R,
                apex_dir="+y",
            )
        )
    # 1x optional M6 bench-bolt hole in the rear C-clamp flange
    cuts.append(
        teardrop_cyl_along_z(
            STAND_M6_X,
            0.0,
            -1.0,
            STAND_Z_FLANGE + 2.0,
            STAND_M6_R,
            apex_dir="+y",
        )
    )
    part = cut(body, cuts)

    if print_oriented:
        # Rotate +90 deg about X: (x, y, z) -> (x, -z, y), so y = -18 -> z_print = -18 (shifted to 0 by print_stl)
        # Print-UP (+z_print) is +y world!
        R_side = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        c.place_local(part, R_side, np.array([0.0, STAND_Z_STEP, STAND_HALF_Y]))
    return part


def build_beam_cal_pan():
    """Part 2: Free-end self-centering deadweight stacking pan + front string-hook eye.

    Prints UPRIGHT in local coordinates (z_p = 0 sits flat on print bed AND flat on the
    TAL220 beam's top live face at Z_BEAM_TOP = 34.70 mm).
    Max overhang = 45.0 deg everywhere (cone flare & string-hook teardrop). Zero bridges.
    """
    # 1. Rectangular M4 live-end mounting foot (x in [-5, +20], y in [-7.5, +7.5])
    foot = box(PAN_FOOT_X0, PAN_FOOT_X1, -PAN_FOOT_HY, PAN_FOOT_HY, 0.0, PAN_FOOT_H)
    # 2. Front string-hook lug extending in -X past beam free tip (x in [-14, -5])
    hook_lug = box(HOOK_X0, PAN_FOOT_X0 + 1.0, -HOOK_HY, HOOK_HY, 0.0, HOOK_H)
    # 3. Exact 45.0-deg flared circular pedestal (r = 7.5 at z=4.0 -> r = 25.0 at z=21.5)
    cone = occ.addCone(
        X_PAN_CTR,
        0.0,
        PAN_CONE_Z0,
        0.0,
        0.0,
        PAN_CONE_Z1 - PAN_CONE_Z0,
        PAN_CONE_R0,
        PAN_CUP_R_OUT,
    )
    # 4. Outer cylindrical cup rim (z = 21.5 .. 29.0)
    cup_outer = cylinder((X_PAN_CTR, 0.0, PAN_CONE_Z1 - 0.1), (0.0, 0.0, PAN_Z_TOP - PAN_CONE_Z1 + 0.1), PAN_CUP_R_OUT)

    body = union(foot, hook_lug, cone, cup_outer)

    # Cuts (all opening upward -> 0 deg overhang, except teardrop string-hook cross-hole -> 45 deg!)
    cuts = [
        # Upper Ø44.25 mm pocket for 486.1 g Cylinder B (z = 23.5 .. 29.0)
        cylinder((X_PAN_CTR, 0.0, PAN_Z_FLOOR_B), (0.0, 0.0, PAN_Z_TOP - PAN_Z_FLOOR_B + 1.0), PAN_POCK_B_R),
        # 0.6 mm 45-deg top lead-in chamfer on cup rim
        occ.addCone(X_PAN_CTR, 0.0, PAN_Z_TOP - 0.6, 0.0, 0.0, 0.8, PAN_POCK_B_R, PAN_POCK_B_R + 0.8),
        # Lower Ø40.70 mm inner centering recess for 881.0 g Cylinder A (z = 21.5 .. 23.6)
        cylinder((X_PAN_CTR, 0.0, PAN_Z_FLOOR_A), (0.0, 0.0, (PAN_Z_FLOOR_B - PAN_Z_FLOOR_A) + 0.5), PAN_POCK_A_R),
        # Horizontal Ø4.50 mm teardrop string-hook cross-hole at x = -9.5, z = 4.2
        teardrop_cyl_along_y(HOOK_HOLE_X, -HOOK_HY - 1.0, HOOK_HOLE_Z, 2.0 * HOOK_HY + 2.0, HOOK_HOLE_R),
    ]
    # 2x M4 clearance bores + recessed upward-opening DIN 912 counterbores at x = 0.0, 15.0
    for hx in LIVE_X:
        cuts.append(cylinder((hx, 0.0, -1.0), (0.0, 0.0, PAN_M4_GRIP + 2.0), PAN_M4_R))
        cuts.append(cylinder((hx, 0.0, PAN_M4_GRIP), (0.0, 0.0, PAN_Z_TOP - PAN_M4_GRIP + 1.0), PAN_M4_CB_R))

    return cut(body, cuts)


def audit_assembled_fit():
    """Exact OpenCASCADE Boolean clearance audit against real TAL220 CAD cell, conservative
    RTV potting + cable envelopes, M5/M4 DIN 912 bolts + washers, and stacked 2x 486.1 g
    (and single 881.0 g) steel calibration cylinders!
    """
    gmsh.clear()
    gmsh.model.add("Beam_Cal_Jig_Assembly_Audit")

    stand = build_beam_cal_stand(print_oriented=False)
    pan = build_beam_cal_pan()
    c.place_local(pan, np.eye(3), np.array([0.0, 0.0, Z_BEAM_TOP]))

    beam = cad_cell()
    c.place_local(beam, np.eye(3), np.array([0.0, 0.0, Z_BEAM_CTR]))

    # Conservative RTV silicone potting envelopes (top & bottom faces, x in [22, 48], 3.0 mm proud!)
    potting_top = box(22.0, 48.0, -HALF_W, HALF_W, Z_BEAM_TOP, Z_BEAM_TOP + 3.0)
    potting_bot = box(22.0, 48.0, -HALF_W, HALF_W, STAND_Z_STEP - 3.0, STAND_Z_STEP)

    # Conservative 5x5 mm cable exit envelope straight out of x = +75.0 mm
    cable = box(75.0, 96.0, -2.5, 2.5, Z_BEAM_CTR - 2.5, Z_BEAM_CTR + 2.5)

    # 2x M5x25 DIN 912 bolt heads + washers inside stand underside arch (tested vs stand & bench z <= 0!)
    bench = box(-40.0, 140.0, -40.0, 40.0, -5.0, 0.0)
    fasteners = []
    for idx, hx in enumerate(DEAD_X, start=1):
        # M5 washer (Ø10 x 1.0 mm) + DIN 912 head (Ø8.5 x 5.0 mm) + M5 shank (Ø5.0 x 12 mm through stand)
        washer = cylinder((hx, 0.0, STAND_Z_FLANGE - 1.05), (0.0, 0.0, 1.0), 4.95)
        head = cylinder((hx, 0.0, STAND_Z_FLANGE - 6.05), (0.0, 0.0, 5.0), 4.25)
        shank = cylinder((hx, 0.0, STAND_Z_FLANGE - 0.1), (0.0, 0.0, STAND_Z_STEP - STAND_Z_FLANGE), 2.48)
        fasteners.append((f"m5_bolt_{idx}", union(washer, head, shank)))

    for idx, hx in enumerate(LIVE_X, start=1):
        # M4x20 DIN 912 head (Ø7.0 x 4.0 mm) + M4 shank (Ø4.0 x 10 mm through pan)
        head = cylinder((hx, 0.0, Z_BEAM_TOP + PAN_M4_GRIP + 0.05), (0.0, 0.0, 4.0), 3.50)
        shank = cylinder((hx, 0.0, Z_BEAM_TOP + 0.05), (0.0, 0.0, PAN_M4_GRIP + 0.1), 1.98)
        fasteners.append((f"m4_bolt_{idx}", union(head, shank)))

    # 2x stacked 486.1 g Cylinder B deadweights seated on PAN_Z_FLOOR_B
    z_b1 = Z_BEAM_TOP + PAN_Z_FLOOR_B + 0.05
    cyl_b1 = cylinder((X_PAN_CTR, 0.0, z_b1), (0.0, 0.0, CYL_B_H_EST), CYL_B_OD / 2.0)
    cyl_b2 = cylinder((X_PAN_CTR, 0.0, z_b1 + CYL_B_H_EST + 0.05), (0.0, 0.0, CYL_B_H_EST), CYL_B_OD / 2.0)

    items = [
        ("beam_cal_stand", stand),
        ("beam_cal_pan", pan),
        ("tal220_beam", beam),
        ("potting_top", potting_top),
        ("potting_bot", potting_bot),
        ("cable_exit", cable),
        ("bench_plane", bench),
        ("cyl_B_1w", cyl_b1),
        ("cyl_B_2w", cyl_b2),
    ] + fasteners

    occ.synchronize()
    overlaps = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            v = c.interference_vol(items[i][1], items[j][1])
            if v > 1e-4:
                overlaps.append({"first": items[i][0], "second": items[j][0], "volume_mm3": round(v, 5)})

    # Also separately verify Cylinder A (881.0 g, Ø40.27 mm) seated on inner PAN_Z_FLOOR_A!
    cyl_a = cylinder((X_PAN_CTR, 0.0, Z_BEAM_TOP + PAN_Z_FLOOR_A + 0.05), (0.0, 0.0, CYL_A_H_EST), CYL_A_OD / 2.0)
    occ.synchronize()
    for name, tag in [("beam_cal_pan", pan), ("m4_bolt_1", fasteners[2][1]), ("m4_bolt_2", fasteners[3][1])]:
        va = c.interference_vol(cyl_a, tag)
        if va > 1e-4:
            overlaps.append({"first": "cyl_A_881g", "second": name, "volume_mm3": round(va, 5)})
    occ.remove([(3, cyl_a)], recursive=True)
    occ.synchronize()

    for name, tag in items:
        gmsh.model.setEntityName(3, tag, name)
    gmsh.write(str(OUT_DIR / "beam_cal_assembly_audit.step"))

    # Compute exact analytical clearances for the audit summary
    pan_z_at_x22 = PAN_CONE_Z0 + (22.0 - X_PAN_CTR - PAN_CONE_R0)  # height of 45-deg cone at x = 22.0 mm!
    clearances = {
        "beam_bottom_above_bench_mm": STAND_Z_STEP,
        "potting_bot_above_stand_front_leg_mm": round((STAND_Z_STEP - 3.0) - STAND_Z_FLANGE, 2),
        "potting_top_below_pan_cone_at_x22_mm": round(pan_z_at_x22 - 3.0, 2),
        "pan_foot_horizontal_gap_to_potting_mm": round(22.0 - PAN_FOOT_X1, 2),
        "stand_step_horizontal_gap_to_potting_mm": round(STAND_X_STEP0 - 48.0, 2),
        "m5_head_clearance_above_bench_mm": round(STAND_Z_FLANGE - 6.0, 2),
        "m4_head_clearance_below_cylA_floor_mm": round(PAN_Z_FLOOR_A - (PAN_M4_GRIP + 4.0), 2),
        "m4_head_clearance_below_cylB_floor_mm": round(PAN_Z_FLOOR_B - (PAN_M4_GRIP + 4.0), 2),
        "cable_bottom_above_stand_step_mm": round((Z_BEAM_CTR - 2.5) - STAND_Z_STEP, 2),
        "cylB_diametral_fit_mm": round(PAN_POCK_B_ID - CYL_B_OD, 2),
        "cylA_diametral_fit_mm": round(PAN_POCK_A_ID - CYL_A_OD, 2),
    }
    return overlaps, clearances


def export_part(name: str, build_fn, mesh_mm: float = 1.6, export_asm_fn=None):
    """Export STEP, print-oriented watertight STL, and meter-scaled MuJoCo assembly STL."""
    gmsh.clear()
    gmsh.model.add(name)
    tag = build_fn()
    occ.synchronize()
    vol_mm3 = float(occ.getMass(3, tag))
    gmsh.write(str(OUT_DIR / f"{name}.step"))

    gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_mm * 0.35)
    gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_mm)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)
    gmsh.model.mesh.generate(3)
    pts, _, tris = mesh_arrays()

    edges = np.sort(tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2), f"{name} surface mesh is NOT watertight manifold!"

    stl_path = OUT_DIR / f"{name}.stl"
    dims = print_stl(stl_path, name, pts.copy(), tris).tolist()

    # Verify binary STL signed volume matches OCC volume
    with open(stl_path, "rb") as f:
        f.read(80)
        ntri = struct.unpack("<I", f.read(4))[0]
        arr = np.frombuffer(f.read(ntri * 50), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    v = arr["v"].astype(np.float64)
    stl_vol = float(np.einsum("ti,ti->", v[:, 0], np.cross(v[:, 1], v[:, 2])) / 6.0)
    assert stl_vol > 0 and abs(stl_vol - vol_mm3) / vol_mm3 < 0.015, (name, stl_vol, vol_mm3)

    # Also write meter-scaled assembly mesh (and print-bed mesh) for MuJoCo visualization
    c.write_raw_stl(OUT_DIR / f".{name}_print_m.stl", (pts - pts.min(axis=0)) / 1000.0, tris)
    if export_asm_fn is None:
        c.write_raw_stl(OUT_DIR / f".{name}_asm_m.stl", pts / 1000.0, tris)
    else:
        gmsh.clear()
        gmsh.model.add(f"{name}_asm")
        export_asm_fn()
        occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_mm * 0.35)
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_mm)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
        gmsh.option.setNumber("Mesh.Algorithm3D", 10)
        gmsh.model.mesh.generate(3)
        apts, _, atris = mesh_arrays()
        c.write_raw_stl(OUT_DIR / f".{name}_asm_m.stl", apts / 1000.0, atris)

    mass_100_g = vol_mm3 / 1000.0 * PLA_RHO_G_CM3
    print(
        f"  {name:18s}: {len(pts):5d} verts, {len(tris):6d} tris, "
        f"vol={vol_mm3/1000.0:5.2f} cm^3, mass(100%)={mass_100_g:5.1f} g, "
        f"print_box={np.round(dims, 2)} mm  [WATER-TIGHT OK]",
        flush=True,
    )
    return {
        "vertices": len(pts),
        "triangles": len(tris),
        "volume_cm3": round(vol_mm3 / 1000.0, 3),
        "mass_100pct_g": round(mass_100_g, 2),
        "print_box_mm": [round(x, 2) for x in dims],
        "watertight": True,
    }


def export_tal220_asm_mesh():
    """Export real CAD TAL220 load cell as meter-scaled STL for MuJoCo preview."""
    gmsh.clear()
    gmsh.model.add("tal220_preview")
    cad_cell()
    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.7)
    gmsh.option.setNumber("Mesh.MeshSizeMax", 1.8)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 20)
    gmsh.model.mesh.generate(3)
    pts, _, tris = mesh_arrays()
    c.write_raw_stl(OUT_DIR / ".tal220_asm_m.stl", pts / 1000.0, tris)


def build_r4h_bambu_3mf(stl_names: list[str]) -> dict:
    """Package both parts onto one Bambu Lab X1C plate with R4H_ naming and locked
    4-wall / 100% zig-zag overrides, asserting ZERO Bambu Studio --debug 2 floating-region warnings.
    """
    import build_m2_print_project as m2mod

    project_name = "R4H_beam_cal_jig_X1C"
    plate_name = "R4H_beam_cal_jig"
    out_3mf = OUT_DIR / f"{project_name}.3mf"

    with zipfile.ZipFile(m2mod.TEMPLATE_3MF, "r") as zt:
        proj_cfg = json.loads(zt.read("Metadata/project_settings.config").decode("utf-8"))

    proj_cfg["wall_loops"] = "4"
    proj_cfg["sparse_infill_density"] = "100%"
    proj_cfg["sparse_infill_pattern"] = "zig-zag"
    proj_cfg["top_shell_layers"] = "5"
    proj_cfg["bottom_shell_layers"] = "5"
    proj_cfg["enable_support"] = "0"
    proj_cfg["brim_type"] = "no_brim"

    # Place stand & pan cleanly side-by-side around X1C plate center (128, 128) with >= 20 mm gap
    placements = [
        (110.0, 102.0),   # beam_cal_stand (80 x 22 x 36 mm)
        (128.0, 154.0),   # beam_cal_pan   (64 x 50 x 29 mm)
    ]

    object_files: dict[str, str] = {}
    rels_entries = []
    model_resources = []
    build_items = []
    model_settings_objects = []
    plate_instances = []
    assemble_items = []
    cut_info_objs = []

    next_id = 1
    for idx, (stl_name, (px, py)) in enumerate(zip(stl_names, placements), start=1):
        v_raw, t_raw = m2mod.read_binary_stl(OUT_DIR / f"{stl_name}.stl")
        vmin, vmax = v_raw.min(axis=0), v_raw.max(axis=0)
        vmid = 0.5 * (vmin + vmax)
        v_loc = v_raw - vmid
        pz = 0.5 * float(vmax[2] - vmin[2])

        sub_id = next_id
        parent_id = next_id + 1
        next_id += 2
        label = f"R4H_{stl_name}"
        obj_path = f"/3D/Objects/object_{parent_id}.model"

        sub_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"tal220-r4h-{stl_name}-sub"))
        par_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"tal220-r4h-{stl_name}-par"))
        itm_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"tal220-r4h-{stl_name}-itm"))

        object_files[obj_path.lstrip("/")] = m2mod.format_object_model_xml([(sub_id, sub_uuid, v_loc, t_raw)])
        rels_entries.append(
            f' <Relationship Target="{obj_path}" Id="rel-{idx}" '
            f'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        )
        model_resources.append(
            f'  <object id="{parent_id}" p:UUID="{par_uuid}" type="model">\n'
            f'   <components>\n'
            f'    <component p:path="{obj_path}" objectid="{sub_id}" p:UUID="{sub_uuid}" '
            f'transform="1 0 0 0 1 0 0 0 1 0 0 0"/>\n'
            f'   </components>\n'
            f'  </object>'
        )
        build_items.append(
            f'  <item objectid="{parent_id}" p:UUID="{itm_uuid}" '
            f'transform="1 0 0 0 1 0 0 0 1 {px:.6f} {py:.6f} {pz:.6f}" printable="1"/>'
        )
        fc = len(t_raw)
        model_settings_objects.append(
            f'  <object id="{parent_id}">\n'
            f'    <metadata key="name" value="{label}"/>\n'
            f'    <metadata key="extruder" value="1"/>\n'
            f'    <metadata key="wall_loops" value="4"/>\n'
            f'    <metadata key="sparse_infill_density" value="100%"/>\n'
            f'    <metadata key="sparse_infill_pattern" value="zig-zag"/>\n'
            f'    <metadata face_count="{fc}"/>\n'
            f'    <part id="{sub_id}" subtype="normal_part">\n'
            f'      <metadata key="name" value="{label}"/>\n'
            f'      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>\n'
            f'      <metadata key="source_file" value="{stl_name}.stl"/>\n'
            f'      <metadata key="source_object_id" value="0"/>\n'
            f'      <metadata key="source_volume_id" value="0"/>\n'
            f'      <metadata key="source_offset_x" value="{vmid[0]:.6f}"/>\n'
            f'      <metadata key="source_offset_y" value="{vmid[1]:.6f}"/>\n'
            f'      <metadata key="source_offset_z" value="{vmid[2]:.6f}"/>\n'
            f'      <metadata key="wall_loops" value="4"/>\n'
            f'      <metadata key="sparse_infill_density" value="100%"/>\n'
            f'      <metadata key="sparse_infill_pattern" value="zig-zag"/>\n'
            f'      <mesh_stat face_count="{fc}" edges_fixed="0" degenerate_facets="0" '
            f'facets_removed="0" facets_reversed="0" backwards_edges="0"/>\n'
            f'    </part>\n'
            f'  </object>'
        )
        plate_instances.append(
            f'    <model_instance>\n'
            f'      <metadata key="object_id" value="{parent_id}"/>\n'
            f'      <metadata key="instance_id" value="0"/>\n'
            f'      <metadata key="identify_id" value="{400 + idx}"/>\n'
            f'    </model_instance>'
        )
        assemble_items.append(
            f'   <assemble_item object_id="{parent_id}" instance_id="0" '
            f'transform="1 0 0 0 1 0 0 0 1 0 0 {pz:.6f}" offset="0 0 0" />'
        )
        cut_info_objs.append(
            f' <object id="{parent_id}">\n'
            f'  <cut_id id="0" check_sum="1" connectors_cnt="0"/>\n'
            f' </object>'
        )

    main_model_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
        'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" '
        'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" '
        'requiredextensions="p">\n'
        ' <metadata name="Application">BambuStudio-02.07.01.62</metadata>\n'
        ' <metadata name="BambuStudio:3mfVersion">1</metadata>\n'
        f' <metadata name="Title">{project_name}</metadata>\n'
        ' <resources>\n' + "\n".join(model_resources) + "\n"
        ' </resources>\n'
        f' <build p:UUID="{uuid.uuid5(uuid.NAMESPACE_DNS, "tal220-r4h-beam-cal-jig-build")}">\n'
        + "\n".join(build_items) + "\n"
        ' </build>\n'
        '</model>\n'
    )
    model_settings_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<config>\n'
        + "\n".join(model_settings_objects) + "\n"
        '  <plate>\n'
        '    <metadata key="plater_id" value="1"/>\n'
        f'    <metadata key="plater_name" value="{plate_name}"/>\n'
        '    <metadata key="locked" value="false"/>\n'
        '    <metadata key="filament_map_mode" value="Auto For Flush"/>\n'
        '    <metadata key="filament_maps" value="1 1 1 1 1 1 1"/>\n'
        '    <metadata key="filament_volume_maps" value="0 0 0 0 0 0 0"/>\n'
        + "\n".join(plate_instances) + "\n"
        '  </plate>\n'
        '  <assemble>\n' + "\n".join(assemble_items) + "\n"
        '  </assemble>\n'
        '</config>\n'
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        ' <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        ' <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
        ' <Default Extension="png" ContentType="image/png"/>\n'
        ' <Default Extension="gcode" ContentType="text/x.gcode"/>\n'
        '</Types>\n'
    )
    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        ' <Relationship Target="/3D/3dmodel.model" Id="rel-1" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
        '</Relationships>\n'
    )
    model_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        + "\n".join(rels_entries) + "\n"
        '</Relationships>\n'
    )
    slice_info_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<config><header>'
        '<header_item key="X-BBL-Client-Type" value="slicer"/>'
        '<header_item key="X-BBL-Client-Version" value="02.07.01.62"/>'
        '</header></config>\n'
    )
    cut_info_xml = '<?xml version="1.0" encoding="utf-8"?>\n<objects>\n' + "\n".join(cut_info_objs) + "\n</objects>\n"
    fil_seq = {"plate_1": {"nozzle_sequence": [], "optimal_assignment": [], "sequence": []}}

    bambu = m2mod.DEFAULT_BAMBU
    with tempfile.TemporaryDirectory(prefix="tal220_beam_jig_") as tmp:
        tmp_dir = Path(tmp)
        raw_3mf = tmp_dir / "raw.3mf"
        with zipfile.ZipFile(raw_3mf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            zout.writestr("[Content_Types].xml", content_types_xml)
            zout.writestr("_rels/.rels", root_rels_xml)
            zout.writestr("3D/3dmodel.model", main_model_xml)
            zout.writestr("3D/_rels/3dmodel.model.rels", model_rels_xml)
            for rp, content in object_files.items():
                zout.writestr(rp, content)
            zout.writestr("Metadata/project_settings.config", json.dumps(proj_cfg, indent=4))
            zout.writestr("Metadata/model_settings.config", model_settings_xml)
            zout.writestr("Metadata/slice_info.config", slice_info_xml)
            zout.writestr("Metadata/cut_information.xml", cut_info_xml)
            zout.writestr("Metadata/filament_sequence.json", json.dumps(fil_seq))

        clean_dir = tmp_dir / "clean"
        clean_dir.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            [str(bambu), "--arrange", "0", "--outputdir", str(clean_dir),
             "--export-3mf", out_3mf.name, str(raw_3mf)],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, f"Bambu export failed:\n{res.stdout}\n{res.stderr}"
        shutil.copy2(clean_dir / out_3mf.name, out_3mf)

        # Slice final exported 3MF with --debug 2 and ASSERT ZERO floating-region warnings!
        dbg = subprocess.run(
            [str(bambu), "--debug", "2", "--arrange", "0", "--slice", "0",
             "--outputdir", str(tmp_dir / "slice_dbg"), "--export-3mf", "sliced_dbg.3mf", str(out_3mf)],
            capture_output=True, text=True, check=False,
        )
        assert dbg.returncode == 0, f"Bambu slice failed:\n{dbg.stdout}\n{dbg.stderr}"
        warn_lines = [
            ln for ln in (dbg.stdout + "\n" + dbg.stderr).splitlines()
            if "floating region" in ln.lower() or "non_critical slicing warnings" in ln.lower()
        ]
        assert not warn_lines, "Bambu Studio emitted floating-region warnings:\n" + "\n".join(warn_lines)
        print("  Bambu Studio --debug 2 floating-region audit: ZERO WARNINGS!", flush=True)

        sres = m2mod.run_bambu_slice(bambu, out_3mf, tmp_dir / "slice", "sliced.3mf")
        print(
            f"  Bambu Studio sliced {out_3mf.name}: {sres['total_weight_g']:.2f} g, "
            f"{sres['total_time_s']/60:.1f} min",
            flush=True,
        )
        return {
            "file": out_3mf.name,
            "title": project_name,
            "plate_name": plate_name,
            "settings": {"wall_loops": 4, "sparse_infill_density": "100%", "sparse_infill_pattern": "zig-zag", "enable_support": 0},
            "floating_region_warnings": warn_lines,
            "total_weight_g": round(sres["total_weight_g"], 2),
            "total_time_min": round(sres["total_time_s"] / 60.0, 1),
            "plates": sres["plates"],
        }


def render_preview():
    """Render a 4-panel MuJoCo + 2D engineering cross-section verification figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle
    import mujoco
    from scipy.spatial.transform import Rotation

    def fmt(a):
        return " ".join(f"{x:.17g}" for x in a)

    def make_scene_xml(path: Path, mode: str):
        root = ET.Element("mujoco", model=f"Beam_Cal_Jig_{mode}")
        ET.SubElement(root, "compiler", angle="radian")
        vis = ET.SubElement(root, "visual")
        ET.SubElement(vis, "headlight", ambient=".46 .46 .46", diffuse=".74 .74 .74")
        ET.SubElement(vis, "global", offwidth="960", offheight="720")
        assets = ET.SubElement(root, "asset")
        if mode == "asm":
            ET.SubElement(assets, "mesh", name="stand", file=str(OUT_DIR / ".beam_cal_stand_asm_m.stl"))
            ET.SubElement(assets, "mesh", name="pan", file=str(OUT_DIR / ".beam_cal_pan_asm_m.stl"))
            ET.SubElement(assets, "mesh", name="beam", file=str(OUT_DIR / ".tal220_asm_m.stl"))
        else:
            ET.SubElement(assets, "mesh", name="stand_p", file=str(OUT_DIR / ".beam_cal_stand_print_m.stl"))
            ET.SubElement(assets, "mesh", name="pan_p", file=str(OUT_DIR / ".beam_cal_pan_print_m.stl"))

        world = ET.SubElement(root, "worldbody")

        def add_mesh(name, mesh, pos_mm, R_mat, rgba):
            q = Rotation.from_matrix(R_mat).as_quat()[[3, 0, 1, 2]]
            ET.SubElement(
                world, "geom", name=name, type="mesh", mesh=mesh,
                pos=fmt(np.asarray(pos_mm) / 1000.0), quat=fmt(q),
                rgba=rgba, contype="0", conaffinity="0",
            )

        def add_box(name, x0, x1, y0, y1, z0, z1, rgba):
            cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
            sx, sy, sz = 0.5 * (x1 - x0), 0.5 * (y1 - y0), 0.5 * (z1 - z0)
            ET.SubElement(
                world, "geom", name=name, type="box",
                pos=fmt([cx / 1000.0, cy / 1000.0, cz / 1000.0]),
                size=fmt([sx / 1000.0, sy / 1000.0, sz / 1000.0]),
                rgba=rgba, contype="0", conaffinity="0",
            )

        def add_cyl(name, pos_mm, r_mm, h_mm, rgba):
            ET.SubElement(
                world, "geom", name=name, type="cylinder",
                pos=fmt(np.asarray(pos_mm) / 1000.0),
                size=f"{r_mm/1000.0:.6f} {h_mm/2000.0:.6f}",
                rgba=rgba, contype="0", conaffinity="0",
            )

        if mode == "asm":
            # Subtle workbench surface at z = 0
            add_box("bench", -40.0, 135.0, -55.0, 55.0, -2.0, 0.0, ".92 .93 .95 1")
            add_mesh("stand", "stand", [0, 0, 0], np.eye(3), ".16 .56 .84 1")
            add_mesh("beam", "beam", [0, 0, Z_BEAM_CTR], np.eye(3), ".80 .82 .85 1")
            add_mesh("pan", "pan", [0, 0, Z_BEAM_TOP], np.eye(3), ".92 .46 .20 1")
            # RTV potting pads (white/cream)
            add_box("pot_top", 22.0, 48.0, -5.8, 5.8, Z_BEAM_TOP, Z_BEAM_TOP + 2.5, ".96 .95 .88 1")
            add_box("pot_bot", 22.0, 48.0, -5.8, 5.8, STAND_Z_STEP - 2.5, STAND_Z_STEP, ".96 .95 .88 1")
            # Cable exit envelope (dark grey)
            add_box("cable", 75.0, 102.0, -2.2, 2.2, Z_BEAM_CTR - 2.2, Z_BEAM_CTR + 2.2, ".22 .24 .28 1")
            # Fasteners (dark steel)
            for idx, hx in enumerate(DEAD_X, start=1):
                add_cyl(f"m5_h_{idx}", [hx, 0, STAND_Z_FLANGE - 3.5], 4.25, 5.0, ".25 .27 .30 1")
            for idx, hx in enumerate(LIVE_X, start=1):
                add_cyl(f"m4_h_{idx}", [hx, 0, Z_BEAM_TOP + PAN_M4_GRIP + 2.0], 3.5, 4.0, ".25 .27 .30 1")
            # Stacked 2x 486.1 g Cylinder B deadweights (metallic steel)
            z_b1 = Z_BEAM_TOP + PAN_Z_FLOOR_B
            add_cyl("cyl_1w", [X_PAN_CTR, 0, z_b1 + CYL_B_H_EST / 2.0], CYL_B_OD / 2.0, CYL_B_H_EST, ".56 .60 .66 1")
            add_cyl("cyl_2w", [X_PAN_CTR, 0, z_b1 + CYL_B_H_EST + 0.3 + CYL_B_H_EST / 2.0], CYL_B_OD / 2.0, CYL_B_H_EST, ".68 .72 .78 1")
        else:
            add_box("bed", -15.0, 175.0, -15.0, 85.0, -1.0, 0.0, ".93 .94 .96 1")
            add_mesh("stand_p", "stand_p", [5.0, 22.0, 0.0], np.eye(3), ".16 .56 .84 1")
            add_mesh("pan_p", "pan_p", [98.0, 10.0, 0.0], np.eye(3), ".92 .46 .20 1")

        ET.indent(root)
        ET.ElementTree(root).write(path, encoding="unicode")

    xml_asm = OUT_DIR / ".preview_asm.xml"
    xml_prt = OUT_DIR / ".preview_print.xml"
    make_scene_xml(xml_asm, "asm")
    make_scene_xml(xml_prt, "print")

    def render_cam(xml_path, az, el, dist, lookat, w=820, h=580):
        m = mujoco.MjModel.from_xml_path(str(xml_path))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = az, el, dist
        cam.lookat[:] = lookat
        with mujoco.Renderer(m, height=h, width=w) as r:
            r.update_scene(d, camera=cam)
            return r.render()

    img_iso = render_cam(xml_asm, az=132, el=-22, dist=0.29, lookat=[0.042, 0.0, 0.072])
    img_side = render_cam(xml_asm, az=90, el=-6, dist=0.255, lookat=[0.046, 0.0, 0.058])
    img_prt = render_cam(xml_prt, az=54, el=-30, dist=0.24, lookat=[0.082, 0.032, 0.014])

    fig = plt.figure(figsize=(14.6, 10.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0])

    axA = fig.add_subplot(gs[0, 0])
    axA.imshow(img_iso)
    axA.set_title("A. Assembled Pre-Calibration Rig (TAL220 + 2×486.1 g Stacked, 0.000 mm³ Overlap)",
                  fontsize=10.5, fontweight="bold", loc="left")
    axA.text(
        0.02, 0.03,
        "Blue: beam_cal_stand (M5 fixed end, C-clamp or vise)\n"
        "Orange: beam_cal_pan (M4 live end, arrow DOWN, Ø44.25/Ø40.70 dual seat)\n"
        "Steel: 2× 486.1 g (9.534 N) centered at x = 7.5 mm",
        transform=axA.transAxes, fontsize=8.2, va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#666", alpha=0.92),
    )
    axA.set_axis_off()

    axB = fig.add_subplot(gs[0, 1])
    axB.imshow(img_side)
    axB.set_title("B. Side Elevation Close-Up (RTV Potting, M5 Arch, Cable & String-Hook Clearances)",
                  fontsize=10.5, fontweight="bold", loc="left")
    axB.text(
        0.02, 0.03,
        "22.0 mm air clearance under beam  |  8.0 mm clear over 3 mm potting (11.0 mm above beam)\n"
        "Open underside M5 arch (4.0 mm above bench)  |  Unobstructed +X cable exit",
        transform=axB.transAxes, fontsize=8.2, va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#666", alpha=0.92),
    )
    axB.set_axis_off()

    axC = fig.add_subplot(gs[1, 0])
    axC.imshow(img_prt)
    axC.set_title("C. Zero-Support Print-Bed Orientations (Slic3r & Bambu --debug 2: 0 Warnings)",
                  fontsize=10.5, fontweight="bold", loc="left")
    axC.text(
        0.02, 0.03,
        "Left: beam_cal_stand on y = -18 side (continuous XY cantilever fibers, 45° teardrops)\n"
        "Right: beam_cal_pan upright (45° flared cone, upward-opening counterbores & pockets)",
        transform=axC.transAxes, fontsize=8.2, va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#666", alpha=0.92),
    )
    axC.set_axis_off()

    # Panel D: Exact 2D XZ Engineering Cross-Section (y = 0)
    axD = fig.add_subplot(gs[1, 1])
    axD.set_title("D. Exact XZ Cross-Section (y = 0) — Key Dimensions & Clearances (mm)",
                  fontsize=10.5, fontweight="bold", loc="left")

    # Bench
    axD.add_patch(Rectangle((-22, -4), 144, 4, fc="#dfe4ea", ec="#7f8c8d", lw=0.8))
    axD.text(50, -2.2, "Bench surface (z = 0.0 mm)", ha="center", va="center", fontsize=7.8, color="#444")

    # Stand XZ profile
    stand_poly = [
        (STAND_X_FRONT, 0.0), (STAND_X_POCK0, 0.0), (STAND_X_POCK0, STAND_Z_FLANGE),
        (STAND_X_STEP1, STAND_Z_FLANGE), (STAND_X_STEP1, 0.0), (STAND_X_BACK, 0.0),
        (STAND_X_BACK, STAND_Z_FLANGE), (STAND_X_BUTT, STAND_Z_FLANGE),
        (STAND_X_STEP1, STAND_Z_STEP), (STAND_X_STEP0, STAND_Z_STEP),
        (STAND_X_POCK0, STAND_Z_FLANGE + 2.0), (STAND_X_FRONT + 2.0, STAND_Z_FLANGE),
        (STAND_X_FRONT, STAND_Z_FLANGE - 2.0),
    ]
    axD.add_patch(Polygon(stand_poly, fc="#3898d4", ec="#124e78", lw=1.1, alpha=0.90))
    # Stand M5 bores + heads
    for hx in DEAD_X:
        axD.add_patch(Rectangle((hx - 2.75, STAND_Z_FLANGE), 5.5, STAND_Z_STEP - STAND_Z_FLANGE, fc="white", ec="#124e78", lw=0.7))
        axD.add_patch(Rectangle((hx - 4.25, STAND_Z_FLANGE - 6.0), 8.5, 5.0, fc="#555", ec="#222", lw=0.7))
        axD.add_patch(Rectangle((hx - 5.0, STAND_Z_FLANGE - 1.0), 10.0, 1.0, fc="#888", ec="#222", lw=0.6))

    # TAL220 beam + binocular cutout + potting + cable
    axD.add_patch(Rectangle((-5.0, STAND_Z_STEP), 80.0, BEAM_W, fc="#cfd6dc", ec="#444", lw=1.1))
    # Binocular cutout outline
    axD.add_patch(Rectangle((27.15, Z_BEAM_CTR - 4.85), 15.7, 9.7, fc="white", ec="#555", lw=0.8, ls="--"))
    # Potting top & bottom
    axD.add_patch(Rectangle((22.0, Z_BEAM_TOP), 26.0, 3.0, fc="#f6e58d", ec="#b7950b", lw=0.8, alpha=0.85))
    axD.add_patch(Rectangle((22.0, STAND_Z_STEP - 3.0), 26.0, 3.0, fc="#f6e58d", ec="#b7950b", lw=0.8, alpha=0.85))
    axD.text(35.0, Z_BEAM_CTR, "TAL220\n80×12.7×12.7", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#222")
    # Cable
    axD.add_patch(Rectangle((75.0, Z_BEAM_CTR - 2.5), 24.0, 5.0, fc="#34495e", ec="#111", lw=0.8))
    axD.text(87.5, Z_BEAM_CTR + 4.3, "+X cable\n(open air)", ha="center", va="bottom", fontsize=7.5, color="#222")

    # Pan XZ cross-section (shifted by Z_BEAM_TOP)
    zt = Z_BEAM_TOP
    pan_outer = [
        (HOOK_X0, zt), (PAN_FOOT_X1, zt), (PAN_FOOT_X1, zt + PAN_FOOT_H),
        (X_PAN_CTR + PAN_CUP_R_OUT, zt + PAN_CONE_Z1),
        (X_PAN_CTR + PAN_CUP_R_OUT, zt + PAN_Z_TOP),
        (X_PAN_CTR + PAN_POCK_B_R, zt + PAN_Z_TOP),
        (X_PAN_CTR + PAN_POCK_B_R, zt + PAN_Z_FLOOR_B),
        (X_PAN_CTR + PAN_POCK_A_R, zt + PAN_Z_FLOOR_B),
        (X_PAN_CTR + PAN_POCK_A_R, zt + PAN_Z_FLOOR_A),
        (X_PAN_CTR - PAN_POCK_A_R, zt + PAN_Z_FLOOR_A),
        (X_PAN_CTR - PAN_POCK_A_R, zt + PAN_Z_FLOOR_B),
        (X_PAN_CTR - PAN_POCK_B_R, zt + PAN_Z_FLOOR_B),
        (X_PAN_CTR - PAN_POCK_B_R, zt + PAN_Z_TOP),
        (X_PAN_CTR - PAN_CUP_R_OUT, zt + PAN_Z_TOP),
        (X_PAN_CTR - PAN_CUP_R_OUT, zt + PAN_CONE_Z1),
        (PAN_FOOT_X0, zt + PAN_FOOT_H), (PAN_FOOT_X0, zt + HOOK_H), (HOOK_X0, zt + HOOK_H),
    ]
    axD.add_patch(Polygon(pan_outer, fc="#ee7b38", ec="#8c360b", lw=1.1, alpha=0.90))
    # M4 bores + counterbores + heads
    for hx in LIVE_X:
        axD.add_patch(Rectangle((hx - 2.25, zt), 4.5, PAN_M4_GRIP, fc="white", ec="#8c360b", lw=0.7))
        axD.add_patch(Rectangle((hx - 4.30, zt + PAN_M4_GRIP), 8.6, PAN_Z_FLOOR_A - PAN_M4_GRIP, fc="white", ec="#8c360b", lw=0.7))
        axD.add_patch(Rectangle((hx - 3.50, zt + PAN_M4_GRIP), 7.0, 4.0, fc="#555", ec="#222", lw=0.7))
    # String-hook eye
    axD.add_patch(Rectangle((HOOK_HOLE_X - 2.25, zt + HOOK_HOLE_Z - 2.25), 4.5, 4.5, fc="white", ec="#8c360b", lw=0.8))

    # Cylinder B (1w) seated inside pan
    axD.add_patch(Rectangle((X_PAN_CTR - CYL_B_OD / 2.0, zt + PAN_Z_FLOOR_B), CYL_B_OD, 26.0,
                            fc="#95a5a6", ec="#2c3e50", lw=1.0, alpha=0.65))
    axD.text(X_PAN_CTR, zt + PAN_Z_FLOOR_B + 13.0, "486.1 g Cyl B\n(Ø43.86 in Ø44.25)",
             ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1a252f")

    # Key annotations
    axD.annotate("", xy=(7.5, STAND_Z_STEP + 1.8), xytext=(7.5, STAND_Z_STEP + 10.8),
                 arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=1.8))
    axD.text(7.5, STAND_Z_STEP - 2.0, "Arrow DOWN", ha="center", va="top",
             fontsize=7.6, fontweight="bold", color="#c0392b")
    axD.annotate("C-clamp flange\n37.5×36×10 mm", xy=(96.0, 10.0), xytext=(96.0, 16.5),
                 ha="center", va="bottom", fontsize=7.6, color="#124e78",
                 arrowprops=dict(arrowstyle="->", color="#124e78", lw=1.0))
    axD.annotate("45° cone\n(≥8 mm over potting)", xy=(25.0, zt + 14.0), xytext=(45.0, zt + 24.5),
                 ha="left", va="center", fontsize=7.5, color="#8c360b",
                 arrowprops=dict(arrowstyle="->", color="#8c360b", lw=1.0))
    axD.annotate("String eye\nØ4.5 mm", xy=(HOOK_HOLE_X, zt + HOOK_HOLE_Z), xytext=(-22.5, zt - 10.0),
                 ha="left", va="center", fontsize=7.4, color="#8c360b",
                 arrowprops=dict(arrowstyle="->", color="#8c360b", lw=0.9))
    axD.annotate("2× M5×25\n(4 mm clear)", xy=(62.5, 4.0), xytext=(62.5, -7.0),
                 ha="center", va="top", fontsize=7.5, color="#222",
                 arrowprops=dict(arrowstyle="->", color="#222", lw=0.9))

    axD.set_xlim(-24, 120)
    axD.set_ylim(-17, 92)
    axD.set_aspect("equal")
    axD.set_xlabel("Beam X (mm) — M4 free end at x = 0, 15 | M5 fixed end at x = 55, 70", fontsize=8.5)
    axD.set_ylabel("Height Z above bench (mm)", fontsize=8.5)
    axD.grid(True, ls=":", alpha=0.45)

    out_png = OUT_DIR / "beam_cal_jig_preview.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved MuJoCo + engineering preview to {out_png}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()
    if args.render_only:
        render_preview()
        return 0

    _load_cad_deps()
    os.environ["OMP_NUM_THREADS"] = "2"
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 4)
    try:
        print("1. OpenCASCADE Boolean Clearance Audit (Stand + Pan + TAL220 + Potting + Cable + Bolts + Weights)...", flush=True)
        overlaps, clearances = audit_assembled_fit()
        print("   Overlaps:", "ZERO OVERLAPS (0.000 mm^3)!" if not overlaps else overlaps, flush=True)
        assert not overlaps, f"Boolean interference detected: {overlaps}"
        print("   Clearances (mm):", json.dumps(clearances), flush=True)

        print("\n2. Exporting watertight STEP & print-oriented STLs...", flush=True)
        parts = {}
        parts["beam_cal_stand"] = export_part(
            "beam_cal_stand",
            lambda: build_beam_cal_stand(print_oriented=True),
            mesh_mm=1.6,
            export_asm_fn=lambda: build_beam_cal_stand(print_oriented=False),
        )
        parts["beam_cal_pan"] = export_part(
            "beam_cal_pan",
            build_beam_cal_pan,
            mesh_mm=1.6,
        )
        export_tal220_asm_mesh()
    finally:
        gmsh.finalize()

    print("\n3. Slic3r zero-support printability audit...", flush=True)
    for name in ("beam_cal_stand", "beam_cal_pan"):
        sl = c.slicer_audit(OUT_DIR / f"{name}.stl")
        parts[name]["slic3r"] = sl
        print(f"   {name:18s}: {sl}", flush=True)
        assert not sl["supports"], f"{name} required supports!"

    print("\n4. Building & auditing R4H_beam_cal_jig_X1C.3mf in Bambu Studio (--debug 2)...", flush=True)
    bambu_info = build_r4h_bambu_3mf(["beam_cal_stand", "beam_cal_pan"])

    print("\n5. Rendering MuJoCo + XZ cross-section preview...", flush=True)
    try:
        render_preview()
    except ModuleNotFoundError:
        assert PY_MJ_DEFAULT.exists(), f"Missing MuJoCo venv python: {PY_MJ_DEFAULT}"
        subprocess.run([str(PY_MJ_DEFAULT), str(Path(__file__).resolve()), "--render-only"], check=True)

    audit = {
        "overlaps": overlaps,
        "clearances_mm": clearances,
        "parts": parts,
        "bambu_3mf": bambu_info,
    }
    (OUT_DIR / "beam_cal_jig_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL BEAM CAL JIG AUDITS PASSED! Saved {OUT_DIR / 'beam_cal_jig_audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
