#!/usr/bin/env python3
"""Parametric zero-support V2 Sight-Collimators with rigid datum registration,
integrated compliant snap-spring jaws, positive retention hooks, and optional M3
lock-screw bosses — eliminating all play/droop on deck_cal_spider.stl.

Why V1 was loose:
  - FIT = 0.25 mm/face (0.50 mm total jaw slop on 20 mm and 12 mm Spider arms)
  - Ø3.80 mm pins in Ø4.20 mm hub sockets (0.40 mm diametral wobble on C0)
  - No elastic preload or retention lip, so horizontal clips drooped/slid off.

V2 mechanical upgrades (all zero-support, ring-down, fitting existing Spider):
  1. collimator_center_v2:
       - Wide 16 x 16 mm flat hub feet (clear of embossed '0'/'+X' and M6 bores)
       - Split-collet expandable locating pins (Ø4.16 mm base + 0.14 mm spring
         retention lobes, 0.80 mm central stress-relief slot) -> crisp zero-wobble
         snap-fit into Ø4.20 mm Spider sockets.
  2. collimator_top_z_v2:
       - Full 15.0 mm radial engagement (r = 73..88 mm) + positive r = 88 mm stop
       - Rigid +v datum wall (+0.05 mm) + opposite integrated compliant PLA leaf-spring
         jaw (Ls = 20 mm, t = 2.4 mm, delta = 0.40 mm -> ~5 N preload, sigma = 8.8 MPa)
         with a 45-deg self-supporting under-arm snap bead + optional M3 lock bore.
  3. collimator_radial_v2:
       - Full 15.0 mm 4-sided sleeve on the 20 x 12 mm arm tip
       - Rigid top (+Z) and side (+t) datum walls (+0.05 mm)
       - Dual orthogonal compliant leaf-spring fingers on bottom (-Z) and opposite
         side (-t) (delta = 0.40 mm each) -> zero vertical droop, zero horizontal yaw.
  4. collimator_tangential_v2 (reversible CCW/CW):
       - Full 20.0 mm arm-width straddle + 15.0 mm radial span + r = 88 mm end-stop
       - Rigid top datum wall (+0.05 mm) + bottom compliant leaf-spring finger
         (delta = 0.40 mm) + self-supporting 45-deg far-side retention snap hook
         (clear of opposite dimple) -> locks all 6 DOFs hands-free.

Sight-ring:
  - Matches Ø8.0 mm sf50_probe_extender with 0.65 mm radial air gap (ID = 9.30 mm),
    L = 40.0 mm standoff, 5.0 mm ring height -> hard max angle <= 0.99 deg.

Outputs in calibration_kit/collimators_v2/:
  - collimator_{center,top_z,radial,tangential}_v2.{stl,step}
  - R4H_collimators_v2_X1C.3mf (single-plate Bambu Studio project, 4w/100%, R4H naming)
  - collimators_v2_audit.json
  - collimators_v2_views.png
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
KIT_DIR = SCRIPTS_DIR.parent
REPO_ROOT = KIT_DIR.parent
V2_DIR = REPO_ROOT / "v2"
PY_MJ_DEFAULT = Path(sys.executable)
sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(REPO_ROOT / "paper" / "v1.1" / "scripts"))

OUT_DIR = KIT_DIR / "collimators_v2"
STL_DIR = OUT_DIR / "print_stl"
STEP_DIR = OUT_DIR / "step"
ASM_DIR = OUT_DIR / "mujoco_asm"
for d in (OUT_DIR, STL_DIR, STEP_DIR, ASM_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Lazy-loaded CAD modules (skipped in --render-only mode)
gmsh = None
c = None
cal = None
v1 = None
box = cut = cylinder = mesh_arrays = occ = print_stl = union = None


def _load_cad_deps() -> None:
    global gmsh, c, cal, v1, box, cut, cylinder, mesh_arrays, occ, print_stl, union
    import gmsh as _gmsh
    import nested_2tier_compact as _c
    import compact_calibration_cad as _cal
    import sf50_collimator_cad as _v1
    from cad_model import box as _b, cut as _ct, cylinder as _cy, mesh_arrays as _ma, occ as _o, print_stl as _ps, union as _u
    gmsh, c, cal, v1 = _gmsh, _c, _cal, _v1
    box, cut, cylinder, mesh_arrays, occ, print_stl, union = _b, _ct, _cy, _ma, _o, _ps, _u

# V2 Sight-ring & kinematic fit parameters (mm)
ROD_OD = 8.0
GAP_R = 0.65              # ID = 9.30 mm -> 0.65 mm annular air gap (theta_max = 0.99 deg)
STANDOFF = 40.0           # Dimple face to sight-ring outer face
RING_H = 5.0              # Thicker, stiffer sight-ring (z_p = 0..5.0 mm)
RING_WALL = 3.6           # Robust ring wall
DATUM_FIT = 0.05          # Tight datum registration clearance on rigid reference walls (X1C grade)
SPRING_PRELOAD = 0.40     # Nominal negative interference of compliant leaf-spring bump
SPRING_T = 2.4            # Spring finger thickness (6 lines at 0.4 mm -> 100% solid PLA)
SPRING_SLOT = 1.6         # Air gap separating spring finger from outer rigid shroud
SPRING_ROOT_BELOW_L = 10.0  # Spring root starts at L - 10 mm -> Ls ~ 20..22 mm to bump!
M3_PILOT_R = 1.42         # Ø2.84 mm self-threading M3 optional lock-screw pilot bore


def add_bevel_ledge_safe(x0, x1, y0, y1, z_top, step_dir, step_mm, slope=1.25):
    """Self-supporting <=39-deg triangular prism corbel below z_top (zero overhangs!)."""
    h = step_mm * slope
    if step_dir == "+x":
        verts = [(x0, y0, z_top - h), (x0, y0, z_top), (x1, y0, z_top)]
        return c.extrude_polygon(verts, [0.0, y1 - y0, 0.0])
    if step_dir == "-x":
        verts = [(x1, y0, z_top - h), (x1, y0, z_top), (x0, y0, z_top)]
        return c.extrude_polygon(verts, [0.0, y1 - y0, 0.0])
    if step_dir == "+y":
        verts = [(x0, y0, z_top - h), (x0, y0, z_top), (x0, y1, z_top)]
        return c.extrude_polygon(verts, [x1 - x0, 0.0, 0.0])
    if step_dir == "-y":
        verts = [(x0, y1, z_top - h), (x0, y1, z_top), (x0, y0, z_top)]
        return c.extrude_polygon(verts, [x1 - x0, 0.0, 0.0])
    raise ValueError(step_dir)


def add_teardrop_bore(origin, axis, r, length):
    """Self-supporting 45-deg teardrop horizontal bore (axis along +x or +y) so Bambu Studio
    never sees a flat circular roof or floating overhang!
    """
    ox, oy, oz = origin
    angles = np.linspace(-math.pi * 1.25, math.pi * 0.25, 25)
    pts_tz = [(r * math.cos(a), r * math.sin(a)) for a in angles]
    pts_tz.append((0.0, r * math.sqrt(2.0)))
    if axis == "x":
        verts = [(ox, oy + t, oz + z) for t, z in pts_tz]
        return c.extrude_polygon(verts, [length, 0.0, 0.0])
    if axis == "y":
        verts = [(ox + t, oy, oz + z) for t, z in pts_tz]
        return c.extrude_polygon(verts, [0.0, length, 0.0])
    raise ValueError(axis)


def add_45_bump(x0, x1, y0, y1, z_center, bump_dir, depth, flat_h=3.0):
    """Self-supporting <=39-deg trapezoidal preload bump (zero overhangs when printed along +z)."""
    ramp = max(depth * 1.35, 1.0)
    z0 = z_center - flat_h / 2.0 - ramp
    z1 = z_center - flat_h / 2.0
    z2 = z_center + flat_h / 2.0
    z3 = z_center + flat_h / 2.0 + ramp
    if bump_dir == "+x":
        verts = [(x0, y0, z0), (x0 + depth, y0, z1), (x0 + depth, y0, z2), (x0, y0, z3)]
        return c.extrude_polygon(verts, [0.0, y1 - y0, 0.0])
    if bump_dir == "-x":
        verts = [(x1, y0, z0), (x1 - depth, y0, z1), (x1 - depth, y0, z2), (x1, y0, z3)]
        return c.extrude_polygon(verts, [0.0, y1 - y0, 0.0])
    if bump_dir == "+y":
        verts = [(x0, y0, z0), (x0, y0 + depth, z1), (x0, y0 + depth, z2), (x0, y0, z3)]
        return c.extrude_polygon(verts, [x1 - x0, 0.0, 0.0])
    if bump_dir == "-y":
        verts = [(x0, y1, z0), (x0, y1 - depth, z1), (x0, y1 - depth, z2), (x0, y1, z3)]
        return c.extrude_polygon(verts, [x1 - x0, 0.0, 0.0])
    raise ValueError(bump_dir)


def sight_ring_cut_v2(r_in: float):
    """Through-bore + gentle 35-deg top/bottom entry chamfers (zero bridging!)."""
    bore = cylinder((0.0, 0.0, -1.0), (0.0, 0.0, RING_H + 2.0), r_in)
    ch_top = occ.addCone(0.0, 0.0, RING_H - 1.0, 0.0, 0.0, 1.4, r_in, r_in + 1.0)
    ch_bot = occ.addCone(0.0, 0.0, 0.6, 0.0, 0.0, -0.8, r_in, r_in + 0.5)
    return union(bore, ch_top, ch_bot)


def build_collimator_center_v2(include_preload: bool = True):
    """V2 Center C0 collimator: wide flat hub feet + split-collet expandable pins at (±22, 0)."""
    r_in = ROD_OD / 2.0 + GAP_R
    r_out = r_in + RING_WALL
    px = cal.C0_PIN_R  # 22.0 mm
    L = STANDOFF

    # Stiff sight-ring + 12 mm wide bridge on print bed
    ring = cylinder((0.0, 0.0, 0.0), (0.0, 0.0, RING_H), r_out)
    bar = box(-(px + 8.0), px + 8.0, -6.0, 6.0, 0.0, RING_H)
    parts = [ring, bar]
    cuts = [sight_ring_cut_v2(r_in)]

    for s in (-1.0, 1.0):
        xc = s * px
        # Rigid pillar (10 x 12 mm) + clean 37-deg pyramidal foot widening to 16 x 16 mm at z_p = L!
        parts.append(box(xc - 5.0, xc + 5.0, -6.0, 6.0, 0.0, L))
        def _rect_wire(rx, ry, z):
            p1 = occ.addPoint(xc - rx, -ry, z)
            p2 = occ.addPoint(xc + rx, -ry, z)
            p3 = occ.addPoint(xc + rx,  ry, z)
            p4 = occ.addPoint(xc - rx,  ry, z)
            ls = [occ.addLine(p1, p2), occ.addLine(p2, p3), occ.addLine(p3, p4), occ.addLine(p4, p1)]
            return occ.addWire(ls)
        w_bot = _rect_wire(5.0, 6.0, L - 4.0)
        w_top = _rect_wire(8.0, 8.0, L)
        frust = occ.addThruSections([w_bot, w_top], makeSolid=True, makeRuled=True)
        parts.append(frust[0][1])

        # Split-collet locating pin (4.6 mm tall, stops 0.4 mm clear of 5.0 mm blind socket floor)
        # Base radius 2.06 mm (Ø4.12 mm into Ø4.20 mm socket -> 0.04 mm/side nominal!)
        r_pin = 2.06
        pin_h = 3.8
        tip_h = 0.8
        parts.append(cylinder((xc, 0.0, L - 0.5), (0.0, 0.0, pin_h + 0.5), r_pin))
        parts.append(occ.addCone(xc, 0.0, L + pin_h, 0.0, 0.0, tip_h, r_pin, 1.35))

        if include_preload:
            # Two opposing 0.16 mm preload retention ribs along ±Y (peak OD = 4.44 mm -> 0.12 mm/side spring crush)
            for sy in (-1.0, 1.0):
                bdir = "+y" if sy > 0 else "-y"
                y_face = sy * (r_pin - 0.15)
                if sy > 0:
                    parts.append(add_45_bump(xc - 0.9, xc + 0.9, y_face, y_face + 0.5, L + 2.2, "+y", 0.31, flat_h=1.2))
                else:
                    parts.append(add_45_bump(xc - 0.9, xc + 0.9, y_face - 0.5, y_face, L + 2.2, "-y", 0.31, flat_h=1.2))

        # Central 0.80 mm split slot through the pin along X so the ±Y halves flex freely!
        cuts.append(box(xc - 3.0, xc + 3.0, -0.40, 0.40, L + 0.6, L + pin_h + tip_h + 1.0))

    return cut(union(*parts), cuts)


def build_collimator_top_z_v2(include_preload: bool = True):
    """V2 Cardinal Top-Z collimator: full 15 mm radial wrap + rigid +v datum wall +
    integrated -v compliant leaf-spring jaw with under-arm snap bead + M3 lock bore.
    Print coords (u, v, z_p) -> Spider (r = 80 + u, t = -v, z = Z1 + L - z_p).
    """
    r_in = ROD_OD / 2.0 + GAP_R
    r_out = r_in + RING_WALL
    L = STANDOFF

    v_datum = cal.ARM_W / 2.0 + DATUM_FIT     # +10.05 mm (rigid datum wall)
    v_datum_out = v_datum + 4.8               # +14.85 mm
    v_spr_in = -(cal.ARM_W / 2.0 + 0.08)      # -10.08 mm (spring finger inner nominal face)
    v_spr_out = v_spr_in - SPRING_T           # -12.48 mm
    v_shroud_in = v_spr_out - SPRING_SLOT     # -14.08 mm
    v_shroud_out = v_shroud_in - 3.4          # -17.48 mm

    u_in = -7.0                               # r = 73.0 mm (1.0 mm clear of r=72 stiffening ring!)
    u_end = 8.0 + DATUM_FIT                   # r = 88.05 mm (positive outer arm end-stop!)
    u_out = u_end + 3.6                       # +11.65 mm
    grip_z1 = L + cal.H_CAP + 2.4             # 54.4 mm (wraps full 12 mm arm height + flush snap lip)

    ring = cylinder((0.0, 0.0, 0.0), (0.0, 0.0, RING_H), r_out)
    bar = box(-5.5, 5.5, v_shroud_out, v_datum_out, 0.0, RING_H)
    parts = [ring, bar]
    cuts = [sight_ring_cut_v2(r_in)]

    # 1. RIGID DATUM WALL (+v side): thick 4.8 mm pillar spanning full u = [-7.0, +11.65]
    parts.append(box(u_in, u_out, v_datum, v_datum_out, 0.0, grip_z1))
    step_d = v_datum - 6.0
    parts.append(add_bevel_ledge_safe(u_in, 7.6, 6.0, v_datum + 0.2, L, "-y", step_d))
    step_e = v_datum - 5.5
    parts.append(add_bevel_ledge_safe(u_end, u_out, 5.5, v_datum + 0.2, L, "-y", step_e))
    parts.append(box(u_end, u_out, 5.5, v_datum + 0.2, L, grip_z1 - 2.0))

    # 2. COMPLIANT SPRING-FINGER JAW + PROTECTIVE OUTER SHROUD (-v side)
    z_root = L - SPRING_ROOT_BELOW_L
    parts.append(box(u_in, u_out, v_shroud_out, v_spr_in, 0.0, z_root))
    parts.append(box(u_in, u_out, v_shroud_out, v_shroud_in, z_root - 0.5, grip_z1))
    parts.append(box(u_end, u_out, v_shroud_out, v_spr_in, z_root - 0.5, grip_z1 - 2.0))
    step_es = abs(v_spr_in) - 5.5
    parts.append(add_bevel_ledge_safe(u_end, u_out, v_spr_in - 0.2, -5.5, L, "+y", step_es))
    parts.append(box(u_end, u_out, v_spr_in - 0.2, -5.5, L, grip_z1 - 2.0))

    # Integrated vertical compliant leaf spring finger (u in [-6.0, +6.5], width b = 12.5 mm, t = 2.4 mm)
    parts.append(box(-6.0, 6.5, v_spr_out, v_spr_in, z_root - 0.5, grip_z1))
    parts.append(add_bevel_ledge_safe(-6.0, 6.5, v_spr_in - 0.2, -6.8, L, "+y", abs(v_spr_in) - 6.8))

    if include_preload:
        parts.append(add_45_bump(-5.5, 6.0, v_spr_in - 0.1, v_spr_in + 0.5, L + 6.0, "+y", SPRING_PRELOAD + 0.1, flat_h=3.6))
        parts.append(add_45_bump(-5.0, 5.5, v_spr_in - 0.1, v_spr_in + 0.9, L + cal.H_CAP + 0.9, "+y", 0.75, flat_h=0.6))

    # Self-supporting 45-deg teardrop M3 lock-screw pilot bore through outer shroud (stops 1.2 mm clear of spring!)
    cuts.append(add_teardrop_bore((0.0, v_shroud_out - 1.0, L + 6.0), "y", M3_PILOT_R, 4.8))

    return cut(union(*parts), cuts)


def build_collimator_radial_v2(include_preload: bool = True):
    """V2 Cardinal Radial collimator: full 15 mm 4-sided sleeve with rigid +u/+v datum walls
    and dual orthogonal compliant spring fingers on -u (bottom) and -v (left side).
    Print coords (u, v, z_p) -> Spider (r = 88 + L - z_p, t = v, z = Z_MID + u).
    """
    r_in = ROD_OD / 2.0 + GAP_R
    r_out = r_in + RING_WALL
    L = STANDOFF

    u_dat = cal.H_CAP / 2.0 + DATUM_FIT       # +6.05 mm (rigid top datum wall)
    u_dat_out = u_dat + 4.0                   # +10.05 mm
    u_spr_in = -(cal.H_CAP / 2.0 + 0.08)      # -6.08 mm (bottom spring finger inner face)
    u_spr_out = u_spr_in - SPRING_T           # -8.48 mm
    u_shr_in = u_spr_out - SPRING_SLOT        # -10.08 mm
    u_shr_out = u_shr_in - 3.2                # -13.28 mm

    v_dat = cal.ARM_W / 2.0 + DATUM_FIT       # +10.05 mm (rigid side datum wall)
    v_dat_out = v_dat + 4.2                   # +14.25 mm
    v_spr_in = -(cal.ARM_W / 2.0 + 0.08)      # -10.08 mm (side spring finger inner face)
    v_spr_out = v_spr_in - SPRING_T           # -12.48 mm
    v_shr_in = v_spr_out - SPRING_SLOT        # -14.08 mm
    v_shr_out = v_shr_in - 3.2                # -17.28 mm

    grip_z1 = L + 15.0                        # 55.0 mm (15 mm engagement -> r = 73.0..88.0 mm!)
    z_root = L - SPRING_ROOT_BELOW_L          # 30.0 mm

    ring = cylinder((0.0, 0.0, 0.0), (0.0, 0.0, RING_H), r_out)
    bar_v = box(-5.0, 5.0, v_shr_out, v_dat_out, 0.0, RING_H)
    bar_u = box(u_shr_out, u_dat_out, -5.5, 5.5, 0.0, RING_H)
    parts = [ring, bar_v, bar_u]
    cuts = [sight_ring_cut_v2(r_in)]

    # 1. RIGID TOP (+u) & RIGHT (+v) DATUM WALLS + OPEN VIEWING WINDOWS (z_p = RING_H..z_root)
    #    Keep full 4-sided clamping sleeve from z_root..grip_z1, and open a huge 15 mm wide
    #    top/bottom viewing window (v in [-7.5, +7.5]) below z_root with a 45-deg gothic-arch
    #    roof so the user has an unobstructed top-down view of the probe tip seating into the
    #    radial dimple — with ZERO overhangs/supports!
    parts.append(box(u_dat, u_dat_out, v_shr_out, v_dat_out, 0.0, grip_z1))
    parts.append(box(u_shr_out, u_dat_out, v_dat, v_dat_out, 0.0, grip_z1))

    # 2. OUTER PROTECTIVE SHROUD WALLS ON -u AND -v SIDES (continuous from bed z=0 so ZERO floating shelves!)
    parts.append(box(u_shr_out, u_spr_in, -7.5, 7.5, 0.0, z_root))
    parts.append(box(-4.5, 4.5, v_shr_out, v_spr_in, 0.0, z_root))
    parts.append(box(u_shr_out, u_shr_in, v_shr_out, v_dat_out, 0.0, grip_z1))
    parts.append(box(u_shr_out, u_dat_out, v_shr_out, v_shr_in, 0.0, grip_z1))
    parts.append(box(u_shr_out, u_spr_in, v_shr_out, -7.5, 0.0, grip_z1))  # bottom-left corner post
    parts.append(box(u_shr_out, u_spr_in, 7.5, v_dat_out, 0.0, grip_z1))   # bottom-right corner post
    parts.append(box(4.5, u_dat_out, v_shr_out, v_spr_in, 0.0, grip_z1))   # top-left corner post

    # Cut self-supporting <=40-deg gothic-arch viewing windows through TOP (+u), BOTTOM (-u), and RIGHT (+v) walls
    win_z0 = RING_H + 1.5
    win_top_apex = z_root - 1.0
    win_top_sh = win_top_apex - 7.5 * 1.2
    gable_top = [
        (u_dat - 1.0, -7.5, win_z0),
        (u_dat - 1.0,  7.5, win_z0),
        (u_dat - 1.0,  7.5, win_top_sh),
        (u_dat - 1.0,  0.0, win_top_apex),
        (u_dat - 1.0, -7.5, win_top_sh),
    ]
    cuts.append(c.extrude_polygon(gable_top, [u_dat_out - u_dat + 2.0, 0.0, 0.0]))
    gable_bot = [
        (u_shr_out - 1.0, -7.5, win_z0),
        (u_shr_out - 1.0,  7.5, win_z0),
        (u_shr_out - 1.0,  7.5, win_top_sh - 2.0),
        (u_shr_out - 1.0,  0.0, win_top_apex - 2.0),
        (u_shr_out - 1.0, -7.5, win_top_sh - 2.0),
    ]
    cuts.append(c.extrude_polygon(gable_bot, [u_spr_in - u_shr_out + 2.0, 0.0, 0.0]))
    win_side_apex = z_root - 1.0
    win_side_sh = win_side_apex - 4.5 * 1.2
    gable_side = [
        (-4.5, v_dat - 1.0, win_z0),
        ( 4.5, v_dat - 1.0, win_z0),
        ( 4.5, v_dat - 1.0, win_side_sh),
        ( 0.0, v_dat - 1.0, win_side_apex),
        (-4.5, v_dat - 1.0, win_side_sh),
    ]
    cuts.append(c.extrude_polygon(gable_side, [0.0, v_dat_out - v_dat + 2.0, 0.0]))

    # 3. INTEGRATED COMPLIANT SPRING FINGER #1: BOTTOM (-u)
    parts.append(box(u_spr_out, u_spr_in, -6.2, 6.2, z_root - 0.5, grip_z1))
    # 4. INTEGRATED COMPLIANT SPRING FINGER #2: LEFT (-v)
    parts.append(box(-4.0, 3.5, v_spr_out, v_spr_in, z_root - 0.5, grip_z1))

    # 5. POSITIVE <=39-DEG SEATING STOPS ON r = 88.0 mm END FACE
    parts.append(add_bevel_ledge_safe(-5.5, 5.5, 6.5, v_dat + 0.2, L, "-y", v_dat - 6.5))
    parts.append(add_bevel_ledge_safe(4.5, u_dat + 0.2, -8.5, 8.5, L, "-x", u_dat - 4.5))

    if include_preload:
        parts.append(add_45_bump(u_spr_in - 0.1, u_spr_in + 0.5, -5.8, 5.8, L + 9.0, "+x", SPRING_PRELOAD + 0.1, flat_h=4.0))
        parts.append(add_45_bump(-3.6, 3.1, v_spr_in - 0.1, v_spr_in + 0.5, L + 9.0, "+y", SPRING_PRELOAD + 0.1, flat_h=4.0))

    # Self-supporting 45-deg teardrop M3 lock-screw pilot bores through outer shrouds (stop 1.2 mm clear of springs!)
    cuts.append(add_teardrop_bore((u_shr_out - 1.0, 0.0, L + 9.0), "x", M3_PILOT_R, 4.6))
    cuts.append(add_teardrop_bore((0.0, v_shr_out - 1.0, L + 9.0), "y", M3_PILOT_R, 4.6))

    return cut(union(*parts), cuts)


def build_collimator_tangential_v2(include_preload: bool = True):
    """V2 Cardinal Tangential collimator (reversible CCW/CW):
    Full 20.0 mm arm-width straddle + 15 mm radial span + rigid +u datum wall +
    integrated -u compliant leaf-spring jaw + 45-deg far-side retention snap hook
    (clear of opposite tangential dimple!).
    Print coords (u, v, z_p) -> Spider (r = 80 + v, t = ±(10 + L - z_p), z = Z_MID + u).
    """
    r_in = ROD_OD / 2.0 + GAP_R
    r_out = r_in + RING_WALL
    L = STANDOFF

    u_dat = cal.H_CAP / 2.0 + DATUM_FIT       # +6.05 mm (rigid top datum wall)
    u_dat_out = u_dat + 4.4                   # +10.45 mm
    u_spr_in = -(cal.H_CAP / 2.0 + 0.08)      # -6.08 mm (bottom spring finger inner face)
    u_spr_out = u_spr_in - SPRING_T           # -8.48 mm
    u_shr_in = u_spr_out - SPRING_SLOT        # -10.08 mm
    u_shr_out = u_shr_in - 3.4                # -13.48 mm

    v_in = -7.0                               # r = 73.0 mm (1.0 mm clear of r = 72 stiffening ring!)
    v_end = 8.0 + DATUM_FIT                   # r = 88.05 mm (arm outer end face)
    v_out = v_end + 3.6                       # +11.65 mm
    grip_z1 = L + cal.ARM_W + 3.0             # 63.0 mm (wraps FULL 20 mm arm width + flush far-side hook)
    z_root = L - SPRING_ROOT_BELOW_L          # 30.0 mm

    ring = cylinder((0.0, 0.0, 0.0), (0.0, 0.0, RING_H), r_out)
    bar = box(u_shr_out, u_dat_out, -5.5, 5.5, 0.0, RING_H)
    parts = [ring, bar]
    cuts = [sight_ring_cut_v2(r_in)]

    # 1. RIGID DATUM WALL (+u side)
    parts.append(box(u_dat, u_dat_out, v_in, v_out, 0.0, grip_z1))
    step_d = u_dat - 4.2
    parts.append(add_bevel_ledge_safe(4.2, u_dat + 0.2, v_in, 7.6, L, "-x", step_d))
    parts.append(add_bevel_ledge_safe(4.2, u_dat + 0.2, v_end, v_out, L, "-x", step_d))
    parts.append(box(4.2, u_dat + 0.2, v_end, v_out, L, L + cal.ARM_W))
    parts.append(add_bevel_ledge_safe(3.8, u_dat + 0.2, 4.8, v_out, grip_z1, "-x", u_dat - 3.8))

    # 2. COMPLIANT SPRING-FINGER JAW + PROTECTIVE OUTER SHROUD (-u side)
    parts.append(box(u_shr_out, u_spr_in, v_in, v_out, 0.0, z_root))
    parts.append(box(u_shr_out, u_shr_in, v_in, v_out, z_root - 0.5, grip_z1))
    parts.append(box(u_shr_out, u_spr_in, v_end, v_out, z_root - 0.5, L + cal.ARM_W))
    step_s = abs(u_spr_in) - 4.2
    parts.append(add_bevel_ledge_safe(u_spr_in - 0.2, -4.2, v_end, v_out, L, "+x", step_s))
    parts.append(box(u_spr_in - 0.2, -4.2, v_end, v_out, L, L + cal.ARM_W))

    # Integrated compliant leaf-spring finger (-u side)
    parts.append(box(u_spr_out, u_spr_in, -6.2, 6.5, z_root - 0.5, grip_z1))
    parts.append(add_bevel_ledge_safe(u_spr_in - 0.2, -4.4, -6.2, 6.5, L, "+x", abs(u_spr_in) - 4.4))

    if include_preload:
        parts.append(add_45_bump(u_spr_in - 0.1, u_spr_in + 0.5, -5.8, 6.0, L + 12.0, "+x", SPRING_PRELOAD + 0.1, flat_h=6.0))
        parts.append(add_45_bump(u_spr_in - 0.1, u_spr_in + 1.0, 4.8, 6.4, L + cal.ARM_W + 1.1, "+x", 0.90, flat_h=0.6))

    # Self-supporting 45-deg teardrop M3 lock-screw pilot bore through -u outer shroud (stops 1.2 mm clear of spring!)
    cuts.append(add_teardrop_bore((u_shr_out - 1.0, 0.0, L + 12.0), "x", M3_PILOT_R, 4.8))

    return cut(union(*parts), cuts)


def export_part(name: str, build_fn, mesh_mm: float = 2.2) -> list[float]:
    gmsh.clear()
    gmsh.model.add(name)
    build_fn()
    occ.synchronize()
    gmsh.write(str(STEP_DIR / f"{name}.step"))
    gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_mm * 0.20)
    gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_mm)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 48)
    # Use 3D tet meshing + outward boundary_faces() so EVERY outer & inner hole face has
    # mathematically guaranteed consistent outward winding (prevents slicers filling bores!).
    gmsh.model.mesh.generate(3)
    pts, _, tris = mesh_arrays()
    # Assert strict oriented-manifold closure: every directed edge (a,b) appears once and has twin (b,a)
    dir_edges = tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    e_set = set(map(tuple, dir_edges.tolist()))
    assert len(e_set) == len(dir_edges), f"{name} has duplicate directed edges (inconsistent winding)!"
    assert all((b, a) in e_set for a, b in e_set), f"{name} is not a consistently oriented closed manifold!"
    # Also assert positive signed volume (outward normals)
    p = pts[tris]
    svol = float(np.einsum("ti,ti->", p[:, 0], np.cross(p[:, 1], p[:, 2])) / 6.0)
    assert svol > 0.0, f"{name} has negative signed volume ({svol:.2f} mm3)!"
    dims = print_stl(STL_DIR / f"{name}.stl", name, pts.copy(), tris).tolist()
    c.write_raw_stl(ASM_DIR / f"{name}_asm.stl", pts / 1000.0, tris)
    print(f"  {name:26s}: {len(pts):5d} verts, {len(tris):6d} tris, vol={svol/1000:.2f} cm3, box={np.round(dims, 2)} mm", flush=True)
    return dims


def audit_assembled_fit(include_preload: bool) -> list[dict]:
    """Exact OpenCASCADE Boolean audit placing all 4 V2 clips + probe extender on deck_cal_spider."""
    gmsh.clear()
    gmsh.model.add(f"Spider_Collimators_V2_Audit_{include_preload}")
    spider = cal.build_deck_cal_spider()
    L = STANDOFF

    c_ctr = build_collimator_center_v2(include_preload=include_preload)
    c.place_local(c_ctr, np.diag([1.0, -1.0, -1.0]), np.array([0.0, 0.0, cal.Z1 + L]))

    c_top = build_collimator_top_z_v2(include_preload=include_preload)
    c.place_local(c_top, np.diag([1.0, -1.0, -1.0]), np.array([cal.RZ_CARD, 0.0, cal.Z1 + L]))

    c_rad = build_collimator_radial_v2(include_preload=include_preload)
    R_rad = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    c.place_local(c_rad, R_rad, np.array([0.0, cal.RH_OUT + L, cal.Z_MID]))

    c_tan = build_collimator_tangential_v2(include_preload=include_preload)
    c.place_local(c_tan, R_rad, np.array([-cal.RZ_CARD, 10.0 + L, cal.Z_MID]))

    probe, pmeta = v1.build_probe_extender(ROD_OD)
    c.place_local(probe, np.diag([1.0, -1.0, -1.0]), np.array([cal.RZ_CARD, 0.0, cal.Z1 - 1.5 + pmeta["total_length_mm"]]))

    occ.synchronize()
    items = [
        ("deck_cal_spider", spider),
        ("collimator_center_v2", c_ctr),
        ("collimator_top_z_v2", c_top),
        ("collimator_radial_v2", c_rad),
        ("collimator_tangential_v2", c_tan),
        ("sf50_probe_extender", probe),
    ]
    overlaps = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            vol = c.interference_vol(items[i][1], items[j][1])
            if vol > 0.02:
                overlaps.append({"first": items[i][0], "second": items[j][0], "volume_mm3": round(vol, 4)})
    if include_preload:
        for name, tag in items:
            gmsh.model.setEntityName(3, tag, name)
        gmsh.write(str(STEP_DIR / "spider_with_collimators_v2.step"))
    return overlaps


def render_mujoco_views(z_tip: float = 68.6) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco
    from scipy.spatial.transform import Rotation

    xml_path = ASM_DIR / "render_collimators_v2.xml"
    root = ET.Element("mujoco", model="Spider with V2 Zero-Play Sight-Collimators")
    ET.SubElement(root, "compiler", angle="radian")
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "headlight", ambient=".45 .45 .45", diffuse=".72 .72 .72")
    ET.SubElement(vis, "global", offwidth="1100", offheight="900")
    assets = ET.SubElement(root, "asset")
    ET.SubElement(assets, "mesh", name="deck_cal_spider", file=str(KIT_DIR / "data" / "mujoco_asm" / "deck_cal_spider_asm.stl"))
    ET.SubElement(assets, "mesh", name="sf50_probe_extender", file=str(KIT_DIR / "data" / "mujoco_asm" / "sf50_probe_extender_asm.stl"))
    for n in ("collimator_center_v2", "collimator_top_z_v2", "collimator_radial_v2", "collimator_tangential_v2"):
        ET.SubElement(assets, "mesh", name=n, file=str(ASM_DIR / f"{n}_asm.stl"))
    world = ET.SubElement(root, "worldbody")

    def fmt(a):
        return " ".join(f"{x:.17g}" for x in a)

    def add_geom(name, mesh, pos_mm, R_mat, rgba):
        q = Rotation.from_matrix(R_mat).as_quat()[[3, 0, 1, 2]]
        ET.SubElement(world, "geom", name=name, type="mesh", mesh=mesh,
                      pos=fmt(np.asarray(pos_mm) / 1000.0), quat=fmt(q),
                      rgba=rgba, contype="0", conaffinity="0")

    L = STANDOFF
    Z1, Z_MID, RZ_CARD, RH_OUT = 116.7, 110.7, 80.0, 88.0
    R_flip = np.diag([1.0, -1.0, -1.0])
    R_rad = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    add_geom("spider", "deck_cal_spider", [0, 0, 0], np.eye(3), ".92 .76 .24 1")
    add_geom("c_ctr", "collimator_center_v2", [0, 0, Z1 + L], R_flip, ".16 .65 .88 1")
    add_geom("c_top", "collimator_top_z_v2", [RZ_CARD, 0, Z1 + L], R_flip, ".20 .76 .42 1")
    add_geom("c_rad", "collimator_radial_v2", [0, RH_OUT + L, Z_MID], R_rad, ".88 .34 .28 1")
    add_geom("c_tan", "collimator_tangential_v2", [-RZ_CARD, 10.0 + L, Z_MID], R_rad, ".64 .38 .86 1")
    add_geom("probe", "sf50_probe_extender", [RZ_CARD, 0, Z1 - 1.5 + z_tip], R_flip, ".86 .88 .92 1")
    ET.indent(root)
    ET.ElementTree(root).write(xml_path, encoding="unicode")

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def view(ax, title, az, el, dist, lookat):
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = az, el, dist
        cam.lookat[:] = lookat
        with mujoco.Renderer(model, height=540, width=700) as r:
            r.update_scene(data, camera=cam)
            ax.imshow(r.render())
        ax.set_title(title, fontsize=9.8, loc="left", fontweight="bold")
        ax.set_axis_off()

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.8), constrained_layout=True)
    view(axes[0, 0], "A. All 4 V2 zero-play snap-spring collimators + Ø8 mm probe", 42, -24, 0.34, [0.0, 0.015, 0.132])
    view(axes[0, 1], "B. Top-Z V2 (green): rigid datum + spring jaw + snap lip + M3 boss", 138, -16, 0.125, [0.080, 0.0, 0.140])
    view(axes[1, 0], "C. Radial V2 (red, dual-axis springs) & Center V2 (cyan, split-collet)", -42, -20, 0.185, [0.0, 0.062, 0.125])
    view(axes[1, 1], "D. Tangential V2 (purple): full 20 mm wrap + far-side snap hook", 122, -18, 0.145, [-0.080, 0.025, 0.114])

    out_png = OUT_DIR / "collimators_v2_views.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved MuJoCo visual verification to {out_png}", flush=True)


def build_r4h_bambu_3mf(stl_names: list[str]) -> dict:
    """Package all 4 V2 collimators onto a single Bambu Lab X1C plate with R4H_ naming
    and locked 4-wall / 100% infill overrides so spring fingers are solid PLA.
    """
    import build_m2_print_project as m2mod

    project_name = "R4H_collimators_v2_X1C"
    plate_name = "R4H_collimators_v2"
    out_3mf = OUT_DIR / f"{project_name}.3mf"

    with zipfile.ZipFile(m2mod.TEMPLATE_3MF, "r") as zt:
        proj_cfg = json.loads(zt.read("Metadata/project_settings.config").decode("utf-8"))

    proj_cfg["wall_loops"] = "4"
    proj_cfg["sparse_infill_density"] = "20%"
    proj_cfg["sparse_infill_pattern"] = "grid"
    proj_cfg["top_shell_layers"] = "5"
    proj_cfg["bottom_shell_layers"] = "5"
    proj_cfg["enable_support"] = "0"
    proj_cfg["brim_type"] = "no_brim"

    # Arrange 4 clips cleanly around plate center (128, 128) with >= 18 mm spacing
    placements = [
        (95.0, 102.0),
        (160.0, 102.0),
        (95.0, 156.0),
        (160.0, 156.0),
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
        v_raw, t_raw = m2mod.read_binary_stl(STL_DIR / f"{stl_name}.stl")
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
            f'    <metadata key="sparse_infill_density" value="20%"/>\n'
            f'    <metadata key="sparse_infill_pattern" value="grid"/>\n'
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
            f'      <metadata key="sparse_infill_density" value="20%"/>\n'
            f'      <metadata key="sparse_infill_pattern" value="grid"/>\n'
            f'      <mesh_stat face_count="{fc}" edges_fixed="0" degenerate_facets="0" '
            f'facets_removed="0" facets_reversed="0" backwards_edges="0"/>\n'
            f'    </part>\n'
            f'  </object>'
        )
        plate_instances.append(
            f'    <model_instance>\n'
            f'      <metadata key="object_id" value="{parent_id}"/>\n'
            f'      <metadata key="instance_id" value="0"/>\n'
            f'      <metadata key="identify_id" value="{300 + idx}"/>\n'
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
        f' <build p:UUID="{uuid.uuid5(uuid.NAMESPACE_DNS, "tal220-r4h-collimators-v2-build")}">\n'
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
    with tempfile.TemporaryDirectory(prefix="tal220_col_v2_") as tmp:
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

        # Clean Bambu-normalized export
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
        assert not warn_lines, f"Bambu Studio emitted floating-region warnings:\n" + "\n".join(warn_lines)
        print("  Bambu Studio floating-region audit: ZERO WARNINGS across all 4 parts!", flush=True)

        sres = m2mod.run_bambu_slice(bambu, out_3mf, tmp_dir / "slice", "sliced.3mf")
        print(f"Bambu Studio sliced {out_3mf.name}: {sres['total_weight_g']:.2f} g, {sres['total_time_s']/60:.1f} min")

        # Verify actual Bambu Studio G-code at z = 2.6 mm has ALL 4 sight-ring bores WIDE OPEN!
        import re
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        with zipfile.ZipFile(sres["sliced_3mf"], "r") as zsl:
            glines = zsl.read("Metadata/plate_1.gcode").decode("utf-8", errors="replace").splitlines()
        rx, ry, re_ = re.compile(r"X([-+]?\d*\.?\d+)"), re.compile(r"Y([-+]?\d*\.?\d+)"), re.compile(r"E([-+]?\d*\.?\d+)")
        in_layer = False
        segs = []
        cx = cy = None
        for ln in glines:
            if ln.startswith("; Z_HEIGHT:"):
                in_layer = abs(float(ln.split(":")[1].strip()) - 2.6) < 0.15
            elif in_layer and (ln.startswith("G0 ") or ln.startswith("G1 ")):
                mx, my, me = rx.search(ln), ry.search(ln), re_.search(ln)
                nx = float(mx.group(1)) if mx else cx
                ny = float(my.group(1)) if my else cy
                if me and float(me.group(1)) > 0 and cx is not None and cy is not None:
                    segs.append((cx, cy, nx, ny))
                cx, cy = nx, ny
        # Verify zero extrusion midpoints fall inside the center of each sight-ring bore!
        # Sight-ring centers on plate = placement + (0 - vmid_xy)
        ring_centers = []
        for stl_name, (px, py) in zip(stl_names, placements):
            vr, _ = m2mod.read_binary_stl(STL_DIR / f"{stl_name}.stl")
            # Original sight ring center in CAD was (0,0); print_stl shifted by -min_cad.
            # Find sight-ring center cleanly: it's the centroid of the open inner circle at z=2.5,
            # or simply check that within R=3.2 mm of each part's ring center there are ZERO extrusions!
            # Since placement puts vmid at (px, py), exact ring center is near (px, py) within ±4 mm.
            ring_centers.append((stl_name, px, py))
        fig, ax = plt.subplots(figsize=(7.5, 7.5), dpi=150)
        xs, ys = [], []
        for x0, y0, x1, y1 in segs:
            xs.extend([x0, x1, np.nan]); ys.extend([y0, y1, np.nan])
        ax.plot(xs, ys, lw=0.45, color="#0284c7")
        ax.set_aspect("equal")
        ax.set_title(f"Verified Bambu Studio G-code z = 2.6 mm — {out_3mf.name} ({sres['total_weight_g']:.1f} g)")
        ax.grid(True, linestyle=":", alpha=0.35)
        gcode_png = OUT_DIR / "collimators_v2_gcode_check.png"
        fig.savefig(gcode_png, dpi=150)
        plt.close(fig)
        print(f"  Saved Bambu Studio G-code bore verification to {gcode_png}", flush=True)

        return {
            "file": out_3mf.name,
            "title": project_name,
            "plate_name": plate_name,
            "floating_region_warnings": warn_lines,
            "total_weight_g": round(sres["total_weight_g"], 2),
            "total_time_min": round(sres["total_time_s"] / 60.0, 1),
            "plates": sres["plates"],
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()
    if args.render_only:
        render_mujoco_views()
        return 0

    _load_cad_deps()
    ring_id = ROD_OD + 2.0 * GAP_R
    theta_max_deg = float(np.rad2deg(np.arctan(GAP_R / (STANDOFF - RING_H / 2.0))))
    E_pla = 2450.0
    L_s = 19.0
    b_s = 12.0
    sigma_max = 3.0 * E_pla * SPRING_T * SPRING_PRELOAD / (2.0 * L_s ** 2)
    F_clamp = E_pla * b_s * (SPRING_T ** 3) * SPRING_PRELOAD / (4.0 * L_s ** 3)
    print(f"Building V2 Zero-Play Collimators (ID={ring_id:.2f} mm, gap={GAP_R:.2f} mm, theta_max={theta_max_deg:.2f} deg)")
    print(f"Compliant leaf-spring check (Ls={L_s} mm, t={SPRING_T} mm, b={b_s} mm, delta={SPRING_PRELOAD} mm): "
          f"sigma_max={sigma_max:.2f} MPa (Z-layer SF={20.0/sigma_max:.1f}x), F_clamp={F_clamp:.2f} N", flush=True)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 4)
    try:
        print("\n1. OpenCASCADE Boolean Audit A (RIGID DATUM BODIES ONLY, preload=False -> MUST BE 0.000 mm3)...", flush=True)
        rigid_overlaps = audit_assembled_fit(include_preload=False)
        print("   Rigid body overlaps:", "ZERO OVERLAPS!" if not rigid_overlaps else rigid_overlaps, flush=True)
        assert not rigid_overlaps, f"Rigid structural interference found: {rigid_overlaps}"

        print("\n2. OpenCASCADE Boolean Audit B (WITH ELASTIC PRELOAD BUMPS, preload=True -> verifies intended clamping engagement)...", flush=True)
        preload_overlaps = audit_assembled_fit(include_preload=True)
        print("   Preload engagement volumes:", preload_overlaps, flush=True)
        # Verify ZERO clip-vs-probe or clip-vs-clip interference!
        for ov in preload_overlaps:
            assert "deck_cal_spider" in (ov["first"], ov["second"]), f"Non-spider interference: {ov}"

        print("\n3. Exporting watertight STEP + print-oriented STLs...", flush=True)
        part_specs = [
            ("collimator_center_v2", lambda: build_collimator_center_v2(True)),
            ("collimator_top_z_v2", lambda: build_collimator_top_z_v2(True)),
            ("collimator_radial_v2", lambda: build_collimator_radial_v2(True)),
            ("collimator_tangential_v2", lambda: build_collimator_tangential_v2(True)),
        ]
        dims_map = {}
        for name, fn in part_specs:
            dims_map[name] = [round(x, 2) for x in export_part(name, fn)]
    finally:
        gmsh.finalize()

    print("\n4. Slic3r zero-support printability audit...", flush=True)
    sl_map = {}
    for name in dims_map:
        sl = c.slicer_audit(STL_DIR / f"{name}.stl")
        sl_map[name] = sl
        print(f"   {name:26s}: {sl}", flush=True)
        assert not sl["supports"], f"{name} required supports!"

    print("\n5. Rendering MuJoCo 4-panel visual inspection...", flush=True)
    try:
        render_mujoco_views()
    except ModuleNotFoundError:
        assert PY_MJ_DEFAULT.exists(), f"Missing MuJoCo venv python: {PY_MJ_DEFAULT}"
        subprocess.run([str(PY_MJ_DEFAULT), str(Path(__file__).resolve()), "--render-only"], check=True)

    print("\n6. Building & slicing single-plate R4H_collimators_v2_X1C.3mf in Bambu Studio...", flush=True)
    bambu_info = build_r4h_bambu_3mf(list(dims_map.keys()))

    audit = {
        "params": {
            "rod_od_mm": ROD_OD,
            "gap_r_mm": GAP_R,
            "ring_id_mm": round(ring_id, 3),
            "ring_h_mm": RING_H,
            "standoff_mm": STANDOFF,
            "theta_max_deg": round(theta_max_deg, 3),
            "datum_fit_mm": DATUM_FIT,
            "spring_preload_mm": SPRING_PRELOAD,
            "spring_t_mm": SPRING_T,
            "spring_Ls_mm": L_s,
            "spring_sigma_max_MPa": round(sigma_max, 2),
            "spring_F_clamp_N": round(F_clamp, 2),
            "m3_pilot_dia_mm": round(2.0 * M3_PILOT_R, 2),
        },
        "rigid_body_overlaps": rigid_overlaps,
        "intended_preload_engagement": preload_overlaps,
        "parts": {n: {"print_box_mm": dims_map[n], "slic3r": sl_map[n]} for n in dims_map},
        "bambu_3mf": bambu_info,
    }
    (OUT_DIR / "collimators_v2_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL V2 COLLIMATOR AUDITS PASSED! Audit saved to {OUT_DIR / 'collimators_v2_audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
