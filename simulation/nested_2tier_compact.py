"""Parametric 3-part compact ground-seated printable CAD, clearance/access audits,
coupled 3D solid FEM, and Slic3r audit for the Compact Ground-Seated Nested 2-Tier
(3+3) Monolithic-Slot TAL220 sensor.

Key geometric iteration over v2 (nested_2tier_revised, Ø212 x 132.7 mm):
1. Tier-2 vertical beams are inverted (M4 live end at bottom, M5 dead + cable at top)
   and pulled all the way down to ground level (z = 0.0 mm), eliminating the 24 mm
   bottom pedestal and all underside cable raceways.
2. The Tier-2 cables exit upward from z = 80.0 mm into open air below the top flange
   plane (z = 104.7 mm), sharing the 24.7 mm vertical headroom already occupied by
   Tier-1 and the Deck in the interleaved sectors.
3. Radii are compacted (R1 = R2 = 60 mm, OD = Ø180 mm) with exact 60 deg interleaving,
   cutting bounding cylinder volume by ~43% and filament by ~48%.
4. All three printed parts are simplified:
   - Base: thin 10 mm flat plate + 3 short ground-seated lugs (total height 26 mm vs 51 mm)
     with open tangential M4 bolt bays and zero cable tunnels.
   - Mid-Plate: Ø180 x 25 mm slotted plate + minimal 2 mm Tier-1 dead-end pads;
     upper M5 driver access is an open-top U-channel (only 3 lower gabled tunnels remain).
   - Deck: compact 3-lobed flange (Ø168 x 10 mm) connecting the Ø80 mm center flange to
     the three Tier-1 live pads with zero cutout windows and open overhead clearance
     above all three Tier-2 cables.
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import gmsh
import numpy as np
from scipy.linalg import block_diag
from scipy.sparse import coo_matrix, triu
from scipy.sparse.linalg import splu

from cad_model import boundary_faces, box, cell as cad_cell, cut, cylinder, mesh_arrays, occ, print_stl, union
from cell_port import SCALE_LENGTH, cell_port, constitutive, tetrahedra
import layout as L

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "cad" / "nested_2tier_compact"

G = 9.80665
MASS = 2.4917330153589488
SCALE = np.r_[np.full(3, SCALE_LENGTH), np.ones(3)]
W_BOX = np.r_[L.LOAD_LIMITS[:3] / SCALE_LENGTH, L.LOAD_LIMITS[3:]]
CORNERS = np.array([W_BOX * np.array(s) for s in itertools.product((-1, 1), repeat=6)])
W_GRAV = np.array([0., 0., 0., 0., 0., -MASS * G])

# --- Dimensional contract (mm) ---
RAD = 90.0              # Ø180 mm outer envelope (down from Ø212 mm!)
RIM_BOLT = 82.0         # Ø164 mm rim M6 bolt circle
CENTER_BOLT = 40.0      # Ø80 mm standard center M6 flange bolt circle
BEAM_W = L.BEAM_WIDTH   # 12.7 mm
HALF_W = BEAM_W / 2.0   # 6.35 mm

BASE_Z0 = 0.0           # Ground / mounting plane
BASE_Z1 = 13.0          # Continuous-rim 13 mm ground-level Base (beam drops through to z = 0.0 mm — ZERO pedestal!)
T2_Z0 = 0.0             # Tier-2 live (M4) end sits FLUSH at ground level z = 0.0 mm!
T2_Z1 = T2_Z0 + 80.0    # 80.0 mm (top dead M5 end + cable exit!)
LUG_Z1 = 26.5           # Short Base lug rises only 13.5 mm above the 13 mm Base plate (M4 holes at z=5, 20)

MID_Z0 = 55.0           # 25 mm tall Mid-Plate spans 55..80 mm (clamps Tier-2 M5 holes at z=60, 75!)
MID_Z1 = 80.0
BOSS_Z1 = 82.0          # Minimal 2 mm Tier-1 dead-end pads on top of Mid-Plate (zero supports!)

T1_Z0 = BOSS_Z1         # 82.0 mm
T1_Z1 = T1_Z0 + BEAM_W  # 94.7 mm

DECK_Z0 = T1_Z1         # 94.7 mm (flat underside rests directly on Tier-1 live faces!)
DECK_Z1 = DECK_Z0 + 10.0  # 104.7 mm physical top flange (24.7 mm headroom above T2_Z1=80!)

# Radial & angular placement (mm, deg)
R1 = 60.0               # Tier-1 horizontal beams radial center
T1_SHIFT = -35.0        # Beam spans t in [-40, +40] mm symmetrically
R2 = 60.0               # Tier-2 vertical beams radial center (matches R1!)
T2_CLOCK_OFFSET = 60.0  # Exact symmetric 60 deg interleaving

# Monolithic parallelogram radial flexure slot on Mid-Plate (clamping Tier-2 DEAD face at t=+12.7!)
# Tier-2 body occupies t in [0, +12.7], r in [R2-6.35, R2+6.35].
# Inverted orientation: x2 = +ez, y2 = -er, z2 = -et -> live face (+z2) at t=0, dead face (-z2) at t=+12.7!
SHUTTLE_T0 = BEAM_W                 # 12.7 mm (dead face of Tier-2!)
SHUTTLE_T1 = BEAM_W + 13.0          # 25.7 mm (13 mm thick shuttle for M5x25 bolts)
BLADE_LEN = 30.0                    # 30 mm blade length (matches v2 (t/L)^3 stiffness)
BLADE_T0 = BEAM_W - BLADE_LEN       # -17.3 mm
BLADE_THICK = 2.3                   # 2.3 mm radial blade thickness (5 perimeters @ 0.45 mm)
BLADE_GAP_R = 2.3                   # Radial clearance between TAL220 side and blades
BLADE_R_IN0 = R2 - HALF_W - BLADE_GAP_R - BLADE_THICK   # 49.05 mm
BLADE_R_IN1 = R2 - HALF_W - BLADE_GAP_R                 # 51.35 mm
BLADE_R_OUT0 = R2 + HALF_W + BLADE_GAP_R                # 68.65 mm
BLADE_R_OUT1 = R2 + HALF_W + BLADE_GAP_R + BLADE_THICK  # 70.95 mm
SLOT_WIN_R0 = BLADE_R_IN0 - 4.2                         # 44.85 mm
SLOT_WIN_R1 = BLADE_R_OUT1 + 4.2                        # 75.15 mm
SLOT_WIN_T1 = SHUTTLE_T1 + 12.0                         # 37.7 mm (open M5 bolt & driver pocket)

ROOT_RADIUS = 1.8
M4_TOOL_RADIUS = 4.0     # Ø8.0 mm M4 driver/socket envelope (clears z=0 at z=5 by 1.0 mm!)
M5_TOOL_RADIUS = 4.5     # Ø9.0 mm M5 driver/socket envelope
M5_TUNNEL_RADIUS = 4.8   # Ø9.6 mm gabled tunnel core for M5 insertion
CABLE_HALF = 2.5         # 5.0 mm square conservative cable envelope (matches v2 revised!)
CABLE_BEND_RADIUS = 6.0  # 6.0 mm centerline bend radius (matches v2 revised!)
CABLE_STRAIGHT = 14.0    # 14.0 mm straight exit (matches v2 revised!)


def place_local(tag, R_mat, origin_mm):
    M = np.eye(4)
    M[:3, :3] = R_mat
    M[:3, 3] = origin_mm
    occ.affineTransform([(3, tag)], M.ravel().tolist())
    return tag


def sector_basis(deg):
    th = np.deg2rad(deg)
    er = np.array([np.cos(th), np.sin(th), 0.])
    et = np.array([-np.sin(th), np.cos(th), 0.])
    ez = np.array([0., 0., 1.])
    return er, et, ez


def extrude_edges(edges, direction):
    face = occ.addPlaneSurface([occ.addCurveLoop(edges)])
    volumes = [tag for dim, tag in occ.extrude([(2, face)], *direction) if dim == 3]
    (volume,) = volumes
    return volume


def extrude_polygon(vertices, direction):
    points = [occ.addPoint(*p) for p in vertices]
    edges = [occ.addLine(a, b) for a, b in zip(points, points[1:] + points[:1])]
    return extrude_edges(edges, direction)


def round_vertical_edges(volume, xy, z0, z1, radius=ROOT_RADIUS):
    occ.synchronize()
    faces = gmsh.model.getBoundary([(3, volume)], oriented=False)
    edges = gmsh.model.getBoundary(faces, combined=False, oriented=False)
    selected = []
    for dim, tag in set(edges):
        lo, hi = np.reshape(occ.getBoundingBox(dim, tag), (2, 3))
        if np.allclose([lo[2], hi[2]], [z0, z1], atol=2e-6) and any(
            np.allclose(lo[:2], corner, atol=2e-6) and np.allclose(hi[:2], corner, atol=2e-6)
            for corner in xy
        ):
            selected.append(tag)
    if len(selected) != len(xy):
        raise RuntimeError(f"Expected {len(xy)} vertical edges, found {len(selected)}")
    [(dim, rounded)] = occ.fillet([volume], sorted(selected), [radius])
    assert dim == 3
    return rounded


def layout_channels():
    t1, t2 = [], []
    for k in range(3):
        # Tier 1 (top, horizontal): x1 = et, y1 = -er, z1 = ez
        er, et, ez = sector_basis(120.0 * k)
        R1_mat = np.column_stack([et, -er, ez])
        orig1 = R1 * er + T1_SHIFT * et + (T1_Z0 + HALF_W) * ez
        live1 = orig1 + HALF_W * ez
        dead1 = orig1 + 62.5 * et - HALF_W * ez
        t1.append({"name": f"T1_{k+1}", "deg": 120.0 * k, "R": R1_mat,
                   "origin": orig1, "live_face": live1, "dead_seat": dead1,
                   "er": er, "et": et, "ez": ez})

        # Tier 2 (bottom, vertical, INVERTED):
        # x2 = +ez (live M4 bottom at z=0, dead M5 + cable top at z=80)
        # y2 = -er (radial lateral axis)
        # z2 = -et (sensing axis tangential; live face +z2 at t=0 on Base lug, dead face -z2 at t=12.7 on Mid-Plate shuttle!)
        deg2 = 120.0 * k + T2_CLOCK_OFFSET
        er2, et2, ez2 = sector_basis(deg2)
        R2_mat = np.column_stack([ez2, -er2, -et2])
        orig2 = R2 * er2 + HALF_W * et2 + (T2_Z0 + 5.0) * ez2
        live2 = orig2 + HALF_W * (-et2)                  # t=0.0 mm, z=5.0 mm (on Base lug!)
        dead2 = orig2 + 62.5 * ez2 - HALF_W * (-et2)     # t=12.7 mm, z=67.5 mm (on Mid-Plate shuttle!)
        t2.append({"name": f"T2_{k+1}", "deg": deg2, "R": R2_mat,
                   "origin": orig2, "live_face": live2, "dead_seat": dead2,
                   "er": er2, "et": et2, "ez": ez2})
    return t1, t2


def reinforce_base_lug(lug):
    """Quarter-round root fillets along all 3 free faces (-r, +r, -t) of the short Base lug at z=BASE_Z1."""
    a = ROOT_RADIUS
    z = BASE_Z1
    roots = []
    # Lug spans r in [R2-11, R2+11], t in [-14, 0], z in [0, LUG_Z1]
    for axis, along, origin in (
        (np.array([-1., 0, 0]), [0., 14., 0], [R2 - 11., -14., z]),
        (np.array([1., 0, 0]), [0., 14., 0], [R2 + 11., -14., z]),
        (np.array([0., -1., 0]), [22., 0., 0], [R2 - 11., -14., z]),
    ):
        def point(u, h):
            return occ.addPoint(*(np.array(origin) + u * axis + [0., 0., h]))

        p0, p1, p2, p3, p4 = [point(u, h) for u, h in
                              [(-0.3, -0.3), (a, -0.3), (a, 0), (0, a), (-0.3, a)]]
        center = point(a, a)
        roots.append(extrude_edges([occ.addLine(p0, p1), occ.addLine(p1, p2),
                                    occ.addCircleArc(p2, center, p3), occ.addLine(p3, p4),
                                    occ.addLine(p4, p0)], along))
    return union(lug, *roots)


def base_m4_tunnel(z_hole):
    """45-degree gabled lower M4 tool tunnel (r=4.3 mm -> apex at z=11.08 mm < BASE_Z1=13 mm).
    Preserves a continuous 360-degree solid outer rim on the Base while keeping 100% zero-support printability."""
    t0 = -(RAD + 5.0)
    t1 = -14.0
    r = R2
    rad = 4.3
    a = rad / np.sqrt(2)
    roof = extrude_polygon([(r - a, t0, z_hole + a), (r + a, t0, z_hole + a),
                            (r, t0, z_hole + 2 * a)], [0., t1 - t0, 0.])
    core = cylinder((r, t0, z_hole), (0., t1 - t0, 0.), rad)
    return union(core, roof)


def build_base(t2):
    """Continuous-rim 13 mm ground-level Base plate (z=0..13) + 3 short vertical lugs (z=0..26.5).

    Each Tier-2 vertical beam drops cleanly through a pocket down to ground level z=0.0 mm
    (zero pedestal!). The upper M4 bolt (z=20) sits in open air above the 13 mm plate; the
    lower M4 bolt (z=5) enters via a single support-free 45-degree gabled rim tunnel, keeping
    the outer ring continuous and stiff with zero underside cable raceways.
    """
    plate = cylinder((0., 0., BASE_Z0), (0., 0., BASE_Z1 - BASE_Z0), RAD)
    lugs = []
    cuts = [cylinder((0., 0., BASE_Z0 - 1.0), (0., 0., BASE_Z1 - BASE_Z0 + 2.0), 14.0)]
    # Center Ø80 mm M6 flange bolt circle (6 holes)
    for a in np.deg2rad(np.arange(0, 360, 60)):
        cuts.append(cylinder((CENTER_BOLT * np.cos(a), CENTER_BOLT * np.sin(a), BASE_Z0 - 1.0),
                             (0., 0., BASE_Z1 - BASE_Z0 + 2.0), 3.3))
    # Rim Ø164 mm M6 bolt circle (6 holes clocked clear of the 3 lower M4 tunnels!)
    for k in range(3):
        for off in (14.0, 56.0):
            a = np.deg2rad(120.0 * k + T2_CLOCK_OFFSET + off)
            cuts.append(cylinder((RIM_BOLT * np.cos(a), RIM_BOLT * np.sin(a), BASE_Z0 - 1.0),
                                 (0., 0., BASE_Z1 - BASE_Z0 + 2.0), 3.3))

    for ch in t2:
        R_sec = np.column_stack([ch["er"], ch["et"], ch["ez"]])
        # Sturdy short vertical lug against Tier-2 live face (+z2 at t=0): r in [R2-11, R2+11], t in [-14, 0], z in [0, LUG_Z1]
        lug = box(R2 - 11.0, R2 + 11.0, -14.0, 0.0, BASE_Z0, LUG_Z1)
        lug = reinforce_base_lug(lug)
        place_local(lug, R_sec, np.zeros(3))
        lugs.append(lug)

        # Through-pocket for Tier-2 beam to sit FLUSH on ground z=0.0 mm!
        beam_pocket = box(R2 - HALF_W - 0.5, R2 + HALF_W + 0.5, 0.0, BEAM_W + 0.8, BASE_Z0 - 1.0, BASE_Z1 + 1.0)
        place_local(beam_pocket, R_sec, np.zeros(3))
        cuts.append(beam_pocket)

        # Lower M4 gabled driver tunnel at z=5 mm (upper M4 at z=20 mm is in open air above BASE_Z1=13!)
        tun = base_m4_tunnel(T2_Z0 + 5.0)
        place_local(tun, R_sec, np.zeros(3))
        cuts.append(tun)

        # Two straight horizontal M4 through-bores through the 14 mm lug at z=5 and z=20 mm (M4x25 screws!)
        for z_hole in (T2_Z0 + 5.0, T2_Z0 + 20.0):
            hb = cylinder((R2, -16.0, z_hole), (0., 18.0, 0.), 2.25)
            place_local(hb, R_sec, np.zeros(3))
            cuts.append(hb)

    return cut(union(plate, *lugs), cuts)


def rounded_slots(height):
    """Round the roots and shuttle-side ends while retaining the 2.3 mm blade land."""
    a, b, c, d = SLOT_WIN_R0, BLADE_R_IN0, BLADE_R_OUT1, SLOT_WIN_R1
    t0, t1, t2 = BLADE_T0, SHUTTLE_T1, SLOT_WIN_T1
    polygon = [(a, t0), (b, t0), (b, t1), (c, t1),
               (c, t0), (d, t0), (d, t2), (a, t2)]
    outer = extrude_polygon([(r, t, -1.) for r, t in polygon], [0., 0., height + 2.])
    corners = [polygon[i] for i in (0, 1, 4, 5, 6, 7)]
    outer = round_vertical_edges(outer, corners, -1., height + 1., radius=ROOT_RADIUS)
    lo, hi = BLADE_R_IN1, BLADE_R_OUT0
    inside = box(lo, hi, t0, SHUTTLE_T0, -1., height + 1.)
    corners = [(r, t) for r in (lo, hi) for t in (t0, SHUTTLE_T0)]
    inside = round_vertical_edges(inside, corners, -1., height + 1., radius=ROOT_RADIUS)
    return outer, inside


def shuttle_driver_access(z_local, height, open_rim=False):
    """M5 driver access from outer rim into shuttle pocket.

    - Lower M5 hole (z_local=5): 9.6 mm circular core + 45 deg gable (100% support-free!).
    - Upper M5 hole (z_local=20): open-top U-channel (radius 4.8 mm, opens cleanly at z=height=25 mm, zero roof!).
    - If open_rim=True: single full-height vertical slot through rim (testing maximum simplification).
    """
    t0 = SLOT_WIN_T1 - 3.0
    t1 = RAD + 5.0
    r = R2
    rad = M5_TUNNEL_RADIUS
    if open_rim:
        return box(r - rad, r + rad, t0, t1, -1.0, height + 1.0)
    if z_local + rad * np.sqrt(2) >= height - 0.5:
        # Open-top U-channel: bottom half-cylinder + straight vertical walls out the top!
        core = cylinder((r, t0, z_local), (0., t1 - t0, 0.), rad)
        top_open = box(r - rad, r + rad, t0, t1, z_local, height + 1.0)
        return union(core, top_open)
    a = rad / np.sqrt(2)
    roof = extrude_polygon([(r - a, t0, z_local + a), (r + a, t0, z_local + a),
                            (r, t0, z_local + 2 * a)], [0., t1 - t0, 0.])
    core = cylinder((r, t0, z_local), (0., t1 - t0, 0.), rad)
    return union(core, roof)


def build_mid_plate(t1, t2, *, open_rim=False):
    """Flat Slotted Mid-Plate (Ø180 x 25 mm, z=55..80) + minimal 2 mm Tier-1 dead-end pads (z=80..82)."""
    h_mid = MID_Z1 - MID_Z0
    plate = cylinder((0., 0., MID_Z0), (0., 0., h_mid), RAD)
    bosses = []
    cuts = [cylinder((0., 0., MID_Z0 - 1.0), (0., 0., h_mid + 2.0), 22.0)]

    # Minimal 2 mm Tier-1 dead-end pads on TOP of Mid-Plate (z = 80..82 mm, zero supports!)
    for ch in t1:
        b = box(48.0, 76.0, -8.5, 8.5, -HALF_W - (BOSS_Z1 - MID_Z1 + 1.0), -HALF_W)
        place_local(b, ch["R"], ch["origin"])
        bosses.append(b)
        for hx in (55.0, 70.0):
            # M5 through-bore from underside of Mid-Plate (z=55) up to z=82 + chamfered bottom counterbore
            h_thru = cylinder((hx, 0., -HALF_W - (BOSS_Z1 - MID_Z0) - 1.0), (0., 0., (BOSS_Z1 - MID_Z0) + 2.0), 2.75)
            h_cb = cylinder((hx, 0., -HALF_W - (BOSS_Z1 - MID_Z0) - 1.5), (0., 0., 15.5), 5.0)
            h_cone = occ.addCone(hx, 0., -HALF_W - (BOSS_Z1 - MID_Z0) + 14.0, 0., 0., 2.25, 5.0, 2.75)
            bore = union(h_thru, h_cb, h_cone)
            place_local(bore, ch["R"], ch["origin"])
            cuts.append(bore)

    # Tier-2 monolithic 2-blade parallelogram radial flexure slots clamping M5 dead end at t=12.7!
    for ch in t2:
        R_sec = np.column_stack([ch["er"], ch["et"], ch["ez"]])
        orig_sec = np.array([0., 0., MID_Z0])
        for c in rounded_slots(h_mid):
            place_local(c, R_sec, orig_sec)
            cuts.append(c)
        if open_rim:
            acc = shuttle_driver_access(0.0, h_mid, open_rim=True)
            place_local(acc, R_sec, orig_sec)
            cuts.append(acc)
        for z_hole in (T2_Z0 + 60.0, T2_Z0 + 75.0):
            hb = cylinder((R2, SHUTTLE_T0 - 2.0, z_hole - MID_Z0), (0., SHUTTLE_T1 - SHUTTLE_T0 + 4.0, 0.), 2.75)
            place_local(hb, R_sec, orig_sec)
            cuts.append(hb)
            if not open_rim:
                acc = shuttle_driver_access(z_hole - MID_Z0, h_mid, open_rim=False)
                place_local(acc, R_sec, orig_sec)
                cuts.append(acc)

    return cut(union(plate, *bosses), cuts)


def build_deck(t1):
    """Compact 3-lobed flat 10 mm Deck / Flange (z=94.7..104.7).

    Connects the Ø80 mm center flange hub (r=52 mm) directly to the three Tier-1 live pads.
    Eliminates all rectangular inspection windows and leaves 100% open overhead clearance above
    all three Tier-2 dead ends and cables!
    """
    h_deck = DECK_Z1 - DECK_Z0
    hub = cylinder((0., 0., DECK_Z0), (0., 0., h_deck), 52.0)
    arms = []
    for ch in t1:
        # Wide rounded arm connecting center hub directly to Tier-1 live pad (x1 in [-6, 22], y1 in [-10, 10])
        # In Tier-1 local frame: live pad center is x1=7.5, y1=0, extending inward in +y1 (toward center -er) to y1=R1!
        # Use a clean tapered polygon from hub to live pad + rounded outer corners!
        poly = [
            (-8.0, -10.5),   # outer live tip (-x1, +r)
            (22.5, -10.5),   # outer live edge (+x1, +r)
            (28.0, 16.0),    # blend smoothly into center hub
            (-8.0, 16.0),    # blend straight into center hub (stays well clear of adjacent T2 cable!)
        ]
        arm = extrude_polygon([(x, y, HALF_W) for x, y in poly], [0., 0., h_deck])
        arm = round_vertical_edges(arm, [(-8.0, -10.5), (22.5, -10.5)], HALF_W, HALF_W + h_deck, radius=4.0)
        place_local(arm, ch["R"], ch["origin"])
        arms.append(arm)

    body = union(hub, *arms)
    cuts = [cylinder((0., 0., DECK_Z0 - 1.0), (0., 0., h_deck + 2.0), 20.0)]
    for a in np.deg2rad(np.arange(0, 360, 60)):
        cuts.append(cylinder((CENTER_BOLT * np.cos(a), CENTER_BOLT * np.sin(a), DECK_Z0 - 1.0),
                             (0., 0., h_deck + 2.0), 3.3))
    for ch in t1:
        for hx in (0.0, 15.0):
            # M4 through-bore + top counterbore (5.5 mm solid grip + 4.5 mm counterbore for 4.0 mm DIN 912 head!)
            h_thru = cylinder((hx, 0., HALF_W - 1.0), (0., 0., h_deck + 2.0), 2.25)
            h_cb = cylinder((hx, 0., HALF_W + 5.5), (0., 0., h_deck - 4.0), 4.25)
            bore = union(h_thru, h_cb)
            place_local(bore, ch["R"], ch["origin"])
            cuts.append(bore)
    return cut(body, cuts)


def interference_vol(a, b):
    aa = np.array(gmsh.model.getBoundingBox(3, a)).reshape(2, 3)
    bb = np.array(gmsh.model.getBoundingBox(3, b)).reshape(2, 3)
    if np.any(np.minimum(aa[1], bb[1]) - np.maximum(aa[0], bb[0]) < 1e-4):
        return 0.0
    added, _ = occ.intersect([(3, a)], [(3, b)], removeObject=False, removeTool=False)
    vol = sum(occ.getMass(dim, tag) for dim, tag in added if dim == 3)
    if added:
        occ.remove(added, recursive=True)
    return float(vol)


def audit_access(solids, t1, t2):
    """Intersect installation sweeps and conservative cable envelopes with the full assembly
    plus both flat ground backing (z <= 0) and flat top payload backing (z >= DECK_Z1)."""
    rows = []
    d = CABLE_HALF
    for ch in t2:
        frame = np.column_stack([ch["er"], ch["et"], ch["ez"]])
        r, t = R2, HALF_W
        # Tier-2 cable exits straight UP from top dead end (z = T2_Z1 = 80 mm) and bends radially outward
        # below the flat top payload plane (z = DECK_Z1 = 104.7 mm)!
        exit_z = T2_Z1 + CABLE_STRAIGHT          # 94.0 mm
        run_z = exit_z + CABLE_BEND_RADIUS       # 100.0 mm (top of 5 mm box = 102.5 mm < 104.7 mm!)
        trials = [
            ("cable stem", box(r - d, r + d, t - d, t + d, T2_Z1, exit_z)),
            ("cable bend envelope", box(r - d, r + CABLE_BEND_RADIUS + d, t - d, t + d,
                                        exit_z - d, run_z + d)),
            ("cable radial run", box(r + CABLE_BEND_RADIUS, RAD + 5, t - d, t + d,
                                     run_z - d, run_z + d)),
        ]
        # M4 bottom insertion from outside into Base lug at z=5 and z=20 mm!
        for z in (T2_Z0 + 5.0, T2_Z0 + 20.0):
            trials.append((f"M4 base insertion at z={z:g}",
                           cylinder((r, -100.0, z), (0., 86.0, 0.), M4_TOOL_RADIUS)))
        # M5 top insertion from outside through Mid-Plate rim into shuttle at z=60 and z=75 mm!
        for z in (T2_Z0 + 60.0, T2_Z0 + 75.0):
            trials.append((f"M5 shuttle insertion at z={z:g}",
                           cylinder((r, SHUTTLE_T1, z), (0., 90.0, 0.), M5_TOOL_RADIUS)))
        for name, tag in trials:
            place_local(tag, frame, np.zeros(3))
            rows.append((ch["name"], name, tag, solids))

    for ch in t1:
        # Tier-1 horizontal cable exits +x1 (x1 in [75, 89]) straight into open air!
        c_tag = box(75.0, 89.0, -d, d, -d, d)
        place_local(c_tag, ch["R"], ch["origin"])
        rows.append((ch["name"], "cable straight exit", c_tag, solids))
        for name, xs, z, dz, radius, targets in (
            ("M4 top access", (0., 15.), HALF_W + 5.5, 35., M4_TOOL_RADIUS, solids),
            ("M5 underside access before stack assembly", (55., 70.), -HALF_W - (BOSS_Z1 - MID_Z0) - 1.0, -35., M5_TOOL_RADIUS,
             [(n, tg) for n, tg in solids if n == "mid_plate" or n.startswith("T1")]),
        ):
            for x in xs:
                tag = cylinder((x, 0., z), (0., 0., dz), radius)
                place_local(tag, ch["R"], ch["origin"])
                rows.append((ch["name"], f"{name} x={x:g}", tag, targets))

    # Flat solid ground backing (z <= 0) AND flat full-width top payload backing (z >= DECK_Z1)!
    ground_backing = box(-140., 140., -140., 140., BASE_Z0 - 5.0, BASE_Z0)
    top_backing = box(-140., 140., -140., 140., DECK_Z1, DECK_Z1 + 5.0)
    occ.synchronize()
    checks = []
    for channel, name, tag, targets in rows:
        t_list = list(targets)
        if name.startswith("cable") or "M4 base" in name:
            t_list = t_list + [("flat_ground", ground_backing), ("flat_top_payload", top_backing)]
        volumes = {part: interference_vol(tag, body) for part, body in t_list}
        hits = {part: volume for part, volume in volumes.items() if volume > 1e-5}
        checks.append({"channel": channel, "sweep": name, "overlaps_mm3": hits})
    occ.remove([(3, tag) for _, _, tag, _ in rows] + [(3, ground_backing), (3, top_backing)], recursive=True)
    occ.synchronize()
    failed = [c for c in checks if c["overlaps_mm3"]]
    if failed:
        raise RuntimeError(f"Installation/cable sweep interference: {failed}")
    return {
        "checks": checks,
        "num_checks": len(checks),
        "volume_threshold_mm3": 1e-5,
        "tier2_cable_clearance_below_top_flange_mm": round(DECK_Z1 - (T2_Z1 + CABLE_STRAIGHT + CABLE_BEND_RADIUS + CABLE_HALF), 3),
        "base_m4_tool_clearance_above_ground_mm": round((T2_Z0 + 5.0) - M4_TOOL_RADIUS - BASE_Z0, 3),
        "cable_bend_centerline_radius_mm": CABLE_BEND_RADIUS,
        "cable_box_width_mm": 2 * CABLE_HALF,
        "straight_exit_mm": CABLE_STRAIGHT,
        "base_m4_tool_diameter_mm": 2 * M4_TOOL_RADIUS,
        "shuttle_m5_tool_diameter_mm": 2 * M5_TOOL_RADIUS,
    }


def audit_assembly(t1, t2, *, open_rim=False, out=OUT):
    gmsh.clear()
    gmsh.model.add("Nested_2Tier_Compact_Assembly")
    base = build_base(t2)
    mid = build_mid_plate(t1, t2, open_rim=open_rim)
    deck = build_deck(t1)
    printed = [("base", base), ("mid_plate", mid), ("deck", deck)]

    beams, cables = [], []
    for ch in t1 + t2:
        b_tag = cad_cell()
        place_local(b_tag, ch["R"], ch["origin"])
        beams.append((ch["name"], b_tag))
        c_tag = box(75.0, 89.0, -2.5, 2.5, -2.5, 2.5)
        place_local(c_tag, ch["R"], ch["origin"])
        cables.append((ch["name"] + "_cable", c_tag))

    occ.synchronize()
    overlaps = []
    all_parts = printed + beams + cables
    for i in range(len(all_parts)):
        for j in range(i + 1, len(all_parts)):
            v = interference_vol(all_parts[i][1], all_parts[j][1])
            if v > 0.05:
                overlaps.append({"first": all_parts[i][0], "second": all_parts[j][0], "volume_mm3": v})

    occ.remove([(3, t) for _, t in cables], recursive=True)
    occ.synchronize()
    for name, tag in printed + beams:
        gmsh.model.setEntityName(3, tag, name)
    access = audit_access(printed + beams, t1, t2)
    gmsh.write(str(out / "assembly.step"))
    return overlaps, access


def slicer_audit(stl_path):
    with TemporaryDirectory(prefix="tal220-compact-") as d:
        gc = Path(d) / "part.gcode"
        cmd = ["slic3r", "--output", str(gc), "--nozzle-diameter", ".4", "--filament-diameter", "1.75",
               "--layer-height", ".20", "--first-layer-height", ".20", "--extrusion-width", ".45",
               "--perimeters", "4", "--fill-density", "100%", "--fill-pattern", "rectilinear",
               "--bridge-speed", "22", "--gcode-comments", "--skirts", "0", str(stl_path)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode:
            raise RuntimeError(res.stderr or res.stdout)
        text = gc.read_text()
        assert "; support_material = 0" in text
        layers = len(re.findall(r"^G1 Z[.0-9]+[^;]*; move to next layer", text, re.M))
        fil = float(re.search(r"filament used = ([.0-9]+)mm", text).group(1))
        return {"layers": layers, "filament_m": round(fil / 1000.0, 2), "supports": False}


def port_nodal_loads_general(points, tets, ports):
    distribute = np.zeros((3 * len(points), 6 * len(ports)))
    surface = boundary_faces(points, tets)
    edges = points[surface[:, 1:]] - points[surface[:, :1]]
    areas = 0.5 * np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=-1)
    counts = []
    for i, p in enumerate(ports):
        coord = (points - p["seat"]) @ p["frame"]
        sel = ((abs(coord[:, 2]) < 1e-6)
               & (coord[:, 0] >= p["x_lim"][0] - 1e-6) & (coord[:, 0] <= p["x_lim"][1] + 1e-6)
               & (coord[:, 1] >= p["y_lim"][0] - 1e-6) & (coord[:, 1] <= p["y_lim"][1] + 1e-6))
        face = np.all(sel[surface], axis=1)
        node_area = np.bincount(surface[face].ravel(), np.repeat(areas[face] / 3.0, 3), minlength=len(points))
        patch = np.flatnonzero(node_area)
        assert len(patch) >= 6, (p["name"], len(patch))
        counts.append(len(patch))
        local_spin = np.cross(np.eye(3), coord[patch, None, :]).transpose(0, 2, 1) / SCALE_LENGTH
        motion = np.concatenate((local_spin, np.broadcast_to(np.eye(3), local_spin.shape)), axis=2)
        world = (p["frame"][None, :, :] @ motion).reshape(-1, 6)
        weighted = world * np.repeat(node_area[patch], 3)[:, None]
        weights = weighted @ np.linalg.inv(world.T @ weighted)
        rows = (3 * patch[:, None] + np.arange(3)).ravel()
        distribute[rows, 6 * i:6 * i + 6] = weights
        np.testing.assert_allclose(world.T @ weights, np.eye(6), atol=1e-11)
    return distribute, counts


def solve_elastic_modes(stiffness, free, loads):
    system = stiffness[free, :][:, free]
    rhs = loads[free]
    backend = os.environ.get("TAL220_SPARSE_SOLVER", "superlu")
    if backend == "pardiso":
        from pypardiso import PyPardisoSolver
        solver = PyPardisoSolver(mtype=2)
        try:
            solution = solver.solve(triu(system, format="csr"), rhs)
        finally:
            solver.free_memory(everything=True)
    elif backend == "superlu":
        solution = splu(system).solve(rhs)
    else:
        raise ValueError(f"Unknown TAL220_SPARSE_SOLVER: {backend}")
    if np.linalg.norm(system @ solution - rhs) > 1e-7 * np.linalg.norm(rhs):
        raise RuntimeError("Elastic port solve failed its residual check")
    return solution


def condense_solid(points, tets, ports, support_fn, E_ref=1e9, isostatic=False):
    B, vol = tetrahedra(points, tets)
    D = constitutive() * (E_ref / 69e9)
    element = (B.transpose(0, 2, 1) @ D @ B) * vol[:, None, None]
    dofs = (3 * tets[:, :, None] + np.arange(3)).reshape(-1, 12)
    rows = np.broadcast_to(dofs[:, :, None], element.shape).ravel()
    cols = np.broadcast_to(dofs[:, None, :], element.shape).ravel()
    n = 3 * len(points)
    K = coo_matrix((element.ravel(), (rows, cols)), shape=(n, n)).tocsc()

    if isostatic:
        hub = np.flatnonzero((abs(points[:, 2] - MID_Z0 / 1000.0) < 1e-4)
                             & (np.linalg.norm(points[:, :2], axis=1) < 0.036))
        a = hub[np.argmax(points[hub, 0])]
        b = hub[np.argmin(points[hub, 0])]
        c = hub[np.argmax(points[hub, 1])]
        fixed_dofs = [3 * a, 3 * a + 1, 3 * a + 2, 3 * b + 1, 3 * b + 2, 3 * c + 2]
        free = np.ones(n, dtype=bool)
        free[fixed_dofs] = False
        n_sup = 3
    else:
        sup = support_fn(points)
        assert sup.sum() >= 6, sup.sum()
        free = ~np.repeat(sup, 3)
        n_sup = int(sup.sum())

    G_load, counts = port_nodal_loads_general(points, tets, ports)
    sol = solve_elastic_modes(K, free, G_load)
    C_ref = G_load[free].T @ sol
    C_ref = 0.5 * (C_ref + C_ref.T)
    if not isostatic:
        assert np.linalg.eigvalsh(C_ref).min() > 0.0
    disp = np.zeros_like(G_load)
    disp[free] = sol
    stress_basis = (D @ B @ disp[dofs]) / 1e6
    info = {"nodes": len(points), "tetrahedra": len(tets), "seat_nodes": counts, "support_nodes": n_sup}
    return C_ref, stress_basis, points[tets].mean(axis=1), vol, info


def write_raw_stl(path, vertices, triangles):
    import struct
    v0, v1, v2 = vertices[triangles[:, 0]], vertices[triangles[:, 1]], vertices[triangles[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 0)
    with open(path, "wb") as f:
        f.write(b"Assembly STL".ljust(80, b" "))
        f.write(struct.pack("<I", len(triangles)))
        for n, a, b, c in zip(normals, v0, v1, v2):
            f.write(struct.pack("<12fH", *n, *a, *b, *c, 0))


def solid_mesh_arrays():
    points, tets, tris = mesh_arrays()
    used, inverse = np.unique(tets, return_inverse=True)
    return points[used], inverse.reshape(tets.shape), np.searchsorted(used, tris)


def mesh_and_export(name, build_fn, mesh_mm, blade_mm=1.35, refine_blades=None, *, out=OUT, write_files=True):
    gmsh.clear()
    gmsh.model.add(name)
    build_fn()
    occ.synchronize()
    if write_files:
        gmsh.write(str(out / f"{name}.step"))
    gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_mm * 0.35)
    gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_mm)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 16)
    if refine_blades is not None:
        fields = []
        for ch in refine_blades:
            R_sec = np.column_stack([ch["er"], ch["et"], ch["ez"]])
            pts_c = [R_sec @ np.array([r, t, 0.5 * (MID_Z0 + MID_Z1)])
                     for r in (BLADE_R_IN0, BLADE_R_OUT1) for t in (BLADE_T0, 0.5 * (BLADE_T0 + SHUTTLE_T0), SHUTTLE_T0)]
            for pt in pts_c:
                f = gmsh.model.mesh.field.add("Ball")
                gmsh.model.mesh.field.setNumber(f, "VIn", blade_mm)
                gmsh.model.mesh.field.setNumber(f, "VOut", mesh_mm)
                gmsh.model.mesh.field.setNumber(f, "Radius", 9.0)
                gmsh.model.mesh.field.setNumber(f, "XCenter", float(pt[0]))
                gmsh.model.mesh.field.setNumber(f, "YCenter", float(pt[1]))
                gmsh.model.mesh.field.setNumber(f, "ZCenter", float(pt[2]))
                fields.append(f)
        fmin = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(fmin, "FieldsList", fields)
        gmsh.model.mesh.field.setAsBackgroundMesh(fmin)
    gmsh.model.mesh.generate(3)
    points, tets, tris = solid_mesh_arrays()
    edges = np.sort(tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2), f"{name} not watertight!"
    dims = (points.max(axis=0) - points.min(axis=0)).tolist()
    if write_files:
        dims = print_stl(out / f"{name}.stl", name, points.copy(), tris).tolist()
        write_raw_stl(out / f"{name}_asm.stl", points / 1000.0, tris)
    print(f"  {name:10s}: {len(points):6d} nodes, {len(tets):7d} tets, print box = {np.round(dims, 1)} mm", flush=True)
    return points / 1000.0, tets, dims


def point_map(r):
    J = np.eye(6)
    J[3:, :3] = np.stack([np.cross(ax, r) for ax in np.eye(3)], axis=-1) / SCALE_LENGTH
    return J


def local_J(R, r):
    return np.kron(np.eye(2), R.T) @ point_map(r)


def principal_and_layer_stress(stress_basis, load_matrix, vol):
    max_p1 = np.zeros(len(vol))
    max_zz = np.zeros(len(vol))
    max_vm = np.zeros(len(vol))
    for j in range(load_matrix.shape[1]):
        s = np.einsum("eij,j->ei", stress_basis, load_matrix[:, j])
        xx, yy, zz, yz, xz, xy = s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4], s[:, 5]
        vm = np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3.0 * (xy ** 2 + yz ** 2 + xz ** 2))
        max_vm = np.maximum(max_vm, vm)
        max_zz = np.maximum(max_zz, zz)
        T = np.zeros((len(vol), 3, 3))
        T[:, 0, 0] = xx; T[:, 1, 1] = yy; T[:, 2, 2] = zz
        T[:, 1, 2] = T[:, 2, 1] = yz
        T[:, 0, 2] = T[:, 2, 0] = xz
        T[:, 0, 1] = T[:, 1, 0] = xy
        max_p1 = np.maximum(max_p1, np.linalg.eigvalsh(T)[:, 2])
    order = np.argsort(max_p1)
    cdf = np.cumsum(vol[order]) / np.sum(vol)
    p999 = float(max_p1[order[np.searchsorted(cdf, 0.999)]])
    return {
        "peak_principal_tension_MPa": float(max_p1.max()),
        "p999_principal_tension_MPa": p999,
        "peak_layer_normal_zz_MPa": float(max_zz.max()),
        "peak_von_mises_MPa": float(max_vm.max()),
    }


def solve_coupled_48_inverted(t1, t2, K_cell, D_cell, gauges, stress_op, vm_rated,
                              C_base_ref, C_mid_ref, C_deck_ref,
                              s_base, s_mid, s_deck, v_base, v_mid, v_deck,
                              E_GPa, label):
    """Exact symmetric 48x48 coupled system for INVERTED Tier-2 (live on Base, dead on Mid-Plate)
    + Tier-1 (dead on Mid-Plate, live on Deck):
      f2 (18): wrench exerted BY Base ON Tier-2 cells (at T2 live faces!)
      f1 (18): wrench exerted BY Deck ON Tier-1 cells (at T1 live faces!)
      Base ports are [T2_live (0..18)], receiving -f2.
      Mid-Plate ports are [T2_dead (0..18); T1_dead (18..36)], receiving [+T3^T f2; +T3^T f1].
      Deck ports are [T1_live (0..18)], receiving -f1.
    """
    scale = 0.0 if E_GPa is None else (1.0 / E_GPa)
    Cb = C_base_ref * scale
    Cm = C_mid_ref * scale
    Cd = C_deck_ref * scale

    r_flange = np.array([0., 0., DECK_Z1 / 1000.0])
    T_d2l = point_map([-0.0625, 0.0, BEAM_W / 1000.0])
    T3 = block_diag(T_d2l, T_d2l, T_d2l)
    D3 = block_diag(D_cell, D_cell, D_cell)

    Jm_t2 = np.vstack([local_J(ch["R"], ch["dead_seat"] / 1000.0 - r_flange) for ch in t2])  # Mid T2_dead
    Jm_t1 = np.vstack([local_J(ch["R"], ch["dead_seat"] / 1000.0 - r_flange) for ch in t1])  # Mid T1_dead
    Jd_t1 = np.vstack([local_J(ch["R"], ch["live_face"] / 1000.0 - r_flange) for ch in t1])  # Deck T1_live

    Cm11, Cm12 = Cm[:18, :18], Cm[:18, 18:]
    Cm21, Cm22 = Cm[18:, :18], Cm[18:, 18:]

    M = np.zeros((48, 48))
    M[0:18, 0:18] = D3 + Cb + T3 @ Cm11 @ T3.T
    M[0:18, 18:36] = T3 @ Cm12 @ T3.T
    M[0:18, 36:42] = T3 @ Jm_t2
    M[18:36, 0:18] = T3 @ Cm21 @ T3.T
    M[18:36, 18:36] = D3 + Cd + T3 @ Cm22 @ T3.T
    M[18:36, 36:42] = T3 @ Jm_t1
    M[18:36, 42:48] = -Jd_t1
    M[36:42, 0:18] = Jm_t2.T @ T3.T
    M[36:42, 18:36] = Jm_t1.T @ T3.T
    M[42:48, 18:36] = -Jd_t1.T
    np.testing.assert_allclose(M, M.T, atol=1e-12)

    RHS = np.zeros((48, 6))
    RHS[42:48, :] = -np.eye(6)
    SOL = np.linalg.solve(M, RHS)
    F2_map = SOL[0:18, :]
    F1_map = SOL[18:36, :]
    S_flange = SOL[42:48, :]
    np.testing.assert_allclose(S_flange, S_flange.T, atol=1e-12)
    assert np.linalg.eigvalsh(S_flange).min() > 0.0
    K_flange = np.linalg.inv(0.5 * (S_flange + S_flange.T))

    # Channel order: T1_1, T1_2, T1_3, T2_1, T2_2, T2_3
    q_maps = [D_cell @ F1_map[6 * i:6 * i + 6, :] for i in range(3)] + \
             [D_cell @ F2_map[6 * i:6 * i + 6, :] for i in range(3)]
    H = {gn: np.array([g @ qm for qm in q_maps]) for gn, g in gauges.items()}
    Hc = H["central"]
    sv = np.linalg.svd(Hc, compute_uv=False)

    W_full = (CORNERS + W_GRAV).T
    W_75 = (0.75 * CORNERS + W_GRAV).T
    dx_tared = S_flange @ CORNERS.T
    peak_disp_full = float(1e6 * np.linalg.norm(dx_tared[3:, :], axis=0).max())
    peak_disp_75 = float(0.75 * peak_disp_full)

    all_q_full = np.concatenate([(qm @ W_full).T for qm in q_maps], axis=0)
    all_q_75 = np.concatenate([(qm @ W_75).T for qm in q_maps], axis=0)
    f_all_full = np.concatenate([(K_cell @ (qm @ W_full)).T for qm in q_maps], axis=0)

    def vm_lig(qs):
        s = np.einsum("eij,pj->eip", stress_op, qs)
        xx, yy, zz, yz, xz, xy = s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4], s[:, 5]
        return float(np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2)
                             + 3.0 * (xy ** 2 + yz ** 2 + xz ** 2)).max())

    lig_vm_full = vm_lig(all_q_full)
    lig_vm_75 = vm_lig(all_q_75)
    lig_vm_t1 = vm_lig(np.concatenate([(qm @ W_full).T for qm in q_maps[:3]], axis=0))
    lig_vm_t2 = vm_lig(np.concatenate([(qm @ W_full).T for qm in q_maps[3:]], axis=0))
    f_t1 = np.concatenate([(K_cell @ (qm @ W_full)).T for qm in q_maps[:3]], axis=0)
    f_t2 = np.concatenate([(K_cell @ (qm @ W_full)).T for qm in q_maps[3:]], axis=0)

    res_stress = {}
    if E_GPa is not None:
        for lvl_name, W_mat in (("full_100pct", W_full), ("level_75pct", W_75)):
            f1_mat = F1_map @ W_mat
            f2_mat = F2_map @ W_mat
            l_base = -f2_mat
            l_mid = np.vstack([T3.T @ f2_mat, T3.T @ f1_mat])
            l_deck = -f1_mat
            res_stress[lvl_name] = {
                "base": principal_and_layer_stress(s_base, l_base, v_base),
                "mid_plate": principal_and_layer_stress(s_mid, l_mid, v_mid),
                "deck": principal_and_layer_stress(s_deck, l_deck, v_deck),
            }

    fit = {}
    for tag, row_off in (("tier2_ch0", 0), ("tier1_ch0", 18)):
        for ax_name, ax in (("normal_z", 5), ("axial_x", 3)):
            rhs_e = np.zeros(48)
            rhs_e[row_off + ax] = 1e-5
            sol_e = np.linalg.solve(M, rhs_e)
            f_e = np.concatenate([sol_e[18:36].reshape(3, 6), sol_e[0:18].reshape(3, 6)], axis=0)
            fit[f"{tag}_{ax_name}"] = {
                "max_normal_N": float(np.max(np.abs(f_e[:, 5]))),
                "max_side_N": float(np.linalg.norm(f_e[:, 3:5], axis=1).max()),
            }

    return {
        "label": label,
        "E_GPa": E_GPa,
        "sigma_min_H": float(sv[-1]),
        "condition_number": float(sv[0] / sv[-1]),
        "minimum_gain_by_proxy": {k: float(np.linalg.svd(v, compute_uv=False)[-1]) for k, v in H.items()},
        "peak_tared_flange_travel_full_um": peak_disp_full,
        "peak_tared_flange_travel_75_um": peak_disp_75,
        "peak_normal_force_N": float(np.max(np.abs(f_all_full[:, 5]))),
        "peak_lateral_Fy_N": float(np.max(np.abs(f_all_full[:, 4]))),
        "peak_ligament_stress_full_MPa": lig_vm_full,
        "ligament_pct_rated_full": float(100.0 * lig_vm_full / vm_rated),
        "ligament_pct_rated_75": float(100.0 * lig_vm_75 / vm_rated),
        "tier1_peak_Fn_N": float(np.max(np.abs(f_t1[:, 5]))),
        "tier1_peak_Fy_N": float(np.max(np.abs(f_t1[:, 4]))),
        "tier1_lig_pct": float(100.0 * lig_vm_t1 / vm_rated),
        "tier2_peak_Fn_N": float(np.max(np.abs(f_t2[:, 5]))),
        "tier2_peak_Fy_N": float(np.max(np.abs(f_t2[:, 4]))),
        "tier2_lig_pct": float(100.0 * lig_vm_t2 / vm_rated),
        "fixture_stresses": res_stress,
        "fit_error_10um": fit,
        "K_flange": K_flange.tolist(),
        "S_flange": S_flange.tolist(),
        "H_central": Hc.tolist(),
    }


def make_ports(t1, t2):
    # Base port: vertical lug face clamping Tier-2 LIVE face (+z2 at t=0, z in [0, LUG_Z1=26])
    # Relative to live_face (x2=0 at z=5): x2 in [-5, +21] mm -> [-0.005, +0.021] m!
    base_ports = [{
        "name": ch["name"] + "_live",
        "seat": ch["live_face"] / 1000.0,
        "frame": ch["R"],
        "x_lim": (-0.005, 0.021),
        "y_lim": (-0.010, 0.010),
    } for ch in t2]

    # Mid-Plate ports:
    # 1) Tier-2 DEAD face (-z2 at t=12.7, z in [55, 80]) -> rel to dead_seat (x2=62.5, z=67.5): x2 in [-12.5, +12.5] mm!
    # 2) Tier-1 DEAD face (-z1 at z=82, x1 in [48, 76]) -> rel to dead_seat (x1=62.5): x1 in [-14.5, +13.5] mm!
    mid_ports = [{
        "name": ch["name"] + "_dead",
        "seat": ch["dead_seat"] / 1000.0,
        "frame": ch["R"],
        "x_lim": (-0.0125, 0.0125),
        "y_lim": (-0.0085, 0.0085),
    } for ch in t2] + [{
        "name": ch["name"] + "_dead",
        "seat": ch["dead_seat"] / 1000.0,
        "frame": ch["R"],
        "x_lim": (-0.0145, 0.0135),
        "y_lim": (-0.0085, 0.0085),
    } for ch in t1]

    # Deck ports: Tier-1 LIVE face (+z1 at z=94.7, x1 in [-7, +21])
    deck_ports = [{
        "name": ch["name"] + "_live",
        "seat": ch["live_face"] / 1000.0,
        "frame": ch["R"],
        "x_lim": (-0.007, 0.021),
        "y_lim": (-0.009, 0.009),
    } for ch in t1]
    return base_ports, mid_ports, deck_ports


def base_support(rim):
    def fn(pts):
        clamped = np.linalg.norm(pts[:, :2], axis=1) < 0.052
        if rim:
            angs = []
            for k in range(3):
                for off in (14.0, 56.0):
                    angs.append(np.deg2rad(120.0 * k + T2_CLOCK_OFFSET + off))
            angs = np.array(angs)
            pads = (RIM_BOLT / 1000.0) * np.column_stack((np.cos(angs), np.sin(angs)))
            clamped |= np.linalg.norm(pts[:, None, :2] - pads, axis=-1).min(axis=1) < 0.0085
        return (abs(pts[:, 2] - BASE_Z0 / 1000.0) < 1e-6) & clamped
    return fn


def deck_support(pts):
    return (abs(pts[:, 2] - DECK_Z1 / 1000.0) < 1e-6) & (np.linalg.norm(pts[:, :2], axis=1) < 0.052)


def run_convergence(t1, t2, out=OUT):
    """3-level mesh convergence study (coarse, medium, fine) for PLA and PETG."""
    import time
    levels = (
        ("coarse", 7.0, 2.20),
        ("medium", 5.0, 1.35),
        ("fine", 3.8, 0.85),
    )
    cell_data, stress_op = cell_port("fine")
    K_cell = np.array(cell_data["port_N_m"])
    D_cell = np.linalg.inv(K_cell)
    gauges = {k: np.array(v["signal_per_pose"]) for k, v in cell_data["bridge_proxies"].items()}
    s_r = np.einsum("eij,j->ei", stress_op, D_cell[:, 5] * L.CELL_RATED_N)
    vm_rated = float(np.sqrt(0.5 * ((s_r[:, 0] - s_r[:, 1]) ** 2 + (s_r[:, 1] - s_r[:, 2]) ** 2 + (s_r[:, 2] - s_r[:, 0]) ** 2)
                             + 3.0 * (s_r[:, 5] ** 2 + s_r[:, 3] ** 2 + s_r[:, 4] ** 2)).max())
    base_ports, mid_ports, deck_ports = make_ports(t1, t2)

    results = {}
    for lvl_name, mesh_mm, blade_mm in levels:
        t0 = time.time()
        print(f"\n--- Convergence level: {lvl_name} (mesh={mesh_mm} mm, blade={blade_mm} mm) ---", flush=True)
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 4)
        try:
            p_b, t_b, _ = mesh_and_export("base", lambda: build_base(t2), mesh_mm, write_files=False)
            p_m, t_m, _ = mesh_and_export("mid_plate", lambda: build_mid_plate(t1, t2), mesh_mm,
                                          blade_mm=blade_mm, refine_blades=t2, write_files=False)
            p_d, t_d, _ = mesh_and_export("deck", lambda: build_deck(t1), mesh_mm, write_files=False)
        finally:
            gmsh.finalize()

        Cb, sb, _, vb, info_b = condense_solid(p_b, t_b, base_ports, base_support(True))
        Cm, sm, _, vm, info_m = condense_solid(p_m, t_m, mid_ports, None, isostatic=True)
        Cd, sd, _, vd, info_d = condense_solid(p_d, t_d, deck_ports, deck_support)

        pla = solve_coupled_48_inverted(t1, t2, K_cell, D_cell, gauges, stress_op, vm_rated,
                                        Cb, Cm, Cd, sb, sm, sd, vb, vm, vd, 2.45, f"PLA {lvl_name}")
        petg = solve_coupled_48_inverted(t1, t2, K_cell, D_cell, gauges, stress_op, vm_rated,
                                         Cb, Cm, Cd, sb, sm, sd, vb, vm, vd, 1.11, f"PETG {lvl_name}")
        dt = time.time() - t0
        tot_tets = info_b["tetrahedra"] + info_m["tetrahedra"] + info_d["tetrahedra"]
        results[lvl_name] = {
            "mesh_mm": mesh_mm,
            "blade_mm": blade_mm,
            "elapsed_s": round(dt, 1),
            "total_tetrahedra": tot_tets,
            "parts": {"base": info_b, "mid_plate": info_m, "deck": info_d},
            "PLA_2p45_rim": pla,
            "PETG_1p11_rim": petg,
        }
        fs_p = pla["fixture_stresses"]["full_100pct"]
        fs_g = petg["fixture_stresses"]["full_100pct"]
        print(f"  [{lvl_name:6s}] {tot_tets:7d} tets ({dt:.1f}s) | "
              f"PLA: smin={pla['sigma_min_H']:.4f} k={pla['condition_number']:.2f} "
              f"disp={pla['peak_tared_flange_travel_full_um']:.1f}um Fn={pla['peak_normal_force_N']:.1f}N lig={pla['ligament_pct_rated_full']:.1f}% "
              f"Base={fs_p['base']['peak_principal_tension_MPa']:.2f} Mid={fs_p['mid_plate']['peak_principal_tension_MPa']:.2f} "
              f"(P99.9={fs_p['mid_plate']['p999_principal_tension_MPa']:.2f}) Deck={fs_p['deck']['peak_principal_tension_MPa']:.2f} MPa", flush=True)
        print(f"           PETG: smin={petg['sigma_min_H']:.4f} k={petg['condition_number']:.2f} "
              f"disp={petg['peak_tared_flange_travel_full_um']:.1f}um Base={fs_g['base']['peak_principal_tension_MPa']:.2f} "
              f"Mid={fs_g['mid_plate']['peak_principal_tension_MPa']:.2f} Deck={fs_g['deck']['peak_principal_tension_MPa']:.2f} MPa", flush=True)

    (out / "fem_convergence.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh-mm", type=float, default=5.0)
    parser.add_argument("--blade-mm", type=float, default=1.35)
    parser.add_argument("--open-rim", action="store_true",
                        help="test Mid-Plate with full-height open-rim bays instead of lower gabled tunnels")
    parser.add_argument("--convergence", action="store_true",
                        help="run 3-level (coarse/medium/fine) convergence study")
    args = parser.parse_args()

    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    t1, t2 = layout_channels()

    if args.convergence:
        run_convergence(t1, t2, out=out)
        return

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 4)
    try:
        print(f"1. Building Compact Ground-Seated 3-part assembly (Ø{2*RAD:.0f} x {DECK_Z1:.1f} mm, open_rim={args.open_rim})...", flush=True)
        overlaps, access = audit_assembly(t1, t2, open_rim=args.open_rim, out=out)
        print("   Interference audit:", "ZERO OVERLAPS!" if not overlaps else overlaps, flush=True)
        print(f"   Access & cable audit: {access['num_checks']} sweeps PASSED! "
              f"(cable below top flange: {access['tier2_cable_clearance_below_top_flange_mm']} mm, "
              f"M4 tool above ground: {access['base_m4_tool_clearance_above_ground_mm']} mm)", flush=True)
        assert not overlaps, f"Found CAD overlaps: {overlaps}"

        print("2. Exporting STEP/STL and generating 3D tetrahedral meshes...", flush=True)
        p_base, t_base, d_base = mesh_and_export("base", lambda: build_base(t2), args.mesh_mm, out=out)
        p_mid, t_mid, d_mid = mesh_and_export("mid_plate", lambda: build_mid_plate(t1, t2, open_rim=args.open_rim),
                                              args.mesh_mm, blade_mm=args.blade_mm, refine_blades=t2, out=out)
        p_deck, t_deck, d_deck = mesh_and_export("deck", lambda: build_deck(t1), args.mesh_mm, out=out)
    finally:
        gmsh.finalize()

    print("3. Running Slic3r zero-support printability audit on all 3 STLs...", flush=True)
    slice_info = {}
    tot_fil = 0.0
    for name in ("base", "mid_plate", "deck"):
        slice_info[name] = slicer_audit(out / f"{name}.stl")
        tot_fil += slice_info[name]["filament_m"]
        print(f"   {name:10s}: {slice_info[name]}", flush=True)
    print(f"   TOTAL filament: {tot_fil:.2f} m (vs 789.6 m in v2 revised -> {(1 - tot_fil/789.6)*100:.1f}% savings!)", flush=True)

    print("4. Condensing 3D tetrahedral FEM ports for Base, Slotted Mid-Plate, and Deck...", flush=True)
    base_ports, mid_ports, deck_ports = make_ports(t1, t2)
    Cb_rim, sb_rim, _, vb, info_b_rim = condense_solid(p_base, t_base, base_ports, base_support(True))
    Cb_ctr, sb_ctr, _, _, info_b_ctr = condense_solid(p_base, t_base, base_ports, base_support(False))
    Cm, sm, _, vm, info_m = condense_solid(p_mid, t_mid, mid_ports, None, isostatic=True)
    Cd, sd, _, vd, info_d = condense_solid(p_deck, t_deck, deck_ports, deck_support)
    print("   Condensed ports:", {"base": info_b_rim["seat_nodes"], "mid": info_m["seat_nodes"], "deck": info_d["seat_nodes"]}, flush=True)

    print("5. Solving coupled 48x48 3D-continuum + 6-TAL220 models (PLA, PETG, Center-only, Al)...", flush=True)
    cell_data, stress_op = cell_port("fine")
    K_cell = np.array(cell_data["port_N_m"])
    D_cell = np.linalg.inv(K_cell)
    gauges = {k: np.array(v["signal_per_pose"]) for k, v in cell_data["bridge_proxies"].items()}
    s_r = np.einsum("eij,j->ei", stress_op, D_cell[:, 5] * L.CELL_RATED_N)
    vm_rated = float(np.sqrt(0.5 * ((s_r[:, 0] - s_r[:, 1]) ** 2 + (s_r[:, 1] - s_r[:, 2]) ** 2 + (s_r[:, 2] - s_r[:, 0]) ** 2)
                             + 3.0 * (s_r[:, 5] ** 2 + s_r[:, 3] ** 2 + s_r[:, 4] ** 2)).max())

    cases = {
        "PLA_2p45_rim": solve_coupled_48_inverted(t1, t2, K_cell, D_cell, gauges, stress_op, vm_rated,
                                                  Cb_rim, Cm, Cd, sb_rim, sm, sd, vb, vm, vd, 2.45, "PLA 2.45 GPa (ground+rim)"),
        "PETG_1p11_rim": solve_coupled_48_inverted(t1, t2, K_cell, D_cell, gauges, stress_op, vm_rated,
                                                   Cb_rim, Cm, Cd, sb_rim, sm, sd, vb, vm, vd, 1.11, "PETG 1.11 GPa (ground+rim)"),
        "PLA_2p45_center": solve_coupled_48_inverted(t1, t2, K_cell, D_cell, gauges, stress_op, vm_rated,
                                                     Cb_ctr, Cm, Cd, sb_ctr, sm, sd, vb, vm, vd, 2.45, "PLA 2.45 GPa (center only)"),
        "Al_69_rim": solve_coupled_48_inverted(t1, t2, K_cell, D_cell, gauges, stress_op, vm_rated,
                                               Cb_rim, Cm, Cd, sb_rim, sm, sd, vb, vm, vd, 69.0, "Al 69 GPa (ground+rim)"),
    }

    H_pla = np.array(cases["PLA_2p45_rim"]["H_central"])
    H_petg = np.array(cases["PETG_1p11_rim"]["H_central"])
    errs = [np.linalg.norm(np.linalg.solve(H_pla, H_petg @ wc) - wc) / np.linalg.norm(wc) for wc in CORNERS]
    pla_to_petg_rms = float(100.0 * np.sqrt(np.mean(np.square(errs))))

    summary = {
        "architecture": "Compact Ground-Seated Nested 2-Tier (Inverted Tier-2 at z=0 + Slotted Mid-Plate + 3-Lobed Deck)",
        "open_rim": args.open_rim,
        "z_stack_mm": {"base_z0": BASE_Z0, "base_z1": BASE_Z1, "t2_z0": T2_Z0, "t2_z1": T2_Z1,
                       "lug_z1": LUG_Z1, "mid_z0": MID_Z0, "mid_z1": MID_Z1, "boss_z1": BOSS_Z1,
                       "t1_z0": T1_Z0, "t1_z1": T1_Z1, "deck_z0": DECK_Z0, "deck_z1": DECK_Z1},
        "envelope_mm": {"outer_diameter": 2.0 * RAD, "total_height": DECK_Z1 - BASE_Z0,
                        "base_print": d_base, "mid_plate_print": d_mid, "deck_print": d_deck},
        "blade_geometry_mm": {"length": BLADE_LEN, "height": MID_Z1 - MID_Z0,
                              "thickness": BLADE_THICK, "radial_spacing": BLADE_R_OUT0 - BLADE_R_IN1},
        "interference_overlaps": overlaps,
        "assembly_access": access,
        "slic3r_audit": slice_info,
        "total_filament_m": round(tot_fil, 2),
        "mesh_info": {"base": info_b_rim, "mid_plate": info_m, "deck": info_d},
        "rated_ligament_vm_MPa": vm_rated,
        "pla_to_petg_unchanged_cal_rms_pct": pla_to_petg_rms,
        "cells": [{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                   for k, v in ch.items() if k in ("name", "R", "origin", "live_face", "dead_seat")}
                  for ch in t1 + t2],
        "cases": cases,
    }
    (out / "study.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== COMPACT GROUND-SEATED COUPLED 3D SOLID FEM RESULTS ===")
    for k, c in cases.items():
        fs100 = c["fixture_stresses"]["full_100pct"]
        fs75 = c["fixture_stresses"]["level_75pct"]
        print(f"  {c['label']:28s} | smin={c['sigma_min_H']:.4f} (k={c['condition_number']:.2f}) | "
              f"disp100/75={c['peak_tared_flange_travel_full_um']:5.1f}/{c['peak_tared_flange_travel_75_um']:5.1f}um | "
              f"Fn={c['peak_normal_force_N']:5.1f}N lig={c['ligament_pct_rated_full']:4.1f}% | "
              f"Mid P1(100/75)={fs100['mid_plate']['peak_principal_tension_MPa']:4.1f}/{fs75['mid_plate']['peak_principal_tension_MPa']:4.1f}MPa "
              f"(P99.9={fs100['mid_plate']['p999_principal_tension_MPa']:4.1f}, zz={fs100['mid_plate']['peak_layer_normal_zz_MPa']:4.1f}) | "
              f"Base={fs100['base']['peak_principal_tension_MPa']:4.1f} Deck={fs100['deck']['peak_principal_tension_MPa']:4.1f}MPa")
        print(f"     10um fit errors: T1_z={c['fit_error_10um']['tier1_ch0_normal_z']['max_normal_N']:.2f}N, "
              f"T1_x(side)={c['fit_error_10um']['tier1_ch0_axial_x']['max_side_N']:.1f}N, "
              f"T2_z={c['fit_error_10um']['tier2_ch0_normal_z']['max_normal_N']:.2f}N, "
              f"T2_x(side)={c['fit_error_10um']['tier2_ch0_axial_x']['max_side_N']:.1f}N")
    print(f"\n  PLA (2.45 GPa) -> PETG (1.11 GPa) unchanged-calibration RMS error: {pla_to_petg_rms:.3f}%")


if __name__ == "__main__":
    main()
