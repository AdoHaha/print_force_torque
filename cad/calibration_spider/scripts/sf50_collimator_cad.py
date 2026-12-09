"""Parametric zero-support CAD, OpenCASCADE clearance audit, Slic3r audit, and
MuJoCo visual verification for the SF-50 Probe Extender and 4 Reusable Non-Contact
Sight-Collimator Clips matching the measured SF-50 M6 shaft (references/p3):

Measured SF-50 bare shaft (colleague caliper measurements):
  - Threaded stud:         Ø5.75 - 5.80 mm (standard M6 x 1.0 male)
  - Narrow relief neck:    Ø4.64 mm
  - Wide unthreaded shank: Ø5.95 mm (coaxial datum shoulder near housing)
  - Protrusion from photo: ~19.5 mm

Generated zero-support STL & STEP parts (in v2/cad/nested_2tier_compact_cal/):
  1. sf50_probe_extender (.stl / .step):
       Ø8.0 mm smooth barrel + 90-deg cone nose + Ø6.25 mm coaxial pilot bore
       for the Ø5.95 mm shank + captive DIN 934 M6 hex nut slot.
       (42x Euler buckling safety factor at 50 N in PLA.)
  2. collimator_center (.stl / .step):     Plugs into Spider hub (±22 mm, 0) for C0.
  3. collimator_top_z (.stl / .step):      Clips onto any cardinal arm for Z_±X/Y.
  4. collimator_radial (.stl / .step):     Clips onto any cardinal arm end for R_±X/Y.
  5. collimator_tangential (.stl / .step): Clips onto any cardinal arm side for T_*_ccw/cw.

All 4 collimators print RING-DOWN (ring flat on bed -> XY-round aperture, zero supports)
and hold an open-frame thin sight-ring (ID = rod_od + 2*gap = Ø9.60 mm default) at
L = 40.0 mm from the dimple face -> hard max angle <= 1.21 deg, RMS ~ 0.5-0.8 deg.
"""
import argparse
import json
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import gmsh
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
KIT_DIR = SCRIPTS_DIR.parent
V2_DIR = KIT_DIR.parent / "v2"
sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

import nested_2tier_compact as c
import compact_calibration_cad as cal
from cad_model import box, cut, cylinder, occ, print_stl, union

STL_DIR = cal.STL_DIR
STEP_DIR = cal.STEP_DIR
DATA_DIR = cal.DATA_DIR
ASM_DIR = cal.ASM_DIR
FIG_DIR = KIT_DIR / "figures"
OUT = DATA_DIR

# Default dimensions (mm)
DEFAULT_ROD_OD = 8.0      # Matches sf50_probe_extender barrel OD (override with --rod-od-mm)
DEFAULT_GAP_R = 0.80      # 0.80 mm radial clearance all 360 deg around shaft
DEFAULT_STANDOFF = 40.0   # Distance from Spider dimple face to sight-ring outer edge
RING_H = 4.0              # Ring thickness on print bed (z_p = 0..4 mm)
RING_WALL = 3.2           # Radial wall thickness of sight-ring
FIT = 0.25                # Slip-fit clearance per mating face onto printed Spider arm

# Measured SF-50 shaft parameters (mm)
SF50_SHANK_OD = 5.95      # Measured wider unthreaded shank
SF50_PILOT_ID = 6.25      # +0.30 mm slip-fit coaxial pilot bore
SF50_THREAD_CLEAR = 6.40  # Clearance bore for Ø5.80 mm M6 stud above nut
M6_NUT_AF = 10.30         # DIN 934 M6 hex nut (10.0 mm AF + 0.30 mm fit)
M6_NUT_H = 5.50           # DIN 934 M6 hex nut (5.0 mm thick + 0.50 mm fit)


def add_bevel_ledge(x0, x1, y0, y1, z_top, step_dir, step_mm):
    """45-degree self-supporting triangular prism corbel below z_top (no overhangs!).
    step_dir in ('+x', '-x', '+y', '-y') indicates which direction the ledge grows as z rises.
    """
    h = step_mm
    if step_dir == "+x":
        # Full width [x0, x1] at z_top; tapers to x0 at z_top - h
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


def sight_ring_cut(r_in):
    """Through-bore + gentle 0.8 mm top entry chamfer for the sight-ring."""
    bore = cylinder((0.0, 0.0, -1.0), (0.0, 0.0, RING_H + 2.0), r_in)
    ch_top = occ.addCone(0.0, 0.0, RING_H - 0.8, 0.0, 0.0, 1.3, r_in, r_in + 1.3)
    ch_bot = occ.addCone(0.0, 0.0, 0.8, 0.0, 0.0, -1.3, r_in, r_in + 1.3)
    return union(bore, ch_top, ch_bot)


def build_probe_extender(rod_od=DEFAULT_ROD_OD):
    """Build sf50_probe_extender upright (z=0 on bed, cone tip at z=68.6 mm).
    Uses a standard DIN 934 M6 hex nut dropped into a side slot, plus a Ø6.25 mm
    coaxial pilot bore riding on the measured Ø5.95 mm unthreaded SF-50 shank.
    """
    r_collar = 7.5   # Ø15.0 mm base collar (ample wall around 10.3 mm AF M6 nut)
    r_rod = rod_od / 2.0
    z_col = 20.0
    z_taper = z_col + (r_collar - r_rod)  # 45-deg self-supporting taper! (23.5 mm)
    z_barrel_end = 65.0
    cone_h = r_rod - 0.4                  # 45-deg cone tapering to Ø0.8 mm blunted apex (3.6 mm)
    z_tip = z_barrel_end + cone_h         # 68.6 mm

    collar = cylinder((0.0, 0.0, 0.0), (0.0, 0.0, z_col), r_collar)
    taper = occ.addCone(0.0, 0.0, z_col, 0.0, 0.0, z_taper - z_col, r_collar, r_rod)
    barrel = cylinder((0.0, 0.0, z_taper - 0.2), (0.0, 0.0, z_barrel_end - z_taper + 0.2), r_rod)
    cone = occ.addCone(0.0, 0.0, z_barrel_end, 0.0, 0.0, cone_h, r_rod, 0.4)
    body = union(collar, taper, barrel, cone)

    cuts = []
    # Two wrench flats on collar (13.0 mm across flats) for easy tightening
    cuts.append(box(-10.0, 10.0, 6.5, 10.0, -0.5, z_col - 1.0))
    cuts.append(box(-10.0, 10.0, -10.0, -6.5, -0.5, z_col - 1.0))

    # Coaxial pilot bore for Ø5.95 mm unthreaded shank (z = 0..6.5 mm) + entry chamfer
    cuts.append(cylinder((0.0, 0.0, -1.0), (0.0, 0.0, 7.6), SF50_PILOT_ID / 2.0))
    cuts.append(occ.addCone(0.0, 0.0, 0.8, 0.0, 0.0, -1.3, SF50_PILOT_ID / 2.0, SF50_PILOT_ID / 2.0 + 1.3))

    # Side-entry captive DIN 934 M6 hex nut slot (z = 6.5..12.0 mm, enters from +X)
    # Regular hexagon with flat-to-flat = M6_NUT_AF along Y -> circumradius = AF / sqrt(3)
    af = M6_NUT_AF
    rc = af / np.sqrt(3.0)
    hex_poly = [
        (-rc, 0.0),
        (-rc / 2.0, -af / 2.0),
        (10.0, -af / 2.0),
        (10.0, +af / 2.0),
        (-rc / 2.0, +af / 2.0),
    ]
    nut_slot = c.extrude_polygon([(x, y, 6.5) for x, y in hex_poly], [0.0, 0.0, M6_NUT_H])
    cuts.append(nut_slot)

    # Clearance bore above nut for the Ø5.80 mm M6 male stud tip (up to z = 20.5 mm)
    cuts.append(cylinder((0.0, 0.0, 11.5), (0.0, 0.0, 9.0), SF50_THREAD_CLEAR / 2.0))

    return cut(body, cuts), {"total_length_mm": round(z_tip, 2), "barrel_z_range_mm": [round(z_taper, 2), z_barrel_end]}


def build_collimator_center(rod_od=DEFAULT_ROD_OD, gap_r=DEFAULT_GAP_R, L=DEFAULT_STANDOFF):
    """Ring-down Center C0 collimator: plugs into Spider hub (±22 mm, 0) locating sockets."""
    r_in = rod_od / 2.0 + gap_r
    r_out = r_in + RING_WALL
    px = cal.C0_PIN_R  # 22.0 mm

    ring = cylinder((0.0, 0.0, 0.0), (0.0, 0.0, RING_H), r_out)
    bar = box(-(px + 4.0), px + 4.0, -4.0, 4.0, 0.0, RING_H)
    parts = [ring, bar]
    for s in (-1.0, 1.0):
        # Straight vertical pillar (7 x 8 mm) resting flat on Spider hub at z_p = L
        parts.append(box(s * px - 3.5, s * px + 3.5, -4.0, 4.0, 0.0, L))
        # Ø3.8 mm x 4.5 mm locating pin + 0.6 mm tip chamfer
        parts.append(cylinder((s * px, 0.0, L - 0.5), (0.0, 0.0, 4.4), 1.9))
        parts.append(occ.addCone(s * px, 0.0, L + 3.9, 0.0, 0.0, 0.6, 1.9, 1.3))
    return cut(union(*parts), [sight_ring_cut(r_in)])


def build_collimator_top_z(rod_od=DEFAULT_ROD_OD, gap_r=DEFAULT_GAP_R, L=DEFAULT_STANDOFF):
    """Ring-down Cardinal Top-Z collimator: straddles the 20 mm arm width with end-stop
    at r = 88 mm and 45-deg seating ledges resting on top face z = Z1.
    Print coords (u, v, z_p) -> Spider (r = 80 + u, t = v, z = Z1 + L - z_p).
    """
    r_in = rod_od / 2.0 + gap_r
    r_out = r_in + RING_WALL
    v_arm = cal.ARM_W / 2.0 + FIT     # 10.25 mm
    v_out = v_arm + 3.8               # 14.05 mm
    u_end = 8.0 + FIT                 # 8.25 mm (outer end face at r = 88 mm)
    u_out = u_end + 3.2               # 11.45 mm
    grip_z1 = L + 10.0                # 10 mm down the 12 mm arm sides

    ring = cylinder((0.0, 0.0, 0.0), (0.0, 0.0, RING_H), r_out)
    bar = box(-4.5, 4.5, -v_out, v_out, 0.0, RING_H)
    parts = [ring, bar]

    for s in (-1.0, 1.0):
        vy0, vy1 = (v_arm, v_out) if s > 0 else (-v_out, -v_arm)
        # Main vertical side pillar gripping arm side (u in [-5.5, +u_out])
        parts.append(box(-5.5, u_out, vy0, vy1, 0.0, grip_z1))
        # Base connector gusset from u=4.5 to u_out at bed z_p=0..RING_H (already fused above!)
        # 45-deg self-supporting seating ledge resting on arm top face at z_p = L (v_in = 7.0, clear of Ø7.2 dimple!)
        ledge_in = 7.0
        step = v_arm - ledge_in  # 3.25 mm -> 45-deg corbel from L - 3.25 to L
        if s > 0:
            parts.append(add_bevel_ledge(-5.5, 7.5, ledge_in, v_arm + 0.2, L, "-y", step))
        else:
            parts.append(add_bevel_ledge(-5.5, 7.5, -(v_arm + 0.2), -ledge_in, L, "+y", step))
        # End-stop corner ear hooking around r = 88 mm end face (u in [u_end, u_out], v in [5.5, v_out])
        # Grown via 45-deg bevel from v_arm to v=5.5 at z_p = L - 4.75 .. L, then straight up to grip_z1!
        ear_in = 5.5
        step_e = v_arm - ear_in  # 4.75 mm
        if s > 0:
            parts.append(add_bevel_ledge(u_end, u_out, ear_in, v_arm + 0.2, L, "-y", step_e))
            parts.append(box(u_end, u_out, ear_in, v_arm + 0.2, L, grip_z1))
        else:
            parts.append(add_bevel_ledge(u_end, u_out, -(v_arm + 0.2), -ear_in, L, "+y", step_e))
            parts.append(box(u_end, u_out, -(v_arm + 0.2), -ear_in, L, grip_z1))

    return cut(union(*parts), [sight_ring_cut(r_in)])


def build_collimator_radial(rod_od=DEFAULT_ROD_OD, gap_r=DEFAULT_GAP_R, L=DEFAULT_STANDOFF):
    """Ring-down Cardinal Radial collimator: slides onto the 20 x 12 mm arm tip from outside,
    gripping all 4 sides via two vertical C-channels and seating via 45-deg ledges on r = 88 mm.
    Print coords (u, v, z_p) -> Spider (r = 88 + L - z_p, t = v, z = Z_MID + u).
    """
    r_in = rod_od / 2.0 + gap_r
    r_out = r_in + RING_WALL
    u_arm = cal.H_CAP / 2.0 + FIT     # 6.25 mm (half of 12 mm arm height)
    u_out = u_arm + 3.2               # 9.45 mm
    v_arm = cal.ARM_W / 2.0 + FIT     # 10.25 mm (half of 20 mm arm width)
    v_out = v_arm + 3.8               # 14.05 mm
    grip_z1 = L + 12.0                # 12 mm grip along the 16 mm exposed arm tip

    ring = cylinder((0.0, 0.0, 0.0), (0.0, 0.0, RING_H), r_out)
    bar = box(-4.5, 4.5, -v_out, v_out, 0.0, RING_H)
    parts = [ring, bar]

    for sv in (-1.0, 1.0):
        vy0, vy1 = (v_arm, v_out) if sv > 0 else (-v_out, -v_arm)
        # Main vertical side rail along v = ±[10.25..14.05], spanning u in [-u_out, +u_out]
        parts.append(box(-u_out, u_out, vy0, vy1, 0.0, grip_z1))
        # Top & bottom C-channel lips (u = ±[6.25..9.45], extending inward to v = ±6.5 mm from bed up!)
        # Wait: running the C-channel lips from z_p = 0 to grip_z1 means ZERO overhangs anywhere!
        v_lip = 6.5
        ly0, ly1 = (v_lip, v_out) if sv > 0 else (-v_out, -v_lip)
        for su in (-1.0, 1.0):
            ux0, ux1 = (u_arm, u_out) if su > 0 else (-u_out, -u_arm)
            parts.append(box(ux0, ux1, ly0, ly1, 0.0, grip_z1))
        # 45-deg self-supporting seating stop resting on the r = 88 mm end face at z_p = L
        # (reaches inward to v = ±7.0 mm, completely clear of the Ø7.2 mm radial dimple at ±3.6 mm!)
        step = v_arm - 7.0
        if sv > 0:
            parts.append(add_bevel_ledge(-5.5, 5.5, 7.0, v_arm + 0.2, L, "-y", step))
        else:
            parts.append(add_bevel_ledge(-5.5, 5.5, -(v_arm + 0.2), -7.0, L, "+y", step))

    return cut(union(*parts), [sight_ring_cut(r_in)])


def build_collimator_tangential(rod_od=DEFAULT_ROD_OD, gap_r=DEFAULT_GAP_R, L=DEFAULT_STANDOFF):
    """Ring-down Cardinal Tangential collimator (reversible for all 8 CCW & CW yaw dimples!):
    Straddles the 12 mm arm height (top & bottom) with corner stops hooking around the r = 88 mm
    arm end to auto-center at exact r = 80.0 mm, and 45-deg seating ledges on t = ±10.0 mm.
    Print coords (u, v, z_p) -> Spider (r = 80 + v, t = ±(10 + L - z_p), z = Z_MID + u).
    """
    r_in = rod_od / 2.0 + gap_r
    r_out = r_in + RING_WALL
    u_arm = cal.H_CAP / 2.0 + FIT     # 6.25 mm
    u_out = u_arm + 3.6               # 9.85 mm
    v_end = 8.0 + FIT                 # 8.25 mm (arm outer end at r = 88 mm)
    v_out = v_end + 3.2               # 11.45 mm
    v_in = -6.5                       # Stops 1.5 mm clear of stiffening ring at r = 72 mm (v = -8.0)!
    grip_z1 = L + 14.0                # 14 mm grip across the 20 mm arm width

    ring = cylinder((0.0, 0.0, 0.0), (0.0, 0.0, RING_H), r_out)
    bar = box(-u_out, u_out, -4.5, 4.5, 0.0, RING_H)
    parts = [ring, bar]

    for su in (-1.0, 1.0):
        ux0, ux1 = (u_arm, u_out) if su > 0 else (-u_out, -u_arm)
        # Main vertical pillar gripping top/bottom of arm (v in [-6.5, +11.45])
        parts.append(box(ux0, ux1, v_in, v_out, 0.0, grip_z1))
        # 45-deg seating ledge resting on side face t = ±10 mm at z_p = L (u_in = 4.2, clear of Ø7.2 dimple!)
        u_ledge = 4.2
        step = u_arm - u_ledge  # 2.05 mm
        if su > 0:
            parts.append(add_bevel_ledge(u_ledge, u_arm + 0.2, -6.0, 7.5, L, "-x", step))
        else:
            parts.append(add_bevel_ledge(-(u_arm + 0.2), -u_ledge, -6.0, 7.5, L, "+x", step))
        # Corner end-stop hooking around r = 88 mm outer end face (v in [v_end, v_out], u in [4.2, u_out])
        if su > 0:
            parts.append(add_bevel_ledge(u_ledge, u_arm + 0.2, v_end, v_out, L, "-x", step))
            parts.append(box(u_ledge, u_arm + 0.2, v_end, v_out, L, grip_z1))
        else:
            parts.append(add_bevel_ledge(-(u_arm + 0.2), -u_ledge, v_end, v_out, L, "+x", step))
            parts.append(box(-(u_arm + 0.2), -u_ledge, v_end, v_out, L, grip_z1))

    return cut(union(*parts), [sight_ring_cut(r_in)])


def export_part(name, build_fn, mesh_mm=2.2):
    gmsh.clear()
    gmsh.model.add(name)
    res = build_fn()
    meta = {}
    if isinstance(res, tuple):
        _, meta = res
    occ.synchronize()
    gmsh.write(str(STEP_DIR / f"{name}.step"))
    gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_mm * 0.35)
    gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_mm)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
    gmsh.model.mesh.generate(2)
    # Extract watertight surface triangles directly (faster than 3D tet mesh for small clips!)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    pts = coords.reshape(-1, 3)
    node_map = {int(t): i for i, t in enumerate(tags)}
    tris = []
    for _, ent in gmsh.model.getEntities(2):
        types, _, enodes = gmsh.model.mesh.getElements(2, ent)
        for et, en in zip(types, enodes):
            if et == 2:
                arr = np.vectorize(node_map.get)(en.reshape(-1, 3))
                tris.append(arr)
    tris = np.vstack(tris)
    edges = np.sort(tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2), f"{name} surface not watertight!"
    dims = print_stl(STL_DIR / f"{name}.stl", name, pts.copy(), tris).tolist()
    c.write_raw_stl(ASM_DIR / f"{name}_asm.stl", pts / 1000.0, tris)
    print(f"  {name:24s}: {len(pts):5d} verts, {len(tris):6d} tris, print box = {np.round(dims, 1)} mm", flush=True)
    return dims, meta


def audit_assembled_fit(rod_od, gap_r, L):
    """Exact OpenCASCADE Boolean fit audit placing ALL 4 clips + probe extender simultaneously
    on deck_cal_spider (on distinct stations so we check spider-vs-clip AND probe-vs-clip)!
      - collimator_center     at C0 (0, 0, Z1)
      - collimator_top_z      on +X arm (0 deg)
      - collimator_radial     on +Y arm (90 deg)
      - collimator_tangential on -X arm (180 deg, CCW side)
      - sf50_probe_extender   inserted coaxially through collimator_top_z into Z_+X dimple!
    """
    gmsh.clear()
    gmsh.model.add("Spider_Collimators_Fit_Audit")
    spider = cal.build_deck_cal_spider()

    # 1. Center clip: (u, v, z_p) -> (u, v, Z1 + L - z_p) => R = diag(1, -1, -1) [det=+1!], orig = (0, 0, Z1 + L)
    c_ctr = build_collimator_center(rod_od, gap_r, L)
    c.place_local(c_ctr, np.diag([1.0, -1.0, -1.0]), np.array([0.0, 0.0, cal.Z1 + L]))

    # 2. Top-Z clip on +X arm: (u, v, z_p) -> (80+u, -v, Z1+L-z_p) [det=+1!]
    c_top = build_collimator_top_z(rod_od, gap_r, L)
    c.place_local(c_top, np.diag([1.0, -1.0, -1.0]), np.array([cal.RZ_CARD, 0.0, cal.Z1 + L]))

    # 3. Radial clip on +Y arm: (u, v, z_p) -> (-v, 88+L-z_p, Z_MID+u)
    #    Check det: cols = [(0,0,1), (-1,0,0), (0,-1,0)] -> det = +1!
    c_rad = build_collimator_radial(rod_od, gap_r, L)
    R_rad = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    assert np.isclose(np.linalg.det(R_rad), 1.0)
    c.place_local(c_rad, R_rad, np.array([0.0, cal.RH_OUT + L, cal.Z_MID]))

    # 4. Tangential clip on -X arm (+Y side, CCW pushing -Y):
    #    Spider -X arm has r = -x, t = -y; +Y side is y = +10 mm.
    #    Want u -> z - Z_MID, v -> (-x) - 80 (so v=+8 -> x=-88!), z_p -> (10+L) - y!
    #    Cols: u=(0,0,1), v=(-1,0,0), z_p=(0,-1,0) -> det = +1!
    c_tan = build_collimator_tangential(rod_od, gap_r, L)
    R_tan = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    c.place_local(c_tan, R_tan, np.array([-cal.RZ_CARD, 10.0 + L, cal.Z_MID]))

    # 5. Probe extender inserted vertically through collimator_top_z into +X top Z dimple!
    #    Cone apex is at z_local = 68.6 mm; seats ~2.0 mm below Z1 (dimple seat depth), so place apex at Z1 - 1.5 mm
    probe, pmeta = build_probe_extender(rod_od)
    z_tip = pmeta["total_length_mm"]
    # Invert probe: local +z -> world -z: R = diag(1, -1, -1), origin = (80, 0, Z1 - 1.5 + z_tip)
    c.place_local(probe, np.diag([1.0, -1.0, -1.0]), np.array([cal.RZ_CARD, 0.0, cal.Z1 - 1.5 + z_tip]))

    occ.synchronize()
    items = [
        ("deck_cal_spider", spider),
        ("collimator_center", c_ctr),
        ("collimator_top_z", c_top),
        ("collimator_radial", c_rad),
        ("collimator_tangential", c_tan),
        ("sf50_probe_extender", probe),
    ]
    overlaps = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            v = c.interference_vol(items[i][1], items[j][1])
            if v > 0.05:
                overlaps.append({"first": items[i][0], "second": items[j][0], "volume_mm3": round(v, 4)})
    for name, tag in items:
        gmsh.model.setEntityName(3, tag, name)
    gmsh.write(str(STEP_DIR / "spider_with_collimators.step"))
    return overlaps, pmeta


def render_collimator_views(L, z_tip):
    """Render 4-panel MuJoCo visual inspection of the probe extender + all 4 clips seated on the Spider."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco
    from scipy.spatial.transform import Rotation

    xml_path = OUT / "render_collimators.xml"
    root = ET.Element("mujoco", model="Spider with Sight-Collimators and SF-50 Probe Extender")
    ET.SubElement(root, "compiler", angle="radian")
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "headlight", ambient=".45 .45 .45", diffuse=".72 .72 .72")
    ET.SubElement(vis, "global", offwidth="1100", offheight="900")
    assets = ET.SubElement(root, "asset")
    for n in ("deck_cal_spider", "collimator_center", "collimator_top_z",
              "collimator_radial", "collimator_tangential", "sf50_probe_extender"):
        ET.SubElement(assets, "mesh", name=n, file=str(OUT / f"{n}_asm.stl"))
    world = ET.SubElement(root, "worldbody")

    def fmt(a):
        return " ".join(f"{x:.17g}" for x in a)

    def add_geom(name, mesh, pos_mm, R_mat, rgba):
        q = Rotation.from_matrix(R_mat).as_quat()[[3, 0, 1, 2]]
        ET.SubElement(world, "geom", name=name, type="mesh", mesh=mesh,
                      pos=fmt(np.asarray(pos_mm) / 1000.0), quat=fmt(q),
                      rgba=rgba, contype="0", conaffinity="0")

    R_flip = np.diag([1.0, -1.0, -1.0])
    R_rad = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    add_geom("spider", "deck_cal_spider", [0, 0, 0], np.eye(3), ".92 .76 .24 1")
    add_geom("c_ctr", "collimator_center", [0, 0, cal.Z1 + L], R_flip, ".20 .68 .88 1")
    add_geom("c_top", "collimator_top_z", [cal.RZ_CARD, 0, cal.Z1 + L], R_flip, ".24 .78 .45 1")
    add_geom("c_rad", "collimator_radial", [0, cal.RH_OUT + L, cal.Z_MID], R_rad, ".88 .38 .32 1")
    add_geom("c_tan", "collimator_tangential", [-cal.RZ_CARD, 10.0 + L, cal.Z_MID], R_rad, ".68 .42 .88 1")
    add_geom("probe", "sf50_probe_extender", [cal.RZ_CARD, 0, cal.Z1 - 1.5 + z_tip], R_flip, ".82 .85 .90 1")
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
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
        ax.set_axis_off()

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.8), constrained_layout=True)
    view(axes[0, 0], "A. All 4 reusable sight-collimators + Ø8 mm probe on Spider", 42, -24, 0.34, [0.0, 0.015, 0.132])
    view(axes[0, 1], "B. Top-Z clip (green) + probe extender (0.80 mm annular air gap)", 145, -18, 0.12, [0.080, 0.0, 0.145])
    view(axes[1, 0], "C. Radial clip (red, +Y) & Center clip (cyan, C0 pins)", -42, -22, 0.19, [0.0, 0.065, 0.125])
    view(axes[1, 1], "D. Reversible Tangential clip (purple, -X arm yaw) & end-stops", 125, -20, 0.15, [-0.080, 0.025, 0.112])

    out_fig = FIG_DIR / "tal220-compact-cal-collimators.png"
    fig.savefig(out_fig, dpi=150)
    fig.savefig(OUT / "collimators_views.png", dpi=150)
    plt.close(fig)
    print(f"Saved collimator visual inspection to {out_fig}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rod-od-mm", type=float, default=DEFAULT_ROD_OD)
    parser.add_argument("--gap-r-mm", type=float, default=DEFAULT_GAP_R)
    parser.add_argument("--standoff-mm", type=float, default=DEFAULT_STANDOFF)
    args = parser.parse_args()

    rod_od, gap_r, L = args.rod_od_mm, args.gap_r_mm, args.standoff_mm
    ring_id = rod_od + 2.0 * gap_r
    theta_max_deg = float(np.rad2deg(np.arctan(gap_r / (L - RING_H / 2.0))))
    print(f"Building SF-50 Probe Extender (OD={rod_od} mm) & 4 Sight-Collimators "
          f"(ID={ring_id:.2f} mm, gap={gap_r:.2f} mm, L={L:.1f} mm -> theta_max={theta_max_deg:.2f} deg)...", flush=True)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 4)
    try:
        print("1. Running exact OpenCASCADE assembled Boolean clearance audit (all 4 clips + probe vs Spider)...", flush=True)
        overlaps, pmeta = audit_assembled_fit(rod_od, gap_r, L)
        print("   Assembled fit audit:", "ZERO OVERLAPS!" if not overlaps else overlaps, flush=True)
        assert not overlaps, f"Found overlaps: {overlaps}"

        print("2. Exporting STEP + print-oriented STLs...", flush=True)
        part_specs = [
            ("sf50_probe_extender", lambda: build_probe_extender(rod_od)),
            ("collimator_center", lambda: build_collimator_center(rod_od, gap_r, L)),
            ("collimator_top_z", lambda: build_collimator_top_z(rod_od, gap_r, L)),
            ("collimator_radial", lambda: build_collimator_radial(rod_od, gap_r, L)),
            ("collimator_tangential", lambda: build_collimator_tangential(rod_od, gap_r, L)),
        ]
        dims_map = {}
        for name, fn in part_specs:
            dims, _ = export_part(name, fn)
            dims_map[name] = [round(x, 2) for x in dims]
    finally:
        gmsh.finalize()

    print("3. Running Slic3r zero-support printability audit on all 5 new STLs...", flush=True)
    sl_map = {}
    tot_fil = 0.0
    for name in dims_map:
        sl = c.slicer_audit(STL_DIR / f"{name}.stl")
        sl_map[name] = sl
        tot_fil += sl["filament_m"]
        print(f"   {name:24s}: {sl}", flush=True)
    print(f"   TOTAL filament for extender + all 4 clips: {tot_fil:.2f} m (~{tot_fil * 3.0:.0f} g PLA at 100% infill!)", flush=True)

    # Buckling & compressive stress summary at 50 N in PLA (E=2.45 GPa)
    A_mm2 = np.pi * (rod_od / 2.0) ** 2
    I_mm4 = np.pi * (rod_od ** 4) / 64.0
    L_eff = 45.0
    P_cr_pinned = float(np.pi ** 2 * 2450.0 * I_mm4 / (L_eff ** 2))
    summary = {
        "measured_sf50_shaft_mm": {"thread_od": [5.75, 5.80], "neck_od": 4.64, "shank_od": 5.95, "protrusion_est": 19.5},
        "collimator_params": {
            "rod_od_mm": rod_od, "gap_r_mm": gap_r, "ring_id_mm": round(ring_id, 3),
            "standoff_mm": L, "theta_max_deg": round(theta_max_deg, 3),
            "sigma_alpha_uniform_deg": round(theta_max_deg / np.sqrt(2.0), 3),
        },
        "probe_extender_mechanics": {
            **pmeta,
            "compressive_stress_50N_MPa": round(50.0 / A_mm2, 3),
            "euler_buckling_pinned_N": round(P_cr_pinned, 1),
            "buckling_safety_factor_50N": round(P_cr_pinned / 50.0, 1),
        },
        "overlaps": overlaps,
        "parts": {n: {"print_box_mm": dims_map[n], "slic3r": sl_map[n]} for n in dims_map},
        "total_filament_m": round(tot_fil, 2),
    }
    (OUT / "collimator_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved collimator audit to {OUT / 'collimator_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
