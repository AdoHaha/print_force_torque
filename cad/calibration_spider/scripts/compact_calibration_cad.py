"""Parametric printable CAD, OpenCASCADE clearance audit, 3D FEM stiffness/stress
check, and Slic3r zero-support printability audit for the Compact TAL220 SF-50
Calibration Hardware:

1. deck_cal_spider (.step / .stl): Bolt-on 4-spoke + stiffening-ring Calibration
   Spider mounting directly to the existing Deck's 6x M6 Ø80 mm bolt circle
   (z = 104.7..116.7 mm, OD = Ø176 mm, 100% clears all Tier-2 cables by 2.2 mm,
   zero supports, zero disassembly of an already-built sensor).
   Provides:
   - Center conical seat + Ø3.2 mm pull-cord bore at (0, 0, +12 mm) for pure ±Fz
   - 4 cardinal top conical seats + pull-cord bores at R = 80 mm (0/90/180/270 deg)
   - 4 cardinal radial push dimples at R = 88 mm, dz = +6 mm
   - 8 cardinal tangential push dimples (CW & CCW) at R = 80 mm, dz = +6 mm
   - 4 direct SF-50 hook cutouts along the cardinal spokes (for hooking without cord)
   - 4 diagonal 45-deg top dimples (R = 76 mm) + 4 diagonal radial dimples (R = 88 mm)
     for independent held-out Validation loads in webapp/calibration.mjs
   - Visual +X orientation notch and spoke alignment sight-grooves (<1 deg aiming)

2. mid_plate_cal (.step / .stl): Optional revised Mid-Plate keeping 100% of the
   verified flexure/shuttle/tunnel geometry while adding 4 cardinal radial dimples
   and 4 low-profile tangential diagnostic lugs at z = 67.5 mm (exact Tier-2
   mid-height) for isolated Tier-2 polarity/gain verification.
"""
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import gmsh
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

KIT_DIR = Path(__file__).resolve().parent.parent
V2_DIR = KIT_DIR.parent / "v2"
sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nested_2tier_compact as c
from emboss_digits import emboss_label
from cad_model import box, cell as cad_cell, cut, cylinder, mesh_arrays, occ, print_stl, union
from cell_port import constitutive, tetrahedra

STL_DIR = KIT_DIR / "print_stl"
STEP_DIR = KIT_DIR / "step"
DATA_DIR = KIT_DIR / "data"
ASM_DIR = DATA_DIR / "mujoco_asm"
for d in (STL_DIR, STEP_DIR, DATA_DIR, ASM_DIR):
    d.mkdir(parents=True, exist_ok=True)
OUT = DATA_DIR

# Calibration Spider dimensional contract (mm)
Z0 = c.DECK_Z1           # 104.7 mm (flat bottom rests directly on Deck top face)
H_CAP = 12.0             # 12.0 mm thick (z = 104.7 .. 116.7 mm)
Z1 = Z0 + H_CAP          # 116.7 mm
Z_MID = Z0 + 6.0         # 110.7 mm (dz = +6.0 mm above Deck flange)

HUB_R = 47.0             # Covers 6x M6 Ø80 mm bolt circle (r = 40 mm) with 7 mm wall
RING_R_IN = 62.0         # Stiffening ring inner radius (leaves r=72..88 mm 100% open for tangential dimples!)
RING_R_OUT = 72.0        # Stiffening ring outer radius (centered at R_DIAG = 67.0 mm)
RZ_CARD = 80.0           # Cardinal vertical dimple & tangential lever radius (center of exposed 72..88 mm pad!)
RH_OUT = 88.0            # Outer radial push face radius (inside Ø180 mm sensor OD!)
R_DIAG = 67.0            # Diagonal 45-deg vertical validation dimple radius on stiffening ring
ARM_W = 20.0             # Cardinal arm width (tangential faces at +/-10.0 mm)

# Conical dimple geometry (90 deg included angle -> 45 deg overhang -> 100% support-free!)
DIMPLE_TOP_R = 3.6       # Ø7.2 mm mouth (fits both 90-deg cone tip and bare Ø5.80 mm SF-50 M6 stud!)
DIMPLE_TOP_THROAT = 1.6  # Ø3.2 mm pull-cord / wire loop through-bore
DIMPLE_SIDE_R = 3.6      # Ø7.2 mm mouth on horizontal faces (3.2 mm deep -> 45 deg roof!)
DIMPLE_SIDE_DEPTH = 3.2
C0_PIN_R = 22.0          # Locating pin hole radius on center hub for collimator_center.stl
C0_PIN_HOLE_R = 2.1      # Ø4.2 mm blind socket (5.0 mm deep) for Ø3.8 mm clip pins

# Mid-Plate diagnostic dimple geometry (exact mid-height z = 67.5 mm)
MID_Z_DIAG = 0.5 * (c.MID_Z0 + c.MID_Z1)  # 67.5 mm


def cone_dimple(origin, axis, r_mouth, depth, r_tip=0.4):
    """90-degree-ish conical recess extending from origin inward along +axis."""
    u = np.asarray(axis, dtype=float)
    u = u / np.linalg.norm(u)
    p0 = np.asarray(origin, dtype=float) - 0.5 * u  # extend 0.5 mm outside surface for clean Boolean cut
    d_vec = (depth + 0.5) * u
    r0 = r_mouth + 0.5 * (r_mouth - r_tip) / depth
    return occ.addCone(*p0, *d_vec, r0, r_tip)


def top_countersunk_seat(x, y):
    """Top 90-deg countersunk seat (Ø7.0 -> Ø3.2 mm) + Ø3.2 mm vertical pull-cord through-bore."""
    # Cone starts 0.5 mm above Z1 for clean Boolean, reaches r=1.6 at depth 1.9 mm below Z1
    cone_depth = DIMPLE_TOP_R - DIMPLE_TOP_THROAT  # 1.9 mm (exact 45 deg cone!)
    c_top = occ.addCone(x, y, Z1 + 0.5, 0.0, 0.0, -(cone_depth + 0.5),
                        DIMPLE_TOP_R + 0.5, DIMPLE_TOP_THROAT)
    thru = cylinder((x, y, Z0 - 1.0), (0.0, 0.0, H_CAP + 2.0), DIMPLE_TOP_THROAT)
    # Small bottom chamfer (1.0 mm) so a pull-cord knot/loop seats cleanly underneath
    c_bot = occ.addCone(x, y, Z0 - 0.5, 0.0, 0.0, 1.5, DIMPLE_TOP_THROAT + 1.5, DIMPLE_TOP_THROAT)
    return union(c_top, thru, c_bot)


def build_deck_cal_spider():
    """Build the bolt-on 4-spoke + stiffening-ring Calibration Spider (z = 104.7..116.7 mm)."""
    hub = cylinder((0.0, 0.0, Z0), (0.0, 0.0, H_CAP), HUB_R)
    ring_outer = cylinder((0.0, 0.0, Z0), (0.0, 0.0, H_CAP), RING_R_OUT)
    ring_inner = cylinder((0.0, 0.0, Z0 - 1.0), (0.0, 0.0, H_CAP + 2.0), RING_R_IN)
    ring = cut(ring_outer, [ring_inner])

    parts = [hub, ring]

    # 4 cardinal arms (+X, +Y, -X, -Y) extending out to RH_OUT = 88 mm, width 20 mm
    for deg in (0.0, 90.0, 180.0, 270.0):
        er, et, ez = c.sector_basis(deg)
        R_sec = np.column_stack([er, et, ez])
        arm = box(HUB_R - 6.0, RH_OUT, -ARM_W / 2.0, ARM_W / 2.0, Z0, Z1)
        c.place_local(arm, R_sec, np.zeros(3))
        parts.append(arm)

    # 4 diagonal 45-deg validation radial pads extending from ring out to RH_OUT = 88 mm (width 14 mm)
    for deg in (45.0, 135.0, 225.0, 315.0):
        er, et, ez = c.sector_basis(deg)
        R_sec = np.column_stack([er, et, ez])
        pad = box(RING_R_IN + 2.0, RH_OUT, -7.0, 7.0, Z0, Z1)
        c.place_local(pad, R_sec, np.zeros(3))
        parts.append(pad)

    body = union(*parts)
    cuts = []

    # 1. Six M6 mounting holes on Ø80 mm bolt circle (r = 40 mm) with flush counterbores for DIN 912 M6!
    # Wait: M6 socket head is Ø10 mm x 6 mm tall -> counterbore Ø10.8 mm, depth 6.5 mm leaves 5.5 mm grip!
    for a_deg in (0, 60, 120, 180, 240, 300):
        a = np.deg2rad(a_deg)
        x, y = c.CENTER_BOLT * np.cos(a), c.CENTER_BOLT * np.sin(a)
        h_thru = cylinder((x, y, Z0 - 1.0), (0.0, 0.0, H_CAP + 2.0), 3.3)
        h_cb = cylinder((x, y, Z1 - 6.5), (0.0, 0.0, 7.5), 5.4)
        cuts.append(union(h_thru, h_cb))

    # 2. Center C0 vertical conical seat + Ø3.2 mm pull-cord bore at (0, 0)
    #    plus two Ø4.2 mm x 5 mm locating sockets at (±22 mm, 0) for collimator_center.stl
    cuts.append(top_countersunk_seat(0.0, 0.0))
    for sx in (-C0_PIN_R, C0_PIN_R):
        cuts.append(cylinder((sx, 0.0, Z1 - 5.0), (0.0, 0.0, 6.0), C0_PIN_HOLE_R))

    # 3. Four cardinal calibration arm stations (+X, +Y, -X, -Y)
    for deg in (0.0, 90.0, 180.0, 270.0):
        er, et, ez = c.sector_basis(deg)
        R_sec = np.column_stack([er, et, ez])

        # (a) Top vertical conical seat at R = 80.0 mm
        pt_z = RZ_CARD * er
        cuts.append(top_countersunk_seat(pt_z[0], pt_z[1]))

        # (b) Outer radial push dimple at R = 88.0 mm, z = Z_MID (axis inward along -er)
        cuts.append(cone_dimple(RH_OUT * er + Z_MID * ez, -er, DIMPLE_SIDE_R, DIMPLE_SIDE_DEPTH))

        # (c) Two opposed tangential push dimples at R = 80.0 mm, t = +/-10.0 mm, z = Z_MID
        #     -t face (y_loc = -10): pushed along +et (CCW -> +Mz)
        #     +t face (y_loc = +10): pushed along -et (CW -> -Mz)
        cuts.append(cone_dimple(RZ_CARD * er - (ARM_W / 2.0) * et + Z_MID * ez, +et,
                                DIMPLE_SIDE_R, DIMPLE_SIDE_DEPTH))
        cuts.append(cone_dimple(RZ_CARD * er + (ARM_W / 2.0) * et + Z_MID * ez, -et,
                                DIMPLE_SIDE_R, DIMPLE_SIDE_DEPTH))

        # (d) Direct SF-50 hook eye slot along the spoke between hub (r=47) and ring (r=62):
        #     Ø8.5 mm hole centered at r=54.5 mm -> 3.25 mm solid wall to hub/ring & 5.75 mm side rails!
        hook_slot = cylinder((54.5, 0.0, Z0 - 1.0), (0.0, 0.0, H_CAP + 2.0), 4.25)
        c.place_local(hook_slot, R_sec, np.zeros(3))
        cuts.append(hook_slot)

        # (e) Shallow 1.0 mm visual alignment sight-groove on top face from r=64 to r=75 mm
        groove = box(63.5, 74.5, -0.6, 0.6, Z1 - 0.8, Z1 + 0.5)
        c.place_local(groove, R_sec, np.zeros(3))
        cuts.append(groove)

    # 4. Asymmetric "+X" datum notch (two small shallow witness ticks on top of +X arm near r=46 mm)
    #    so the user can always visually identify +X without ambiguity!
    for y_off in (-5.5, 5.5):
        cuts.append(box(44.5, 50.5, y_off - 0.8, y_off + 0.8, Z1 - 0.8, Z1 + 0.5))

    # 5. Four diagonal 45-deg held-out validation points (top dimple at R=67 mm + radial dimple at R=88 mm)
    for deg in (45.0, 135.0, 225.0, 315.0):
        er, et, ez = c.sector_basis(deg)
        pt_v = R_DIAG * er
        cuts.append(top_countersunk_seat(pt_v[0], pt_v[1]))
        cuts.append(cone_dimple(RH_OUT * er + Z_MID * ez, -er, DIMPLE_SIDE_R, DIMPLE_SIDE_DEPTH))

    # 6. Bold embossed numbers (0.8 mm proud on top face Z1, strictly clear of all 4 collimator clips & bolts!)
    #    0 = Center C0; 1..4 = Cardinal arms (+X, +Y, -X, -Y); 5..8 = 45-deg validation pads (V1..V4); +X datum
    labels = []
    labels.extend(emboss_label("0", (0.0, 13.5), Z1, height=0.8, char_w=4.4, char_h=7.2, stroke=1.25))
    labels.extend(emboss_label("+X", (20.0, 14.0), Z1, height=0.8, char_w=3.8, char_h=6.0, stroke=1.1, spacing=1.2))
    for num, deg in zip(("1", "2", "3", "4"), (0.0, 90.0, 180.0, 270.0)):
        th = np.deg2rad(deg + 20.0)
        labels.extend(emboss_label(num, (R_DIAG * np.cos(th), R_DIAG * np.sin(th)), Z1,
                                   height=0.8, char_w=4.2, char_h=6.8, stroke=1.2, angle_deg=deg - 90.0))
    for num, deg in zip(("5", "6", "7", "8"), (45.0, 135.0, 225.0, 315.0)):
        th = np.deg2rad(deg + 14.0)
        labels.extend(emboss_label(num, (R_DIAG * np.cos(th), R_DIAG * np.sin(th)), Z1,
                                   height=0.8, char_w=4.0, char_h=6.4, stroke=1.15, angle_deg=deg - 90.0))

    return union(cut(body, cuts), *labels)


def build_mid_plate_cal(t1, t2):
    """Build Mid-Plate with integrated Tier-2 diagnostic push dimples at z = 67.5 mm.
    Adds:
      - 4 cardinal radial conical dimples on the outer cylindrical rim (0, 90, 180, 270 deg; R = 90 mm)
      - 4 low-profile tangential diagnostic tabs (protruding 6 mm to R = 96 mm, width 14 mm,
        height 12 mm around z = 67.5 mm with 45-deg support-free lower chamfer!) at 0, 90, 180, 270 deg
        Wait: placing tangential tabs at 30, 150, 270 (or 0, 90, 180, 270) — let's put radial dimples
        at 0, 90, 180, 270 deg (flush on the Ø180 rim!) and tangential push lugs at 35, 155, 275 deg
        Wait: 0, 90, 180, 270 deg are ALL clear of M5 tunnels (at 108, 228, 348 deg)!
        So putting a small 14 mm wide x 6 mm proud radial boss at 0, 90, 180, 270 deg gives BOTH
        a flat outer radial dimple (at R = 96 mm) AND two flat opposed tangential dimples (at R = 92 mm)
        with a 45-deg self-supporting underside bevel!
    """
    base_mid = c.build_mid_plate(t1, t2, open_rim=False)
    tabs = []
    cuts = []
    # Tab z-range: full height from MID_Z0 (55 mm) to MID_Z1 (80 mm) -> ZERO overhangs, 100% flat on bed!
    # Wait: check if full-height tab at 0, 90, 180, 270 interferes with ANYTHING (beams, cables, M5 tools)!
    # At 180 deg, Tier-2_2 beam is at r = 60 mm, cable goes radially outward at z = 94..102.5 mm (well above z=80!).
    # M5 tunnels exit at 108, 228, 348 deg -> 0 deg is 12 deg (18.8 mm!) from 348 deg! Half-width 7 mm -> 11.8 mm clearance!
    for deg in (0.0, 90.0, 180.0, 270.0):
        er, et, ez = c.sector_basis(deg)
        R_sec = np.column_stack([er, et, ez])
        tab = box(c.RAD - 3.0, c.RAD + 7.0, -7.5, 7.5, c.MID_Z0, c.MID_Z1)
        c.place_local(tab, R_sec, np.zeros(3))
        tabs.append(tab)

        # Radial diagnostic dimple on outer face (R = 97.0 mm, z = 67.5 mm)
        cuts.append(cone_dimple((c.RAD + 7.0) * er + MID_Z_DIAG * ez, -er,
                                DIMPLE_SIDE_R, DIMPLE_SIDE_DEPTH))
        # Opposed tangential diagnostic dimples on side faces (R = 93.0 mm, t = +/-7.5 mm, z = 67.5 mm)
        cuts.append(cone_dimple((c.RAD + 3.0) * er - 7.5 * et + MID_Z_DIAG * ez, +et,
                                DIMPLE_SIDE_R, DIMPLE_SIDE_DEPTH))
        cuts.append(cone_dimple((c.RAD + 3.0) * er + 7.5 * et + MID_Z_DIAG * ez, -et,
                                DIMPLE_SIDE_R, DIMPLE_SIDE_DEPTH))

    return cut(union(base_mid, *tabs), cuts)


def audit_spider_fem(points_m, tets):
    """3D tetrahedral linear-elastic FEM check of the Calibration Spider in PLA (2.45 GPa)
    under worst-case 50 N SF-50 pushes (vertical & tangential at R = 80 mm arm tip).
    Supports: clamped bottom face on the Deck contact footprint (z = Z0, r <= 48 mm).
    """
    B, vol = tetrahedra(points_m, tets)
    D = constitutive() * (2.45e9 / 69e9)
    element = (B.transpose(0, 2, 1) @ D @ B) * vol[:, None, None]
    dofs = (3 * tets[:, :, None] + np.arange(3)).reshape(-1, 12)
    rows = np.broadcast_to(dofs[:, :, None], element.shape).ravel()
    cols = np.broadcast_to(dofs[:, None, :], element.shape).ravel()
    n = 3 * len(points_m)
    K = coo_matrix((element.ravel(), (rows, cols)), shape=(n, n)).tocsc()

    # Clamp bottom contact face against Deck hub (z = Z0, r <= 48 mm)
    z0_m = Z0 / 1000.0
    sup = (abs(points_m[:, 2] - z0_m) < 1e-4) & (np.linalg.norm(points_m[:, :2], axis=1) <= 0.0485)
    assert sup.sum() >= 20, sup.sum()
    free = ~np.repeat(sup, 3)

    # Build 3 worst-case 50 N point-patch load vectors on the +X arm
    cases = [
        ("vertical_50N_at_R80",   np.array([0.080, 0.0, Z1 / 1000.0]),      np.array([0.0, 0.0, -50.0])),
        ("tangential_50N_at_R80", np.array([0.080, -0.010, Z_MID / 1000.0]), np.array([0.0, 50.0, 0.0])),
        ("radial_50N_at_R88",     np.array([0.088, 0.0, Z_MID / 1000.0]),   np.array([-50.0, 0.0, 0.0])),
        ("center_50N_at_R0",      np.array([0.0, 0.0, Z1 / 1000.0]),        np.array([0.0, 0.0, -50.0])),
    ]
    F_mat = np.zeros((n, len(cases)))
    for j, (name, target, force) in enumerate(cases):
        dist = np.linalg.norm(points_m - target, axis=1)
        patch = np.flatnonzero(dist < 0.0055)
        assert len(patch) >= 3, (name, len(patch))
        f_node = force / len(patch)
        for p in patch:
            F_mat[3 * p:3 * p + 3, j] = f_node

    sol = splu(K[free, :][:, free]).solve(F_mat[free])
    disp = np.zeros_like(F_mat)
    disp[free] = sol

    out = {"nodes": len(points_m), "tetrahedra": len(tets), "support_nodes": int(sup.sum()), "load_cases_50N_PLA": {}}
    for j, (name, target, force) in enumerate(cases):
        u = disp[:, j].reshape(-1, 3)
        dist = np.linalg.norm(points_m - target, axis=1)
        u_load = u[np.argmin(dist)]
        u_mag_um = float(1e6 * np.linalg.norm(u_load))
        s = (D @ B @ disp[dofs, j][:, :, None])[:, :, 0] / 1e6
        xx, yy, zz, yz, xz, xy = s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4], s[:, 5]
        vm = np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3.0 * (xy ** 2 + yz ** 2 + xz ** 2))
        T = np.zeros((len(vol), 3, 3))
        T[:, 0, 0] = xx; T[:, 1, 1] = yy; T[:, 2, 2] = zz
        T[:, 1, 2] = T[:, 2, 1] = yz; T[:, 0, 2] = T[:, 2, 0] = xz; T[:, 0, 1] = T[:, 1, 0] = xy
        p1 = np.linalg.eigvalsh(T)[:, 2]
        order = np.argsort(p1)
        cdf = np.cumsum(vol[order]) / np.sum(vol)
        p999 = float(p1[order[np.searchsorted(cdf, 0.999)]])
        out["load_cases_50N_PLA"][name] = {
            "load_point_deflection_um": round(u_mag_um, 1),
            "lever_shift_pct": round(100.0 * (u_mag_um / 1e6) / 0.080, 3),
            "peak_principal_tension_MPa": round(float(p1.max()), 2),
            "p999_principal_tension_MPa": round(p999, 2),
            "peak_von_mises_MPa": round(float(vm.max()), 2),
        }
    return out


def main():
    t1, t2 = c.layout_channels()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 4)
    try:
        print("1. Building full assembly + Calibration Spider + Diagnostic Mid-Plate for exact Boolean audit...", flush=True)
        gmsh.clear()
        gmsh.model.add("Compact_Cal_Assembly")
        base = c.build_base(t2)
        mid_cal = build_mid_plate_cal(t1, t2)
        deck = c.build_deck(t1)
        spider = build_deck_cal_spider()
        printed = [("base", base), ("mid_plate_cal", mid_cal), ("deck", deck), ("deck_cal_spider", spider)]

        beams, cables = [], []
        d = c.CABLE_HALF
        for ch in t1 + t2:
            b_tag = cad_cell()
            c.place_local(b_tag, ch["R"], ch["origin"])
            beams.append((ch["name"], b_tag))
            if ch["name"].startswith("T1"):
                c_tag = box(75.0, 89.0, -d, d, -d, d)
                c.place_local(c_tag, ch["R"], ch["origin"])
                cables.append((ch["name"] + "_cable", c_tag))
            else:
                frame = np.column_stack([ch["er"], ch["et"], ch["ez"]])
                r, t = c.R2, c.HALF_W
                exit_z = c.T2_Z1 + c.CABLE_STRAIGHT
                run_z = exit_z + c.CABLE_BEND_RADIUS
                c_env = union(
                    box(r - d, r + d, t - d, t + d, c.T2_Z1, exit_z),
                    box(r - d, r + c.CABLE_BEND_RADIUS + d, t - d, t + d, exit_z - d, run_z + d),
                    box(r + c.CABLE_BEND_RADIUS, c.RAD + 5, t - d, t + d, run_z - d, run_z + d),
                )
                c.place_local(c_env, frame, np.zeros(3))
                cables.append((ch["name"] + "_cable", c_env))

        occ.synchronize()
        overlaps = []
        all_parts = printed + beams + cables
        for i in range(len(all_parts)):
            for j in range(i + 1, len(all_parts)):
                v = c.interference_vol(all_parts[i][1], all_parts[j][1])
                if v > 0.05:
                    overlaps.append({"first": all_parts[i][0], "second": all_parts[j][0], "volume_mm3": round(v, 4)})
        print("   Interference audit:", "ZERO OVERLAPS!" if not overlaps else overlaps, flush=True)
        assert not overlaps, f"Found overlaps: {overlaps}"

        # Also check M5 driver sweeps clear the new Mid-Plate diagnostic tabs!
        sweeps = []
        for ch in t2:
            frame = np.column_stack([ch["er"], ch["et"], ch["ez"]])
            for z in (c.T2_Z0 + 60.0, c.T2_Z0 + 75.0):
                sw = cylinder((c.R2, c.SHUTTLE_T1, z), (0.0, 95.0, 0.0), c.M5_TOOL_RADIUS)
                c.place_local(sw, frame, np.zeros(3))
                sweeps.append((ch["name"], z, sw))
        occ.synchronize()
        m5_hits = []
        for cname, z, sw in sweeps:
            v = c.interference_vol(sw, mid_cal)
            if v > 1e-4:
                m5_hits.append({"channel": cname, "z": z, "vol_mm3": round(v, 4)})
        occ.remove([(3, s) for _, _, s in sweeps] + [(3, tg) for _, tg in cables], recursive=True)
        occ.synchronize()
        print("   M5 tool sweep vs mid_plate_cal:", "ALL CLEAR!" if not m5_hits else m5_hits, flush=True)
        assert not m5_hits, f"M5 tool hits mid_plate_cal: {m5_hits}"

        for name, tag in printed + beams:
            gmsh.model.setEntityName(3, tag, name)
        gmsh.write(str(STEP_DIR / "assembly_with_cal_spider.step"))

        print("2. Meshing & exporting deck_cal_spider and mid_plate_cal (STEP + STL + asm STL)...", flush=True)
        p_sp, t_sp, dims_sp = c.mesh_and_export("deck_cal_spider", build_deck_cal_spider, 4.0, out=ASM_DIR)
        p_mc, t_mc, dims_mc = c.mesh_and_export("mid_plate_cal", lambda: build_mid_plate_cal(t1, t2), 5.0,
                                                blade_mm=1.35, refine_blades=t2, out=ASM_DIR)
        (ASM_DIR / "deck_cal_spider.step").replace(STEP_DIR / "deck_cal_spider.step")
        (ASM_DIR / "mid_plate_cal.step").replace(STEP_DIR / "mid_plate_cal.step")
        (ASM_DIR / "deck_cal_spider.stl").replace(STL_DIR / "deck_cal_spider.stl")
        (ASM_DIR / "mid_plate_cal.stl").replace(STL_DIR / "optional_mid_plate_cal.stl")
    finally:
        gmsh.finalize()

    print("3. Running Slic3r zero-support printability audit...", flush=True)
    sl_sp = c.slicer_audit(STL_DIR / "deck_cal_spider.stl")
    sl_mc = c.slicer_audit(STL_DIR / "optional_mid_plate_cal.stl")
    print(f"   deck_cal_spider : {sl_sp}", flush=True)
    print(f"   mid_plate_cal   : {sl_mc}", flush=True)

    print("4. Running 3D solid FEM check on deck_cal_spider under 50 N SF-50 full-capacity loads (PLA 2.45 GPa)...", flush=True)
    fem_sp = audit_spider_fem(p_sp, t_sp)
    for k, v in fem_sp["load_cases_50N_PLA"].items():
        print(f"   {k:24s}: disp = {v['load_point_deflection_um']:5.1f} um "
              f"(lever shift {v['lever_shift_pct']:.3f}%), "
              f"P1 = {v['peak_principal_tension_MPa']:4.2f} MPa (P99.9 = {v['p999_principal_tension_MPa']:.2f} MPa)", flush=True)

    audit = {
        "interference_overlaps": overlaps,
        "m5_tool_hits_mid_cal": m5_hits,
        "deck_cal_spider": {
            "print_box_mm": [round(x, 2) for x in dims_sp],
            "slic3r": sl_sp,
            "fem_50N_PLA": fem_sp,
            "tier2_cable_clearance_mm": round(Z0 - (c.T2_Z1 + c.CABLE_STRAIGHT + c.CABLE_BEND_RADIUS + c.CABLE_HALF), 2),
        },
        "mid_plate_cal": {
            "print_box_mm": [round(x, 2) for x in dims_mc],
            "slic3r": sl_mc,
        },
    }
    (OUT / "cad_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"\nSaved CAD & FEM audit to {OUT / 'cad_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
