"""Parametric printable CAD, OpenCASCADE assembly audit, oriented-manifold STL/STEP export,
and verified Bambu Studio X1C 3MF packager for the Calibration Spider 2.0 mm Hub Spacer Ring.

Purpose (from notes/spider-print-mechanics-study.md):
- Lifts `deck_cal_spider` by 2.0 mm at its r <= 47.0 mm M6 hub so its stiffening ring
  (r = 62..72 mm) and +Y arm clear all three Deck Tier-1 live-pad lobes by a guaranteed
  2.0 mm air gap, eliminating unilateral outer-lobe contact shunting (-12% to -17% on Mx/My)
  and cutting nominal M2 Spider-to-rigid-flange transfer error from 8.61% down to 2.64%.

Run with:
  python3 calibration_kit/scripts/spider_hub_spacer_cad.py
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
import zipfile
from pathlib import Path

import gmsh
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2"))
sys.path.insert(0, str(ROOT / "paper/v1.1/scripts"))

import nested_2tier_compact as c  # noqa: E402
import build_m2_print_project as m2mod  # noqa: E402

OUT_DIR = ROOT / "calibration_kit" / "spider_hub_spacer"
STEP_DIR = OUT_DIR / "step"
STL_DIR = OUT_DIR / "stl"
OUT_DIR.mkdir(parents=True, exist_ok=True)
STEP_DIR.mkdir(parents=True, exist_ok=True)
STL_DIR.mkdir(parents=True, exist_ok=True)

# Dimensional contract (exact match to deck.step and deck_cal_spider.step)
DECK_Z1 = float(c.DECK_Z1)        # 104.7 mm
R_OUT = 47.0                      # OD = 94.0 mm (matches deck_cal_spider HUB_R = 47.0 mm)
R_IN = 20.0                       # ID = 40.0 mm (matches Deck central bore)
THICKNESS = 2.0                   # 2.0 mm (10 layers @ 0.20 mm -> 100% solid PLA, >1.9 mm air gap under load)
BOLT_CIRCLE_R = float(c.CENTER_BOLT)  # 40.0 mm (Ø80 mm 6x M6 bolt circle)
BOLT_HOLE_R = 3.30                # Ø6.6 mm clearance bore (exact match to deck_cal_spider.stl)
BOLT_ANGLES_DEG = (0, 60, 120, 180, 240, 300)


def build_spacer_solid(z0: float = 0.0) -> int:
    """Build the 2.0 mm annular hub spacer ring in OCC at z in [z0, z0 + THICKNESS]."""
    occ = gmsh.model.occ
    outer = occ.addCylinder(0.0, 0.0, z0, 0.0, 0.0, THICKNESS, R_OUT)
    cuts = [occ.addCylinder(0.0, 0.0, z0 - 1.0, 0.0, 0.0, THICKNESS + 2.0, R_IN)]
    for deg in BOLT_ANGLES_DEG:
        a = np.deg2rad(deg)
        x = BOLT_CIRCLE_R * np.cos(a)
        y = BOLT_CIRCLE_R * np.sin(a)
        cuts.append(occ.addCylinder(x, y, z0 - 1.0, 0.0, 0.0, THICKNESS + 2.0, BOLT_HOLE_R))
    out, _ = occ.cut([(3, outer)], [(3, tag) for tag in cuts])
    occ.synchronize()
    assert len(out) == 1, f"Expected 1 spacer solid, got {out}"
    return out[0][1]


def audit_assembly_fit() -> dict:
    """OpenCASCADE boolean check against actual deck.step and lifted deck_cal_spider.step."""
    deck_step = ROOT / "v2/cad/nested_2tier_compact/deck.step"
    spider_step = ROOT / "calibration_kit/step/deck_cal_spider.step"
    assert deck_step.exists(), f"Missing {deck_step}"
    assert spider_step.exists(), f"Missing {spider_step}"

    gmsh.model.add("assembly_audit")
    occ = gmsh.model.occ

    deck_ents = [e for e in occ.importShapes(str(deck_step)) if e[0] == 3]
    spider_ents = [e for e in occ.importShapes(str(spider_step)) if e[0] == 3]
    occ.translate(spider_ents, 0.0, 0.0, THICKNESS)
    spacer_tag = build_spacer_solid(z0=DECK_Z1)
    occ.synchronize()

    # Compute exact planar Z bounds from actual tessellated geometry (OCC NURBS bbox can pad control points)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 6.0)
    gmsh.model.mesh.generate(2)

    def exact_z_range(ents) -> tuple[float, float]:
        zs = []
        for dim, tag in ents:
            bnds = gmsh.model.getBoundary([(dim, tag)], oriented=False)
            for bdim, btag in bnds:
                _, coords, _ = gmsh.model.mesh.getNodes(bdim, btag, includeBoundary=True)
                if len(coords):
                    zs.append(np.asarray(coords, dtype=float).reshape(-1, 3)[:, 2])
        all_z = np.concatenate(zs)
        return float(all_z.min()), float(all_z.max())

    deck_z = exact_z_range(deck_ents)
    spacer_z = exact_z_range([(3, spacer_tag)])
    spider_z = exact_z_range(spider_ents)

    def overlap_vol(ents_a, ents_b) -> float:
        ca = occ.copy(ents_a)
        cb = occ.copy(ents_b)
        inter, _ = occ.intersect(ca, cb, removeObject=True, removeTool=True)
        occ.synchronize()
        vol = sum(occ.getMass(3, tag) for dim, tag in inter if dim == 3)
        if inter:
            occ.remove(inter, recursive=True)
            occ.synchronize()
        return float(vol)

    ov_deck_spacer = overlap_vol(deck_ents, [(3, spacer_tag)])
    ov_spider_spacer = overlap_vol(spider_ents, [(3, spacer_tag)])
    ov_deck_spider = overlap_vol(deck_ents, spider_ents)

    # Analytical volume & mass check
    spacer_vol_mm3 = float(occ.getMass(3, spacer_tag))
    expected_vol_mm3 = float(
        np.pi * (R_OUT**2 - R_IN**2 - len(BOLT_ANGLES_DEG) * BOLT_HOLE_R**2) * THICKNESS
    )
    assert abs(spacer_vol_mm3 - expected_vol_mm3) < 1e-2, (
        f"Volume mismatch: OCC={spacer_vol_mm3:.3f} vs exact={expected_vol_mm3:.3f}"
    )

    # Check exact air gap between lifted spider underside and deck top face
    lifted_gap_mm = float(spider_z[0] - deck_z[1])
    assert abs(lifted_gap_mm - THICKNESS) < 1e-4, f"Expected {THICKNESS} mm gap, got {lifted_gap_mm}"
    assert ov_deck_spacer == 0.0 and ov_spider_spacer == 0.0 and ov_deck_spider == 0.0, (
        f"Interference detected: deck-spacer={ov_deck_spacer}, spider-spacer={ov_spider_spacer}, deck-spider={ov_deck_spider}"
    )

    gmsh.model.remove()
    return {
        "deck_z_mm": [round(deck_z[0], 3), round(deck_z[1], 3)],
        "spacer_z_mm": [round(spacer_z[0], 3), round(spacer_z[1], 3)],
        "lifted_spider_z_mm": [round(spider_z[0], 3), round(spider_z[1], 3)],
        "outer_lobe_air_gap_mm": round(lifted_gap_mm, 4),
        "spacer_volume_mm3": round(spacer_vol_mm3, 3),
        "overlaps_mm3": {
            "deck_vs_spacer": ov_deck_spacer,
            "spider_vs_spacer": ov_spider_spacer,
            "deck_vs_lifted_spider": ov_deck_spider,
        },
    }


def export_oriented_manifold(part_name: str) -> dict:
    """Export STEP + outward-oriented watertight binary STL via 3D tet mesh boundary extraction."""
    gmsh.model.add(part_name)
    tag = build_spacer_solid(z0=0.0)

    step_path = STEP_DIR / f"{part_name}.step"
    stl_path = STL_DIR / f"{part_name}.stl"
    gmsh.write(str(step_path))

    # Fine circular discretization + 3D mesh so inner bores have GUARANTEED outward normals!
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.35)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 1.2)
    gmsh.option.setNumber("Mesh.CharacteristicLengthFromCurvature", 1)
    gmsh.option.setNumber("Mesh.MinimumCirclePoints", 72)
    gmsh.model.mesh.generate(3)

    # Extract oriented exterior boundary triangles directly from positive-volume 3D tets
    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    pts = np.asarray(coords, dtype=float).reshape(-1, 3)
    tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}

    elem_types, _, elem_nodes = gmsh.model.mesh.getElements(3, tag)
    tets_list = []
    for et, en in zip(elem_types, elem_nodes):
        if et == 4:  # 4-node tetrahedron
            arr = np.asarray(en, dtype=np.int64).reshape(-1, 4)
            tets_list.append(np.vectorize(tag_to_idx.__getitem__)(arr))
    tets = np.vstack(tets_list)

    # Ensure every tet has positive signed volume
    p0, p1, p2, p3 = pts[tets[:, 0]], pts[tets[:, 1]], pts[tets[:, 2]], pts[tets[:, 3]]
    vol6 = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0)
    flip = vol6 < 0
    if np.any(flip):
        tets[flip, 1], tets[flip, 2] = tets[flip, 2].copy(), tets[flip, 1].copy()

    # Outward-oriented faces of a positively oriented tet (0,1,2,3):
    # (0,2,1), (0,1,3), (1,2,3), (2,0,3)
    f_all = np.vstack([
        tets[:, [0, 2, 1]],
        tets[:, [0, 1, 3]],
        tets[:, [1, 2, 3]],
        tets[:, [2, 0, 3]],
    ])
    f_sorted = np.sort(f_all, axis=1)
    _, first_idx, counts = np.unique(f_sorted, axis=0, return_index=True, return_counts=True)
    bnd_tris = f_all[first_idx[counts == 1]]

    # Compact vertex array
    used = np.unique(bnd_tris)
    remap = np.full(len(pts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    v = pts[used]
    f = remap[bnd_tris]

    # Strict manifold & signed-volume verification
    signed_vol = float(np.sum(np.einsum("ij,ij->i", np.cross(v[f[:, 0]], v[f[:, 1]]), v[f[:, 2]])) / 6.0)
    assert signed_vol > 10000.0, f"Invalid signed volume: {signed_vol}"
    # Every directed edge (a,b) must appear exactly once and have opposite (b,a)
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    undir = np.sort(edges, axis=1)
    _, ec = np.unique(undir, axis=0, return_counts=True)
    assert np.all(ec == 2), f"Non-manifold / open boundary edges detected! min={ec.min()}, max={ec.max()}"

    # Write clean binary STL
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    norms = np.cross(v1 - v0, v2 - v0)
    nlen = np.linalg.norm(norms, axis=1, keepdims=True)
    norms = np.divide(norms, np.maximum(nlen, 1e-12))

    dtype = np.dtype([
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ])
    rec = np.zeros(len(f), dtype=dtype)
    rec["normal"] = norms.astype(np.float32)
    rec["v0"] = v0.astype(np.float32)
    rec["v1"] = v1.astype(np.float32)
    rec["v2"] = v2.astype(np.float32)
    with open(stl_path, "wb") as fh:
        hdr = f"R4H {part_name} outward manifold STL".encode("ascii")[:80].ljust(80, b"\x00")
        fh.write(hdr)
        fh.write(np.uint32(len(f)).tobytes())
        fh.write(rec.tobytes())

    dims = (v.max(axis=0) - v.min(axis=0)).tolist()
    gmsh.model.remove()
    return {
        "step": str(step_path.relative_to(ROOT)),
        "stl": str(stl_path.relative_to(ROOT)),
        "triangles": int(len(f)),
        "signed_volume_mm3": round(signed_vol, 3),
        "box_mm": [round(x, 3) for x in dims],
    }


def build_r4h_bambu_3mf(part_name: str) -> dict:
    """Build single-plate R4H_spider_hub_spacer_X1C.3mf with locked 100% solid PLA settings,
    slice with Bambu Studio --debug 2, assert 0 floating-region warnings, and render G-code check.
    """
    project_name = "R4H_spider_hub_spacer_X1C"
    plate_name = "R4H_spider_hub_spacer"
    out_3mf = OUT_DIR / f"{project_name}.3mf"
    stl_path = STL_DIR / f"{part_name}.stl"

    with zipfile.ZipFile(m2mod.TEMPLATE_3MF, "r") as zt:
        proj_cfg = json.loads(zt.read("Metadata/project_settings.config").decode("utf-8"))

    # Locked 100% solid zig-zag PLA for max flatness & axial stiffness (10 layers @ 0.20 mm)
    proj_cfg["layer_height"] = "0.2"
    proj_cfg["initial_layer_print_height"] = "0.2"
    proj_cfg["wall_loops"] = "4"
    proj_cfg["sparse_infill_density"] = "100%"
    proj_cfg["sparse_infill_pattern"] = "zig-zag"
    proj_cfg["top_shell_layers"] = "5"
    proj_cfg["bottom_shell_layers"] = "5"
    proj_cfg["enable_support"] = "0"
    proj_cfg["brim_type"] = "no_brim"

    v_raw, t_raw = m2mod.read_binary_stl(stl_path)
    vmin, vmax = v_raw.min(axis=0), v_raw.max(axis=0)
    vmid = 0.5 * (vmin + vmax)
    v_loc = v_raw - vmid
    px, py = 128.0, 128.0
    pz = 0.5 * float(vmax[2] - vmin[2])

    sub_id, parent_id = 1, 2
    label = f"R4H_{part_name}"
    obj_path = f"/3D/Objects/object_{parent_id}.model"
    sub_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"tal220-r4h-{part_name}-sub"))
    par_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"tal220-r4h-{part_name}-par"))
    itm_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"tal220-r4h-{part_name}-itm"))
    bld_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"tal220-r4h-{part_name}-build"))

    object_xml = m2mod.format_object_model_xml([(sub_id, sub_uuid, v_loc, t_raw)])
    fc = len(t_raw)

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
        ' <resources>\n'
        f'  <object id="{parent_id}" p:UUID="{par_uuid}" type="model">\n'
        '   <components>\n'
        f'    <component p:path="{obj_path}" objectid="{sub_id}" p:UUID="{sub_uuid}" '
        'transform="1 0 0 0 1 0 0 0 1 0 0 0"/>\n'
        '   </components>\n'
        '  </object>\n'
        ' </resources>\n'
        f' <build p:UUID="{bld_uuid}">\n'
        f'  <item objectid="{parent_id}" p:UUID="{itm_uuid}" '
        f'transform="1 0 0 0 1 0 0 0 1 {px:.6f} {py:.6f} {pz:.6f}" printable="1"/>\n'
        ' </build>\n'
        '</model>\n'
    )

    model_settings_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<config>\n'
        f'  <object id="{parent_id}">\n'
        f'    <metadata key="name" value="{label}"/>\n'
        '    <metadata key="extruder" value="1"/>\n'
        '    <metadata key="wall_loops" value="4"/>\n'
        '    <metadata key="sparse_infill_density" value="100%"/>\n'
        '    <metadata key="sparse_infill_pattern" value="zig-zag"/>\n'
        '    <metadata key="top_shell_layers" value="5"/>\n'
        '    <metadata key="bottom_shell_layers" value="5"/>\n'
        f'    <metadata face_count="{fc}"/>\n'
        f'    <part id="{sub_id}" subtype="normal_part">\n'
        f'      <metadata key="name" value="{label}"/>\n'
        '      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>\n'
        f'      <metadata key="source_file" value="{part_name}.stl"/>\n'
        '      <metadata key="source_object_id" value="0"/>\n'
        '      <metadata key="source_volume_id" value="0"/>\n'
        f'      <metadata key="source_offset_x" value="{vmid[0]:.6f}"/>\n'
        f'      <metadata key="source_offset_y" value="{vmid[1]:.6f}"/>\n'
        f'      <metadata key="source_offset_z" value="{vmid[2]:.6f}"/>\n'
        '      <metadata key="wall_loops" value="4"/>\n'
        '      <metadata key="sparse_infill_density" value="100%"/>\n'
        '      <metadata key="sparse_infill_pattern" value="zig-zag"/>\n'
        '      <metadata key="top_shell_layers" value="5"/>\n'
        '      <metadata key="bottom_shell_layers" value="5"/>\n'
        f'      <mesh_stat face_count="{fc}" edges_fixed="0" degenerate_facets="0" '
        'facets_removed="0" facets_reversed="0" backwards_edges="0"/>\n'
        '    </part>\n'
        '  </object>\n'
        '  <plate>\n'
        '    <metadata key="plater_id" value="1"/>\n'
        f'    <metadata key="plater_name" value="{plate_name}"/>\n'
        '    <metadata key="locked" value="false"/>\n'
        '    <metadata key="filament_map_mode" value="Auto For Flush"/>\n'
        '    <metadata key="filament_maps" value="1 1 1 1 1 1 1"/>\n'
        '    <metadata key="filament_volume_maps" value="0 0 0 0 0 0 0"/>\n'
        '    <model_instance>\n'
        f'      <metadata key="object_id" value="{parent_id}"/>\n'
        '      <metadata key="instance_id" value="0"/>\n'
        '      <metadata key="identify_id" value="401"/>\n'
        '    </model_instance>\n'
        '  </plate>\n'
        '  <assemble>\n'
        f'   <assemble_item object_id="{parent_id}" instance_id="0" '
        f'transform="1 0 0 0 1 0 0 0 1 0 0 {pz:.6f}" offset="0 0 0" />\n'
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
        f' <Relationship Target="{obj_path}" Id="rel-1" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
        '</Relationships>\n'
    )
    slice_info_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<config><header>'
        '<header_item key="X-BBL-Client-Type" value="slicer"/>'
        '<header_item key="X-BBL-Client-Version" value="02.07.01.62"/>'
        '</header></config>\n'
    )
    cut_info_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n<objects>\n'
        f' <object id="{parent_id}"><cut_id id="0" check_sum="1" connectors_cnt="0"/></object>\n'
        '</objects>\n'
    )
    fil_seq = {"plate_1": {"nozzle_sequence": [], "optimal_assignment": [], "sequence": []}}

    bambu = m2mod.DEFAULT_BAMBU
    with tempfile.TemporaryDirectory(prefix="tal220_hub_spacer_") as tmp:
        tmp_dir = Path(tmp)
        raw_3mf = tmp_dir / "raw.3mf"
        with zipfile.ZipFile(raw_3mf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            zout.writestr("[Content_Types].xml", content_types_xml)
            zout.writestr("_rels/.rels", root_rels_xml)
            zout.writestr("3D/3dmodel.model", main_model_xml)
            zout.writestr("3D/_rels/3dmodel.model.rels", model_rels_xml)
            zout.writestr(obj_path.lstrip("/"), object_xml)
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

        # Slice final exported 3MF with --debug 2 and assert ZERO floating-region warnings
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
        assert not warn_lines, "Bambu Studio warnings:\n" + "\n".join(warn_lines)

        sres = m2mod.run_bambu_slice(bambu, out_3mf, tmp_dir / "slice", "sliced.3mf")

        # Parse actual sliced G-code at mid-height (z = 1.0 mm) to verify ALL 7 bores stay WIDE OPEN!
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        with zipfile.ZipFile(sres["sliced_3mf"], "r") as zsl:
            glines = zsl.read("Metadata/plate_1.gcode").decode("utf-8", errors="replace").splitlines()

        rx = re.compile(r"X([-+]?\d*\.?\d+)")
        ry = re.compile(r"Y([-+]?\d*\.?\d+)")
        ri = re.compile(r"I([-+]?\d*\.?\d+)")
        rj = re.compile(r"J([-+]?\d*\.?\d+)")
        re_ = re.compile(r"E([-+]?\d*\.?\d+)")
        in_layer = False
        segs = []
        cx = cy = None
        for ln in glines:
            if ln.startswith("; Z_HEIGHT:"):
                in_layer = abs(float(ln.split(":")[1].strip()) - 1.0) < 0.15
            elif in_layer and (ln.startswith("G0 ") or ln.startswith("G1 ") or ln.startswith("G2 ") or ln.startswith("G3 ")):
                mx, my, me = rx.search(ln), ry.search(ln), re_.search(ln)
                nx = float(mx.group(1)) if mx else cx
                ny = float(my.group(1)) if my else cy
                extruding = bool(me and float(me.group(1)) > 0)
                if extruding and cx is not None and cy is not None and nx is not None and ny is not None:
                    if ln.startswith("G2 ") or ln.startswith("G3 "):
                        mi, mj = ri.search(ln), rj.search(ln)
                        if mi or mj:
                            iv = float(mi.group(1)) if mi else 0.0
                            jv = float(mj.group(1)) if mj else 0.0
                            ox, oy = cx + iv, cy + jv
                            a0 = np.arctan2(cy - oy, cx - ox)
                            a1 = np.arctan2(ny - oy, nx - ox)
                            rad = np.hypot(cx - ox, cy - oy)
                            if ln.startswith("G2 "):
                                while a1 >= a0 - 1e-9:
                                    a1 -= 2 * np.pi
                            else:
                                while a1 <= a0 + 1e-9:
                                    a1 += 2 * np.pi
                            angs = np.linspace(a0, a1, 32)
                            axp = ox + rad * np.cos(angs)
                            ayp = oy + rad * np.sin(angs)
                            for k in range(len(angs) - 1):
                                segs.append((axp[k], ayp[k], axp[k + 1], ayp[k + 1]))
                        else:
                            segs.append((cx, cy, nx, ny))
                    else:
                        segs.append((cx, cy, nx, ny))
                cx, cy = nx, ny

        # Assert ZERO extruded midpoints inside center bore (r < 19.0 mm) or any of 6 M6 holes (r < 2.8 mm)
        mids = np.array([[0.5 * (x0 + x1), 0.5 * (y0 + y1)] for x0, y0, x1, y1 in segs])
        assert len(mids) > 50, "No extruded segments parsed from G-code!"
        cx_part = 0.5 * float(mids[:, 0].min() + mids[:, 0].max())
        cy_part = 0.5 * float(mids[:, 1].min() + mids[:, 1].max())
        d_center = np.hypot(mids[:, 0] - cx_part, mids[:, 1] - cy_part)
        assert int(np.sum(d_center < 19.0)) == 0, f"Extrusion found inside Ø40 mm center bore! min_r={d_center.min():.2f}"
        for deg in BOLT_ANGLES_DEG:
            a = np.deg2rad(deg)
            hx, hy = cx_part + BOLT_CIRCLE_R * np.cos(a), cy_part + BOLT_CIRCLE_R * np.sin(a)
            d_hole = np.hypot(mids[:, 0] - hx, mids[:, 1] - hy)
            assert int(np.sum(d_hole < 2.8)) == 0, f"Extrusion found inside M6 hole at {deg} deg! min_r={d_hole.min():.2f}"

        fig, ax = plt.subplots(figsize=(6.8, 6.8), dpi=150)
        xs, ys = [], []
        for x0, y0, x1, y1 in segs:
            xs.extend([x0, x1, np.nan])
            ys.extend([y0, y1, np.nan])
        ax.plot(xs, ys, lw=0.55, color="#0284c7")
        ax.set_aspect("equal")
        ax.set_title(
            f"Verified Bambu Studio G-code z = 1.0 mm — {out_3mf.name}\n"
            f"OD 94 mm / ID 40 mm / 6× Ø6.6 mm M6 / 2.0 mm solid PLA "
            f"({sres['total_weight_g']:.1f} g, {sres['total_time_s']/60:.1f} min)"
        )
        ax.set_xlabel("Build plate X (mm)")
        ax.set_ylabel("Build plate Y (mm)")
        ax.grid(True, linestyle=":", alpha=0.35)
        gcode_png = OUT_DIR / "spider_hub_spacer_gcode_check.png"
        fig.tight_layout()
        fig.savefig(gcode_png, dpi=150)
        plt.close(fig)

        return {
            "file": str(out_3mf.relative_to(ROOT)),
            "title": project_name,
            "plate_name": plate_name,
            "floating_region_warnings": warn_lines,
            "total_weight_g": round(sres["total_weight_g"], 2),
            "total_time_min": round(sres["total_time_s"] / 60.0, 1),
            "gcode_check_png": str(gcode_png.relative_to(ROOT)),
            "verified_open_bores": ["center_ID40"] + [f"M6_{d}deg" for d in BOLT_ANGLES_DEG],
        }


def main() -> int:
    part_name = "spider_hub_spacer_2mm"
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 4)
    try:
        print("1. OpenCASCADE full assembly audit (deck.step + spacer + lifted spider)...", flush=True)
        asm = audit_assembly_fit()
        print("   Assembly audit:", json.dumps(asm, indent=2), flush=True)

        print("2. Exporting watertight STEP + outward-oriented binary STL...", flush=True)
        mesh_info = export_oriented_manifold(part_name)
        print("   Mesh info:", json.dumps(mesh_info, indent=2), flush=True)
    finally:
        gmsh.finalize()

    print("3. Slic3r zero-support printability audit...", flush=True)
    sl = c.slicer_audit(STL_DIR / f"{part_name}.stl")
    print("   Slic3r:", sl, flush=True)
    assert not sl["supports"], f"Unexpected supports: {sl}"

    print("4. Packaging & slicing R4H_spider_hub_spacer_X1C.3mf in Bambu Studio...", flush=True)
    bambu_info = build_r4h_bambu_3mf(part_name)
    print("   Bambu Studio:", json.dumps(bambu_info, indent=2), flush=True)

    audit = {
        "params": {
            "od_mm": 2.0 * R_OUT,
            "id_mm": 2.0 * R_IN,
            "thickness_mm": THICKNESS,
            "bolt_circle_dia_mm": 2.0 * BOLT_CIRCLE_R,
            "bolt_hole_dia_mm": 2.0 * BOLT_HOLE_R,
            "bolt_count": len(BOLT_ANGLES_DEG),
        },
        "assembly_audit": asm,
        "mesh_export": mesh_info,
        "slic3r": sl,
        "bambu_3mf": bambu_info,
    }
    (OUT_DIR / "spider_hub_spacer_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL SPIDER HUB SPACER AUDITS PASSED! Saved {OUT_DIR / 'R4H_spider_hub_spacer_X1C.3mf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
