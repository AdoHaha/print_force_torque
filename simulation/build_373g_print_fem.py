#!/usr/bin/env python3
"""Exact continuum FEM, MuJoCo model, and post-hoc hardware validation for the
actually-printed 373 g (2w + 8% cubic mid-plate + shrunk asymmetric bosses)
Bambu Studio 3MF project (paper/v1.3/print_project_373g/R4H_compact_ft_sensor_M2_3plates_X1C.3mf).

Run with:
  OPENBLAS_NUM_THREADS=1 python3 paper/v1.3/scripts/build_373g_print_fem.py

Key design guarantees:
  1. Parses the exact 3MF archive (Metadata/project_settings.config,
     Metadata/model_settings.config, 3D/3dmodel.model, 3D/Objects/object_*.model)
     without hardcoding modifier positions, radii, or densities.
  2. Reuses the exact same Gmsh CAD meshes (standard 152k, fine 264k, finer 430k tets),
     64-subtet quadrature, isotropic/orthotropic PLA constitutive tensors, and
     TAL220 aluminum beam coupling as paper/v1.1/scripts/build_current_print_model.py.
  3. Models all four disjoint print phases per part:
       - shell (top 1.0 mm, bottom 0.6 mm, 2-loop side wall 0.87 mm) -> E_s
       - 100% zig-zag boss modifiers                                -> E_s
       - 70% zig-zag boss modifiers (mid_plate seats 1-3)           -> 0.70^p * E_s
       - sparse bulk infill (15% grid in base/deck; 8% cubic in mid_plate) -> rho^p * E_s
  4. Sweeps uniform exponent p in [1.0, 1.33] (matching build_current_print_model.py),
     3D cubic Ashby-Gibson exponent sensitivity p_cubic in {1.50, 1.67, 2.00},
     Bambu PLA Matte modulus (E_s = 2000 MPa vs PLA Basic 2450 MPa),
     interlayer anisotropy (E_z = 0.80 E_xy), and counterfactual ablations
     (no modifiers; symmetric unshifted modifiers).
  5. Exports paper/v1.3/models/assembly_pla_373g_mid.xml and verifies 64-corner
     static wrench settling in MuJoCo (generalized and physical world loads).
  6. Evaluates Route 1b (exact Phase 0 bare beam gains from a7) head-to-head across
     ideal, pla_m2, pla_2w15, pla_373g variants, and Route 2 (C_a3) on all seven
     373 g hardware datasets (a6_C0, a4_dw, fixture_bench, a3_fit, a3_chk, a3_all, a5_cord).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile

sys.dont_write_bytecode = True
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

SIM_DIR = Path(__file__).resolve().parent
ROOT = SIM_DIR.parent
PAPER_V13 = SIM_DIR
PAPER_V11 = SIM_DIR
CAD = ROOT / "cad/sensor_m2/parts"
ARCHIVE_373G = ROOT / "cad/sensor_sparse_373g/R4H_compact_ft_sensor_sparse_373g_3plates_X1C.3mf"
REF_V11_JSON = SIM_DIR / "data/m2_midpoint_model.json"
OUT_JSON = SIM_DIR / "data/sparse_373g_fem_model.json"
OUT_MODELS_DIR = SIM_DIR / "mujoco"
OUT_MJ_XML = OUT_MODELS_DIR / "assembly_pla_373g_mid.xml"
OUT_FIG_DIR = ROOT / "docs/images"
OUT_FIG_PNG = OUT_FIG_DIR / "fem_373g_validation.png"
OUT_FIG_PDF = SIM_DIR / "data/fem_373g_validation.pdf"

NAMES = ("base", "mid_plate", "deck")
P_GRID = [1.0 + i * 0.33 / 8.0 for i in range(9)]
MIDDLE = 4  # p = 1.165
CUBIC_EXPONENTS_MID_ONLY = (1.00, 1.165, 1.33, 1.50, 1.67, 2.00)
E_BASIC_MPA = 2450.0
E_MATTE_MPA = 2000.0
BAMBU_SLICED_MASS_G = 373.3

NS_3MF = {
    "m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02",
    "p": "http://schemas.microsoft.com/3dmanufacturing/production/2015/06",
}


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n"
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fem_modules():
    v11_scripts = str(PAPER_V11 / "scripts")
    if v11_scripts not in sys.path:
        sys.path.insert(0, v11_scripts)
    if Path("/tmp/tal220-pardiso").is_dir() and "/tmp/tal220-pardiso" not in sys.path:
        sys.path.append("/tmp/tal220-pardiso")
    mkl = Path("python3")
    if mkl.is_file():
        os.environ.setdefault("PYPARDISO_MKL_RT", str(mkl))
    import infill_pareto_study as pipeline

    return pipeline, pipeline.fem, pipeline.c


# ---------------------------------------------------------------------------
# 1. Exact 3MF Archive Parsing & Modifier Geometry Audit
# ---------------------------------------------------------------------------
def parse_3mf_transform(tstr: str) -> np.ndarray:
    """Parse 3MF 12-float affine matrix (row-vector convention) to 4x4 column-vector matrix."""
    vals = [float(x) for x in tstr.split()]
    if len(vals) != 12:
        raise ValueError(f"Expected 12 floats in 3MF transform, got {len(vals)}")
    M = np.eye(4, dtype=float)
    M[0, :3] = vals[0:3]
    M[1, :3] = vals[3:6]
    M[2, :3] = vals[6:9]
    M[3, :3] = vals[9:12]
    return M.T


def read_3mf_mesh(z: zipfile.ZipFile, obj_path: str, obj_id: str) -> tuple[np.ndarray, np.ndarray]:
    root = ET.fromstring(z.read(obj_path.lstrip("/")))
    for obj in root.findall(".//m:object", NS_3MF):
        if obj.get("id") == str(obj_id):
            verts = np.array(
                [[float(v.get("x")), float(v.get("y")), float(v.get("z"))] for v in obj.findall(".//m:vertex", NS_3MF)],
                dtype=float,
            )
            tris = np.array(
                [[int(t.get("v1")), int(t.get("v2")), int(t.get("v3"))] for t in obj.findall(".//m:triangle", NS_3MF)],
                dtype=int,
            )
            return verts, tris
    raise ValueError(f"Object id={obj_id} not found in {obj_path}")


def boss_channel_labels(c) -> dict[str, list[tuple[str, np.ndarray]]]:
    """Map each CAD boss center (same ordering as pipeline.boss_centers) to its beam channel."""
    t1, t2 = c.layout_channels()
    out: dict[str, list[tuple[str, np.ndarray]]] = {n: [] for n in NAMES}
    for i, ch in enumerate(t1, start=1):
        for b_idx, hx in enumerate((0.0, 15.0), start=1):
            out["deck"].append((f"T1_{i}_bolt{b_idx}", (ch["origin"] + hx * ch["et"])[:2]))
        for b_idx, hx in enumerate((55.0, 70.0), start=1):
            out["mid_plate"].append((f"T1_{i}_bolt{b_idx}", (ch["origin"] + hx * ch["et"])[:2]))
    for i, ch in enumerate(t2, start=1):
        out["base"].append((f"T2_{i}_base", (c.R2 * ch["er"] + (-7.0) * ch["et"])[:2]))
        t_mid = 0.5 * (c.SHUTTLE_T0 + c.SHUTTLE_T1)
        out["mid_plate"].append((f"T2_{i}_shuttle", (c.R2 * ch["er"] + t_mid * ch["et"])[:2]))
    return out


def parse_373g_3mf(archive_path: Path, c) -> dict:
    """Extract all global settings, per-part overrides, and exact 3D modifier geometry."""
    with zipfile.ZipFile(archive_path) as z:
        cfg = json.loads(z.read("Metadata/project_settings.config"))
        ms = ET.fromstring(z.read("Metadata/model_settings.config"))
        m3d = ET.fromstring(z.read("3D/3dmodel.model"))

        # Validate key global settings from the archived 3MF
        wall_loops = int(cfg["wall_loops"])
        outer_w = float(cfg["outer_wall_line_width"])
        inner_w = float(cfg["inner_wall_line_width"])
        layer_h = float(cfg["layer_height"])
        top_layers = int(cfg["top_shell_layers"])
        bot_layers = int(cfg["bottom_shell_layers"])
        assert wall_loops == 2, f"Expected wall_loops=2, got {wall_loops}"
        side_mm = outer_w + (wall_loops - 1) * inner_w  # 0.42 + 0.45 = 0.87 mm
        top_mm = top_layers * layer_h  # 1.0 mm
        bot_mm = bot_layers * layer_h  # 0.6 mm

        # Validate 3MF model unit and build-item rigid rotations (must be pure translation)
        unit = m3d.get("unit", "")
        assert unit == "millimeter", f"Expected 3MF unit='millimeter', got {unit!r}"
        for item in m3d.findall(".//m:build/m:item", NS_3MF):
            T_build = parse_3mf_transform(item.get("transform", "1 0 0 0 1 0 0 0 1 0 0 0"))
            np.testing.assert_allclose(
                T_build[:3, :3], np.eye(3), atol=1e-6,
                err_msg=f"Unexpected non-identity build rotation on item {item.get('objectid')}",
            )

        # Key components by (object_id, component_id) storing exact (path, transform)
        comp_map: dict[str, dict[str, tuple[str, np.ndarray]]] = {}
        for obj in m3d.findall(".//m:resources/m:object", NS_3MF):
            oid = obj.get("id")
            comps = {}
            for comp in obj.findall("./m:components/m:component", NS_3MF):
                cid = comp.get("objectid")
                cpath = comp.get(f"{{{NS_3MF['p']}}}path")
                tstr = comp.get("transform", "1 0 0 0 1 0 0 0 1 0 0 0")
                assert (cpath, cid) not in comps, f"Duplicate component {(cpath, cid)}"
                comps[cid] = (cpath, parse_3mf_transform(tstr))
            comp_map[oid] = comps

        plate_names = {}
        for plate_el in ms.findall("plate"):
            pm = {m.get("key"): m.get("value") for m in plate_el.findall("metadata")}
            inst = plate_el.find("model_instance/metadata[@key='object_id']")
            if inst is not None:
                plate_names[inst.get("value")] = {
                    "plater_id": int(pm["plater_id"]),
                    "plater_name": pm.get("plater_name", ""),
                }

        boss_labels = boss_channel_labels(c)
        parts_spec = {}

        for obj in ms.findall("object"):
            oid = obj.get("id")
            oname = obj.find("metadata[@key='name']").get("value")
            pkey = Path(oname).stem
            if pkey not in NAMES:
                continue
            extruder_slot = int(obj.find("metadata[@key='extruder']").get("value")) - 1
            fil_density = float(cfg["filament_density"][extruder_slot])
            fil_name = cfg["filament_settings_id"][extruder_slot]

            np_el = obj.find("part[@subtype='normal_part']")
            np_id = np_el.get("id")
            np_path, np_T = comp_map[oid][np_id]
            np_v, _ = read_3mf_mesh(z, np_path, np_id)
            np_v_obj = (np_T[:3, :3] @ np_v.T).T + np_T[:3, 3]
            np_meta = {m.get("key"): m.get("value") for m in np_el.findall("metadata") if m.get("key")}

            bulk_rho = float(np_meta.get("sparse_infill_density", cfg["sparse_infill_density"]).rstrip("%")) / 100.0
            bulk_pat = np_meta.get("sparse_infill_pattern", cfg["sparse_infill_pattern"])
            part_walls = int(np_meta.get("wall_loops", wall_loops))
            part_side_mm = outer_w + (part_walls - 1) * inner_w

            obj_bbox_min = np_v_obj.min(axis=0)
            obj_bbox_max = np_v_obj.max(axis=0)
            obj_center = 0.5 * (obj_bbox_min + obj_bbox_max)

            mods = []
            for mod_el in obj.findall("part[@subtype='modifier_part']"):
                pid = mod_el.get("id")
                pmeta = {m.get("key"): m.get("value") for m in mod_el.findall("metadata") if m.get("key")}
                mpath, mT = comp_map[oid][pid]
                mv, mt = read_3mf_mesh(z, mpath, pid)
                # Raw modifier vertices are centered cylinders (radius ~20 mm, height = part height)
                r_raw = float(np.linalg.norm(mv[:, :2], axis=1).max())
                z_half_raw = float(0.5 * (mv[:, 2].max() - mv[:, 2].min()))
                mdens = float(pmeta.get("sparse_infill_density", cfg["sparse_infill_density"]).rstrip("%")) / 100.0
                assert abs(mdens - 1.0) < 1e-6 or abs(mdens - 0.70) < 1e-6, (
                    f"Unsupported modifier density {mdens} on part {pid}; expected 1.0 or 0.70"
                )
                mpat = pmeta.get("sparse_infill_pattern", cfg["sparse_infill_pattern"])
                # Verify no tilt coupling between XY and Z in mT
                assert np.allclose(mT[2, :2], 0.0, atol=1e-6) and np.allclose(mT[:2, 2], 0.0, atol=1e-6), (
                    f"Tilted modifier transform on part {pid}: {mT}"
                )
                # Principal semi-axes in XY from linear part mT[:2, :2]
                U, sv, _ = np.linalg.svd(mT[:2, :2])
                angle_deg = math.degrees(math.atan2(U[1, 0], U[0, 0]))
                mods.append(
                    dict(
                        part_id=int(pid),
                        name=pmeta["name"],
                        mesh_path=mpath,
                        transform_4x4=mT,
                        raw_verts=mv,
                        raw_tris=mt,
                        raw_radius_mm=r_raw,
                        raw_z_half_mm=z_half_raw,
                        r_major_mm=float(sv[0] * r_raw),
                        r_minor_mm=float(sv[1] * r_raw),
                        major_axis_deg=float(angle_deg),
                        infill_density=mdens,
                        infill_pattern=mpat,
                    )
                )

            parts_spec[pkey] = dict(
                object_id=int(oid),
                stl=oname,
                plate=plate_names.get(oid, {}),
                filament=fil_name,
                density_g_cm3=fil_density,
                wall_loops=part_walls,
                side_mm=part_side_mm,
                top_mm=top_mm,
                bottom_mm=bot_mm,
                bulk_infill_density=bulk_rho,
                bulk_infill_pattern=bulk_pat,
                obj_bbox_min=obj_bbox_min,
                obj_bbox_max=obj_bbox_max,
                obj_center=obj_center,
                modifiers=mods,
                boss_labels=boss_labels[pkey],
            )

    return dict(
        archive=str(archive_path.relative_to(ROOT)),
        sha256=sha256_file(archive_path),
        bambu_version=cfg.get("version"),
        print_settings_id=cfg.get("print_settings_id"),
        global_settings=dict(
            wall_loops=wall_loops,
            outer_wall_line_width_mm=outer_w,
            inner_wall_line_width_mm=inner_w,
            side_mm=side_mm,
            layer_height_mm=layer_h,
            top_shell_layers=top_layers,
            top_mm=top_mm,
            bottom_shell_layers=bot_layers,
            bottom_mm=bot_mm,
            sparse_infill_density=cfg["sparse_infill_density"],
            sparse_infill_pattern=cfg["sparse_infill_pattern"],
            brim_type=cfg.get("brim_type"),
            infill_wall_overlap=cfg.get("infill_wall_overlap"),
            filament_settings_id=cfg["filament_settings_id"][0],
            filament_density_g_cm3=float(cfg["filament_density"][0]),
        ),
        parts=parts_spec,
    )


def attach_cad_modifier_audit(spec_part: dict, cad_p: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Compute exact object-to-CAD translation and audit every modifier vs CAD bosses."""
    cad_min = cad_p.min(axis=0)
    cad_max = cad_p.max(axis=0)
    cad_center = 0.5 * (cad_min + cad_max)
    cad_shift = cad_center - spec_part["obj_center"]

    cad_ext = cad_max - cad_min
    obj_ext = spec_part["obj_bbox_max"] - spec_part["obj_bbox_min"]
    assert np.allclose(cad_ext, obj_ext, atol=0.05), (
        f"STL vs STEP extent mismatch: {obj_ext} vs {cad_ext}"
    )

    boss_pts = np.array([xy for _, xy in spec_part["boss_labels"]], dtype=float)
    audited = []
    for m in spec_part["modifiers"]:
        T = m["transform_4x4"]
        mv_cad = (T[:3, :3] @ m["raw_verts"].T).T + T[:3, 3] + cad_shift
        center_cad = 0.5 * (mv_cad.min(axis=0) + mv_cad.max(axis=0))
        dists = np.linalg.norm(boss_pts - center_cad[:2], axis=1)
        bi = int(np.argmin(dists))
        b_lbl, b_xy = spec_part["boss_labels"][bi]
        delta_xy = center_cad[:2] - b_xy
        z_min = float(mv_cad[:, 2].min())
        z_max = float(mv_cad[:, 2].max())
        audited.append(
            dict(
                part_id=m["part_id"],
                name=m["name"],
                mesh_path=m["mesh_path"],
                boss_index=bi,
                channel_boss=b_lbl,
                boss_cad_xy_mm=[round(float(b_xy[0]), 4), round(float(b_xy[1]), 4)],
                center_cad_xy_mm=[round(float(center_cad[0]), 4), round(float(center_cad[1]), 4)],
                offset_xy_mm=[round(float(delta_xy[0]), 4), round(float(delta_xy[1]), 4)],
                offset_dist_mm=round(float(dists[bi]), 4),
                r_major_mm=round(m["r_major_mm"], 4),
                r_minor_mm=round(m["r_minor_mm"], 4),
                major_axis_deg=round(m["major_axis_deg"], 2),
                z_range_cad_mm=[round(z_min, 3), round(z_max, 3)],
                covers_full_part_z=bool(z_min <= cad_min[2] + 1e-3 and z_max >= cad_max[2] - 1e-3),
                infill_density=m["infill_density"],
                infill_pattern=m["infill_pattern"],
                _Minv=np.linalg.inv(T[:3, :3]),
                _origin_cad=T[:3, 3] + cad_shift,
                _r_raw=m["raw_radius_mm"],
                _z_half_raw=m["raw_z_half_mm"],
                _mv_cad=mv_cad,
                _mt=m["raw_tris"],
            )
        )
    return cad_shift, audited


# ---------------------------------------------------------------------------
# 2. 3-Phase Subcell Quadrature & FEM Part Condensation
# ---------------------------------------------------------------------------
def phase_fractions_373g(part: dict, name: str, spec_part: dict, audited_mods: list[dict], level: str) -> dict[str, np.ndarray]:
    """Compute exact 64-subtet phase fractions for shell, 100% mod, 70% mod, and bulk infill.

    Also computes counterfactual masks on `finer` (no_mod, sym_mod) and `standard` (m2_ref).
    """
    import open3d as o3d
    from scipy.spatial import cKDTree

    pipeline, fem, c = fem_modules()
    p, t = part["p"], part["t"]
    faces = c.boundary_faces(p, t)
    surface = p[faces]
    normals = np.cross(surface[:, 1] - surface[:, 0], surface[:, 2] - surface[:, 0])
    nz = normals[:, 2] / np.linalg.norm(normals, axis=1)
    groups = {"top": nz > 1 - 1e-8, "bottom": nz < -1 + 1e-8}
    groups["wall"] = ~(groups["top"] | groups["bottom"])

    scenes = {}
    for key, mask in groups.items():
        scene = o3d.t.geometry.RaycastingScene(nthreads=2)
        scene.add_triangles(
            o3d.core.Tensor(p.astype("float32")), o3d.core.Tensor(faces[mask].astype("uint32"))
        )
        scenes[key] = scene

    def inside_surface(q: np.ndarray, key: str, thresholds: list[float]) -> list[np.ndarray]:
        dist = scenes[key].compute_distance(o3d.core.Tensor(q.astype("float32")), nthreads=3).numpy()
        out = []
        for width in thresholds:
            close = dist.astype(float) <= width
            ambiguous = np.abs(dist - width) < 1e-4
            if ambiguous.any():
                close[ambiguous] = fem.nearby_distances(q[ambiguous], surface[groups[key]], width) <= width
            out.append(close)
        return out

    weights = pipeline.subcell_weights()
    side_mm = spec_part["side_mm"]
    top_mm = spec_part["top_mm"]
    bot_mm = spec_part["bottom_mm"]

    # Counterfactual symmetric unshifted bosses: equal-area circular radius per boss group, 100% dense
    # (For mid_plate: separate mean radius for the 6 T1 bosses and 3 T2 shuttle bosses;
    #  for base/deck: mean equal-area radius sqrt(R_maj * R_min) centered exactly on CAD boss centers.)
    compute_ablations = level == "finer"
    compute_m2_check = level == "standard"
    boss_pts = pipeline.boss_centers(name)
    boss_tree = cKDTree(boss_pts)

    if compute_ablations:
        if name == "mid_plate":
            t1_r = np.mean([math.sqrt(m["r_major_mm"] * m["r_minor_mm"]) for m in audited_mods if m["channel_boss"].startswith("T1")])
            t2_r = np.mean([math.sqrt(m["r_major_mm"] * m["r_minor_mm"]) for m in audited_mods if m["channel_boss"].startswith("T2")])
            sym_radii = np.array([t1_r] * 6 + [t2_r] * 3, dtype=float)
        else:
            avg_r = float(np.mean([math.sqrt(m["r_major_mm"] * m["r_minor_mm"]) for m in audited_mods]))
            sym_radii = np.full(len(boss_pts), avg_r, dtype=float)

    n_tet = len(t)
    fracs = {
        "shell": np.empty(n_tet),
        "mod100": np.empty(n_tet),
        "mod70": np.empty(n_tet),
        "bulk": np.empty(n_tet),
    }
    if compute_ablations:
        fracs["no_mod_bulk"] = np.empty(n_tet)
        fracs["sym_mod_bulk"] = np.empty(n_tet)
    if compute_m2_check:
        fracs["m2_bulk"] = np.empty(n_tet)

    wall_thresholds = [side_mm, 1.77] if compute_m2_check else [side_mm]

    for start in range(0, n_tet, 2048):
        rows = slice(start, start + 2048)
        q = (weights @ p[t[rows]]).reshape(-1, 3)
        skin = inside_surface(q, "top", [top_mm])[0] | inside_surface(q, "bottom", [bot_mm])[0]
        wall_hits = inside_surface(q, "wall", wall_thresholds)
        is_shell = skin | wall_hits[0]

        in_100 = np.zeros(len(q), dtype=bool)
        in_70 = np.zeros(len(q), dtype=bool)
        for m in audited_mods:
            rel = (q - m["_origin_cad"]) @ m["_Minv"].T
            hit = (rel[:, 0] ** 2 + rel[:, 1] ** 2 <= m["_r_raw"] ** 2) & (np.abs(rel[:, 2]) <= m["_z_half_raw"])
            if m["infill_density"] >= 0.99:
                in_100 |= hit
            else:
                in_70 |= hit

        # Verify zero overlap between 100% and 70% modifier cylinders
        assert not np.any(in_100 & in_70), f"Unexpected 100%/70% modifier overlap in {name}"

        m100 = (~is_shell) & in_100
        m70 = (~is_shell) & (~in_100) & in_70
        bulk = (~is_shell) & (~in_100) & (~in_70)

        fracs["shell"][rows] = is_shell.reshape(-1, 64).mean(axis=1)
        fracs["mod100"][rows] = m100.reshape(-1, 64).mean(axis=1)
        fracs["mod70"][rows] = m70.reshape(-1, 64).mean(axis=1)
        fracs["bulk"][rows] = bulk.reshape(-1, 64).mean(axis=1)

        if compute_ablations:
            fracs["no_mod_bulk"][rows] = (~is_shell).reshape(-1, 64).mean(axis=1)
            d_boss, idx_boss = boss_tree.query(q[:, :2])
            in_sym = d_boss <= sym_radii[idx_boss]
            fracs["sym_mod_bulk"][rows] = ((~is_shell) & (~in_sym)).reshape(-1, 64).mean(axis=1)

        if compute_m2_check:
            is_shell_m2 = skin | wall_hits[1]
            outside_m2 = boss_tree.query(q[:, :2])[0] > 20.0
            fracs["m2_bulk"][rows] = ((~is_shell_m2) & outside_m2).reshape(-1, 64).mean(axis=1)

    np.testing.assert_allclose(
        fracs["shell"] + fracs["mod100"] + fracs["mod70"] + fracs["bulk"], 1.0, atol=1e-14
    )
    return fracs


def solve_linear_system(K, part: dict):
    """Solve condensed port modes with PyPardiso MKL (SuperLU fallback), verifying residual & reciprocity."""
    G = part["loads"]
    free = ~part["fixed"].ravel()
    rhs = G[free]

    def _run_solver():
        if os.environ.get("TAL220_SPARSE_SOLVER") == "pardiso":
            from pypardiso import PyPardisoSolver
            from scipy.sparse import triu

            solver = PyPardisoSolver(mtype=2)
            try:
                return solver.solve(triu(K, format="csr"), rhs)
            finally:
                solver.free_memory(everything=True)
        from scipy.sparse.linalg import splu

        return splu(K, permc_spec="COLAMD").solve(rhs)

    if os.environ.get("TAL220_SPARSE_SOLVER") == "pardiso":
        from pypardiso.pardiso_wrapper import PyPardisoError

        try:
            u = _run_solver()
        except (OSError, PyPardisoError) as err:
            print("Retrying with SuperLU:", err, flush=True)
            os.environ["TAL220_SPARSE_SOLVER"] = "superlu"
            u = _run_solver()
    else:
        u = _run_solver()

    err = float(np.max(np.linalg.norm(K @ u - rhs, axis=0) / np.linalg.norm(rhs, axis=0)))
    C = rhs.T @ u
    reciprocity = float(np.linalg.norm(C - C.T) / np.linalg.norm(C))
    assert err < 1e-7 and reciprocity < 1e-8, (err, reciprocity)
    sol = np.zeros_like(G)
    sol[free] = u
    return (C + C.T) / 2.0, sol, dict(
        max_relative_free_residual=err,
        reciprocity=reciprocity,
        solver=os.environ["TAL220_SPARSE_SOLVER"],
    )


def condense_part(name: str, work: Path, level: str) -> None:
    """Subprocess worker: mesh one part, integrate 3MF phases, and condense all compliance modes."""
    pipeline, fem, c = fem_modules()
    from compact_sofa_anisotropy import tensor as orthotropic_tensor
    from scipy.sparse import coo_matrix

    pipeline.set_solver()
    spec = parse_373g_3mf(ARCHIVE_373G, c)
    spec_part = spec["parts"][name]

    if level == "standard":
        part = pipeline.mesh(name)
        ref = json.loads(pipeline.DATA.read_text())
        assert part["info"]["mesh_sha256"] == ref["mesh"][name]["mesh_sha256"]
    else:
        fem.gmsh.initialize(readConfigFiles=False)
        try:
            fem.gmsh.option.setNumber("General.NumThreads", 1)
            fem.gmsh.option.setNumber("General.Verbosity", 2)
            ports = c.make_ports(*c.layout_channels())[NAMES.index(name)]
            sizes = (4.0, 1.05, 20) if level == "fine" else (3.2, 0.85, 24)
            part = fem.setup_part(c, name, ports, *sizes)
        finally:
            fem.gmsh.finalize()

    cad_shift, audited_mods = attach_cad_modifier_audit(spec_part, part["p"])
    fracs = phase_fractions_373g(part, name, spec_part, audited_mods, level)
    prefix = work / f"{name}_{level}"

    vol = part["vol"]
    vol_cm3 = float(vol.sum() / 1000.0)
    phase_cm3 = {k: float(f @ vol / 1000.0) for k, f in fracs.items()}
    bulk_rho = spec_part["bulk_infill_density"]
    part_density = spec_part["density_g_cm3"]
    pla_cm3 = phase_cm3["shell"] + phase_cm3["mod100"] + 0.70 * phase_cm3["mod70"] + bulk_rho * phase_cm3["bulk"]

    # On standard mesh, record reproducible Open3D triangulated-mesh vs inverse-affine cylinder occupancy audit
    mesh_vs_cyl_audit = None
    if level == "standard":
        import open3d as o3d

        q_cent = part["p"][part["t"]].mean(axis=1)
        mismatches = 0
        for m in audited_mods:
            sc = o3d.t.geometry.RaycastingScene()
            sc.add_triangles(
                o3d.core.Tensor(m["_mv_cad"].astype("float32")),
                o3d.core.Tensor(m["_mt"].astype("uint32")),
            )
            occ_mesh = sc.compute_occupancy(o3d.core.Tensor(q_cent.astype("float32"))).numpy() > 0.5
            rel = (q_cent - m["_origin_cad"]) @ m["_Minv"].T
            occ_cyl = (rel[:, 0] ** 2 + rel[:, 1] ** 2 <= m["_r_raw"] ** 2) & (np.abs(rel[:, 2]) <= m["_z_half_raw"])
            mismatches += int(np.sum(occ_mesh != occ_cyl))
        mesh_vs_cyl_audit = dict(
            tested_centroids=len(q_cent),
            mismatched_centroids=mismatches,
            agreement_pct=round(100.0 * (1.0 - mismatches / len(q_cent)), 4),
        )

    print(
        f"Integrated {prefix.name}: V={vol_cm3:.2f} cm3, PLA={pla_cm3:.2f} cm3 "
        f"(m@{part_density:.2f}={pla_cm3 * part_density:.2f} g)",
        flush=True,
    )

    if level in ("standard", "finer"):
        np.savez(
            str(prefix) + "_stress.npz",
            p=part["p"],
            t=part["t"],
            B=part["B"],
            dofs=part["dofs"],
            shell=fracs["shell"] > 0,
        )

    # Assemble K_solid, K_bulk, K_mod70 (plus ablation matrices if present)
    B, dofs = part["B"], part["dofs"]
    D_iso = c.constitutive() * (fem.E_MPA / 69e9)
    element = (B.transpose(0, 2, 1) @ D_iso @ B) * vol[:, None, None]
    n_dof = len(part["loads"])
    free = ~part["fixed"].ravel()

    def assemble(frac_arr=None):
        if frac_arr is None:
            sel = slice(None)
            local = element
            indices = dofs
        else:
            sel = frac_arr > 0
            if not np.any(sel):
                return None
            local = element[sel] * frac_arr[sel, None, None]
            indices = dofs[sel]
        rows = np.broadcast_to(indices[:, :, None], local.shape)
        cols = np.broadcast_to(indices[:, None, :], local.shape)
        K = coo_matrix((local.ravel(), (rows.ravel(), cols.ravel())), shape=(n_dof, n_dof)).tocsc()
        return K[free][:, free]

    K_solid = assemble(None)
    K_bulk = assemble(fracs["bulk"])
    K_mod70 = assemble(fracs["mod70"])

    compliance: dict[str, np.ndarray] = {}
    checks: dict[str, dict] = {}

    def run_case(key: str, r_bulk: float, r_mod70: float, K_override=None, keep_u: bool = False):
        if K_override is not None:
            K = K_override
        else:
            K = K_solid - (1.0 - r_bulk) * K_bulk
            if K_mod70 is not None:
                K = K - (1.0 - r_mod70) * K_mod70
        C, u, chk = solve_linear_system(K, part)
        compliance[key] = C
        checks[key] = chk
        if keep_u:
            np.save(f"{prefix}_{key}.npy", u)

    production = level == "finer"
    p_indices = range(len(P_GRID)) if production else (0, MIDDLE, 8)
    for idx in p_indices:
        p_exp = P_GRID[idx]
        run_case(
            f"p{idx}",
            bulk_rho ** p_exp,
            0.70 ** p_exp,
            keep_u=(level in ("standard", "finer") and idx in (0, MIDDLE, 8)),
        )

    if level == "standard":
        K_m2 = assemble(fracs["m2_bulk"])
        run_case("m2_p4", 0.15 ** P_GRID[MIDDLE], 1.0, K_override=K_solid - (1.0 - 0.15 ** P_GRID[MIDDLE]) * K_m2)

    if production:
        # Pure fixed-background mid-plate 8% cubic exponent sweep across [1.00, 2.00]:
        # holds base/deck (15% grid) and mid_plate 70% bosses fixed at p=1.165, varying ONLY mid_plate 8% bulk.
        for p_cub in CUBIC_EXPONENTS_MID_ONLY:
            tag = f"cubic_p{p_cub:.2f}".replace(".", "p")
            if abs(p_cub - P_GRID[MIDDLE]) < 1e-6:
                tag = "cubic_p1p165"
                compliance[tag] = compliance["p4"]
            elif name == "mid_plate":
                run_case(tag, bulk_rho ** p_cub, 0.70 ** P_GRID[MIDDLE], keep_u=(abs(p_cub - 1.50) < 1e-6))
            else:
                compliance[tag] = compliance["p4"]

        # Exact Bambu PLA Matte scaling (E_s = 2000 MPa vs 2450 MPa Basic; exact linear scaling per part)
        scale_matte = E_BASIC_MPA / E_MATTE_MPA
        for base_key, matte_key in (
            ("p0", "matte_p0"),
            ("p4", "matte_p4"),
            ("p8", "matte_p8"),
            ("cubic_p1p50", "matte_cubic_p1p50"),
            ("cubic_p1p67", "matte_cubic_p1p67"),
            ("cubic_p2p00", "matte_cubic_p2p00"),
        ):
            compliance[matte_key] = compliance[base_key] * scale_matte

        # Counterfactual ablations at p=1.165, E_s=2450 MPa
        K_no_mod = assemble(fracs["no_mod_bulk"])
        K_sym_mod = assemble(fracs["sym_mod_bulk"])
        r_bulk_mid = bulk_rho ** P_GRID[MIDDLE]
        run_case("no_mod_p4", r_bulk_mid, 1.0, K_override=K_solid - (1.0 - r_bulk_mid) * K_no_mod)
        run_case("sym_mod_p4", r_bulk_mid, 1.0, K_override=K_solid - (1.0 - r_bulk_mid) * K_sym_mod)

        # Interlayer anisotropy (E_z = 0.80 E_xy, G_xz = G_yz = 0.80 G_xy) at p=1.165
        del K_solid, K_bulk, K_mod70, K_no_mod, K_sym_mod, element
        weights_tet = vol * (
            1.0
            - fracs["bulk"] * (1.0 - r_bulk_mid)
            - fracs["mod70"] * (1.0 - 0.70 ** P_GRID[MIDDLE])
        )
        local_aniso = (B.transpose(0, 2, 1) @ orthotropic_tensor(0.80) @ B) * weights_tet[:, None, None]
        rows = np.broadcast_to(dofs[:, :, None], local_aniso.shape)
        cols = np.broadcast_to(dofs[:, None, :], local_aniso.shape)
        K_aniso = coo_matrix((local_aniso.ravel(), (rows.ravel(), cols.ravel())), shape=(n_dof, n_dof)).tocsc()
        run_case("interlayer_p4", 1.0, 1.0, K_override=K_aniso[free][:, free], keep_u=True)
        compliance["interlayer_matte_p4"] = compliance["interlayer_p4"] * scale_matte

    np.savez(f"{prefix}_modes.npz", **compliance)
    mods_clean = [{k: v for k, v in m.items() if not k.startswith("_")} for m in audited_mods]
    write_json(
        Path(f"{prefix}.json"),
        dict(
            mesh=part["info"],
            cad_shift_mm=cad_shift,
            volume_cm3=vol_cm3,
            phase_cm3=phase_cm3,
            pla_volume_cm3=pla_cm3,
            resolved_density_g_cm3=part_density,
            filament_g_resolved=pla_cm3 * part_density,
            filament_g_at_1p24=pla_cm3 * 1.24,
            bulk_infill_density=bulk_rho,
            bulk_infill_pattern=spec_part["bulk_infill_pattern"],
            side_mm=spec_part["side_mm"],
            modifiers=mods_clean,
            mesh_vs_cylinder_occupancy_audit=mesh_vs_cyl_audit,
            checks=checks,
        ),
    )
    print(f"Condensed {prefix.name}", flush=True)


# ---------------------------------------------------------------------------
# 3. Assembly, Midpoint Selection, Stress Envelope & Corner Benchmark
# ---------------------------------------------------------------------------
def metrics(predicted: np.ndarray, truth: np.ndarray, scale: np.ndarray) -> dict:
    residual = predicted - truth
    return dict(
        axis_rms_SI=np.sqrt(np.mean(residual**2, axis=0)),
        rms_pct=float(100.0 * np.linalg.norm(residual / scale) / np.linalg.norm(truth / scale)),
    )


def single_k(C: np.ndarray, H: np.ndarray, c) -> dict:
    loads = c.CORNERS * c.SCALE
    top = np.eye(6)[5] * (-0.5 * c.G)
    k = float((C @ H @ top)[5] / top[5])
    assert k > 0
    return dict(k=k, **metrics(c.CORNERS @ H.T @ C.T / k, loads, c.SCALE))


def response(H: np.ndarray, S: np.ndarray, mass: np.ndarray, c) -> dict:
    from scipy.linalg import eigvalsh

    S = 0.5 * (S + S.T)
    K = np.linalg.inv(S)
    freqs = np.sqrt(eigvalsh(0.5 * (K + K.T), mass)) / (2.0 * np.pi)
    C = c.SCALE[:, None] * np.linalg.inv(H)
    np.testing.assert_allclose(C @ H, np.diag(c.SCALE), atol=1e-13)
    travel = np.linalg.norm((S @ c.CORNERS.T)[3:], axis=0) * 1e6
    sv = np.linalg.svd(H, compute_uv=False)
    return dict(
        H=H,
        S_m_per_N=S,
        K_N_per_m=K,
        C_SI=C,
        compliance_diag_m_per_N=np.diag(S),
        stiffness_diag_N_per_m=np.diag(K),
        frequencies_Hz=freqs,
        f1_Hz=float(freqs[0]),
        travel_um=float(travel.max()),
        travel_corner=int(travel.argmax()),
        sigma_min_H=float(sv[-1]),
        condition_H=float(sv[0] / sv[-1]),
    )


def compare_midpoints(rows: dict, prefix: str, indices, mass: np.ndarray, c):
    low, exp_mid, high = (rows[prefix + str(i)] for i in (0, MIDDLE, 8))
    average = response(
        0.5 * (low["H"] + high["H"]),
        0.5 * (low["S_m_per_N"] + high["S_m_per_N"]),
        mass,
        c,
    )
    candidates = {"exponent": exp_mid, "mean_response": average}
    sweep = {
        key: [single_k(v["C_SI"], rows[prefix + str(i)]["H"], c)["rms_pct"] for i in indices]
        for key, v in candidates.items()
    }
    best = min(candidates, key=lambda k: max(sweep[k]))
    return (
        dict(
            selected=best,
            exponents=[P_GRID[i] for i in indices],
            rms_pct=sweep,
            worst_pct={k: max(v) for k, v in sweep.items()},
        ),
        candidates[best],
    )


def compute_shell_stress_peaks(work: Path, level: str, keys_efforts: dict, selected_mid_rule: str, fem, c) -> dict:
    from compact_sofa_anisotropy import tensor as orthotropic_tensor

    D_iso = c.constitutive() * (fem.E_MPA / 69e9)
    full = c.W_GRAV[:, None] + c.CORNERS.T
    out = {k: {} for k in keys_efforts}
    out["selected_mid"] = {}

    for i, name in enumerate(NAMES):
        prefix = work / f"{name}_{level}"
        with np.load(f"{prefix}_stress.npz") as arc:
            part = dict(arc)
        ids = np.flatnonzero(part["shell"])
        sub = {k: v if k == "p" else v[ids] for k, v in part.items() if k != "shell"}
        all_shell = np.ones(len(ids), dtype=bool)

        def peak(u, D):
            rec = fem.peak_stress(sub, D, u, full, all_shell)["shell"]["P1"]
            rec["tet_index"] = int(ids[rec["tet_index"]])
            return rec

        u_cache = {}
        for k, (_, efforts) in keys_efforts.items():
            if k == "matte_p4":
                u_part = (E_BASIC_MPA / E_MATTE_MPA) * np.load(f"{prefix}_p4.npy") @ efforts[i]
                D = D_iso * (E_MATTE_MPA / E_BASIC_MPA)
            elif k == "interlayer_p4":
                u_part = np.load(f"{prefix}_interlayer_p4.npy") @ efforts[i]
                D = orthotropic_tensor(0.80)
            elif k == "cubic_p1p50":
                u_file = f"{prefix}_cubic_p1p50.npy" if name == "mid_plate" else f"{prefix}_p4.npy"
                u_part = np.load(u_file) @ efforts[i]
                D = D_iso
            else:
                u_part = np.load(f"{prefix}_{k}.npy") @ efforts[i]
                D = D_iso
            u_cache[k] = u_part
            out[k][name] = peak(u_part, D)

        u_mid = 0.5 * (u_cache["p0"] + u_cache["p8"]) if selected_mid_rule == "mean_response" else u_cache["p4"]
        out["selected_mid"][name] = peak(u_mid, D_iso)
    return out


# ---------------------------------------------------------------------------
# 4. MuJoCo Export & 64-Corner Verification
# ---------------------------------------------------------------------------
def run_mujoco_verification(work: Path, mid_model: dict) -> dict:
    """Export assembly_pla_373g_mid.xml and verify static wrench recovery in MuJoCo."""
    import mujoco

    sys.path.insert(0, str(ROOT / "v2"))
    import nested_2tier_compact_mujoco as mj

    study = json.loads((CAD / "study.json").read_text())
    OUT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    H = np.array(mid_model["H"], dtype=float)
    S = np.array(mid_model["S_m_per_N"], dtype=float)
    K = np.array(mid_model["K_N_per_m"], dtype=float)
    C_SI = np.array(mid_model["C_SI"], dtype=float)

    freq = mj.export_xml(OUT_MJ_XML, study, K, H)
    np.testing.assert_allclose(freq, mid_model["frequencies_Hz"], rtol=1e-10)
    tree = ET.parse(OUT_MJ_XML)
    for mesh in tree.findall("asset/mesh"):
        source = (CAD / mesh.get("file")).resolve(strict=True)
        mesh.set("file", os.path.relpath(source, OUT_MODELS_DIR))
    tree.write(OUT_MJ_XML, encoding="unicode")

    model = mujoco.MjModel.from_xml_path(str(OUT_MJ_XML))
    assert model.nq == 6 and model.nsensordata == 6 and model.ntendon == 12
    assert [model.sensor(i).name for i in range(6)] == ["bridge_" + b for b in mj.BRIDGES]

    rec = dict(
        file=str(OUT_MJ_XML.relative_to(ROOT)),
        sha256=sha256_file(OUT_MJ_XML),
        mujoco_version=mujoco.__version__,
        timestep_s=mj.DT,
        damping_ratio=mj.ZETA,
        settle_s=0.24,
        ground_seats=mj.audit_ground_seating(model, study),
    )
    ids = mj.joint_ids(model)
    deck = model.body("deck").id
    for physical in (False, True):
        data = mujoco.MjData(model)
        corners = []
        w_true_list = []
        w_pred_list = []
        for label, w in mj.wrenches():
            if label != "tare" and not label.startswith("corner "):
                continue
            if physical:
                data.xfrc_applied[deck] = np.r_[w[3:], w[:3] * mj.LSTAR]
            else:
                data.qfrc_applied[ids] = w * mj.SCALE
            mujoco.mj_step(model, data, nstep=round(0.24 / model.opt.timestep))
            mujoco.mj_forward(model, data)
            assert not np.any(data.warning.number)
            velocity = float(np.linalg.norm(data.qvel[ids] * mj.SCALE))
            assert velocity < 1e-8 and np.isfinite(data.sensordata).all()
            if label == "tare":
                offset = data.sensordata.copy()
                zero = data.qpos[ids][3:].copy()
                np.testing.assert_allclose(offset, H @ mj.GRAV, atol=2e-6)
                continue
            sig_tared = data.sensordata - offset
            w_true_SI = w * mj.SCALE
            w_pred_SI = C_SI @ sig_tared
            w_true_list.append(w_true_SI)
            w_pred_list.append(w_pred_SI)

            travel = float(1e6 * np.linalg.norm(data.qpos[ids][3:] - zero))
            fem_travel = float(1e6 * np.linalg.norm((S @ w)[3:]))
            err = sig_tared - H @ w
            corners.append(
                dict(
                    corner=label.split()[1],
                    travel_um=travel,
                    fem_travel_um=fem_travel,
                    bridge_error_inf_N_eq=float(np.max(np.abs(err))),
                    travel_delta_um=travel - fem_travel,
                    settled_velocity_m_s=velocity,
                )
            )
        assert len(corners) == 64
        max_travel = max(x["travel_um"] for x in corners)
        discrepancy = max(x["bridge_error_inf_N_eq"] for x in corners)
        assert discrepancy < (0.30 if physical else 2e-5), (physical, discrepancy)
        max_delta = max(abs(x["travel_delta_um"]) for x in corners)
        assert max_delta < (0.01 * max_travel if physical else 0.001), (physical, max_delta)
        w_rec = metrics(np.array(w_pred_list), np.array(w_true_list), mj.SCALE)
        rec["world" if physical else "generalized"] = dict(
            max_travel_um=max_travel,
            fem_max_travel_um=max(x["fem_travel_um"] for x in corners),
            max_bridge_error_N_eq=discrepancy,
            max_abs_travel_difference_um=max_delta,
            max_settled_velocity_m_s=max(x["settled_velocity_m_s"] for x in corners),
            static_wrench_recovery_rms_pct=w_rec["rms_pct"],
            static_wrench_recovery_axis_rms_SI=w_rec["axis_rms_SI"],
        )
    print(
        f"Verified MuJoCo {OUT_MJ_XML.name}: "
        f"gen_rms={rec['generalized']['static_wrench_recovery_rms_pct']:.5f}%, "
        f"world_rms={rec['world']['static_wrench_recovery_rms_pct']:.4f}%, "
        f"world_travel={rec['world']['max_travel_um']:.2f} um",
        flush=True,
    )
    write_json(work / "mujoco_replay.json", rec)
    return rec


# ---------------------------------------------------------------------------
# 5. Head-to-Head Hardware Validation (Phase 0 Bare Gains + 373 g Hardware)
# ---------------------------------------------------------------------------
def evaluate_hardware_head_to_head(models_373g: dict) -> dict:
    """Import scripts/analyze_phase0_posthoc.py and evaluate ALL geometry models on 373 g hardware."""
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import analyze_phase0_posthoc as p0

    a7_path = ROOT / "results/recordings/a7/guided_bench_v2_run_2026-12-10T09-28-40-745Z.json"
    p0_res = p0.analyze_phase0(a7_path)
    k_p0 = p0_res["_k_causal"]
    k_p0_brack = p0_res["_k_brack"]
    K_p0 = np.diag(k_p0)

    base_models, _ = p0.build_geometry_models()
    all_models: dict[str, dict] = {}
    for k in ("ideal", "pla_m2", "pla_2w15"):
        all_models[k] = base_models[k]

    # Add 373 g FEM models (uniform p, cubic Ashby-Gibson, Matte E=2000, interlayer, ablations)
    label_map = {
        "pla_373g_linear": "373g FEM (joint p=1.00, 2450 MPa)",
        "pla_373g_mid": "373g FEM mid (mean resp., 2450 MPa)",
        "pla_373g_exp_mid": "373g FEM (joint p=1.165, 2450 MPa)",
        "pla_373g_power": "373g FEM (joint p=1.33, 2450 MPa)",
        "pla_373g_cubic_p1p00": "373g FEM (mid-only cubic p=1.00, 2450 MPa)",
        "pla_373g_cubic_p1p165": "373g FEM (mid-only cubic p=1.165, 2450 MPa)",
        "pla_373g_cubic_p1p33": "373g FEM (mid-only cubic p=1.33, 2450 MPa)",
        "pla_373g_cubic_p1p50": "373g FEM (mid-only cubic p=1.50, 2450 MPa)",
        "pla_373g_cubic_p1p67": "373g FEM (mid-only cubic p=1.67, 2450 MPa)",
        "pla_373g_cubic_p2p00": "373g FEM (mid-only cubic p=2.00, 2450 MPa)",
        "pla_373g_matte_linear": "373g Matte FEM (p=1.00, 2000 MPa)",
        "pla_373g_matte_mid": "373g Matte FEM (p=1.165, 2000 MPa)",
        "pla_373g_matte_power": "373g Matte FEM (p=1.33, 2000 MPa)",
        "pla_373g_matte_cubic_p1p50": "373g Matte FEM (cubic p=1.50, 2000 MPa)",
        "pla_373g_matte_cubic_p1p67": "373g Matte FEM (cubic p=1.67, 2000 MPa)",
        "pla_373g_matte_cubic_p2p00": "373g Matte FEM (cubic p=2.00, 2000 MPa)",
        "pla_373g_interlayer_2450": "373g FEM interlayer 0.80 (2450 MPa)",
        "pla_373g_interlayer_matte_2000": "373g Matte FEM interlayer 0.80 (2000 MPa)",
        "pla_373g_no_mod": "373g FEM no-boss ablation (p=1.165, 2450 MPa)",
        "pla_373g_sym_mod": "373g FEM symmetric-boss ablation (p=1.165, 2450 MPa)",
    }
    for mkey, lbl in label_map.items():
        if mkey in models_373g:
            H = np.array(models_373g[mkey]["H"], dtype=float)
            C = p0.D_L_INV @ np.linalg.inv(H)
            np.testing.assert_allclose(C, np.array(models_373g[mkey]["C_SI"], dtype=float), atol=1e-12)
            all_models[mkey] = {"C": C, "H": H, "label": lbl}

    # --- Load all 5 hardware datasets using exact analyze_phase0_posthoc conventions ---
    F1_exact = 0.4861 * p0.G_STD
    F2_exact = 0.9722 * p0.G_STD

    a3_path = ROOT / "results/recordings/a3/tal220-hardware-2026-12-08T19-03-33.141Z.json"
    d3 = json.loads(a3_path.read_text())
    p0.validate_hardware_json(d3, a3_path)
    z3 = np.array(d3["session"]["zero"]["mean"], dtype=float)
    fit3 = [t for t in d3["session"]["trials"] if t.get("role") == "fit"]
    chk3 = [t for t in d3["session"]["trials"] if t.get("role") == "check"]
    X3_fit = np.array([np.array(t["capture"]["mean"], dtype=float) - z3 for t in fit3])
    W3_fit = np.array([np.array(t["wrench"], dtype=float) for t in fit3])
    X3_chk = np.array([np.array(t["capture"]["mean"], dtype=float) - z3 for t in chk3])
    W3_chk = np.array([np.array(t["wrench"], dtype=float) for t in chk3])
    X3_all = np.vstack([X3_fit, X3_chk])
    W3_all = np.vstack([W3_fit, W3_chk])
    C_a3 = p0.fit_C(X3_fit, W3_fit)
    H_exp_a3_fwd = np.linalg.lstsq(W3_fit @ p0.D_L, -X3_fit, rcond=None)[0].T
    H_exp_a3_from_C = np.linalg.inv(-p0.D_L @ C_a3)

    from collections import defaultdict
    by_st3 = defaultdict(list)
    for t in d3["session"]["trials"]:
        sp = t.get("spider") or {}
        st = sp.get("point") or t.get("label", "").split("·")[0].strip()
        by_st3[st].append((np.array(t["capture"]["mean"], dtype=float) - z3, np.array(t["wrench"], dtype=float), t["role"], sp.get("alignmentIssue")))

    a4_path = ROOT / "results/recordings/a4/tal220-hardware-2026-12-08T19-38-18.696Z.json"
    d4 = json.loads(a4_path.read_text())
    p0.validate_hardware_json(d4, a4_path)
    z4 = np.array(d4["session"]["zero"]["mean"], dtype=float)
    X4 = np.array([np.array(t["capture"]["mean"], dtype=float) - z4 for t in d4["session"]["trials"]])
    W4 = np.array([np.array(t["wrench"], dtype=float) for t in d4["session"]["trials"]])

    a5_path = ROOT / "results/recordings/a5/tal220-hardware-2026-12-09T15-58-34.136Z.json"
    d5 = json.loads(a5_path.read_text())
    p0.validate_hardware_json(d5, a5_path)
    z5_0 = np.array(d5["session"]["zero"]["mean"], dtype=float)
    t5 = d5["session"]["trials"]
    specs5 = [
        (0, z5_0, [0.0, +0.105, 0.0, +8.780, 0.0, 0.0]),
        (1, z5_0, [0.0, +0.105, 0.0, +8.780, 0.0, 0.0]),
        (3, np.array(t5[2]["capture"]["mean"], dtype=float), [-0.105, 0.0, 0.0, 0.0, +8.780, 0.0]),
        (4, np.array(t5[2]["capture"]["mean"], dtype=float), [-0.105, 0.0, 0.0, 0.0, +8.780, 0.0]),
        (6, np.array(t5[5]["capture"]["mean"], dtype=float), [0.0, -0.105, 0.0, -8.780, 0.0, 0.0]),
        (7, np.array(t5[5]["capture"]["mean"], dtype=float), [0.0, -0.105, 0.0, -8.780, 0.0, 0.0]),
        (9, np.array(t5[8]["capture"]["mean"], dtype=float), [+0.105, 0.0, +0.702, 0.0, -8.780, 0.0]),
        (10, np.array(t5[8]["capture"]["mean"], dtype=float), [+0.105, 0.0, +0.702, 0.0, -8.780, 0.0]),
    ]
    X5 = np.array([np.array(t5[i]["capture"]["mean"], dtype=float) - zr for i, zr, _ in specs5])
    X5_single_zero = np.array([np.array(t5[i]["capture"]["mean"], dtype=float) - z5_0 for i, _, _ in specs5])
    W5 = np.array([wt for _, _, wt in specs5], dtype=float)
    W5_raw_exported = np.array([np.array(t5[i]["wrench"], dtype=float) for i, _, _ in specs5])

    a6_path = ROOT / "results/recordings/a6/tal220-hardware-2026-12-09T16-57-02.721Z.json"
    d6 = json.loads(a6_path.read_text())
    p0.validate_hardware_json(d6, a6_path)
    z6_sess = np.array(d6["session"]["zero"]["mean"], dtype=float)
    t6 = d6["session"]["trials"]
    z6_load1 = np.array(t6[0]["capture"]["mean"], dtype=float)
    X6_sess = np.array([np.array(t["capture"]["mean"], dtype=float) - z6_sess for t in t6[1:4]])
    X6_load1 = np.array([np.array(t["capture"]["mean"], dtype=float) - z6_load1 for t in t6[1:4]])
    W6 = np.array([[0, 0, 0, 0, 0, -F1_exact], [0, 0, 0, 0, 0, -F2_exact], [0, 0, 0, 0, 0, -F1_exact]], dtype=float)

    fb_dir = ROOT / "results/recordings/fixture_bench_2026-12-09T18-22-28"
    Xfb, Wfb, fb_ids, fb_by_id, _ = p0.load_clean_fixture_bench(fb_dir, guard_frames=2, trim_mode="t_us")
    bal_mask = np.array([not sid.startswith("pX_2w_rep") for sid in fb_ids], dtype=bool)

    datasets = {
        "a6_C0": (X6_sess, W6),
        "a6_C0_load1": (X6_load1, W6),
        "a4_dw": (X4, W4),
        "fixture_bench": (Xfb, Wfb),
        "a3_fit": (X3_fit, W3_fit),
        "a3_chk": (X3_chk, W3_chk),
        "a3_all": (X3_all, W3_all),
        "a5_cord": (X5, W5),
    }

    # Precompute bare-gain-normalized channel matrices for forward regressions
    F_fb = -Xfb / k_p0[None, :]
    Ws_fb_sub = (Wfb @ p0.D_L)[:, [0, 1, 5]]
    H_fb_6x3 = np.linalg.lstsq(Ws_fb_sub, F_fb, rcond=None)[0].T
    H_fb_bal_6x3 = np.linalg.lstsq(Ws_fb_sub[bal_mask], F_fb[bal_mask], rcond=None)[0].T

    F_a4 = -X4 / k_p0[None, :]
    H_a4_6x3 = np.linalg.lstsq((W4 @ p0.D_L)[:, [0, 1, 5]], F_a4, rcond=None)[0].T

    z3_all = [(dx, w) for st, rows in by_st3.items() if st.startswith(("C0", "Z_")) for dx, w, role, _ in rows if role == "fit"]
    H_a3z_6x3 = np.linalg.lstsq((np.array([w for _, w in z3_all]) @ p0.D_L)[:, [0, 1, 5]], np.array([-dx / k_p0 for dx, _ in z3_all]), rcond=None)[0].T

    F_a5 = -X5 / k_p0[None, :]
    H_a5_t2 = np.linalg.lstsq((W5 @ p0.D_L)[:, [2, 3, 4]], F_a5[:, 3:6], rcond=None)[0].T

    rt3_all = [(dx, w) for st, rows in by_st3.items() if st.startswith(("R_", "T_")) for dx, w, role, _ in rows if role == "fit"]
    H_a3rt_t2 = np.linalg.lstsq((np.array([w for _, w in rt3_all]) @ p0.D_L)[:, [2, 3, 4]], np.array([(-dx / k_p0)[3:6] for dx, _ in rt3_all]), rcond=None)[0].T

    # Route 2 (C_a3) baseline (including per-axis SI RMS for transparency on a6 Fz-only)
    route2_rms = {}
    route2_axis_rms_SI = {}
    for dkey, (X, W) in datasets.items():
        r2, ax2 = p0.scaled_rms(X @ C_a3.T, W)
        route2_rms[dkey] = round(r2, 4)
        route2_axis_rms_SI[dkey] = np.round(ax2, 5).tolist()

    # Sensitivity of a5 (raw exported refs & single session zero) under pla_373g_mid
    C_373_mid = all_models["pla_373g_mid"]["C"]
    a5_sensitivity = dict(
        pla_373g_mid_override_local_zero_pct=round(p0.scaled_rms((-X5 / k_p0[None, :]) @ C_373_mid.T, W5)[0], 4),
        pla_373g_mid_raw_exported_local_zero_pct=round(p0.scaled_rms((-X5 / k_p0[None, :]) @ C_373_mid.T, W5_raw_exported)[0], 4),
        pla_373g_mid_override_single_session_zero_pct=round(p0.scaled_rms((-X5_single_zero / k_p0[None, :]) @ C_373_mid.T, W5)[0], 4),
    )

    # Reverse-direction Print B (pla_m2 plant) decoded by Print A (pla_373g_mid decoder)
    G_373_decoder_on_m2 = np.linalg.inv(all_models["pla_373g_mid"]["H"]) @ all_models["pla_m2"]["H"]
    reverse_print_b_pred = dict(
        G_diag=np.round(np.diag(G_373_decoder_on_m2), 4).tolist(),
        Mx_My_polar=p0.polar_2x2(G_373_decoder_on_m2[:2, :2]),
    )

    # Direct bare-normalized fb_C0 Tier-1 vertical load shares
    fb_c0_ids = [sid for sid in fb_ids if fb_by_id[sid]["fixture"].get("arm") == "C0"]
    Xfb_c0 = np.array([fb_by_id[sid]["dx"] for sid in fb_c0_ids])
    Wfb_c0 = np.array([fb_by_id[sid]["wt"] for sid in fb_c0_ids])
    fb_c0_t1_slopes = [
        float(np.dot(-Xfb_c0[:, j] / k_p0[j], Wfb_c0[:, 5]) / np.dot(Wfb_c0[:, 5], Wfb_c0[:, 5]))
        for j in range(3)
    ]
    fb_c0_direct_t1 = dict(
        bare_norm_slopes_T1=np.round(fb_c0_t1_slopes, 5).tolist(),
        p2p_spread_pct=round(float((max(fb_c0_t1_slopes) - min(fb_c0_t1_slopes)) / np.mean(fb_c0_t1_slopes) * 100.0), 3),
    )

    # Pure FEM-to-FEM transfer relative to pla_m2 (shows exact structural shift predicted by 373g FEM alone!)
    H_m2 = all_models["pla_m2"]["H"]
    fem_vs_m2 = {}
    for mkey, mobj in all_models.items():
        H_mod = mobj["H"]
        G_rel = np.linalg.inv(H_m2) @ H_mod  # W_decoded_by_m2 / W_true if true plant is H_mod
        M_ch_rel = H_mod @ np.linalg.inv(H_m2)  # channel transfer ratio relative to M2
        fem_vs_m2[mkey] = dict(
            G_m2_decoder_on_model_diag=np.round(np.diag(G_rel), 4).tolist(),
            G_m2_decoder_on_model_Mx_My_polar=p0.polar_2x2(G_rel[:2, :2]),
            G_m2_decoder_on_model_Fx_Fy_polar=p0.polar_2x2(G_rel[3:5, 3:5]),
            M_ch_rel_diag=np.round(np.diag(M_ch_rel), 4).tolist(),
            M_ch_rel_T2_p2p_pct=round(float((np.diag(M_ch_rel)[3:].max() - np.diag(M_ch_rel)[3:].min()) / np.diag(M_ch_rel)[3:].mean() * 100.0), 3),
        )

    # Evaluate every model on all datasets
    eval_out = {}
    for mkey, mobj in all_models.items():
        C_mod, H_mod = mobj["C"], mobj["H"]
        rms_by_ds = {}
        for dkey, (X, W) in datasets.items():
            r_c, ax_c = p0.scaled_rms((-X / k_p0[None, :]) @ C_mod.T, W)
            r_b, _ = p0.scaled_rms((-X / k_p0_brack[None, :]) @ C_mod.T, W)
            rms_by_ds[dkey] = dict(
                r1b_causal_rms_pct=round(r_c, 4),
                r1b_bracketed_rms_pct=round(r_b, 4),
                axis_rms_SI=np.round(ax_c, 5).tolist(),
            )

        # Deconvolution operators
        G_fwd_a3 = np.linalg.inv(H_mod) @ np.linalg.inv(K_p0) @ H_exp_a3_fwd
        G_inv_a3 = -p0.D_L @ C_a3 @ K_p0 @ H_mod
        M_ch_a3 = np.linalg.inv(K_p0) @ H_exp_a3_from_C @ np.linalg.inv(H_mod)
        mch_t2 = np.diag(M_ch_a3)[3:]
        mch_t2_p2p = float((mch_t2.max() - mch_t2.min()) / mch_t2.mean() * 100.0)

        G_fb = np.linalg.inv(H_mod) @ H_fb_6x3
        G_fb_bal = np.linalg.inv(H_mod) @ H_fb_bal_6x3
        G_a4 = np.linalg.inv(H_mod) @ H_a4_6x3
        G_a3z = np.linalg.inv(H_mod) @ H_a3z_6x3
        H_mod_t2 = H_mod[3:6, [2, 3, 4]]
        G_t2_a5 = np.linalg.inv(H_mod_t2) @ H_a5_t2
        G_t2_a3rt = np.linalg.inv(H_mod_t2) @ H_a3rt_t2

        # CoP on fixture_bench (68.0 mm) and a4 (67.865 mm)
        cop_fb = {}
        for arm_tag, sid in [("+X", "pX_2w_peak"), ("-X", "mX_2w"), ("+Y", "pY_2w"), ("-Y", "mY_2w")]:
            w = C_mod @ (-fb_by_id[sid]["dx"] / k_p0)
            cx, cy = (-w[1] / w[5]) * 1000.0, (w[0] / w[5]) * 1000.0
            along = abs(cx) if "X" in arm_tag else abs(cy)
            cop_fb[arm_tag] = dict(
                cop_mm=[round(float(cx), 2), round(float(cy), 2)],
                along_arm_frac=round(float(along / 68.0), 4),
                radial_frac=round(float(math.hypot(cx, cy) / 68.0), 4),
            )
        cop_a4 = {}
        for arm_tag, idx in [("+X", 1), ("-X", 2), ("+Y", 3), ("-Y", 4)]:
            w = C_mod @ (-X4[idx] / k_p0)
            cx, cy = (-w[1] / w[5]) * 1000.0, (w[0] / w[5]) * 1000.0
            along = abs(cx) if "X" in arm_tag else abs(cy)
            cop_a4[arm_tag] = dict(
                cop_mm=[round(float(cx), 2), round(float(cy), 2)],
                along_arm_frac=round(float(along / 67.865), 4),
                radial_frac=round(float(math.hypot(cx, cy) / 67.865), 4),
            )

        # T_+X vs T_-X yaw response ratio under this decoder
        C_r1b = C_mod * (-1.0 / k_p0)[None, :]
        mz_px = 0.5 * sum(float(np.mean([(C_r1b @ dx)[2] / w[2] for dx, w, _, _ in by_st3[s]])) for s in ("T_pX_ccw", "T_pX_cw"))
        mz_mx = 0.5 * sum(float(np.mean([(C_r1b @ dx)[2] / w[2] for dx, w, _, _ in by_st3[s]])) for s in ("T_mX_ccw", "T_mX_cw"))

        eval_out[mkey] = dict(
            label=mobj["label"],
            rms_by_dataset=rms_by_ds,
            ratios=dict(
                fixture_bench_all15_Mx_My_Fz=[round(float(G_fb[0, 0]), 4), round(float(G_fb[1, 1]), 4), round(float(G_fb[5, 2]), 4)],
                fixture_bench_all15_polar=p0.polar_2x2(G_fb[:2, :2]),
                fixture_bench_bal12_Mx_My_Fz=[round(float(G_fb_bal[0, 0]), 4), round(float(G_fb_bal[1, 1]), 4), round(float(G_fb_bal[5, 2]), 4)],
                fixture_bench_bal12_polar=p0.polar_2x2(G_fb_bal[:2, :2]),
                a4_dw_Mx_My_Fz=[round(float(G_a4[0, 0]), 4), round(float(G_a4[1, 1]), 4), round(float(G_a4[5, 2]), 4)],
                a4_dw_polar=p0.polar_2x2(G_a4[:2, :2]),
                a3_vert_Mx_My_Fz=[round(float(G_a3z[0, 0]), 4), round(float(G_a3z[1, 1]), 4), round(float(G_a3z[5, 2]), 4)],
                a5_cord_Mz_Fx_Fy=np.round(np.diag(G_t2_a5), 4).tolist(),
                a3_RT_Mz_Fx_Fy=np.round(np.diag(G_t2_a3rt), 4).tolist(),
                a3_T_pX_Mz_ratio=round(mz_px, 4),
                a3_T_mX_Mz_ratio=round(mz_mx, 4),
                a3_T_mX_over_T_pX=round(mz_mx / mz_px, 4),
            ),
            deconvolution=dict(
                G_fwd_a3_diag=np.round(np.diag(G_fwd_a3), 4).tolist(),
                G_inv_a3_diag=np.round(np.diag(G_inv_a3), 4).tolist(),
                M_ch_a3_diag=np.round(np.diag(M_ch_a3), 4).tolist(),
                M_ch_a3_T2_p2p_pct=round(mch_t2_p2p, 3),
                M_ch_a3_matrix=np.round(M_ch_a3, 4).tolist(),
            ),
            cop_fixture_bench=cop_fb,
            cop_a4=cop_a4,
        )

    return dict(
        phase0_k_causal_cnt_per_N=np.round(k_p0, 2).tolist(),
        phase0_k_bracketed_cnt_per_N=np.round(k_p0_brack, 2).tolist(),
        hardware_input_sha256={
            str(p.relative_to(ROOT)): sha256_file(p)
            for p in (a7_path, a3_path, a4_path, a5_path, a6_path, fb_dir / "fixture_bench.json", fb_dir / "fixture_bench_raw.csv")
        },
        route2_C_a3_rms_pct=route2_rms,
        route2_C_a3_axis_rms_SI=route2_axis_rms_SI,
        a5_preprocessing_sensitivity=a5_sensitivity,
        reverse_print_b_m2_under_373g_decoder=reverse_print_b_pred,
        fb_c0_direct_t1_shares=fb_c0_direct_t1,
        fem_shift_relative_to_pla_m2=fem_vs_m2,
        models=eval_out,
    )


# ---------------------------------------------------------------------------
# 6. Main Orchestration
# ---------------------------------------------------------------------------
def assemble_all(work: Path, mesh_seconds: dict) -> dict:
    from scipy.linalg import block_diag

    pipeline, fem, c = fem_modules()
    ref_pareto = json.loads(pipeline.DATA.read_text())
    ref_v11 = json.loads(REF_V11_JSON.read_text())
    spec = parse_373g_3mf(ARCHIVE_373G, c)

    cell, stress = c.cell_port("fine")
    D = np.linalg.inv(cell["port_N_m"])
    gauge = cell["bridge_proxies"]["central"]["signal_per_pose"] @ D
    ligament = stress @ D
    rated = float(fem.von_mises(ligament[:, :, 5:6]).max() * c.L.CELL_RATED_N)
    P, J = fem.compact_kinematics(c)
    mass = np.array(ref_pareto["assumptions"]["generalized_mass"], dtype=float)
    full = c.W_GRAV[:, None] + c.CORNERS.T

    grids: dict[str, dict] = {}
    mesh_info: dict[str, dict] = {}
    details: dict[tuple[str, str], tuple] = {}

    for level in ("standard", "fine", "finer"):
        modes = {}
        mesh_info[level] = {}
        for name in NAMES:
            with np.load(work / f"{name}_{level}_modes.npz") as src:
                modes[name] = dict(src)
            mesh_info[level][name] = json.loads((work / f"{name}_{level}.json").read_text())
        rows = {}
        for key in modes["base"]:
            base, mid, deck = (modes[n][key] for n in NAMES)
            F, S = fem.solve_ports(D, (block_diag(base, deck) + P @ mid @ P.T) / 1000.0, J)
            row = response(gauge @ F, S, mass, c)
            if key in ("p0", "p4", "p8", "matte_p4", "interlayer_p4", "cubic_p1p50") and level in ("standard", "finer"):
                f1, f2 = F.reshape(2, 18, 6)
                efforts = (-f2, P.T @ np.vstack((f2, f1)), -f1)
                details[(level, key)] = (F, efforts)
                peak = float(max(fem.von_mises(ligament @ (ch @ full)).max() for ch in F))
                row.update(ligament_vm_MPa=peak, ligament_pct_rated=100.0 * peak / rated)
            rows[key] = row
        grids[level] = rows

    # Verify bit-for-bit mesh identity with paper/v1.1/data/current_print_2w15_model.json
    mesh_sha_verified = {}
    for level in ("standard", "fine", "finer"):
        for name in NAMES:
            expected_sha = ref_v11["mesh"][level][name]["mesh"]["mesh_sha256"]
            actual_sha = mesh_info[level][name]["mesh"]["mesh_sha256"]
            assert actual_sha == expected_sha, f"Mesh SHA mismatch for {name} ({level})"
        mesh_sha_verified[level] = True

    rows_finer = grids["finer"]
    sel_basic, mid_basic = compare_midpoints(rows_finer, "p", range(9), mass, c)

    # Mass reconciliation from finest mesh (430k tets), using each part's resolved filament density
    finer_parts = mesh_info["finer"]
    mass_reconciliation = dict(
        note="Nominal continuum material-volume model vs. Bambu Studio sliced total (does not model brim, overlap, anchors, or measured scale mass).",
        bambu_studio_sliced_total_g=BAMBU_SLICED_MASS_G,
        filament_profile=spec["global_settings"]["filament_settings_id"],
        filament_density_g_cm3=spec["global_settings"]["filament_density_g_cm3"],
        by_part={
            n: dict(
                cad_volume_cm3=round(finer_parts[n]["volume_cm3"], 3),
                shell_cm3=round(finer_parts[n]["phase_cm3"]["shell"], 3),
                mod100_cm3=round(finer_parts[n]["phase_cm3"]["mod100"], 3),
                mod70_cm3=round(finer_parts[n]["phase_cm3"]["mod70"], 3),
                bulk_cm3=round(finer_parts[n]["phase_cm3"]["bulk"], 3),
                bulk_infill_density=finer_parts[n]["bulk_infill_density"],
                bulk_infill_pattern=finer_parts[n]["bulk_infill_pattern"],
                resolved_density_g_cm3=finer_parts[n]["resolved_density_g_cm3"],
                pla_volume_cm3=round(finer_parts[n]["pla_volume_cm3"], 3),
                predicted_mass_g_resolved=round(finer_parts[n]["filament_g_resolved"], 2),
                predicted_mass_g_at_1p24=round(finer_parts[n]["filament_g_at_1p24"], 2),
            )
            for n in NAMES
        },
        total_cad_volume_cm3=round(sum(finer_parts[n]["volume_cm3"] for n in NAMES), 3),
        total_pla_volume_cm3=round(sum(finer_parts[n]["pla_volume_cm3"] for n in NAMES), 3),
        predicted_total_mass_g_resolved=round(sum(finer_parts[n]["filament_g_resolved"] for n in NAMES), 2),
        predicted_total_mass_g_at_1p24=round(sum(finer_parts[n]["filament_g_at_1p24"] for n in NAMES), 2),
    )
    diff_g = mass_reconciliation["predicted_total_mass_g_resolved"] - BAMBU_SLICED_MASS_G
    mass_reconciliation["delta_vs_bambu_g"] = round(diff_g, 2)
    mass_reconciliation["delta_vs_bambu_pct"] = round(100.0 * diff_g / BAMBU_SLICED_MASS_G, 2)

    # Mesh convergence checks for selected_mid
    mesh_checks = {}
    prev_C = None
    for level in ("standard", "fine", "finer"):
        rr = grids[level]
        chk = (
            response(0.5 * (rr["p0"]["H"] + rr["p8"]["H"]), 0.5 * (rr["p0"]["S_m_per_N"] + rr["p8"]["S_m_per_N"]), mass, c)
            if sel_basic["selected"] == "mean_response"
            else rr["p4"]
        )
        if prev_C is None:
            prev_C = chk["C_SI"]
        mesh_checks[level] = dict(
            tetrahedra=sum(m["mesh"]["tetrahedra"] for m in mesh_info[level].values()),
            travel_um=chk["travel_um"],
            f1_Hz=chk["f1_Hz"],
            relative_C_frobenius_pct=float(
                100.0 * np.linalg.norm(chk["C_SI"] - mid_basic["C_SI"]) / np.linalg.norm(mid_basic["C_SI"])
            ),
            previous_mesh_decoder_rms_pct=single_k(prev_C, chk["H"], c)["rms_pct"],
            published_decoder_rms_pct=single_k(mid_basic["C_SI"], chk["H"], c)["rms_pct"],
        )
        prev_C = chk["C_SI"]

    # Shell stress peaks on finer mesh
    stress_keys = {k: details[("finer", k)] for k in ("p0", "p4", "p8", "cubic_p1p50", "matte_p4", "interlayer_p4")}
    shell_peaks_finer = compute_shell_stress_peaks(work, "finer", stress_keys, sel_basic["selected"], fem, c)
    # Add ligament stress for selected_mid
    F_mid = 0.5 * (details[("finer", "p0")][0] + details[("finer", "p8")][0]) if sel_basic["selected"] == "mean_response" else details[("finer", "p4")][0]
    lig_mid = float(max(fem.von_mises(ligament @ (ch @ full)).max() for ch in F_mid))
    mid_basic.update(ligament_vm_MPa=lig_mid, ligament_pct_rated=100.0 * lig_mid / rated)

    models_out = {
        "pla_373g_linear": dict(rows_finer["p0"], shell_P1=shell_peaks_finer["p0"]),
        "pla_373g_exp_mid": dict(rows_finer["p4"], shell_P1=shell_peaks_finer["p4"]),
        "pla_373g_mid": dict(mid_basic, shell_P1=shell_peaks_finer["selected_mid"]),
        "pla_373g_power": dict(rows_finer["p8"], shell_P1=shell_peaks_finer["p8"]),
        "pla_373g_cubic_p1p00": rows_finer["cubic_p1p00"],
        "pla_373g_cubic_p1p165": rows_finer["cubic_p1p165"],
        "pla_373g_cubic_p1p33": rows_finer["cubic_p1p33"],
        "pla_373g_cubic_p1p50": dict(rows_finer["cubic_p1p50"], shell_P1=shell_peaks_finer["cubic_p1p50"]),
        "pla_373g_cubic_p1p67": rows_finer["cubic_p1p67"],
        "pla_373g_cubic_p2p00": rows_finer["cubic_p2p00"],
        "pla_373g_matte_linear": rows_finer["matte_p0"],
        "pla_373g_matte_mid": dict(rows_finer["matte_p4"], shell_P1=shell_peaks_finer["matte_p4"]),
        "pla_373g_matte_power": rows_finer["matte_p8"],
        "pla_373g_matte_cubic_p1p50": rows_finer["matte_cubic_p1p50"],
        "pla_373g_matte_cubic_p1p67": rows_finer["matte_cubic_p1p67"],
        "pla_373g_matte_cubic_p2p00": rows_finer["matte_cubic_p2p00"],
        "pla_373g_interlayer_2450": dict(rows_finer["interlayer_p4"], shell_P1=shell_peaks_finer["interlayer_p4"]),
        "pla_373g_interlayer_matte_2000": rows_finer["interlayer_matte_p4"],
        "pla_373g_no_mod": rows_finer["no_mod_p4"],
        "pla_373g_sym_mod": rows_finer["sym_mod_p4"],
    }

    # Corner benchmark of 373g mid vs v1.1 pla_m2_mid and pla_2w15_mid
    H_m2_v11 = np.array(ref_v11["models"]["pla_m2_mid"]["H"], dtype=float)
    C_m2_v11 = np.array(ref_v11["models"]["pla_m2_mid"]["C_SI"], dtype=float)
    H_2w15_v11 = np.array(ref_v11["models"]["pla_2w15_mid"]["H"], dtype=float)
    C_2w15_v11 = np.array(ref_v11["models"]["pla_2w15_mid"]["C_SI"], dtype=float)
    corner_bench = {
        "m2_decoder_on_373g_mid_plant": single_k(C_m2_v11, mid_basic["H"], c),
        "m2_decoder_on_373g_matte_mid_plant": single_k(C_m2_v11, rows_finer["matte_p4"]["H"], c),
        "m2_decoder_on_373g_matte_cubic_p1p50_plant": single_k(C_m2_v11, rows_finer["matte_cubic_p1p50"]["H"], c),
        "m2_decoder_on_373g_matte_cubic_p2p00_plant": single_k(C_m2_v11, rows_finer["matte_cubic_p2p00"]["H"], c),
        "2w15_decoder_on_373g_mid_plant": single_k(C_2w15_v11, mid_basic["H"], c),
        "373g_mid_decoder_on_m2_plant": single_k(mid_basic["C_SI"], H_m2_v11, c),
        "373g_mid_decoder_on_2w15_plant": single_k(mid_basic["C_SI"], H_2w15_v11, c),
        "373g_mid_decoder_on_373g_linear_plant": single_k(mid_basic["C_SI"], rows_finer["p0"]["H"], c),
        "373g_mid_decoder_on_373g_power_plant": single_k(mid_basic["C_SI"], rows_finer["p8"]["H"], c),
        "373g_sym_decoder_on_373g_actual_plant": single_k(rows_finer["sym_mod_p4"]["C_SI"], rows_finer["p4"]["H"], c),
        "373g_nomod_decoder_on_373g_actual_plant": single_k(rows_finer["no_mod_p4"]["C_SI"], rows_finer["p4"]["H"], c),
    }

    # Head-to-head hardware evaluation
    hw_eval = evaluate_hardware_head_to_head(models_out)

    # Clean 3MF metadata summary for JSON
    print_373g_meta = dict(
        archive=spec["archive"],
        sha256=spec["sha256"],
        bambu_version=spec["bambu_version"],
        print_settings_id=spec["print_settings_id"],
        global_settings=spec["global_settings"],
        parts={
            n: dict(
                stl=spec["parts"][n]["stl"],
                plate=spec["parts"][n]["plate"],
                filament=spec["parts"][n]["filament"],
                density_g_cm3=spec["parts"][n]["density_g_cm3"],
                wall_loops=spec["parts"][n]["wall_loops"],
                side_mm=spec["parts"][n]["side_mm"],
                top_mm=spec["parts"][n]["top_mm"],
                bottom_mm=spec["parts"][n]["bottom_mm"],
                bulk_infill_density=spec["parts"][n]["bulk_infill_density"],
                bulk_infill_pattern=spec["parts"][n]["bulk_infill_pattern"],
                modifiers=finer_parts[n]["modifiers"],
            )
            for n in NAMES
        },
    )

    # Retain full 3x3 mesh provenance, solver checks, and triangulated-mesh vs cylinder occupancy audit
    mesh_provenance = {
        level: {
            n: dict(
                nodes=mesh_info[level][n]["mesh"]["nodes"],
                tetrahedra=mesh_info[level][n]["mesh"]["tetrahedra"],
                min_SICN=mesh_info[level][n]["mesh"]["min_SICN"],
                mesh_sha256=mesh_info[level][n]["mesh"]["mesh_sha256"],
                matches_v11_sha256=bool(
                    mesh_info[level][n]["mesh"]["mesh_sha256"]
                    == ref_v11["mesh"][level][n]["mesh"]["mesh_sha256"]
                ),
                solver_checks=mesh_info[level][n]["checks"],
                mesh_vs_cylinder_occupancy_audit=mesh_info[level][n].get("mesh_vs_cylinder_occupancy_audit"),
            )
            for n in NAMES
        }
        for level in ("standard", "fine", "finer")
    }

    dep_hashes = fem.model_sources()
    for p in (
        ARCHIVE_373G,
        REF_V11_JSON,
        pipeline.DATA,
        Path(pipeline.__file__),
        Path(fem.__file__),
        ROOT / "scripts/analyze_phase0_posthoc.py",
        Path(__file__).resolve(),
    ):
        dep_hashes[str(p.relative_to(ROOT))] = sha256_file(p)

    return dict(
        print_373g_3mf=print_373g_meta,
        assumptions=dict(
            E_basic_MPa=E_BASIC_MPA,
            E_matte_MPa=E_MATTE_MPA,
            nu=0.33,
            interlayer_ratio=0.80,
            subcells=64,
            scale=c.SCALE,
            mass_kg=c.MASS,
            ligament_rated_MPa=rated,
            solver_python=sys.version.split()[0],
            gmsh=fem.gmsh.__version__,
            numpy=np.__version__,
            scipy=fem.scipy.__version__,
        ),
        mass_reconciliation=mass_reconciliation,
        part_stage_wall_seconds=mesh_seconds,
        mesh_sha256_matches_v11=mesh_sha_verified,
        mesh_provenance_and_solver_checks=mesh_provenance,
        mesh_convergence=mesh_checks,
        midpoint_selection=sel_basic,
        corner_benchmark=corner_bench,
        models=models_out,
        hardware_validation=hw_eval,
        source_sha256=dep_hashes,
    )


def find_mujoco_python(work: Path) -> str:
    candidates = [
        os.environ.get("MUJOCO_PYTHON"),
        "python3",
        "/tmp/belki-t-venv/bin/python",
        sys.executable,
    ]
    for py in candidates:
        if (
            py
            and Path(py).is_file()
            and subprocess.run([py, "-B", "-c", "import mujoco, scipy"], cwd=work, capture_output=True).returncode == 0
        ):
            return py
    raise RuntimeError("No Python environment with MuJoCo + SciPy found")


# ---------------------------------------------------------------------------
# 6b. Publication Figure Generation
# ---------------------------------------------------------------------------
def make_figure(data: dict) -> None:
    """Generate 4-panel publication validation figure (PNG + PDF) from saved JSON."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Patch

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8.4,
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.8,
    })

    C_BLUE = "#0072B2"
    C_ORANGE = "#D55E00"
    C_GREEN = "#009E73"
    C_PURPLE = "#CC79A7"
    C_SKY = "#56B4E9"
    C_GRAY = "#6B7280"
    C_INK = "#111827"

    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(11.6, 8.6), dpi=260)
    gs = fig.add_gridspec(2, 2, wspace=0.30, hspace=0.36, left=0.065, right=0.94, top=0.935, bottom=0.075)

    # --- Panel (a): Exact 373 g mid_plate 3MF modifiers vs nominal M2 (R=20 mm) ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_aspect("equal")
    ax_a.add_patch(Circle((0, 0), 90.0, fc="#F3F4F6", ec="#9CA3AF", lw=1.0, zorder=0))
    ax_a.add_patch(Circle((0, 0), 25.0, fc="white", ec="#9CA3AF", lw=0.9, zorder=1))

    mods_mid = data["print_373g_3mf"]["parts"]["mid_plate"]["modifiers"]
    for m in mods_mid:
        bx, by = m["boss_cad_xy_mm"]
        r = m["r_major_mm"]
        dens = m["infill_density"]
        lbl = m["channel_boss"]
        ax_a.add_patch(Circle((bx, by), 20.0, fc="none", ec=C_GRAY, ls="--", lw=0.85, alpha=0.65, zorder=2))
        col = C_ORANGE if dens < 0.99 else C_BLUE
        ax_a.add_patch(Circle((bx, by), r, fc=col, ec=C_INK, lw=0.85, alpha=0.75, zorder=3))
        short = lbl.replace("_bolt", "b").replace("_shuttle", "")
        if short == "T2_2":
            ax_a.annotate(
                f"T2_2 (smallest T2)\nR={r:.1f} mm, 100%",
                xy=(bx + 5.0, by - 4.0), xytext=(-14.0, -34.0),
                fontsize=6.9, fontweight="bold", color="#991B1B",
                ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color="#991B1B", lw=0.95),
                bbox=dict(boxstyle="round,pad=0.20", fc="#FEF2F2", ec="#991B1B", lw=0.75),
                zorder=6,
            )
        elif short == "T2_1":
            ax_a.annotate(
                f"T2_1\nR={r:.1f} mm",
                xy=(bx - 4.0, by - 8.0), xytext=(2.0, 34.0),
                fontsize=6.8, fontweight="bold", color=C_INK, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=0.75),
                zorder=5,
            )
        elif short == "T2_3":
            ax_a.annotate(
                f"T2_3\nR={r:.1f} mm",
                xy=(bx + 7.0, by - 5.0), xytext=(86.0, -68.0),
                fontsize=6.8, fontweight="bold", color=C_INK, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=0.75),
                zorder=5,
            )
        elif short == "T1_1b1":
            ax_a.annotate(
                "T1_1 (70%)\nR=8.5, 7.0 mm",
                xy=(bx + 6.0, by - 4.0), xytext=(86.0, -14.0),
                fontsize=6.6, color="#9A3412", fontweight="bold", ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=C_ORANGE, lw=0.75),
                zorder=5,
            )
        elif short == "T1_2b1":
            ax_a.annotate(
                "T1_2 (70%/100%)\nR=7.2, 6.4 mm",
                xy=(bx - 5.0, by + 5.0), xytext=(-76.0, 88.0),
                fontsize=6.6, color="#9A3412", fontweight="bold", ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=C_ORANGE, lw=0.75),
                zorder=5,
            )
        elif short == "T1_3b1":
            ax_a.annotate(
                "T1_3 (100%)\nR=8.8, 8.0 mm",
                xy=(bx - 7.0, by - 4.0), xytext=(-76.0, -76.0),
                fontsize=6.6, color=C_INK, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=0.75),
                zorder=5,
            )

    mr = data["mass_reconciliation"]
    ax_a.text(
        0.50, 0.015,
        f"Mid-plate: 2w / 8% cubic  |  Base & Deck: 2w / 15% grid\n"
        f"Deck bosses: R=14.8–20.0 mm  |  Base: ~8.7×6.8 mm ellipses\n"
        f"Nominal PLA vol. mass: {mr['predicted_total_mass_g_resolved']:.1f} g vs Bambu {mr['bambu_studio_sliced_total_g']:.1f} g ({mr['delta_vs_bambu_pct']:+.2f}%)",
        transform=ax_a.transAxes, fontsize=6.5, color=C_INK, va="bottom", ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#D1D5DB", lw=0.75, alpha=0.95),
    )
    ax_a.legend(
        handles=[
            Patch(fc="none", ec=C_GRAY, ls="--", lw=0.9, label="Nominal M2 (R=20 mm)"),
            Patch(fc=C_BLUE, ec=C_INK, alpha=0.75, label="373 g boss (100%)"),
            Patch(fc=C_ORANGE, ec=C_INK, alpha=0.75, label="373 g boss (70%)"),
        ],
        loc="upper right", fontsize=6.5, frameon=True, framealpha=0.94,
    )
    ax_a.set_xlim(-116, 118)
    ax_a.set_ylim(-136, 116)
    ax_a.set_xlabel("CAD x (mm)")
    ax_a.set_ylabel("CAD y (mm)")
    ax_a.set_title("(a) Exact 373 g 3MF mid-plate bosses vs. nominal M2", fontsize=9.4, fontweight="bold", color=C_INK, pad=6)

    # --- Panel (b): Head-to-head Route 1b vs Route 2 scaled 6-axis RMS (%) ---
    ax_b = fig.add_subplot(gs[0, 1])
    hw = data["hardware_validation"]
    ds_keys = ["a6_C0", "a4_dw", "fixture_bench", "a3_all", "a5_cord"]
    ds_labels = ["a6 C0\n($F_z$)", "a4 DW\n(1367 g)", "Fixture\n(15-step)", "a3 Spider\n(130 rows)", "a5 Cord\n(8 pulls)"]
    series = [
        ("ideal", "Ideal rigid (R1b)", C_GRAY, None),
        ("pla_2w15", "PLA 2w/15% (R1b)", C_SKY, None),
        ("pla_m2", "PLA M2 609 g (R1b)", C_ORANGE, None),
        ("pla_373g_mid", "PLA 373 g exact (R1b)", C_GREEN, None),
        ("route2", "Route 2 ($C_{a3}$ OLS)", C_PURPLE, "///"),
    ]
    x = np.arange(len(ds_keys))
    w = 0.165
    for idx, (mkey, lbl, col, hatch) in enumerate(series):
        vals = [
            hw["route2_C_a3_rms_pct"][dk] if mkey == "route2"
            else hw["models"][mkey]["rms_by_dataset"][dk]["r1b_causal_rms_pct"]
            for dk in ds_keys
        ]
        bars = ax_b.bar(
            x + (idx - 2.0) * w, vals, width=w, label=lbl,
            color=col, edgecolor=C_INK, linewidth=0.55, hatch=hatch, alpha=0.92, zorder=3,
        )
        if mkey in ("pla_m2", "pla_373g_mid", "route2"):
            for bar, v in zip(bars, vals):
                ax_b.text(
                    bar.get_x() + bar.get_width() / 2.0, v + 0.55, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.4,
                    fontweight="bold" if mkey == "pla_373g_mid" else "normal",
                    color=C_INK, rotation=90,
                )
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(ds_labels, fontsize=7.9)
    ax_b.set_ylabel("Scaled 6-axis RMS error (%)")
    ax_b.set_ylim(0, 38.0)
    ax_b.grid(axis="y", ls=":", lw=0.6, color="#D1D5DB", zorder=0)
    ax_b.legend(loc="upper left", fontsize=6.9, ncol=2, frameon=True, framealpha=0.93)
    ax_b.set_title("(b) Route 1b (Phase 0 bare gains) vs. Route 2 on 373 g hardware", fontsize=9.4, fontweight="bold", color=C_INK, pad=6)

    # --- Panel (c): Flange-plane CoP map on fixture_bench (R = 68.0 mm) ---
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.set_aspect("equal")
    ax_c.add_patch(Circle((0, 0), 68.0, fc="none", ec="#9CA3AF", ls=":", lw=1.0, zorder=1))
    ax_c.axhline(0, color="#E5E7EB", lw=0.8, zorder=0)
    ax_c.axvline(0, color="#E5E7EB", lw=0.8, zorder=0)

    nom_pts = {"+X": (68.0, 0.0), "-X": (-68.0, 0.0), "+Y": (0.0, 68.0), "-Y": (0.0, -68.0)}
    for arm, (nx, ny) in nom_pts.items():
        ax_c.scatter([nx], [ny], marker="*", s=95, color=C_INK, zorder=6, label="Nominal (R=68.0 mm)" if arm == "+X" else None)

    cop_series = [
        ("ideal", "Ideal rigid (−25.2°)", C_GRAY, "s", 34),
        ("pla_m2", "PLA M2 (−6.45°)", C_ORANGE, "^", 44),
        ("pla_373g_mid", "PLA 373 g exact (−0.12°)", C_GREEN, "o", 52),
    ]
    for mkey, lbl, col, mk, sz in cop_series:
        cops = hw["models"][mkey]["cop_fixture_bench"]
        xs = [cops[a]["cop_mm"][0] for a in ("+X", "-X", "+Y", "-Y")]
        ys = [cops[a]["cop_mm"][1] for a in ("+X", "-X", "+Y", "-Y")]
        ax_c.scatter(xs, ys, marker=mk, s=sz, color=col, edgecolor=C_INK, linewidth=0.6, label=lbl, zorder=5)

    c_m2 = hw["models"]["pla_m2"]["cop_fixture_bench"]
    c_373 = hw["models"]["pla_373g_mid"]["cop_fixture_bench"]
    for arm in ("+X", "-X", "+Y", "-Y"):
        x0, y0 = c_m2[arm]["cop_mm"]
        x1, y1 = c_373[arm]["cop_mm"]
        ax_c.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color=C_GREEN, lw=1.15, shrinkA=3, shrinkB=3),
            zorder=4,
        )
    ann_pos = {
        "+X": (56.0, 14.0, "center"),
        "-X": (-52.0, -18.0, "center"),
        "+Y": (-16.0, 74.0, "right"),
        "-Y": (10.0, -66.0, "left"),
    }
    for arm, (tx, ty, ha) in ann_pos.items():
        x1, y1 = c_373[arm]["cop_mm"]
        ax_c.text(
            tx, ty, f"{arm}: ({x1:+.1f}, {y1:+.1f})",
            fontsize=6.8, fontweight="bold", color="#065F46", ha=ha, va="center",
        )
    ax_c.set_xlim(-88, 92)
    ax_c.set_ylim(-88, 86)
    ax_c.set_xlabel("Flange-plane CoP x (mm)")
    ax_c.set_ylabel("Flange-plane CoP y (mm)")
    ax_c.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.93)
    ax_c.set_title("(c) Deadweight CoP recovery (fixture_bench, R = 68.0 mm)", fontsize=9.4, fontweight="bold", color=C_INK, pad=6)

    # --- Panel (d): Pure fixed-background mid-plate 8% cubic modulus sweep (RMS & twist angle) ---
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d2 = ax_d.twinx()

    sweep_specs = [
        (1.00, "pla_373g_cubic_p1p00"),
        (1.165, "pla_373g_cubic_p1p165"),
        (1.33, "pla_373g_cubic_p1p33"),
        (1.50, "pla_373g_cubic_p1p50"),
        (1.67, "pla_373g_cubic_p1p67"),
        (2.00, "pla_373g_cubic_p2p00"),
    ]
    ps = [s[0] for s in sweep_specs]
    fb_rms = [hw["models"][k]["rms_by_dataset"]["fixture_bench"]["r1b_causal_rms_pct"] for _, k in sweep_specs]
    a4_rms = [hw["models"][k]["rms_by_dataset"]["a4_dw"]["r1b_causal_rms_pct"] for _, k in sweep_specs]
    fb_rot = [hw["models"][k]["ratios"]["fixture_bench_all15_polar"]["rotation_deg"] for _, k in sweep_specs]
    a4_rot = [hw["models"][k]["ratios"]["a4_dw_polar"]["rotation_deg"] for _, k in sweep_specs]

    ax_d.axvspan(1.165, 1.33, color=C_GREEN, alpha=0.12, zorder=0, label="A priori band [1.165, 1.33]")
    ax_d.plot(ps, fb_rms, "-o", color=C_BLUE, lw=1.8, ms=5.5, label="fixture_bench RMS (%)")
    ax_d.plot(ps, a4_rms, "--s", color=C_SKY, lw=1.6, ms=5.0, label="a4 DW RMS (%)")
    ax_d.axhline(hw["route2_C_a3_rms_pct"]["fixture_bench"], color=C_PURPLE, ls=":", lw=1.2, label="Route 2 fb RMS (9.32%)")

    ax_d2.plot(ps, fb_rot, "-^", color=C_ORANGE, lw=1.7, ms=5.5, label="fb $(M_x,M_y)$ twist (°)")
    ax_d2.plot(ps, a4_rot, ":v", color="#B45309", lw=1.4, ms=4.8, label="a4 $(M_x,M_y)$ twist (°)")
    ax_d2.axhline(0.0, color=C_ORANGE, ls="--", lw=0.8, alpha=0.55)

    ax_d.set_xlabel("Mid-plate 8% cubic exponent $p_{\\mathrm{cubic}}$ (base/deck fixed at $p=1.165$)")
    ax_d.set_ylabel("Route 1b scaled 6-axis RMS (%)", color=C_BLUE)
    ax_d2.set_ylabel("Residual $(M_x, M_y)$ rotation error (°)", color=C_ORANGE)
    ax_d.tick_params(axis="y", colors=C_BLUE)
    ax_d2.tick_params(axis="y", colors=C_ORANGE)
    ax_d.set_xlim(0.95, 2.06)
    ax_d.set_ylim(6.8, 10.6)
    ax_d2.set_ylim(-2.8, 6.8)
    ax_d.grid(True, ls=":", lw=0.6, color="#D1D5DB", zorder=0)

    fb_min_p = ps[int(np.argmin(fb_rms))]
    fb_min_v = min(fb_rms)
    ax_d.annotate(
        f"Mid-only optimum\nfb {fb_min_v:.2f}% at p={fb_min_p:.2f}, rot≈0°",
        xy=(fb_min_p, fb_min_v), xytext=(1.34, 9.75),
        fontsize=6.8, fontweight="bold", color="#065F46",
        arrowprops=dict(arrowstyle="-|>", color="#065F46", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#065F46", lw=0.7),
    )
    ax_d.annotate(
        f"Low-stiffness limit\n(fb {fb_rms[-1]:.2f}%, twist {fb_rot[-1]:+.1f}°)",
        xy=(2.0, fb_rms[-1]), xytext=(1.53, 7.12),
        fontsize=6.7, color="#9A3412",
        arrowprops=dict(arrowstyle="-|>", color="#9A3412", lw=0.9),
    )

    h1, lab1 = ax_d.get_legend_handles_labels()
    h2, lab2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, lab1 + lab2, loc="upper left", fontsize=6.4, frameon=True, framealpha=0.93)
    ax_d.set_title("(d) Fixed-background mid-plate 8% cubic modulus sweep", fontsize=9.4, fontweight="bold", color=C_INK, pad=6)

    fig.suptitle(
        "Exact Continuum FEM Validation of the Printed 373 g (2w / 8% Cubic + Shrunk Bosses) Sensor",
        fontsize=11.0, fontweight="bold", color=C_INK, y=0.98,
    )
    fig.savefig(OUT_FIG_PNG, dpi=260)
    fig.savefig(OUT_FIG_PDF)
    plt.close(fig)
    print(f"Saved figures: {OUT_FIG_PNG} and {OUT_FIG_PDF}", flush=True)


def verify_standalone_373g_release() -> None:
    """Standalone clean-checkout verification of the 373.3 g 3MF modifier geometry,
    persisted 430k-tet continuum FEM model, MuJoCo XML, and sparse-housing bench holdout.
    """
    class _NominalLayout:
        R1 = 60.0
        T1_SHIFT = -35.0
        T1_Z0 = 82.0
        HALF_W = 6.35
        R2 = 60.0
        T2_CLOCK_OFFSET = 60.0
        SHUTTLE_T0 = 12.7
        SHUTTLE_T1 = 25.7

        @staticmethod
        def layout_channels():
            t1, t2 = [], []
            for k in range(3):
                th1 = math.radians(120.0 * k)
                er1 = np.array([math.cos(th1), math.sin(th1), 0.0])
                et1 = np.array([-math.sin(th1), math.cos(th1), 0.0])
                ez = np.array([0.0, 0.0, 1.0])
                orig1 = 60.0 * er1 - 35.0 * et1 + 88.35 * ez
                t1.append({"name": f"T1_{k+1}", "origin": orig1, "er": er1, "et": et1, "ez": ez})
                th2 = math.radians(120.0 * k + 60.0)
                er2 = np.array([math.cos(th2), math.sin(th2), 0.0])
                et2 = np.array([-math.sin(th2), math.cos(th2), 0.0])
                t2.append({"name": f"T2_{k+1}", "er": er2, "et": et2, "ez": ez})
            return t1, t2

    assert ARCHIVE_373G.is_file(), f"Missing 373.3 g 3MF archive: {ARCHIVE_373G}"
    assert OUT_JSON.is_file(), f"Missing persisted 373.3 g FEM model: {OUT_JSON}"
    assert OUT_MJ_XML.is_file(), f"Missing 373.3 g MuJoCo XML: {OUT_MJ_XML}"

    parsed_3mf = parse_373g_3mf(ARCHIVE_373G, _NominalLayout)
    persisted = json.loads(OUT_JSON.read_text())
    stored_3mf = persisted["print_373g_3mf"]
    assert parsed_3mf["sha256"] == stored_3mf["sha256"], "373.3 g 3MF SHA-256 mismatch!"
    mod_counts = {k: len(parsed_3mf["parts"][k]["modifiers"]) for k in NAMES}
    assert mod_counts == {"base": 3, "mid_plate": 9, "deck": 6}, f"Unexpected modifier counts: {mod_counts}"
    assert abs(parsed_3mf["parts"]["mid_plate"]["bulk_infill_density"] - 0.08) < 1e-9
    assert parsed_3mf["parts"]["mid_plate"]["bulk_infill_pattern"] == "cubic"

    # Cross-check sparse deadweight holdout & coordinate twist via bench/scripts/compute_v16_metrology.py helpers
    sys.path.insert(0, str(ROOT / "bench/scripts"))
    import compute_v16_metrology as cm

    a7 = json.loads((ROOT / "bench/data/isolated_beams_a7/guided_bench_v2_run_2026-12-10T09-28-40-745Z.json").read_text())
    p0_sum = json.loads((ROOT / "bench/data/isolated_beams_a7/phase0_posthoc_summary.json").read_text())
    gains = np.array([b["k_causal_exact_cnt_per_N"] for b in p0_sum["phase0_isolated_beam_audit"]["beams"]], dtype=float)
    signs = np.array([-1.0] * 6)

    C_ideal = cm.build_ideal_decoder_SI()
    C_sp = np.array(persisted["models"]["pla_373g_mid"]["C_SI"], dtype=float)
    m2_ref = json.loads(REF_V11_JSON.read_text())
    C_reinf = np.array(m2_ref["models"]["pla_m2_mid"]["C_SI"], dtype=float)

    X_sp, W_sp, _, _, fb_aud = cm.load_clean_fixture_bench(ROOT / "bench/data/m2_fixture_a6", guard_frames=2, trim_mode="t_us")
    _, _, _, _, fb_aud_seq = cm.load_clean_fixture_bench(ROOT / "bench/data/m2_fixture_a6", guard_frames=2, trim_mode="seq")
    assert fb_aud["total_trimmed_frames"] == 252 and fb_aud_seq["total_trimmed_frames"] == 253

    D_id = C_ideal @ np.diag(signs / gains)
    D_sp = C_sp @ np.diag(signs / gains)
    D_re = C_reinf @ np.diag(signs / gains)

    e_id = cm.scaled_rms((D_id @ X_sp.T).T, W_sp)
    e_sp = cm.scaled_rms((D_sp @ X_sp.T).T, W_sp)
    e_re = cm.scaled_rms((D_re @ X_sp.T).T, W_sp)

    def _tw(P_m):
        B = np.linalg.lstsq(W_sp[:, [0, 1, 5]], P_m[:, :2], rcond=None)[0].T
        return float(math.degrees(math.atan2(B[1, 0] - B[0, 1], B[0, 0] + B[1, 1])))

    tw_id, tw_sp, tw_re = _tw((D_id @ X_sp.T).T), _tw((D_sp @ X_sp.T).T), _tw((D_re @ X_sp.T).T)
    assert abs(e_sp - 7.6278) < 0.01 and abs(tw_sp - (-0.1225)) < 0.01

    mass_rec = persisted["mass_reconciliation"]
    print("=== Sparse 373.3 g Print-Informed FEM Standalone Verification ===")
    print(f"  3MF Archive Verified : {ARCHIVE_373G.relative_to(ROOT)} (SHA-256 {parsed_3mf['sha256'][:16]}..., 18 modifiers: {mod_counts})")
    print(f"  Subcell FEM Mass     : {mass_rec['predicted_total_mass_g_resolved']:.2f} g (vs {mass_rec['bambu_studio_sliced_total_g']:.1f} g slicer; 8% cubic Mid-Plate, 15% grid Base/Deck)")
    print(f"  Deadweight Holdout   : Rigid={e_id:.2f}% (twist {tw_id:+.2f} deg) | Crossed 610g FEM={e_re:.2f}% (twist {tw_re:+.2f} deg) | Matched 373g FEM={e_sp:.2f}% (twist {tw_sp:+.3f} deg)")
    print(f"  FIFO Boundary Audit  : {fb_aud['total_raw_frames']} raw frames across {fb_aud['n_total_steps']} captures -> {fb_aud['total_trimmed_frames']} t_us-trimmed / {fb_aud_seq['total_trimmed_frames']} seq-trimmed frames")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", nargs=3, metavar=("NAME", "WORK", "LEVEL"))
    parser.add_argument("--mujoco", metavar="WORK")
    parser.add_argument("--eval-only", action="store_true", help="Re-run hardware evaluation and figure on existing JSON")
    parser.add_argument("--figure-only", action="store_true", help="Regenerate publication figure from existing JSON")
    parser.add_argument("--rebuild-fem", action="store_true", help="Rebuild all 3D tetrahedral Gmsh meshes from scratch (requires gmsh, open3d, and mesher pipeline)")
    args = parser.parse_args()

    if not (args.part or args.mujoco or args.eval_only or args.figure_only or args.rebuild_fem):
        verify_standalone_373g_release()
        return

    if args.part:
        name, work_str, level = args.part
        condense_part(name, Path(work_str), level)
        return

    if args.mujoco:
        work = Path(args.mujoco)
        mid_model = json.loads((work / "mid_model.json").read_text())
        run_mujoco_verification(work, mid_model)
        return

    if args.figure_only:
        data = json.loads(OUT_JSON.read_text())
        make_figure(data)
        return

    if args.eval_only:
        data = json.loads(OUT_JSON.read_text())
        data["hardware_validation"] = evaluate_hardware_head_to_head(data["models"])
        write_json(OUT_JSON, data)
        make_figure(data)
        print("Updated hardware_validation and figure from", OUT_JSON)
        return

    with tempfile.TemporaryDirectory(prefix=".fem373g-", dir=PAPER_V13) as tmp:
        work = Path(tmp)
        mesh_seconds = {}
        for level in ("standard", "fine", "finer"):
            t0 = time.monotonic()

            def _run(part_name: str):
                subprocess.run(
                    [sys.executable, "-B", str(Path(__file__).resolve()), "--part", part_name, str(work), level],
                    cwd=work,
                    check=True,
                )

            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(_run, NAMES))
            mesh_seconds[level] = round(time.monotonic() - t0, 2)
            print(f"Finished level {level} in {mesh_seconds[level]:.1f} s", flush=True)

        data = assemble_all(work, mesh_seconds)

        # Export & verify MuJoCo model in MuJoCo-enabled Python environment
        write_json(work / "mid_model.json", data["models"]["pla_373g_mid"])
        mj_py = find_mujoco_python(work)
        subprocess.run(
            [mj_py, "-B", str(Path(__file__).resolve()), "--mujoco", str(work)],
            cwd=work,
            check=True,
        )
        data["mujoco"] = json.loads((work / "mujoco_replay.json").read_text())

        write_json(OUT_JSON, data)
        make_figure(data)
        print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
