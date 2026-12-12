#!/usr/bin/env python3
"""Build and verify the nominal M2 Bambu Studio 3-plate project with R4H print-farm naming
and locked per-object slicing overrides.

Outputs in paper/v1.1/print_project/:
  - R4H_compact_ft_sensor_M2_nominal_3plates_X1C.3mf
  - R4H_m2_nominal_verification.png
  - R4H_m2_nominal_summary.json

Key guarantees verified by this script:
  1. Filename, 3MF internal <metadata name="Title">, all 3 plate names (plater_name),
     and all 3 object names start with 'R4H_':
       - Title:   R4H_compact_ft_sensor_M2_nominal_3plates_X1C
       - Plate 1: R4H_base_M2
       - Plate 2: R4H_mid_plate_M2
       - Plate 3: R4H_deck_M2
  2. Exact nominal M2 parameters (4 wall loops, 15% grid bulk, 5 top / 3 bottom layers,
     0 supports, 18 x R=20.0 mm full-height 100% zig-zag bolt-seat modifiers) are set
     BOTH globally in project_settings.config AND as per-object overrides on every plate
     so switching global printer/process presets in Bambu Studio cannot revert to 2 walls
     or 8% infill.
  3. Sliced and audited with Bambu Studio CLI, including a preset-reset resilience test
     confirming that forcing global wall_loops=2 / 8% infill still slices to 609.5 g.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_m2_print_project as base_mod


PROJECT_NAME = "R4H_compact_ft_sensor_M2_nominal_3plates_X1C"
OUT_3MF = base_mod.OUT_DIR / f"{PROJECT_NAME}.3mf"
OUT_PNG = base_mod.OUT_DIR / "R4H_m2_nominal_verification.png"
OUT_JSON = base_mod.OUT_DIR / "R4H_m2_nominal_summary.json"

PLATE_NAMES = {
    "base": "R4H_base_M2",
    "mid_plate": "R4H_mid_plate_M2",
    "deck": "R4H_deck_M2",
}


def write_r4h_m2_3mf(out_path: Path, part_geos: list[dict]) -> None:
    """Create the raw nominal M2 3MF with R4H naming and locked per-object overrides."""
    with zipfile.ZipFile(base_mod.TEMPLATE_3MF, "r") as zt:
        proj_cfg = json.loads(zt.read("Metadata/project_settings.config").decode("utf-8"))

    # Global baseline settings (matching nominal M2 on Bambu Lab X1C 0.4 mm nozzle)
    proj_cfg["wall_loops"] = "4"
    proj_cfg["sparse_infill_density"] = "15%"
    proj_cfg["sparse_infill_pattern"] = "grid"
    proj_cfg["top_shell_layers"] = "5"
    proj_cfg["bottom_shell_layers"] = "3"
    proj_cfg["enable_support"] = "0"
    proj_cfg["brim_type"] = "no_brim"

    object_files: dict[str, str] = {}
    rels_entries = []
    model_resources = []
    build_items = []
    model_settings_objects = []
    model_settings_plates = []
    assemble_items = []
    filament_seq = {}
    cut_info_objs = []

    next_id = 1
    plate_spacing = 307.2

    for plate_idx, geo in enumerate(part_geos, start=1):
        subobjects = []
        components = []
        part_xml_entries = []

        r4h_label = PLATE_NAMES[geo["key"]]

        main_sub_id = next_id
        next_id += 1
        mod_sub_ids = []
        for _ in geo["centers_local_xy"]:
            mod_sub_ids.append(next_id)
            next_id += 1
        parent_obj_id = next_id
        next_id += 1

        parent_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"tal220-r4h-m2-{geo['key']}-parent"))
        obj_path = f"/3D/Objects/object_{parent_obj_id}.model"
        rels_entries.append(
            f' <Relationship Target="{obj_path}" Id="rel-{plate_idx}" '
            f'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        )

        # Main part mesh + per-part locked M2 settings
        main_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"tal220-r4h-m2-{geo['key']}-main"))
        subobjects.append((main_sub_id, main_uuid, geo["v_local"], geo["t_print"]))
        components.append(
            f'    <component p:path="{obj_path}" objectid="{main_sub_id}" '
            f'p:UUID="{main_uuid}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>'
        )
        face_count_main = len(geo["t_print"])
        total_faces = face_count_main
        part_xml_entries.append(
            f'    <part id="{main_sub_id}" subtype="normal_part">\n'
            f'      <metadata key="name" value="{r4h_label}"/>\n'
            f'      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>\n'
            f'      <metadata key="source_file" value="{geo["stl_name"]}"/>\n'
            f'      <metadata key="source_object_id" value="0"/>\n'
            f'      <metadata key="source_volume_id" value="0"/>\n'
            f'      <metadata key="source_offset_x" value="{geo["print_mid"][0]:.6f}"/>\n'
            f'      <metadata key="source_offset_y" value="{geo["print_mid"][1]:.6f}"/>\n'
            f'      <metadata key="source_offset_z" value="{geo["print_mid"][2]:.6f}"/>\n'
            f'      <metadata key="wall_loops" value="4"/>\n'
            f'      <metadata key="sparse_infill_density" value="15%"/>\n'
            f'      <metadata key="sparse_infill_pattern" value="grid"/>\n'
            f'      <metadata key="top_shell_layers" value="5"/>\n'
            f'      <metadata key="bottom_shell_layers" value="3"/>\n'
            f'      <mesh_stat face_count="{face_count_main}" edges_fixed="0" '
            f'degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0"/>\n'
            f'    </part>'
        )

        # 18 exact R=20.0 mm full-height 100% modifiers
        for mod_idx, (mod_sub_id, (lx, ly)) in enumerate(
            zip(mod_sub_ids, geo["centers_local_xy"]), start=1
        ):
            mod_uuid = str(uuid.uuid5(
                uuid.NAMESPACE_DNS, f"tal220-r4h-m2-{geo['key']}-mod-{mod_idx}"
            ))
            cv, ct = base_mod.make_cylinder_mesh(
                lx, ly, -geo["z_half"], geo["z_half"],
                base_mod.MODIFIER_RADIUS_MM, base_mod.CYLINDER_SEGMENTS,
            )
            subobjects.append((mod_sub_id, mod_uuid, cv, ct))
            components.append(
                f'    <component p:path="{obj_path}" objectid="{mod_sub_id}" '
                f'p:UUID="{mod_uuid}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>'
            )
            mod_faces = len(ct)
            total_faces += mod_faces
            part_xml_entries.append(
                f'    <part id="{mod_sub_id}" subtype="modifier_part">\n'
                f'      <metadata key="name" value="M2_solid_seat_{mod_idx:02d}"/>\n'
                f'      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>\n'
                f'      <metadata key="wall_loops" value="4"/>\n'
                f'      <metadata key="sparse_infill_density" value="100%"/>\n'
                f'      <metadata key="sparse_infill_pattern" value="zig-zag"/>\n'
                f'      <mesh_stat face_count="{mod_faces}" edges_fixed="0" '
                f'degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0"/>\n'
                f'    </part>'
            )

        object_files[obj_path.lstrip("/")] = base_mod.format_object_model_xml(subobjects)

        model_resources.append(
            f'  <object id="{parent_obj_id}" p:UUID="{parent_uuid}" type="model">\n'
            f'   <components>\n'
            + "\n".join(components) + "\n"
            f'   </components>\n'
            f'  </object>'
        )

        col = (plate_idx - 1) % 2
        row = (plate_idx - 1) // 2
        px = base_mod.PLATE_CENTER_XY[0] + col * plate_spacing
        py = base_mod.PLATE_CENTER_XY[1] - row * plate_spacing
        pz = geo["z_half"]
        item_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"tal220-r4h-m2-{geo['key']}-item"))
        build_items.append(
            f'  <item objectid="{parent_obj_id}" p:UUID="{item_uuid}" '
            f'transform="1 0 0 0 1 0 0 0 1 {px:.6f} {py:.6f} {pz:.6f}" printable="1"/>'
        )

        # Object-level locked overrides + R4H name
        model_settings_objects.append(
            f'  <object id="{parent_obj_id}">\n'
            f'    <metadata key="name" value="{r4h_label}"/>\n'
            f'    <metadata key="extruder" value="1"/>\n'
            f'    <metadata key="wall_loops" value="4"/>\n'
            f'    <metadata key="sparse_infill_density" value="15%"/>\n'
            f'    <metadata key="sparse_infill_pattern" value="grid"/>\n'
            f'    <metadata key="top_shell_layers" value="5"/>\n'
            f'    <metadata key="bottom_shell_layers" value="3"/>\n'
            f'    <metadata face_count="{total_faces}"/>\n'
            + "\n".join(part_xml_entries) + "\n"
            f'  </object>'
        )

        model_settings_plates.append(
            f'  <plate>\n'
            f'    <metadata key="plater_id" value="{plate_idx}"/>\n'
            f'    <metadata key="plater_name" value="{r4h_label}"/>\n'
            f'    <metadata key="locked" value="false"/>\n'
            f'    <metadata key="filament_map_mode" value="Auto For Flush"/>\n'
            f'    <metadata key="filament_maps" value="1 1 1 1 1 1 1"/>\n'
            f'    <metadata key="filament_volume_maps" value="0 0 0 0 0 0 0"/>\n'
            f'    <model_instance>\n'
            f'      <metadata key="object_id" value="{parent_obj_id}"/>\n'
            f'      <metadata key="instance_id" value="0"/>\n'
            f'      <metadata key="identify_id" value="{260 + plate_idx}"/>\n'
            f'    </model_instance>\n'
            f'  </plate>'
        )
        assemble_items.append(
            f'   <assemble_item object_id="{parent_obj_id}" instance_id="0" '
            f'transform="1 0 0 0 1 0 0 0 1 0 0 {pz:.6f}" offset="0 0 0" />'
        )
        filament_seq[f"plate_{plate_idx}"] = {
            "nozzle_sequence": [], "optimal_assignment": [], "sequence": []
        }
        cut_info_objs.append(
            f' <object id="{parent_obj_id}">\n'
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
        f' <metadata name="Title">{PROJECT_NAME}</metadata>\n'
        ' <resources>\n'
        + "\n".join(model_resources) + "\n"
        ' </resources>\n'
        f' <build p:UUID="{uuid.uuid5(uuid.NAMESPACE_DNS, "tal220-r4h-m2-build")}">\n'
        + "\n".join(build_items) + "\n"
        ' </build>\n'
        '</model>\n'
    )

    model_settings_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<config>\n'
        + "\n".join(model_settings_objects) + "\n"
        + "\n".join(model_settings_plates) + "\n"
        '  <assemble>\n'
        + "\n".join(assemble_items) + "\n"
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
        '<config>\n'
        '  <header>\n'
        '    <header_item key="X-BBL-Client-Type" value="slicer"/>\n'
        '    <header_item key="X-BBL-Client-Version" value="02.07.01.62"/>\n'
        '  </header>\n'
        '</config>\n'
    )

    cut_info_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<objects>\n'
        + "\n".join(cut_info_objs) + "\n"
        '</objects>\n'
    )

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        zout.writestr("[Content_Types].xml", content_types_xml)
        zout.writestr("_rels/.rels", root_rels_xml)
        zout.writestr("3D/3dmodel.model", main_model_xml)
        zout.writestr("3D/_rels/3dmodel.model.rels", model_rels_xml)
        for rel_path, content in object_files.items():
            zout.writestr(rel_path, content)
        zout.writestr("Metadata/project_settings.config", json.dumps(proj_cfg, indent=4))
        zout.writestr("Metadata/model_settings.config", model_settings_xml)
        zout.writestr("Metadata/slice_info.config", slice_info_xml)
        zout.writestr("Metadata/cut_information.xml", cut_info_xml)
        zout.writestr("Metadata/filament_sequence.json", json.dumps(filament_seq))


def verify_3mf_metadata(path: Path) -> dict:
    """Assert Title, all plater_name values, object names, and 18 R=20mm modifiers."""
    info = {"title": None, "plates": [], "objects": []}
    with zipfile.ZipFile(path, "r") as z:
        mroot = ET.fromstring(z.read("3D/3dmodel.model"))
        for el in mroot:
            if el.tag.endswith("metadata") and el.attrib.get("name") == "Title":
                info["title"] = el.text
        assert info["title"] == PROJECT_NAME, f"Bad 3MF Title: {info['title']!r}"

        ms = ET.fromstring(z.read("Metadata/model_settings.config"))
        for pl in ms.findall("plate"):
            pmeta = {m.attrib["key"]: m.attrib["value"] for m in pl.findall("metadata") if "key" in m.attrib}
            pname = pmeta.get("plater_name", "")
            assert pname.startswith("R4H_"), f"Plate missing R4H_ prefix: {pname!r}"
            info["plates"].append({"id": pmeta.get("plater_id"), "name": pname})

        total_mods = 0
        for obj in ms.findall("object"):
            ometa = {m.attrib["key"]: m.attrib["value"] for m in obj.findall("metadata") if "key" in m.attrib}
            oname = ometa.get("name", "")
            assert oname.startswith("R4H_"), f"Object missing R4H_ prefix: {oname!r}"
            mods = [pt for pt in obj.findall("part") if pt.attrib.get("subtype") == "modifier_part"]
            total_mods += len(mods)
            info["objects"].append({
                "name": oname,
                "wall_loops": ometa.get("wall_loops"),
                "sparse_infill_density": ometa.get("sparse_infill_density"),
                "sparse_infill_pattern": ometa.get("sparse_infill_pattern"),
                "modifier_count": len(mods),
            })
        assert total_mods == 18, f"Expected 18 modifiers, got {total_mods}"
    return info


def main() -> int:
    bambu_bin = base_mod.DEFAULT_BAMBU
    assert bambu_bin.exists(), f"Missing Bambu Studio AppImage: {bambu_bin}"

    pareto = json.loads(base_mod.PARETO_JSON.read_text(encoding="utf-8"))
    m2_centers = pareto["assumptions"]["M2_centers_xy_mm"]
    part_geos = [
        base_mod.load_part_geometry(part_key, stl_name, asm_name, m2_centers[part_key])
        for part_key, _, stl_name, asm_name in base_mod.PARTS
    ]

    with tempfile.TemporaryDirectory(prefix="tal220_r4h_m2_") as tmp:
        tmp_dir = Path(tmp)
        raw_3mf = tmp_dir / "raw_r4h_m2.3mf"
        write_r4h_m2_3mf(raw_3mf, part_geos)

        # Clean Bambu-normalized export (without embedded X1C-specific G-code)
        clean_dir = tmp_dir / "clean"
        clean_dir.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            [str(bambu_bin), "--arrange", "0", "--outputdir", str(clean_dir),
             "--export-3mf", OUT_3MF.name, str(raw_3mf)],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, f"Clean export failed:\n{res.stdout}\n{res.stderr}"
        shutil.copy2(clean_dir / OUT_3MF.name, OUT_3MF)

        meta_info = verify_3mf_metadata(OUT_3MF)
        print("Metadata audit PASSED:", json.dumps(meta_info, indent=2))

        # Check 1: Slice final exported 3MF directly
        print("\nSlicing final exported R4H nominal M2 3MF...")
        m2_res = base_mod.run_bambu_slice(bambu_bin, OUT_3MF, tmp_dir / "slice_final", "sliced_final.3mf")
        for p in m2_res["plates"]:
            print(f"  Plate {p['index']}: {p['weight_g']:.2f} g, {p['prediction_s']/3600:.2f} h, objs={p['objects']}")
        print(f"  TOTAL: {m2_res['total_weight_g']:.2f} g ({m2_res['total_time_s']/3600:.2f} h)")

        assert abs(m2_res["plates"][0]["weight_g"] - 182.85) < 1.0, "Plate 1 mass drift!"
        assert abs(m2_res["plates"][1]["weight_g"] - 358.15) < 1.0, "Plate 2 mass drift!"
        assert abs(m2_res["plates"][2]["weight_g"] - 68.51) < 1.0, "Plate 3 mass drift!"
        assert abs(m2_res["total_weight_g"] - 609.51) < 2.0, "Total M2 mass drift!"

        # Check 2: Resilience test — force global wall_loops=2 & 8% cubic, confirm object overrides hold!
        print("\nRunning preset-reset resilience test (forcing global wall_loops=2, 8% cubic)...")
        reset_3mf = tmp_dir / "global_reset_test.3mf"
        with zipfile.ZipFile(OUT_3MF, "r") as zin, zipfile.ZipFile(reset_3mf, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "Metadata/project_settings.config":
                    cfg = json.loads(data.decode("utf-8"))
                    cfg["wall_loops"] = "2"
                    cfg["sparse_infill_density"] = "8%"
                    cfg["sparse_infill_pattern"] = "cubic"
                    data = json.dumps(cfg, indent=4).encode("utf-8")
                zout.writestr(item, data)
        reset_res = base_mod.run_bambu_slice(bambu_bin, reset_3mf, tmp_dir / "slice_reset", "sliced_reset.3mf")
        print(f"  After global preset reset -> TOTAL: {reset_res['total_weight_g']:.2f} g ({reset_res['total_time_s']/3600:.2f} h)")
        assert abs(reset_res["total_weight_g"] - m2_res["total_weight_g"]) < 0.5, (
            f"Per-object overrides failed to survive global preset reset! "
            f"{reset_res['total_weight_g']} vs {m2_res['total_weight_g']}"
        )
        print("  Resilience test PASSED (per-object locks held to <0.5 g)!")

        # Load control_4w15 from existing summary for verification plot
        old_summary = json.loads((base_mod.OUT_DIR / "m2_slice_summary.json").read_text(encoding="utf-8"))
        summary = {
            "project_file": OUT_3MF.name,
            "metadata": meta_info,
            "slicer": "BambuStudio-02.07.01.62",
            "printer": "Bambu Lab X1 Carbon 0.4 nozzle",
            "profile": "0.20mm Standard @BBL X1C",
            "preset_reset_resilience_total_g": round(reset_res["total_weight_g"], 2),
            "m2": {
                "total_weight_g": round(m2_res["total_weight_g"], 2),
                "total_time_s": m2_res["total_time_s"],
                "plates": m2_res["plates"],
            },
            "control_4w15": old_summary["control_4w15"],
        }
        OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        base_mod.plot_verification(Path(m2_res["sliced_3mf"]), part_geos, summary, OUT_PNG)

    print(f"\nALL CHECKS PASSED!\n  3MF : {OUT_3MF}\n  PNG : {OUT_PNG}\n  JSON: {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
