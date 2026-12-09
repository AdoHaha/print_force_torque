"""Export, verify, and render a native MuJoCo model of the compact ground-seated nested sensor."""
import argparse
import itertools
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from layout import LOAD_LIMITS, WRENCH_LABELS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "cad" / "nested_2tier_compact"
V2_REVISED = ROOT / "cad" / "nested_2tier_revised"

LSTAR = 0.08
SCALE = np.array([LSTAR] * 3 + [1.] * 3)
GRAVITY = 9.80665
MASS = 2.4917330153589488
INERTIA = MASS * np.array([0.004, 0.004, 0.007])
ZETA = 0.45
DT = 25e-6
BOX = LOAD_LIMITS / SCALE
GRAV = np.array([0., 0., 0., 0., 0., -MASS * GRAVITY])
JOINTS = ("rx", "ry", "rz", "px", "py", "pz")
BRIDGES = tuple(f"T{tier}_{i}" for tier in (1, 2) for i in (1, 2, 3))


def fmt(a):
    return " ".join(f"{x:.17g}" for x in a)


def export_xml(path, study, stiffness, bridge, *, bare_base=False):
    z_flange = study["z_stack_mm"]["deck_z1"] / 1000.
    root = ET.Element("mujoco", model="TAL220 compact ground-seated nested sensor, fine mesh")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep=str(DT), gravity=fmt([0, 0, -GRAVITY]),
                  integrator="implicitfast")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", ambient=".44 .44 .44", diffuse=".72 .72 .72")
    ET.SubElement(visual, "global", offwidth="1100", offheight="850")
    assets = ET.SubElement(root, "asset")
    for part in ("base", "mid_plate", "deck"):
        ET.SubElement(assets, "mesh", name=part, file=f"{part}_asm.stl")
    ET.SubElement(assets, "mesh", name="tal220", file="../../results/viewer_mesh/tal220.obj")
    world = ET.SubElement(root, "worldbody")

    def geom(parent, name, mesh, pos, rgba, **kw):
        return ET.SubElement(parent, "geom", name=name, type="mesh", mesh=mesh,
                             pos=fmt(pos), rgba=rgba, contype="0", conaffinity="0", **kw)

    geom(world, "base_geom", "base", [0, 0, 0], ".30 .39 .51 1")
    if not bare_base:
        geom(world, "mid_geom", "mid_plate", [0, 0, 0], ".12 .59 .54 1")
        for ch in study["cells"]:
            is_t1 = ch["name"].startswith("T1")
            pos = np.asarray(ch["origin"]) / 1000.
            quat = Rotation.from_matrix(ch["R"]).as_quat()[[3, 0, 1, 2]]
            geom(world, ch["name"], "tal220", pos, ".96 .55 .18 1" if is_t1 else ".82 .86 .91 1",
                 quat=fmt(quat))

    deck = ET.SubElement(world, "body", name="deck", pos=fmt([0, 0, z_flange]))
    for kind, offset in (("slide", 3), ("hinge", 0)):
        for i, axis in enumerate(np.eye(3)):
            ET.SubElement(deck, "joint", name=JOINTS[offset + i], type=kind, axis=fmt(axis))
    ET.SubElement(deck, "inertial", pos="0 0 0", mass=str(MASS), diaginertia=fmt(INERTIA))
    if not bare_base:
        geom(deck, "deck_geom", "deck", [0, 0, -z_flange], ".22 .59 .79 1")

    tendons = ET.SubElement(root, "tendon")
    sensors = ET.SubElement(root, "sensor")

    def tendon(name, coef, **kw):
        node = ET.SubElement(tendons, "fixed", name=name, **kw)
        for joint, value in zip(JOINTS, coef):
            ET.SubElement(node, "joint", joint=joint, coef=f"{value:.17g}")

    sqrt_mass = np.sqrt(np.r_[INERTIA, [MASS] * 3]) / SCALE
    eigenvalues, vectors = np.linalg.eigh(stiffness / np.outer(sqrt_mass, sqrt_mass))
    if not np.all(eigenvalues > 0):
        raise ValueError("The flange stiffness must be positive definite")
    for i, omega2 in enumerate(eigenvalues):
        coef = vectors[:, i] * sqrt_mass * SCALE
        tendon(f"mode_{i + 1}", coef, stiffness=f"{omega2:.17g}",
               damping=f"{2 * ZETA * np.sqrt(omega2):.17g}", springlength="0 0")
    for name, row in zip(BRIDGES, bridge @ stiffness):
        tendon(f"length_{name}", row * SCALE)
        ET.SubElement(sensors, "tendonpos", name=f"bridge_{name}", tendon=f"length_{name}")
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="unicode")
    return np.sqrt(eigenvalues) / (2 * np.pi)


def joint_ids(model):
    return np.array([model.joint(name).qposadr[0] for name in JOINTS])


def audit_ground_seating(model, study):
    """Verify all three vertical Tier-2 beams sit flush at the Base ground plane (z = 0.00 mm)."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def world_vertices_mm(name):
        g = model.geom(name).id
        mesh = model.geom_dataid[g]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        local = model.mesh_vert[start:start + count]
        return 1000. * (data.geom_xpos[g] + local @ data.geom_xmat[g].reshape(3, 3).T)

    base_bottom = float(world_vertices_mm("base_geom")[:, 2].min())
    results = []
    for channel in (ch for ch in study["cells"] if ch["name"].startswith("T2")):
        end = float(world_vertices_mm(channel["name"])[:, 2].min())
        gap = end - base_bottom
        if abs(gap) > 1e-2:
            raise RuntimeError(f"{channel['name']} is off ground plane: gap={gap:.4f} mm")
        results.append({"channel": channel["name"], "ground_z_mm": round(base_bottom, 4),
                        "beam_end_z_mm": round(end, 4), "gap_mm": round(gap, 4)})
    return results


def wrenches():
    yield "tare", np.zeros(6)
    for k, name in enumerate(WRENCH_LABELS):
        for s in (-1, 1):
            yield f"{name} {s:+d}", np.eye(6)[k] * BOX[k] * s
    for signs in itertools.product((-1, 1), repeat=6):
        yield "corner " + "".join("+" if x > 0 else "-" for x in signs), BOX * signs


def verify(path, compliance, bridge, study):
    model = mujoco.MjModel.from_xml_path(str(path))
    ids = joint_ids(model)
    deck = model.body("deck").id
    results = {"ground_seats": audit_ground_seating(model, study)}
    for physical in (False, True):
        data = mujoco.MjData(model)
        checks = []
        for name, wrench in wrenches():
            if physical:
                data.xfrc_applied[deck] = np.r_[wrench[3:], wrench[:3] * LSTAR]
            else:
                data.qfrc_applied[ids] = SCALE * wrench
            duration = round(.24 / model.opt.timestep)
            mujoco.mj_step(model, data, nstep=duration)
            mujoco.mj_forward(model, data)
            x_expected = compliance @ (wrench + GRAV)
            x = data.qpos[ids] * SCALE
            actual = data.sensordata.copy()
            expected = bridge @ (wrench + GRAV)
            estimated = np.linalg.solve(bridge, actual - bridge @ GRAV)
            checks.append({
                "case": name,
                "wrench_N_Nm_moment_first": (wrench * SCALE).tolist(),
                "signal_error_inf_N": float(np.max(np.abs(actual - expected))),
                "wrench_error_norm_N_equivalent": float(np.linalg.norm(estimated - wrench)),
                "flange_position_error_um": float(1e6 * np.linalg.norm(x[3:] - x_expected[3:])),
                "flange_angle_error_urad": float(1e6 / LSTAR * np.linalg.norm(x[:3] - x_expected[:3])),
                "body_velocity_norm_scaled_m_s": float(np.linalg.norm(data.qvel[ids] * SCALE)),
            })
        key = "world_wrench" if physical else "rest_coordinate_effort"
        results[key] = checks
        mx = max(row["signal_error_inf_N"] for row in checks)
        limit = .25 if physical else 2e-5
        if mx > limit:
            raise RuntimeError(f"{key}: {mx:.4g} N bridge mismatch exceeds the {limit:g} N check")
        print(f"{path.name} {key} {len(checks)} equilibria, max bridge mismatch {mx:.5g} N", flush=True)
    return results


def render_views(path, study):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    assembly = mujoco.MjModel.from_xml_path(str(path))

    def render(ax, model, title, az, el, distance, target):
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = az, el, distance
        cam.lookat[:] = target
        with mujoco.Renderer(model, height=500, width=650) as renderer:
            renderer.update_scene(data, camera=cam)
            ax.imshow(renderer.render())
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_axis_off()

    t2 = [ch for ch in study["cells"] if ch["name"].startswith("T2")]
    ch0 = t2[0]
    px, py = np.array(ch0["origin"][:2]) / 1000.
    az0 = np.rad2deg(np.arctan2(py, px)) - 150.

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.6), constrained_layout=True)
    render(axes[0, 0], assembly, "Compact ground-seated sensor (Ø180 × 104.7 mm)", 42, -22, .32, [0, 0, .052])
    render(axes[0, 1], assembly, f"{ch0['name']} ground-flush on Base (z = 0.0 mm)", az0, -14, .090, [px, py, .016])
    render(axes[1, 0], assembly, "Top plan — 3-lobed Deck & open Tier-2 cable zones", 30, -88, .28, [0, 0, .052])
    render(axes[1, 1], assembly, "Base underside — flat ground plane, zero cable raceways", 35, 86, .28, [0, 0, .010])
    fig.savefig(OUT / "placement.png", dpi=150)
    plt.close(fig)

    # Side-by-side scale-matched comparison vs v2 revised!
    v2_xml = V2_REVISED / "assembly.xml"
    if v2_xml.exists():
        v2_model = mujoco.MjModel.from_xml_path(str(v2_xml))
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.8), constrained_layout=True)
        # Match exact camera distance & elevation!
        render(axes[0, 0], v2_model, "v2 Revised — Ø212 × 132.7 mm (789.6 m filament)", 42, -12, .37, [0, 0, .054])
        render(axes[0, 1], assembly, "Compact v3 — Ø180 × 104.7 mm (372.7 m filament, -53%)", 42, -12, .37, [0, 0, .054])
        render(axes[1, 0], v2_model, "v2 Revised — Top view (Ø212 solid Deck + windows)", 30, -88, .33, [0, 0, .054])
        render(axes[1, 1], assembly, "Compact v3 — Top view (Ø180 Mid + Ø142 3-lobed Deck)", 30, -88, .33, [0, 0, .054])
        fig.savefig(OUT / "comparison_v2_vs_compact.png", dpi=150)
        plt.close(fig)


def record_trace(path, compliance, bridge, *, render_video=False):
    import csv
    import subprocess
    from tempfile import TemporaryDirectory
    from PIL import Image

    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    ids = joint_ids(model)
    deck = model.body("deck").id
    phases = [
        ("gravity tare", np.zeros(6)),
        ("+40 N Fx", np.array([0., 0., 0., 40., 0., 0.])),
        ("+5 Nm Mz", np.array([0., 0., 5. / LSTAR, 0., 0., 0.])),
        ("full corner", BOX),
        ("reversed corner", -BOX),
    ]
    phase_s = 0.08
    steps_per_phase = round(phase_s / model.opt.timestep)
    stride = 20
    rows = []
    frames = []
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 42, -22, .32
    cam.lookat[:] = [0, 0, .052]

    renderer = mujoco.Renderer(model, height=480, width=640) if render_video else None
    try:
        for label, wrench in phases:
            data.xfrc_applied[deck] = np.r_[wrench[3:], wrench[:3] * LSTAR]
            for step in range(steps_per_phase):
                mujoco.mj_step(model, data)
                if step % stride == 0:
                    t = float(data.time)
                    est = np.linalg.solve(bridge, data.sensordata - bridge @ GRAV) * SCALE
                    rows.append([t, label, *est.tolist(), *data.sensordata.tolist()])
                if render_video and step % 40 == 0:
                    q_save = data.qpos.copy()
                    data.qpos[ids] = q_save[ids] * 30.0
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera=cam)
                    frames.append(renderer.render().copy())
                    data.qpos[:] = q_save
                    mujoco.mj_forward(model, data)
    finally:
        if renderer is not None:
            renderer.close()

    with open(OUT / "mujoco_trace.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "phase", *WRENCH_LABELS, *[f"bridge_{b}" for b in BRIDGES]])
        w.writerows(rows)

    if render_video and frames:
        with TemporaryDirectory(prefix="mj-compact-") as d:
            for i, img in enumerate(frames):
                Image.fromarray(img).save(Path(d) / f"f_{i:04d}.png")
            subprocess.run([
                "ffmpeg", "-y", "-framerate", "24", "-i", f"{d}/f_%04d.png",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                str(OUT / "fixture-replay.mp4"),
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--level", default="fine", choices=("coarse", "medium", "fine"))
    args = parser.parse_args()

    study = json.loads((OUT / "study.json").read_text())
    conv_path = OUT / "fem_convergence.json"
    if conv_path.exists():
        conv = json.loads(conv_path.read_text())
        src = conv[args.level]
        source_label = f"fem_convergence.json:{args.level}"
    else:
        src = study["cases"]
        source_label = "study.json:medium"

    summary = {"source": source_label, "materials": {}}
    for mat, key, fname in (("PLA", "PLA_2p45_rim", "assembly.xml"),
                            ("PETG", "PETG_1p11_rim", "assembly_petg.xml")):
        case = src[key]
        K = np.array(case["K_flange"])
        S = np.array(case["S_flange"])
        H = np.array(case["H_central"])
        xml_path = OUT / fname
        freqs = export_xml(xml_path, study, K, H)
        checks = verify(xml_path, S, H, study)
        summary["materials"][mat] = {
            "xml": fname,
            "modal_frequencies_Hz": [round(float(x), 2) for x in freqs],
            "max_rest_bridge_err_N": max(r["signal_error_inf_N"] for r in checks["rest_coordinate_effort"]),
            "max_world_bridge_err_N": max(r["signal_error_inf_N"] for r in checks["world_wrench"]),
            "max_world_wrench_err_N_eq": max(r["wrench_error_norm_N_equivalent"] for r in checks["world_wrench"]),
            "ground_seats": checks["ground_seats"],
        }
        if mat == "PLA":
            record_trace(xml_path, S, H, render_video=args.render)
            if args.render:
                render_views(xml_path, study)

    (OUT / "mujoco_checks.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("MuJoCo summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
