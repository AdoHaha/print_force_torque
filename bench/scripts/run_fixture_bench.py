#!/usr/bin/env python3
"""Guided zero-typing bench runner for the 3D-printed deadweight centering fixture.

Connects directly to /dev/ttyUSB0 (460800 baud), guides you step-by-step through
every placement (no manual typing of wrenches!), captures 3 s of 86 Hz raw data
per step on ENTER, verifies 0 ADC glitches, shows live calibrated feedback using
the frozen a3 matrix and Route-1 M2 FEM, and saves a webapp-compatible JSON plus
raw CSV into results/recordings/fixture_bench_<timestamp>/.

Remember to disconnect the browser webapp tab before running so /dev/ttyUSB0 is free.

Usage:
  python3 scripts/run_fixture_bench.py
  python3 scripts/run_fixture_bench.py --mass-g 486.1 --capture-s 3.0
  python3 scripts/run_fixture_bench.py --skip-c0
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import serial
    import termios
except ImportError:
    serial = None
    termios = None


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PORT = "/dev/ttyUSB0"
DEFAULT_BAUD = 460800
DEFAULT_A3 = ROOT / "bench/data/m2_spider_a3/m2_spider_a3_frozen.json"
DEFAULT_M2_MODEL = ROOT / "simulation/data/m2_midpoint_model.json"
DEFAULT_OUT_ROOT = ROOT / "bench/recordings"

G_STD = 9.80665
R_ARM_M = 0.06800  # Exact R_CoM = 68.00 mm in arm_dw_cradle
L_STAR = 0.08
S_SCALE = np.array([1.0 / L_STAR, 1.0 / L_STAR, 1.0 / L_STAR, 1.0, 1.0, 1.0])
CH_NAMES = ["T1_1", "T1_2", "T1_3", "T2_1", "T2_2", "T2_3"]
AX_NAMES = ["Mx", "My", "Mz", "Fx", "Fy", "Fz"]
K_DW_DEFAULT = 22818.5


def build_protocol(mass_g: float, skip_c0: bool = False, include_reps: bool = True) -> list[dict[str, Any]]:
    """Build exact zero-typo step list for two identical weights of mass_g each."""
    m1 = mass_g / 1000.0
    f1 = -m1 * G_STD
    m1_arm = m1 * G_STD * R_ARM_M

    def step(
        sid: str,
        group: str,
        is_local_zero: bool,
        instruction: str,
        n_weights: int,
        arm: str,
    ) -> dict[str, Any]:
        fz = round(n_weights * f1, 6)
        mx = my = 0.0
        if arm == "+X":
            my = round(+n_weights * m1_arm, 6)
        elif arm == "-X":
            my = round(-n_weights * m1_arm, 6)
        elif arm == "+Y":
            mx = round(-n_weights * m1_arm, 6)
        elif arm == "-Y":
            mx = round(+n_weights * m1_arm, 6)
        return {
            "id": sid,
            "group": group,
            "arm": arm,
            "n_weights": n_weights,
            "mass_g": round(n_weights * mass_g, 2),
            "is_local_zero": is_local_zero,
            "wrench": [mx, my, 0.0, 0.0, 0.0, fz],
            "instruction": instruction,
        }

    steps: list[dict[str, Any]] = []
    if not skip_c0:
        steps += [
            step("C0_0_up",    "C0_loop", True,  f"Seat EMPTY center_dw_cradle on C0 (0, 0) [baseline zero]", 0, "C0"),
            step("C0_1w_up",   "C0_loop", False, f"Place 1 weight ({mass_g:.1f} g) in center_dw_cradle on C0", 1, "C0"),
            step("C0_2w_peak", "C0_loop", False, f"Stack 2nd weight ({2*mass_g:.1f} g total) on C0", 2, "C0"),
            step("C0_1w_dn",   "C0_loop", False, f"Remove top weight (leave 1 weight = {mass_g:.1f} g) on C0", 1, "C0"),
            step("C0_0_dn",    "C0_loop", False, f"Remove last weight (EMPTY center_dw_cradle on C0)", 0, "C0"),
        ]

    # Step 2: +X Arm 5-step offset loop
    steps += [
        step("pX_0_up",    "pX_loop", True,  f"Remove C0 cradle. Slip EMPTY arm_dw_cradle onto Arm 1 (+X)", 0, "+X"),
        step("pX_1w_up",   "pX_loop", False, f"Place 1 weight ({mass_g:.1f} g) in arm_dw_cradle on Arm 1 (+X)", 1, "+X"),
        step("pX_2w_peak", "pX_loop", False, f"Stack 2nd weight ({2*mass_g:.1f} g total) on Arm 1 (+X)", 2, "+X"),
        step("pX_1w_dn",   "pX_loop", False, f"Remove top weight (leave 1 weight = {mass_g:.1f} g) on Arm 1 (+X)", 1, "+X"),
        step("pX_0_dn",    "pX_loop", False, f"Remove last weight (EMPTY arm_dw_cradle on Arm 1 +X)", 0, "+X"),
    ]
    if include_reps:
        steps += [
            step("pX_2w_rep1", "pX_rep", False, f"[Repeatability 1/3] Place 2 weights ({2*mass_g:.1f} g) on Arm 1 (+X)", 2, "+X"),
            step("pX_2w_rep2", "pX_rep", False, f"[Repeatability 2/3] Lift both weights off, then re-seat 2 weights on Arm 1 (+X)", 2, "+X"),
            step("pX_2w_rep3", "pX_rep", False, f"[Repeatability 3/3] Lift both weights off, then re-seat 2 weights on Arm 1 (+X)", 2, "+X"),
        ]

    # Steps 3-5: -X, +Y, -Y arms
    for arm_code, arm_name, grp in [
        ("-X", "Arm 3 (−X)", "mX_hold"),
        ("+Y", "Arm 2 (+Y)", "pY_hold"),
        ("-Y", "Arm 4 (−Y)", "mY_hold"),
    ]:
        prefix = arm_code.replace("+", "p").replace("-", "m")
        steps += [
            step(f"{prefix}_0",  grp, True,  f"Move EMPTY arm_dw_cradle onto {arm_name} (local empty zero)", 0, arm_code),
            step(f"{prefix}_1w", grp, False, f"Place 1 weight ({mass_g:.1f} g) on {arm_name}", 1, arm_code),
            step(f"{prefix}_2w", grp, False, f"Stack 2nd weight ({2*mass_g:.1f} g total) on {arm_name}", 2, arm_code),
        ]
    return steps


class SerialReader:
    def __init__(self, port: str, baud: int, dry_run: bool = False):
        self.port = port
        self.baud = baud
        self.dry_run = dry_run
        self.ser = None
        self.seq = 0
        if not dry_run:
            self.connect()

    def connect(self) -> None:
        if serial is None:
            raise RuntimeError("pyserial is not installed in this Python environment.")
        self.close()
        self.ser = serial.Serial(self.port, self.baud, timeout=1.0)
        self.ser.reset_input_buffer()
        self.ser.readline()

    def reconnect_interactive(self, err: Exception) -> None:
        print(f"\n  [USB ERROR: {err}]")
        self.close()
        while True:
            cand = sorted(Path("/dev").glob("ttyUSB*")) + sorted(Path("/dev").glob("ttyACM*"))
            cand_str = ", ".join(str(p) for p in cand) if cand else "none found"
            ans = input(f"  Check/replug USB cable (detected: {cand_str}). Press [ENTER] to reconnect (or type port / 'q' to save & quit): ").strip()
            if ans.lower() == "q":
                raise KeyboardInterrupt("User quit during reconnect")
            if ans.startswith("/dev/"):
                self.port = ans
            elif not Path(self.port).exists() and cand:
                self.port = str(cand[0])
            try:
                self.connect()
                time.sleep(0.3)
                print(f"  Reconnected cleanly on {self.port}!")
                return
            except Exception as e2:
                print(f"  Still cannot open {self.port}: {e2}")

    def close(self) -> None:
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None

    def capture_window(self, duration_s: float, synth_counts: np.ndarray | None = None) -> tuple[np.ndarray, list[list[Any]], dict[str, int]]:
        if self.dry_run:
            n = max(20, int(round(duration_s * 86.0)))
            rng = np.random.default_rng(42 + self.seq)
            base = np.zeros(6) if synth_counts is None else synth_counts
            arr = base[None, :] + rng.normal(0.0, 90.0, size=(n, 6))
            raw_rows = []
            for k in range(n):
                self.seq += 1
                raw_rows.append([self.seq, self.seq * 11625, 64, *[int(round(v)) for v in arr[k]]])
            return arr, raw_rows, {"neg1": 0, "gaps": 0}

        while True:
            try:
                if self.ser is None:
                    self.connect()
                assert self.ser is not None
                self.ser.reset_input_buffer()
                # Drain any stale frames sitting in the USB-UART chip's hardware FIFO
                t_drain = time.monotonic()
                while time.monotonic() - t_drain < 0.25:
                    self.ser.readline()
                t0 = time.monotonic()
                frames = []
                raw_rows = []
                prev_seq = None
                neg1 = 0
                gaps = 0
                while time.monotonic() - t0 < duration_s:
                    raw = self.ser.readline()
                    if not raw:
                        continue
                    line = raw.decode("ascii", errors="replace").strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split(",")
                    if len(parts) != 9:
                        continue
                    try:
                        seq = int(parts[0])
                        t_us = int(parts[1])
                        read_us = int(parts[2])
                        counts = [int(p) for p in parts[3:9]]
                    except ValueError:
                        continue
                    if prev_seq is not None and seq != prev_seq + 1:
                        g = (seq - prev_seq - 1) & 0xFFFFFFFF
                        if g < 100_000:
                            gaps += g
                    prev_seq = seq
                    neg1 += sum(1 for c in counts if c == -1)
                    frames.append(counts)
                    raw_rows.append([seq, t_us, read_us, *counts])
                if len(frames) < 10:
                    raise RuntimeError(f"Only received {len(frames)} frames in {duration_s:.1f} s.")
                return np.array(frames, dtype=float), raw_rows, {"neg1": neg1, "gaps": gaps}
            except Exception as err:
                self.reconnect_interactive(err)
                print(f"  Re-capturing {duration_s:.1f} s...", end="", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-typing guided deadweight fixture bench runner.")
    ap.add_argument("--port", default=DEFAULT_PORT)
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    ap.add_argument("--mass-g", type=float, default=486.1, help="Mass of ONE weight in grams (default: 486.1)")
    ap.add_argument("--capture-s", type=float, default=3.0, help="Capture duration per step in seconds (default: 3.0)")
    ap.add_argument("--skip-c0", action="store_true", help="Skip Step 1 (C0 loop) and start directly at +X arm")
    ap.add_argument("--no-reps", action="store_true", help="Skip the 3x +X repeatability re-seating steps")
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--dry-run", action="store_true", help="Run non-interactively with synthetic counts for self-test")
    args = ap.parse_args()

    with open(DEFAULT_A3) as f:
        C_a3 = np.array(json.load(f)["solution"]["matrix"], dtype=float)
    with open(DEFAULT_M2_MODEL) as f:
        H_m2 = np.array(json.load(f)["models"]["pla_m2_mid"]["H"], dtype=float)
    C_m2_SI = np.diag([L_STAR] * 3 + [1.0] * 3) @ np.linalg.inv(H_m2)

    steps = build_protocol(args.mass_g, skip_c0=args.skip_c0, include_reps=not args.no_reps)
    ts_tag = dt.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    out_dir = Path(args.out_root) / f"fixture_bench_{ts_tag}"
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    print("======================================================================")
    print("  M2 DEADWEIGHT FIXTURE — ZERO-TYPING GUIDED BENCH RUNNER")
    print("======================================================================")
    print(f"  Weight unit   : {args.mass_g:.1f} g (1w = {-args.mass_g/1000*G_STD:.3f} N, 2w = {-2*args.mass_g/1000*G_STD:.3f} N)")
    print(f"  Arm lever R   : {R_ARM_M*1000:.2f} mm (1w = ±{args.mass_g/1000*G_STD*R_ARM_M:.3f} N·m, 2w = ±{2*args.mass_g/1000*G_STD*R_ARM_M:.3f} N·m)")
    print(f"  Total steps   : {len(steps)}  ({args.capture_s:.1f} s capture each)")
    print(f"  Output folder : {out_dir if not args.dry_run else '[DRY-RUN, no files written]'}")
    print("  Controls      : [ENTER]=capture  |  r=redo previous  |  s=skip  |  q=save & quit")
    print("======================================================================\n")

    reader = SerialReader(args.port, args.baud, dry_run=args.dry_run)
    session_zero: dict[str, Any] | None = None
    local_zero: np.ndarray | None = None
    recorded: list[dict[str, Any]] = []
    all_raw_rows: list[list[Any]] = []

    def save_checkpoint() -> None:
        if args.dry_run or session_zero is None:
            return
        payload = {
            "version": 1,
            "source": "hardware",
            "channels": CH_NAMES,
            "axes": AX_NAMES,
            "units": ["N·m", "N·m", "N·m", "N", "N", "N"],
            "firmwarePolarity": 0,
            "datum": "Unloaded flange center",
            "protocol": {
                "type": "deadweight_centering_fixture",
                "weight_unit_g": args.mass_g,
                "arm_r_com_mm": R_ARM_M * 1000.0,
                "g_m_s2": G_STD,
                "created_local": dt.datetime.now().isoformat(),
            },
            "session": {
                "zero": session_zero,
                "trials": recorded,
                "fitted": False,
                "lastSpiderCapture": None,
            },
            "solution": None,
        }
        (out_dir / "fixture_bench.json").write_text(json.dumps(payload, indent=2) + "\n")
        with open(out_dir / "fixture_bench_raw.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step_id", "seq", "t_us", "read_us", *CH_NAMES])
            w.writerows(all_raw_rows)

    try:
        idx = 0
        while idx < len(steps):
            st = steps[idx]
            wt = np.array(st["wrench"], dtype=float)
            print(f"\n[{idx+1}/{len(steps)}] {st['id']}  ({st['group']})")
            print(f"  >>> {st['instruction']}")
            print(f"      Target wrench: M=({wt[0]:+.3f}, {wt[1]:+.3f}, {wt[2]:+.3f}) N·m | F=({wt[3]:+.2f}, {wt[4]:+.2f}, {wt[5]:+.2f}) N")

            if args.dry_run:
                cmd = ""
            else:
                cmd = input("  Wait ~3 s to settle, then press [ENTER] to capture (r/s/q): ").strip().lower()

            if cmd == "q":
                print("  Stopping early and saving captured steps...")
                break
            if cmd == "s":
                print("  Skipped.")
                idx += 1
                continue
            if cmd == "r":
                if idx > 0 and recorded:
                    popped = recorded.pop()
                    all_raw_rows = [r for r in all_raw_rows if r[0] != popped["label"]]
                    save_checkpoint()
                    idx -= 1
                    print(f"  Removed previous step '{popped['label']}' — redoing it now.")
                else:
                    print("  Nothing to redo yet.")
                continue

            # Synthetic counts for --dry-run check
            synth = None
            if args.dry_run:
                synth = -(H_m2 @ (wt * S_SCALE)) * K_DW_DEFAULT

            print(f"  Capturing {args.capture_s:.1f} s...", end="", flush=True)
            arr, raw_rows, stats = reader.capture_window(args.capture_s, synth_counts=synth)
            mu = arr.mean(axis=0)
            sd = arr.std(axis=0)
            print(f" done ({len(arr)} frames, mean SD={sd.mean():.1f} cnt, neg1={stats['neg1']}, gaps={stats['gaps']})")

            if stats["neg1"] > 0 or stats["gaps"] > 0:
                print("  WARNING: glitch/gap detected in this window — type 'r' on the next prompt to redo!")

            if session_zero is None:
                session_zero = {"mean": mu.tolist(), "sd": sd.tolist(), "samples": int(len(arr))}
                local_zero = mu.copy()
                print("  [Locked session zero]")
            elif st["is_local_zero"]:
                local_zero = mu.copy()
                sh = C_a3 @ (local_zero - np.array(session_zero["mean"]))
                print(f"  [Locked local empty-cradle zero for {st['arm']}; delta vs session zero: Fz={sh[5]:+.3f} N, M=({sh[0]:+.4f},{sh[1]:+.4f}) N·m]")

            assert local_zero is not None
            dx_loc = mu - local_zero
            wp_a3 = C_a3 @ dx_loc
            wp_r1 = C_m2_SI @ (-dx_loc / K_DW_DEFAULT)
            nt = float(np.linalg.norm(wt * S_SCALE))
            if nt > 0.1:
                ea3 = float(np.linalg.norm((wp_a3 - wt) * S_SCALE) / nt * 100.0)
                er1 = float(np.linalg.norm((wp_r1 - wt) * S_SCALE) / nt * 100.0)
                print(f"  Live a3 : M=({wp_a3[0]:+.3f},{wp_a3[1]:+.3f},{wp_a3[2]:+.3f}) F=({wp_a3[3]:+.2f},{wp_a3[4]:+.2f},{wp_a3[5]:+.2f})  [6ax={ea3:5.2f}%]")
                print(f"  Live R1 : M=({wp_r1[0]:+.3f},{wp_r1[1]:+.3f},{wp_r1[2]:+.3f}) F=({wp_r1[3]:+.2f},{wp_r1[4]:+.2f},{wp_r1[5]:+.2f})  [6ax={er1:5.2f}%]")
            else:
                print(f"  Zero chk: a3 F=({wp_a3[3]:+.3f},{wp_a3[4]:+.3f},{wp_a3[5]:+.3f}) N  M=({wp_a3[0]:+.4f},{wp_a3[1]:+.4f},{wp_a3[2]:+.4f}) N·m")

            recorded.append({
                "label": st["id"],
                "role": "check",
                "wrench": st["wrench"],
                "capture": {"mean": mu.tolist(), "sd": sd.tolist(), "samples": int(len(arr))},
                "fixture": {
                    "group": st["group"],
                    "arm": st["arm"],
                    "n_weights": st["n_weights"],
                    "mass_g": st["mass_g"],
                    "is_local_zero": st["is_local_zero"],
                    "r_com_mm": 0.0 if st["arm"] == "C0" else R_ARM_M * 1000.0,
                    "neg1": stats["neg1"],
                    "gaps": stats["gaps"],
                },
            })
            for r in raw_rows:
                all_raw_rows.append([st["id"], *r])
            save_checkpoint()
            idx += 1
    except KeyboardInterrupt:
        print("\n  Interrupted — saving all captured steps so far...")
    finally:
        save_checkpoint()
        reader.close()

    if not recorded or session_zero is None:
        print("No steps captured.")
        return 0

    # Summary scorecard across all loaded trials (using local empty-cradle zero per arm)
    cur_z = np.array(session_zero["mean"], dtype=float)
    Wt_l, Wa3_l, Wr1_l = [], [], []
    for rec in recorded:
        mu = np.array(rec["capture"]["mean"], dtype=float)
        if rec["fixture"]["is_local_zero"]:
            cur_z = mu
            continue
        wt = np.array(rec["wrench"], dtype=float)
        if np.linalg.norm(wt * S_SCALE) < 0.1:
            continue
        dx = mu - cur_z
        Wt_l.append(wt)
        Wa3_l.append(C_a3 @ dx)
        Wr1_l.append(C_m2_SI @ (-dx / K_DW_DEFAULT))

    print("\n======================================================================")
    print(f"  BENCH RUN COMPLETE: {len(recorded)} steps captured ({len(Wt_l)} loaded)")
    if Wt_l:
        Wt_a, Wa3_a, Wr1_a = np.array(Wt_l), np.array(Wa3_l), np.array(Wr1_l)
        for name, Wp in [("Frozen a3 (6x6)", Wa3_a), ("Route-1 M2 FEM", Wr1_a)]:
            rel = float(np.sqrt(np.mean(np.sum(((Wp - Wt_a) * S_SCALE) ** 2, axis=1))) / np.sqrt(np.mean(np.sum((Wt_a * S_SCALE) ** 2, axis=1))) * 100.0)
            ax = np.sqrt(np.mean((Wp - Wt_a) ** 2, axis=0))
            print(f"  {name:18s}: 6-axis RMS = {rel:5.2f}% | M=({ax[0]:.4f},{ax[1]:.4f},{ax[2]:.4f}) N·m | F=({ax[3]:.3f},{ax[4]:.3f},{ax[5]:.3f}) N")
    print("======================================================================")

    if not args.dry_run:
        payload = {
            "version": 1,
            "source": "hardware",
            "channels": CH_NAMES,
            "axes": AX_NAMES,
            "units": ["N·m", "N·m", "N·m", "N", "N", "N"],
            "firmwarePolarity": 0,
            "datum": "Unloaded flange center",
            "protocol": {
                "type": "deadweight_centering_fixture",
                "weight_unit_g": args.mass_g,
                "arm_r_com_mm": R_ARM_M * 1000.0,
                "g_m_s2": G_STD,
                "created_local": dt.datetime.now().isoformat(),
            },
            "session": {
                "zero": session_zero,
                "trials": recorded,
                "fitted": False,
                "lastSpiderCapture": None,
            },
            "solution": None,
        }
        json_path = out_dir / "fixture_bench.json"
        csv_path = out_dir / "fixture_bench_raw.csv"
        json_path.write_text(json.dumps(payload, indent=2) + "\n")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step_id", "seq", "t_us", "read_us", *CH_NAMES])
            w.writerows(all_raw_rows)
        print(f"  Saved JSON: {json_path}")
        print(f"  Saved CSV : {csv_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
