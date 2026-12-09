#!/usr/bin/env python3
"""Long-duration static creep & stability logger for the M2 6-axis F/T sensor.

Reads the 86 Hz ESP32-HX711 USB serial stream directly (no browser needed),
records every raw sample plus 1 Hz decimated summaries and calibrated wrenches
(using the frozen a3 6x6 matrix by default), and flushes continuously to disk
so multi-hour / overnight runs survive interruptions cleanly.

Recommended bench sequence:
  1. Close the webapp serial connection (so /dev/ttyUSB0 is free).
  2. Run:
       python3 scripts/log_creep.py --mass-g 1367.1
  3. Leave the sensor UNLOADED for the first 15 s (auto-baseline tare).
  4. Place the deadweight smoothly on C0 (every loading-transient frame is logged).
  5. Leave untouched for 30 min – overnight.
  6. Before pressing Ctrl+C, lift the weight off and wait ~60 s unloaded so
     the recovery / zero-return tail is captured too, then press Ctrl+C.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import serial


DEFAULT_PORT = "/dev/ttyUSB0"
DEFAULT_BAUD = 460800
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CAL = str(ROOT / "bench/data/m2_spider_a3/m2_spider_a3_frozen.json")
DEFAULT_OUT_ROOT = str(ROOT / "bench/recordings")
CH_NAMES = ["T1_1", "T1_2", "T1_3", "T2_1", "T2_2", "T2_3"]
AX_NAMES = ["Mx_Nm", "My_Nm", "Mz_Nm", "Fx_N", "Fy_N", "Fz_N"]


def load_cal_matrix(path: str) -> np.ndarray | None:
    if not path or not os.path.exists(path):
        return None
    with open(path) as f:
        d = json.load(f)
    sol = d.get("solution")
    if sol and "matrix" in sol:
        return np.array(sol["matrix"], dtype=float)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-hour creep logger for ESP32-HX711.")
    ap.add_argument("--port", default=DEFAULT_PORT, help="Serial device (default: /dev/ttyUSB0)")
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="Baud rate (default: 460800)")
    ap.add_argument("--cal", default=DEFAULT_CAL, help="Frozen calibration JSON for live wrench readout")
    ap.add_argument("--mass-g", type=float, default=1367.1, help="Applied deadweight mass in grams (for metadata)")
    ap.add_argument("--baseline-s", type=float, default=15.0, help="Initial unloaded baseline window in seconds")
    ap.add_argument("--out-root", default=DEFAULT_OUT_ROOT, help="Directory for creep_<timestamp> folder")
    ap.add_argument("--note", default="", help="Optional bench note stored in metadata.json")
    args = ap.parse_args()

    C_cal = load_cal_matrix(args.cal)
    ts_tag = dt.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    out_dir = Path(args.out_root) / f"creep_{ts_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = out_dir / "creep_raw.csv"
    sec_path = out_dir / "creep_1hz.csv"
    ev_path = out_dir / "creep_events.log"
    meta_path = out_dir / "metadata.json"

    meta = {
        "started_local": dt.datetime.now().isoformat(),
        "port": args.port,
        "baud": args.baud,
        "calibration_json": args.cal if C_cal is not None else None,
        "mass_g": args.mass_g,
        "expected_Fz_N": round(-(args.mass_g / 1000.0) * 9.80665, 5),
        "baseline_s": args.baseline_s,
        "note": args.note,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(f"Output directory : {out_dir}")
    print(f"Deadweight mass  : {args.mass_g:.1f} g (expected Fz = {meta['expected_Fz_N']:.3f} N)")
    print(f"Calibration      : {args.cal if C_cal is not None else 'NONE (raw counts only)'}")
    print(f"Opening {args.port} @ {args.baud} baud...")

    stop_flag = False

    def handle_sig(signum, _frame):
        nonlocal stop_flag
        stop_flag = True
        print("\nStopping cleanly (flushing files)...", flush=True)

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    ser = serial.Serial(args.port, args.baud, timeout=1.0)
    # Discard partial first line
    ser.reset_input_buffer()
    ser.readline()

    t0 = time.monotonic()
    baseline_buf: list[list[int]] = []
    zero: np.ndarray | None = None
    baseline_done = False

    bin_start = t0
    bin_counts: list[list[int]] = []
    bin_read_us: list[int] = []

    prev_seq: int | None = None
    total_frames = 0
    total_neg1 = 0
    total_gaps = 0
    total_faults = 0
    last_status_t = t0

    print(f"\n>>> KEEP UNLOADED for {args.baseline_s:.0f} s to record baseline zero...", flush=True)

    with (
        open(raw_path, "w", newline="") as f_raw,
        open(sec_path, "w", newline="") as f_sec,
        open(ev_path, "w") as f_ev,
    ):
        w_raw = csv.writer(f_raw)
        w_sec = csv.writer(f_sec)
        w_raw.writerow(["iso_time", "elapsed_s", "seq", "t_us", "read_us", *CH_NAMES])
        w_sec.writerow(
            [
                "iso_time",
                "elapsed_s",
                "n_frames",
                "read_us_med",
                *[f"{c}_mean" for c in CH_NAMES],
                *[f"{c}_sd" for c in CH_NAMES],
                *AX_NAMES,
            ]
        )

        try:
            while not stop_flag:
                line_bytes = ser.readline()
                if not line_bytes:
                    continue
                now_mono = time.monotonic()
                elapsed = now_mono - t0
                iso = dt.datetime.now().isoformat(timespec="milliseconds")
                line = line_bytes.decode("ascii", errors="replace").strip()
                if not line:
                    continue
                if line.startswith("#"):
                    if "bridge_polarity" not in line:
                        total_faults += 1
                        f_ev.write(f"{iso} {elapsed:.3f}s {line}\n")
                        f_ev.flush()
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
                    gap = (seq - prev_seq - 1) & 0xFFFFFFFF
                    if gap < 1_000_000:
                        total_gaps += gap
                        f_ev.write(f"{iso} {elapsed:.3f}s seq_gap={gap} ({prev_seq}->{seq})\n")
                        f_ev.flush()
                prev_seq = seq

                total_frames += 1
                neg1_here = sum(1 for c in counts if c == -1)
                if neg1_here:
                    total_neg1 += neg1_here
                    f_ev.write(f"{iso} {elapsed:.3f}s raw_neg1 seq={seq} counts={counts}\n")
                    f_ev.flush()

                w_raw.writerow([iso, f"{elapsed:.4f}", seq, t_us, read_us, *counts])

                if not baseline_done:
                    baseline_buf.append(counts)
                    if elapsed >= args.baseline_s and len(baseline_buf) >= 20:
                        arr = np.array(baseline_buf, dtype=float)
                        zero = arr.mean(axis=0)
                        z_sd = arr.std(axis=0)
                        baseline_done = True
                        meta["zero_mean"] = zero.tolist()
                        meta["zero_sd"] = z_sd.tolist()
                        meta["zero_frames"] = len(baseline_buf)
                        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
                        print(
                            f"\n>>> BASELINE LOCKED ({len(baseline_buf)} frames, mean SD={z_sd.mean():.1f} cnt, "
                            f"neg1={total_neg1}, gaps={total_gaps})",
                            flush=True,
                        )
                        print(
                            ">>> PLACE DEADWEIGHT ON C0 NOW! Logging continuously until Ctrl+C.\n"
                            "    (Before stopping tomorrow, lift weight off and wait ~60 s unloaded!)\n",
                            flush=True,
                        )

                bin_counts.append(counts)
                bin_read_us.append(read_us)

                if now_mono - bin_start >= 1.0 and bin_counts:
                    arr = np.array(bin_counts, dtype=float)
                    mu = arr.mean(axis=0)
                    sd = arr.std(axis=0)
                    ru_med = float(np.median(bin_read_us))
                    if C_cal is not None and zero is not None:
                        w = C_cal @ (mu - zero)
                    else:
                        w = np.zeros(6)
                    w_sec.writerow(
                        [
                            iso,
                            f"{elapsed:.3f}",
                            len(bin_counts),
                            f"{ru_med:.1f}",
                            *[f"{v:.2f}" for v in mu],
                            *[f"{v:.2f}" for v in sd],
                            *[f"{v:.5f}" for v in w],
                        ]
                    )
                    f_raw.flush()
                    f_sec.flush()
                    bin_counts.clear()
                    bin_read_us.clear()
                    bin_start = now_mono

                    if now_mono - last_status_t >= 10.0:
                        hrs, rem = divmod(int(elapsed), 3600)
                        mins, secs = divmod(rem, 60)
                        print(
                            f"[{hrs:02d}:{mins:02d}:{secs:02d}] frames={total_frames:7d} "
                            f"Fz={w[5]:+7.3f} N  Fx={w[3]:+6.3f} Fy={w[4]:+6.3f}  "
                            f"M=({w[0]:+.4f},{w[1]:+.4f},{w[2]:+.4f}) N·m | "
                            f"neg1={total_neg1} gaps={total_gaps} faults={total_faults}",
                            flush=True,
                        )
                        last_status_t = now_mono
        finally:
            ser.close()
            meta["ended_local"] = dt.datetime.now().isoformat()
            meta["elapsed_s"] = round(time.monotonic() - t0, 2)
            meta["total_frames"] = total_frames
            meta["total_neg1"] = total_neg1
            meta["total_gaps"] = total_gaps
            meta["total_faults"] = total_faults
            meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(
        f"\nSaved {total_frames} frames ({meta['elapsed_s']:.1f} s) to {out_dir}\n"
        f"  neg1={total_neg1}, gaps={total_gaps}, faults={total_faults}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
