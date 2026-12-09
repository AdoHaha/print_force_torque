# Print Force–Torque (`print_force_torque`)

**A 3D-Printable, Open-Hardware Six-Axis Force–Torque Sensor Using Commercial Bending-Beam Load Cells**

![Assembled M2 six-axis F/T sensor with Dimple Calibration Spider and ESP32/HX711 DAQ](docs/images/m2_hardware_setup.jpg)

A compact ($\varnothing 180 \times 104.7\,\mathrm{mm}$), support-free 3D-printable six-axis force–torque (F/T) sensor built from **three flat FFF/FDM PLA plates**, **six commodity 10 kg aluminum parallel-beam load cells** ($80 \times 12.7 \times 12.7\,\mathrm{mm}$, TAL220 / YZC-131 footprint), metric socket-cap fasteners, six `XFW-HX711` 24-bit ADC boards, and an ESP32 microcontroller.

A serial **3+3 load-path architecture** routes $(F_z, M_x, M_y)$ through three upper horizontal load cells and $(F_x, F_y, M_z)$ through three inverted lower vertical load cells suspended on **monolithic 3D-printed PLA parallel leaf flexures**—providing frictionless radial release without CNC machining, spherical bearings, or manual strain-gauge bonding.

---

## Key Bench & Simulation Performance (`M2` Recommended Build)

| Parameter | Modeled (`M2` 430k-tet FEM) | Fabricated `M2` Bench Measurement |
|---|---|---|
| Envelope & Mass | $\varnothing 180 \times 104.7\,\mathrm{mm}$; `609.5 g` sliced PLA (`12.18 h`) | $\varnothing 180 \times 104.7\,\mathrm{mm}$; `734 g` assembled w/ Dimple Spider |
| Observability / Conditioning | $\sigma_{\min}(H) = 0.5794$, $\kappa_2(H) = 1.58$ | Full rank 6; calibrated $\kappa_2(D_s^{-1} C_{\mathrm{fit}}) = 1.48$ |
| DAQ Reliability (`3.3 V` ESP32) | 80 SPS (`~86 Hz`), TLC-verified deadline gate | **`5,200,788` frames (`16.79 h`) @ `86.024 Hz`, `0` glitches, `0` gaps** |
| Unloaded Noise (per-frame SD) | `1.69 mN` / `0.12 mN·m` (ideal 5 V, 10 SPS) | **`11.07 mN`** (`6.1–6.7 mN`/axis), **`0.804 mN·m`** (`3.3 V`, `86 Hz`) |
| 6×6 Calibration & Holdout RMS | `0.48–1.53%` (Spider MC), `2.69%` (Route 1) | `7.61%` fit, `12.36%` untouched `V_Q` Spider, **`8.68–9.32%`** gravity DW (`11.8%` Route 1) |
| Linearity & Hysteresis (`9.53 N` / `0.65 N·m`) | Linear elastic FEM (`0.61%` corotational check) | **`0.02–0.04%`** ($F_z$ on `C0`/`+X`), **`0.45–0.47%`** ($M_y$ on `+X`) |
| 4× Re-seat Repeatability (`972.2 g` on `+X`) | — | **`0.04%`** (`4.2 mN` $F_z$), **`0.64%`** (`4.2 mN·m` $M_y$) |
| Static Creep (`1367.1 g` on `C0`) | — | **`0.17%`** (30 min), `0.77%` (`16.66 h`), **`0.04%` load-step invariance** |

![Experimental validation of the fabricated M2 sensor](docs/images/m2_bench_validation.png)
![Overnight 16.79 h static creep and DAQ stability audit](docs/images/m2_creep_study.png)

---

## Repository Structure

```text
print_force_torque/
├── cad/
│   ├── sensor_m2/              # Recommended M2 3-plate 3MF (X1C), 100% bolt-seat modifier STLs, base/mid_plate/deck STLs & STEPs
│   ├── calibration_spider/     # Dimple Calibration Spider STL/STEP, SF-50 collimators, station CSVs, CAD scripts
│   └── deadweight_fixture/     # Zero-support slip-on deadweight centering cradles (R_CoM = 68.00 mm) + stacking ring + audit
├── firmware/esp32-hx711/       # PlatformIO ESP32 firmware (Core-0 deadline gate), KiCad 5V schematic, wiring & TLA+/TLC formal audit
├── webapp/                     # Browser-local Web Serial DAQ, live 6-axis plots, Spider calibration, Docking Game & unit tests
├── formal/lean4/               # Zero-sorry Lean 4 symbolic verification proofs (22 theorems: equilibrium, Gram, conditioning, reciprocity)
├── simulation/                 # Coupled 3D continuum FEM & MuJoCo 4.0.0 verification scripts + M2 midpoint model JSON
├── bench/
│   ├── scripts/                # Reproducible analysis (analyze_m2_bench.py, analyze_creep.py) & USB loggers (log_creep.py, run_fixture_bench.py)
│   ├── data/                   # Clean M2 hardware datasets (Spider a2/a3, deadweights a4/a6, level-cord a5, 16.79 h 1 Hz creep, pilot baseline)
│   └── guides/                 # Printable A4 bench protocol PDFs (deadweight, level-cord winch, centering fixture)
└── docs/images/                # Hardware photos and experimental validation figures
```

---

## Quick Start

### 1. 3D Printing (`cad/sensor_m2/`)
- Open `cad/sensor_m2/compact_ft_sensor_M2_3plates_X1C.3mf` in Bambu Studio / OrcaSlicer (`0.4 mm` nozzle, `0.20 mm` layers, **0 supports**, 4 walls, 15% grid bulk + 18× $\varnothing 40\,\mathrm{mm}$ 100% bolt-seat cylinders; `609.5 g` PLA, `12.18 h`).
- Individual plate STLs/STEPs (`base`, `mid_plate`, `deck`) and modifier STLs are provided for any printer with a $\ge 185 \times 185\,\mathrm{mm}$ bed.

### 2. Firmware & Wiring (`firmware/esp32-hx711/`)
- Wire six 10 kg parallel-beam load cells through six `XFW-HX711` boards (`80 SPS` jumper bridged) to an ESP32 dev board (see `firmware/esp32-hx711/wiring.png` and `README.md`; optional 5 V buffered schematic in `kicad/`).
- Flash with PlatformIO:
  ```bash
  cd firmware/esp32-hx711
  pio run -t upload
  ```
- Firmware runs a **TLA+/TLC-verified** Core-0 $20\,\mu\mathrm{s}$ level-transition observer and fail-closed deadline gate (`firmware/esp32-hx711/formal/HX711SharedClock.tla`) to eliminate asynchronous shared-clock `0xFFFFFF` wrap glitches.

### 3. Browser-Local Software (`webapp/`)
- Serve `webapp/` locally (e.g. `python3 -m http.server 8000` in `webapp/`) and open `http://localhost:8000` in Chromium/Chrome (Web Serial API, 100% browser-local, zero cloud dependencies).
- Supports **Route 1** (single known top deadweight + pre-computed `pla_m2` FEM matrix) and **Route 2** (full 6×6 Dimple Calibration Spider fit with optional webcam SF-50 OCR), plus an interactive 6-axis **Docking Game**.
- Run unit tests (23/23 passing):
  ```bash
  node --test webapp/tests/*.test.mjs
  ```

### 4. Reproducing Bench Results & Formal Proofs
- **Reproduce all M2 bench metrics** (`a2`/`a3` Spider fit/LOO/validation, `a4` deadweights, `a5` level-cord, `a6` centered fixture linearity/hysteresis/repeatability):
  ```bash
  python3 bench/scripts/analyze_m2_bench.py
  ```
- **Run zero-typing guided deadweight bench tests** (disconnect browser first):
  ```bash
  python3 bench/scripts/run_fixture_bench.py
  ```
- **Run long-duration creep logging**:
  ```bash
  python3 bench/scripts/log_creep.py --mass-g 1367.1
  ```
- **Verify HX711 shared-clock model**:
  ```bash
  python3 firmware/esp32-hx711/formal/verify_hx711_model.py
  ```
- **Verify Lean 4 proofs:** See `formal/lean4/lean4_verification_summary.md` (`SensorDerivations.lean`, 22 public theorems, 0 `sorry`).

---

## Funding & Citation

This work was partially sponsored by **The National Centre for Research and Development (NCBR)**, grant number **`LIDER/50/0203/L-11/19/NCBR/2020`**.

If you use this hardware design, firmware, calibration software, or datasets, please cite:
> I. Zubrycki, *"A 3D-Printable, Open-Hardware Six-Axis Force–Torque Sensor Using Commercial Bending-Beam Load Cells,"* Institute of Automatic Control, Lodz University of Technology (2026). Correspondence: `igor.zubrycki@p.lodz.pl`.

## License

- Software, firmware, simulation scripts, and formal proofs: **MIT License** (see [LICENSE](LICENSE)).
- CAD models, STLs, 3MF print profiles, KiCad schematics, and bench documentation: **CERN-OHL-P v2 / CC-BY-4.0**.
