# Print Force–Torque (`print_force_torque`)

**A 3D-Printable, Open-Hardware Six-Axis Force–Torque Sensor Using Commercial Bending-Beam Load Cells**

> **Zero-Install Live Web Serial App (Chrome / Edge / Chromium over HTTPS):**
> - **Live 6-Axis Acquisition, Calibration & Docking Dashboard:** [**https://adohaha.github.io/print_force_torque/**](https://adohaha.github.io/print_force_torque/)
> - **Guided 3-Stage Calibration & Live Webcam OCR Wizard:** [**https://adohaha.github.io/print_force_torque/guided-bench.html**](https://adohaha.github.io/print_force_torque/guided-bench.html)
> - **Pre-Calibrated `610 g` Profile (`.json`):** [`profiles/seat_reinforced_610g_calibration.json`](https://adohaha.github.io/print_force_torque/profiles/seat_reinforced_610g_calibration.json)

![Fabricated three-plate PLA six-axis F/T sensor and locally reinforced slicing cross-section](docs/images/hardware_and_slicing.png)

An open-hardware, support-free 3D-printable six-axis force–torque (F/T) sensor ($\varnothing 180 \times 104.7\,\mathrm{mm}$, $\sim\$49$ component BOM) built from **three flat FFF/FDM PLA plates**, **six commercial $10\,\mathrm{kg}$ aluminum parallel-beam load cells** ($80 \times 12.7 \times 12.7\,\mathrm{mm}$, TAL220 / YZC-131 footprint), metric socket-cap fasteners, six rate-modified `HX711` 24-bit $\Sigma$-$\Delta$ ADC modules (`>80 Hz` mode; `86.0 Hz` measured), and a dual-core ESP32 microcontroller.

Designed for stationary benchtop characterization of soft robotic actuators, continuum manipulators, compliant mechanisms, and teaching laboratories, a serial **3+3 load-path architecture** routes $(F_z, M_x, M_y)$ through three upper horizontal load cells and $(F_x, F_y, M_z)$ through three inverted lower vertical load cells suspended on **monolithic 3D-printed PLA parallel leaf flexures**—eliminating CNC machining, discrete spherical bearings, and manual strain-gauge bonding.

---

## Modeled vs. Measured Performance (`610 g` Seat-Reinforced PLA Sensor)

| Characteristic | Modeled Continuum Prediction | Experimental Bench Measurement |
|---|---|---|
| **Envelope & Mass** | $\varnothing 180 \times 104.7\,\mathrm{mm}$; `601–602 g` FEM PLA (`53%` of solid mass) | $\varnothing 180 \times 104.7\,\mathrm{mm}$; `609.5 g` sliced PLA (`12.2 h` print) + `13.2 g` (`2.09 mm`) hub spacer (`~855 g` bare assembly) |
| **Wrench Envelope** | Modeled box: $\pm 40\,\mathrm{N}$ ($F_{x,y}$), $\pm 80\,\mathrm{N}$ ($F_z$), $\pm 3\,\mathrm{N\cdot m}$ ($M_{x,y}$), $\pm 5\,\mathrm{N\cdot m}$ ($M_z$) at `66.7%` rated-load cell stress | Tested quasi-static bench maxima: `31.3 N` ($|F_x|$), `42.4 N` ($|F_y|$), `38.7 N` ($|F_z|$), `2.48 N·m` ($|M_x|$), `3.09 N·m` ($|M_y|$), `2.50 N·m` ($|M_z|$) |
| **Observability & Conditioning** | $\sigma_{\min}(H_{\mathrm{FEM}}) = 0.579$, $\kappa_2(H_{\mathrm{FEM}}) = 1.58$ ($L_* = 80\,\mathrm{mm}$) | Six-beam deadweight batch spread `2.91%` peak-to-peak (`CV = 1.27%`); fitted $\kappa_2(D_s^{-1}C_{\mathrm{fit}}) = 1.96$ |
| **Stiffness & Resonance** | `0.53 MN/m` lateral, `1.27 MN/m` vertical; `176.8 µm` max box travel (`81–84%` of solid PLA); $f_1 = 62.6\,\mathrm{Hz}$ (`2.49 kg` load) | Elastic load redistribution verified via two-housing twist cancellation (`-19.52° -> -0.47°` on `610 g`; `-25.23° -> -0.12°` on `373 g`) |
| **Level-1 Accuracy (FEM + Deadweights)** | `2.69%` median 64-corner RMS (vs. `17.17%` analytical rigid decoder $D_s\bar A_d$) | **`6.27%`** upper 3-output ($F_z$ `17.2 mN`), **`15.02%`** 6-output on `610 g` build (`7.63%` 6-output on `373 g` sparse build) |
| **Level-2 Accuracy ($6\times 6$ Gauge Fit)** | CAD-dimple 15-station MC DW median: `1.02%` (`1°` aim), `2.52%` (`3°`), `4.13%` (`5°`; `7.43%` 95th pct); `2.89%` spider-to-flange 64-corner transfer | Deadweights ($N=15$, rank 3): **`7.10%`** 6-output (`5.91%` upper; $F_z$ `72.6 mN`, parasitic $M_z$ `11.3 mN·m`). Held-out $45^\circ$ diagonals ($N=16$; combined external holdout rank 5): **`9.18%`** vertical, **`17.80%`** radial (**`2.42%`** $\|F\|_2$ RMS) |
| **Tested-Loop Hysteresis & Reseating** | `0.606%` max corotational vs. linear leaf-flexure difference | `9.53 N` / `0.65 N·m` loops: **`0.013%`** ($F_z$, `1.25 mN`) & **`0.097%`** ($M_y$, `0.63 mN·m`) midpoint hyst.; `4×` reseating CV **`0.013% / 0.20%`** |
| **Noise & DAQ Endurance** | `1.7 mN` / `0.12 mN·m` ideal `5 V`, `10 SPS` ADC limit | **`13.1 mN`** (`6.8–8.0 mN`/axis) & **`0.73 mN·m`** (`0.33–0.56 mN·m`/axis) median `2.0 s` zero windows (`29.7 mN` / `2.48 mN·m` on `10 s` noise floor) @ `86.16 Hz` (`3.3 V`); **`5,200,788` frames (`16.8 h`) with `0` spikes, `0` gaps** (`0.17%` 30-min drift, `0.039%` step invariance on `373 g` build) |

![Two-level calibration framework and print-informed 3D continuum FEM](docs/images/calibration_concept_diagram.png)

![Print-informed FEM coordinate-twist cancellation and out-of-fit holdout error](docs/images/fem_twist_and_holdouts.png)

![Empirical deadweight CoP, diagonal force-magnitude ratio, and tested-loop hysteresis](docs/images/empirical_cop_and_hysteresis.png)

---

## Repository Structure

```text
print_force_torque/
├── cad/
│   ├── sensor_m2/              # Recommended 610 g seat-reinforced 3-plate Bambu 3MF (R4H), plate STLs/STEPs, R=20 mm modifier STLs
│   ├── sensor_sparse_373g/     # Secondary 373.3 g sparse-infill 3-plate Bambu 3MF used in two-housing FEM validation
│   ├── calibration_spider/     # Bolt-on 176×176 mm calibration spider STL/STEP, compliant v2 guide sleeves (3MF/STL/STEP), station CSVs
│   ├── spider_hub_spacer/      # 2.0 mm 100%-solid PLA central annular hub spacer (eliminates outer-lobe moment shunting; 3MF/STL/STEP)
│   ├── beam_cal_jig/           # Support-free single-beam cantilever deadweight pre-calibration stand & pan (3MF/STL/STEP)
│   ├── deadweight_fixture/     # Slip-on self-centering deadweight cradles (R_dw = 68.00 mm) + stacking ring (STL/STEP)
│   └── exploratory_bistable_pull/ # Exploratory buckled-beam bistable pull cartridge CAD/STEP/STL & simulation summary
├── firmware/esp32-hx711/       # Dual-core ESP32 shared-clock firmware (Core-0 polling gate, one-shot '?' polarity), KiCad 5V schematic & TLA+/TLC spec
├── webapp/                     # Zero-backend Web Serial browser app: live 6-axis dashboard, guided calibration + webcam OCR wizard, profiles & 32 unit tests
├── formal/lean4/               # Zero-sorry Lean 4 symbolic proofs (SensorDerivations.lean: equilibrium, Gram orthogonality, singular values, reciprocity)
├── simulation/                 # 64-subcell 3D continuum FEM, coupled unilateral-contact spider FEM, and MuJoCo models (610 g & 373 g housings)
├── bench/
│   ├── scripts/                # Standalone verification & MC suite (verify_benchmark_metrics.py), session analyzer, creep & fixture loggers
│   ├── data/                   # Raw 86 Hz benchmark recordings (a7 beams, a10 610 g, a6 373 g) & 16.8 h 1 Hz + boundary-slice creep archive
│   └── guides/                 # Printable A4 bench preparation & calibration protocol PDFs
└── docs/images/                # System architecture diagrams, sliced G-code verifications, and validation figures
```

---

## Quick Start

### 1. 3D Printing (`cad/`)
1. **Sensor housing (`609.5 g` PLA, `12.18 h`, zero supports):** Open [`cad/sensor_m2/R4H_compact_ft_sensor_M2_nominal_3plates_X1C.3mf`](cad/sensor_m2/R4H_compact_ft_sensor_M2_nominal_3plates_X1C.3mf) in Bambu Studio / OrcaSlicer (`0.4 mm` nozzle, `0.20 mm` layers, 4 perimeter wall loops solidifying the $2.3\,\mathrm{mm}$ leaf flexures, $15\%$ grid bulk core, and 18 locked $R = 20\,\mathrm{mm}$ $100\%$-rectilinear bolt-seat cylinders). Standalone plate STLs/STEPs are in `cad/sensor_m2/parts/` for any $\ge 185 \times 185\,\mathrm{mm}$ bed.
2. **Calibration fixtures (optional, zero supports):**
   - Single-beam deadweight jig: [`cad/beam_cal_jig/R4H_beam_cal_jig_X1C.3mf`](cad/beam_cal_jig/R4H_beam_cal_jig_X1C.3mf)
   - Calibration spider (`cad/calibration_spider/stl/deck_cal_spider.stl`), `2.0 mm` central hub spacer ([`cad/spider_hub_spacer/R4H_spider_hub_spacer_X1C.3mf`](cad/spider_hub_spacer/R4H_spider_hub_spacer_X1C.3mf)), compliant v2 guide sleeves ([`cad/calibration_spider/collimators_v2/R4H_collimators_v2_X1C.3mf`](cad/calibration_spider/collimators_v2/R4H_collimators_v2_X1C.3mf)), and self-centering deadweight cradles (`cad/deadweight_fixture/`).

### 2. Electronics & ESP32 Firmware (`firmware/esp32-hx711/`)

![Shared-clock six-channel acquisition hardware and Web Serial browser architecture](docs/images/daq_system_concept.png)

1. **Switch all six HX711 boards to `80 SPS` mode:** Move the on-board $0\,\Omega$ rate link from `10Hz` to `80Hz` (tying pin 15 `RATE` to `DVDD`) on **all six** modules; leaving even one board at `10Hz` paces shared-clock readout to $\approx 10\,\mathrm{Hz}$.
2. **Wiring:** Connect the six parallel `DT` lines and one shared `SCK` line to an ESP32 DevKit (`3.3 V` minimal bench wiring in `firmware/esp32-hx711/wiring.png`; optional `5 V` push–pull buffered KiCad schematic in `firmware/esp32-hx711/kicad/` and `wiring_5v_esp32.pdf`).
3. **Flash firmware (PlatformIO):**
   ```bash
   cd firmware/esp32-hx711
   pio run -t upload
   ```
   Core 0 runs a $20\,\mu\mathrm{s}$ polling deadline gate (`64 µs` median 25-pulse burst; abstract shared-clock protocol model-checked in TLA+/TLC) streaming clean six-channel frames at `460,800 baud`, emitting `bridge_polarity` once at boot and on demand when queried with `'?'`.

### 3. Zero-Install Web Serial App (`webapp/` & GitHub Pages)
Because the app is 100% static client-side JavaScript using the Web Serial and WebRTC APIs, you can open it **directly from GitHub Pages over HTTPS** in Chrome, Edge, or Chromium—no local server or installation required:
- **Live Readout & Profile Loader:** [**`https://adohaha.github.io/print_force_torque/`**](https://adohaha.github.io/print_force_torque/) — stream integrity checks, unloaded baseline zeroing ($r_0$), Level-1 continuum-FEM decoders, `localStorage` auto-persistence, `.json` calibration profile import/export (load [`webapp/profiles/seat_reinforced_610g_calibration.json`](webapp/profiles/seat_reinforced_610g_calibration.json) to inspect or stream with the calibrated `610 g` matrix), `.csv` logging, and 6-DOF Docking Game.
- **Guided Calibration & Webcam OCR Wizard:** [**`https://adohaha.github.io/print_force_torque/guided-bench.html`**](https://adohaha.github.io/print_force_torque/guided-bench.html) — step-by-step illustrated wizard covering isolated 6-beam deadweight pre-calibration ($K_{\mathrm{beam}}$), hub-spaced multi-axis deadweight holdouts, and $6\times 6$ uniaxial force-gauge spider calibration ($C_{\mathrm{fit}}$) with live USB-webcam seven-segment LCD OCR.

To run offline instead, serve the repository locally (`python3 -m http.server 8000`) and open `http://localhost:8000/webapp/index.html`.
- **Run all 32 browser unit tests:**
  ```bash
  node --test webapp/tests/*.test.mjs
  ```

### 4. Reproducing Benchmarks, Simulations & Formal Proofs
- **Reproduce complete multi-metric metrology (`% FS`, `% Tested`, MAE/RMSE/Max, cross-talk, 15-station & 3-arm yaw LOO, unloaded noise, CAD-dimple Monte Carlo, and hysteresis/repeatability):**
  ```bash
  python3 bench/scripts/compute_v17_metrology.py
  python3 bench/scripts/verify_benchmark_metrics.py
  ```
- **Analyze a guided-bench session JSON, secondary `373 g` datasets, or the `16.8 h` creep log:**
  ```bash
  python3 bench/scripts/analyze_m2_bench.py --session bench/data/seat_reinforced_610g_a10/guided_bench_v2_M2_merged_a7_a10.json
  python3 bench/scripts/analyze_m2_bench.py
  python3 bench/scripts/analyze_creep.py
  ```
- **Verify symbolic equilibrium, subcell continuum FEM & HX711 shared-clock protocol:**
  ```bash
  python3 simulation/verify_m2_and_symbolic.py
  python3 firmware/esp32-hx711/formal/verify_hx711_model.py
  ```
- **Lean 4 machine-checked symbolic derivations (`22` public theorems, `0` `sorry`):** See [`formal/lean4/SensorDerivations.lean`](formal/lean4/SensorDerivations.lean) and [`formal/lean4/lean4_verification_summary.md`](formal/lean4/lean4_verification_summary.md).

---

## Funding & Citation

Partially sponsored. Project funded by **The National Centre for Research and Development (NCBR)**, grant number **`LIDER/50/0203/L-11/19/NCBR/2020`**.

If you use this hardware design, firmware, calibration software, simulation models, or datasets, please cite:
> I. Zubrycki, *"A 3D-Printable, Open-Hardware Six-Axis Force–Torque Sensor Using Commercial Bending-Beam Load Cells,"* Institute of Automatic Control, Lodz University of Technology, 2026. Correspondence: `igor.zubrycki@p.lodz.pl`.

## License

- Software, firmware, simulation scripts, and formal proofs: **MIT License** (see [LICENSE](LICENSE)).
- CAD models, STLs, 3MF print profiles, KiCad schematics, and bench documentation: **CERN-OHL-P v2 / CC-BY-4.0**.
