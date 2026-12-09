# Overnight Multi-Hour Static Creep & DAQ Reliability Study — M2 PLA Six-Axis F/T Sensor

**Recording:** `results/recordings/creep_2026-12-08T20-46-27/`  
**Specimen:** Recommended **M2** 3-plate PLA build (4 perimeter loops, 15% grid core, 18 full-height $\varnothing 40\,\mathrm{mm}$ 100% solid bolt-seat cylinders)  
**Decoders:** Frozen `a3` full $6\times 6$ calibration matrix (`results/recordings/a3/tal220-hardware-2026-12-08T19-03-33.141Z.json`) and Route-1 coupled 3D FEM inverse `pla_m2_mid` (`paper/v1.1/data/current_print_2w15_model.json`, single-weight gain $k_{\mathrm{R1}} = 22{,}818.58\,\mathrm{counts/N}$ from `a4` Load 1, polarity $s = [-1,-1,-1,-1,-1,-1]^\top$)  
**Applied load:** $1367.1\,\mathrm{g}$ ($F_z = -13.4067\,\mathrm{N}$, stacked cylinders A + B) centered on Deck datum $C_0$ atop a small spacer ($\le \varnothing 18\,\mathrm{mm}$, inferred mass $2.46 \pm 0.10\,\mathrm{g}$)  
**Analysis script & metrics:** `paper/v1.3/creep_study/analyze_creep.py`, `paper/v1.3/creep_study/creep_metrics.json`  
**Figures:** `paper/v1.3/figures/m2_creep_study.pdf` (`paper/v1.3/creep_study/m2_creep_study.png`), `paper/v1.3/creep_study/m2_creep_diagnostics.{pdf,png}`

---

## Executive Summary (Paper v1.3 Highlights)

1. **Zero-Fault 16.79-Hour DAQ Streaming Reliability:** Across **`60,454.69 s` (`16.793 h`)** of continuous 86 Hz ESP32 + 6× HX711 USB-serial acquisition (`2026-12-08 20:46:27.644` to `2026-12-09 13:34:02.337` local time), the firmware streamed **`5,200,788` consecutive frames** (`31,204,728` individual 24-bit ADC conversions) at **`86.0244 Hz`** (ESP32 `t_us`) / **`86.0278 Hz`** (host monotonic clock; `39.5 ppm` crystal offset) with **`0` sequence gaps**, **`0` `raw == -1` timeout glitches**, **`0` firmware fault lines**, and deterministic burst readout timing **`read_us` = `64 µs` median, `70 µs` p99/max (range `63–70 µs`)**.
2. **Low Sustained-Load Vertical Creep (`Fz`):** Under `1367.1 g` (`-13.4067 N`, `16.8%` of the `80 N` M2 vertical half-width):
   - **30 min:** $\Delta F_z = -22.91\,\mathrm{mN}$ (**`0.168%`** of applied load; `0.046%` of `50 N` FS; `0.029%` of `80 N` M2 box).
   - **1 h:** $\Delta F_z = -27.43\,\mathrm{mN}$ (**`0.202%`** of applied load; `0.055%` of `50 N` FS), followed by a flat plateau (`-25.2` to `-31.6 mN`) from `1 h` to `4 h`.
   - **Peak overnight excursion (`13.75 h`, `10:32` local, 60 s mean):** $\Delta F_z = -122.19\,\mathrm{mN}$ (**`0.898%`** of applied load; `0.244%` of `50 N` FS; `0.153%` of `80 N` box), then reversing (`+9.1 mN/h` midday warming) to **`-104.40 mN`** (**`0.767%`** of load; `0.209%` of `50 N` FS; `0.131%` of `80 N` box) at **end of hold (`16.66 h`)**.
3. **Physics Decomposition via Unloaded Tier-2 Witness:** Because the three lower-tier beams (`T2_1, T2_2, T2_3`) carry negligible vertical load during a centered $C_0$ hold, they act as an **in-situ zero-load relaxation & thermal witness**. Remarkably, unloaded `T2_1` and `T2_2` drifted **`3×` to `7×` more** (`-1.674 N` and `-0.792 N` equivalent) than any loaded Tier-1 beam (`+0.230, +0.287, -0.613 N`), obeying **textbook logarithmic viscoelastic stress relaxation** $a + b\ln(1 + t/\tau)$ over the entire `16.66 h` with **`R² = 0.9995` (`τ = 5.97 h`)** and **`R² = 0.9984` (`τ = 5.79 h`)**, and continuing the **exact same drift direction already observed while unloaded** during the `1.3 h` between `a3` calibration and the creep start (`+14,688` counts on `T2_1` before loading!). This proves that the multi-hour cross-axis drift ($\Delta F_x = +2.04\,\mathrm{N}$, $\Delta M_z = -153.7\,\mathrm{mN{\cdot}m}$) is driven by **post-assembly M4/M5 bolt-preload relaxation in the freshly bolted statically-indeterminate PLA lower-tier ring** (plus aluminum–PLA CTE mismatch $\Delta\alpha \approx 45\,\mathrm{ppm/K}$), rather than load-induced creep of the active sensing path.
4. **Forensic Unloading, Spacer Mass & True Matched-Spacer Zero-Return:** High-rate `86 Hz` inspection resolves all three unloading stages (`t = 60,007.1–60,010.2 s`): top cylinder (`~882 g`) lifted, bottom cylinder (`~486 g`) lifted — leaving the spacer still on the Deck for `0.9 s` (`60,008.85–60,009.75 s`) in the **exact initial tare configuration** — followed by removal of the spacer at `60,010.1 s`, and its re-addition (`+6 min` later at `60,366.7 s`, brief lift at `60,372.4 s`, final re-addition at `60,375.3 s`). Across all four clean steps at constant $F_x = +2.01\,\mathrm{N}$, the spacer step is **`24.47 ± 0.98 mN`** (`a3`) / **`24.05 ± 0.98 mN`** (`R1`), yielding an inferred spacer mass of **`2.46 ± 0.10 g`** (gain-corrected; **`2.45 ± 0.10 g`** via Route-1 M2 FEM). Crucially:
   - The **load-off step height with matched spacer** (`+13.6148 N` `a3`, `+13.4045 N` `R1`) matches the **initial load-on step height** (`-13.6094 N` `a3`, `-13.4006 N` `R1`) to **`+5.35 mN` (`0.039%` of load)** (`a3`) / **`+3.85 mN` (`0.029%`)** (`R1`)!
   - The **true matched-spacer post-unload zero offset** is **`-99.07 mN`** immediately (`t_off + 0.5 s`) and **`-100.99 mN`** after spacer re-addition at `+6 min` (`0.728%–0.742%` of load) — accounting for **95%–97% of the `-104.40 mN` overnight $F_z$ drift** as persistent zero-baseline shift rather than reversible load-induced creep.

---

## 1. Firmware & DAQ Multi-Hour Reliability Audit

Audited by streaming all `5,200,788` rows of `creep_raw.csv` (`495 MB`) plus `metadata.json` and `creep_events.log`:

| Metric | Value | Notes |
| --- | --- | --- |
| Start / end (local time) | `2026-12-08 20:46:27.644` → `2026-12-09 13:34:02.337` | Continuous overnight + morning bench run |
| Total wall-clock duration | **`60,454.69 s`** (`16.7930 h`, `16 h 47 min 35 s`) | ESP32 `t_us` span: `60,457.08 s` (`+39.5 ppm` vs host) |
| Total 86 Hz frames | **`5,200,788`** (`seq 598,319 → 5,799,106`) | `31,204,728` individual 24-bit ADC channel reads |
| Effective sample rate | **`86.0244 Hz`** (`t_us`) / **`86.0278 Hz`** (wall) | Mean $\Delta t = 11{,}624.6\,\mu\mathrm{s}$ (sync-all-6 barrier) |
| `raw == -1` timeout glitches | **`0`** (`0.000000%`) | Verified across all `31.20M` channel readings |
| Sequence gaps / dropped frames | **`0`** (`0` missing `seq`) | Zero USB serial or FreeRTOS queue drops |
| Firmware fault lines (`creep_events.log`) | **`0`** (`0 bytes`) | Clean continuous operation |
| Burst readout time `read_us` | **`64 µs` median**, `63 µs` min/p01, `69 µs` p95, **`70 µs` p99/p99.9/max** | `64 µs`: 78.2%, `63 µs`: 15.4%, `70 µs`: 3.3%, `69 µs`: 3.1%, `65 µs`: 0.04% |

> **Why `read_us ∈ [63, 70] µs` matters:** Each HX711 powers down if `PD_SCK` remains high for `> 60 µs`. Because the ESP32 firmware disables interrupts only during the synchronized 25-clock parallel bit-bang burst (total burst `63–70 µs`, individual clock high pulse `~1–2 µs`), zero ISR preemption stalls ever occurred in `5.20M` frames. Occasional inter-frame intervals (`dt_us ∈ [10.7, 31.8] ms`) reflect the benign beat period of six free-running HX711 internal RC oscillators behind the sync-all-6 `DOUT` readiness barrier.

### Per-Channel Noise Stability (Early vs. Mid vs. Late Hold)

| Window | `T1_1` | `T1_2` | `T1_3` | `T2_1` | `T2_2` | `T2_3` | Interpretation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline `0–15 s` (1 s median SD, cnt) | `87.3` | `85.7` | `87.1` | `88.5` | `86.2` | `83.4` | Unloaded; 86 Hz `Fz` SD = `6.82 mN` |
| Early hold `0.1–2 h` (`20:52–22:46`) | `88.9` | `89.3` | `90.4` | `88.1` | `88.5` | `86.0` | Stable |
| Mid hold `6–10 h` (`02:46–06:46`, night) | `89.2` | `88.9` | `90.2` | `87.7` | `88.5` | `86.0` | Quietest floor-vibration hours |
| Late hold `14–16.5 h` (`10:46–13:16`, day) | `92.5` | `94.1` | `93.9` | `88.4` | `89.3` | `86.8` | Tier-2 flat (`±0.8 cnt`); Tier-1 `+3.5 cnt` daytime vertical floor vib. |
| Full quiet hold `0.1–16.6 h` (median SD) | `90.3` | `90.6` | `91.3` | `88.0` | `88.8` | `86.3` | Zero electronics/ADC degradation |

**86 Hz unloaded baseline noise SD in SI units (`0–15 s`, `n = 1,290` frames, decoded with frozen `a3`):**
- $M_x$: **`0.732 mN·m`** (`0.024%` of `3 N·m`), $M_y$: **`0.459 mN·m`** (`0.015%`), $M_z$: **`0.576 mN·m`** (`0.012%` of `5 N·m`)
- $F_x$: **`5.429 mN`** (`0.014%` of `40 N`), $F_y$: **`5.890 mN`** (`0.015%`), $F_z$: **`6.821 mN`** (`0.0085%` of `80 N`)

---

## 2. Exact Event Segmentation & Step Detection (86 Hz + 1 Hz)

| Event | `elapsed_s` | Local Wall Time | $F_z$ (`a3`, N) | $F_z$ (`R1`, N) | Notes / Physical Identification |
| --- | ---: | --- | ---: | ---: | --- |
| Baseline tare (spacer already on $C_0$) | `0.00 – 15.00` | `20:46:27.6 – 20:46:42.6` | `0.0000` | `0.0000` | `1,291` frames locked into `zero_mean`; zero step in `15.0–19.2 s` confirms spacer was tared in |
| Load onset (Cylinder A placed) | `19.408` | `20:46:47.018` | `0 → -5.191` | `0 → -5.11` | Intermediate plateau `20.4–21.0 s` (`~520 g` first cylinder) |
| Cylinder B stacked → peak overshoot | `22.302` | `20:46:49.912` | **`-15.0208`** | **`-14.7956`** | Manual placement overshoot `-1.411 N` (`10.37%`) |
| Load settled (within `±0.04 N`) | `23.152` | `20:46:50.762` | **`-13.6098`** | **`-13.4010`** | Settled `0.85 s` after peak (`3.74 s` from onset); `R1` matches `-13.4067 N` to **`0.042%`**! |
| Steady continuous hold | `23.15 – 60007.09` | `20:46:50.8 – 13:26:34.7` | `-13.610 → -13.714` | `-13.401 → -13.504` | Exact hold duration **`59,983.94 s` (`16.6622 h`)** |
| Unload stage 1: top cylinder lifted | `60007.09 – 60007.60` | `13:26:34.7 – 13:26:35.2` | `-13.714 → -4.936` | — | Step `+8.778 N` → inferred top cylinder mass **`881.7 g`** (gain-corrected) |
| Unload stage 2: bottom cylinder lifted | `60008.45 – 60008.74` | `13:26:36.1 – 13:26:36.4` | `-4.936 → -0.0991` | `-0.0962` | Step `+4.837 N` → inferred bottom cylinder **`485.9 g`** (sum = `1367.6 g` vs `1367.1 g`!) |
| **Matched-spacer unloaded plateau #0** | `60008.85 – 60009.75` | `13:26:36.5 – 13:26:37.4` | **`-0.0991`** | **`-0.0962`** | `0.9 s` clean window with **spacer still on $C_0$** (`Fx = +2.004 N`) |
| Unload stage 3: **spacer removed** | `60009.90 – 60010.25` | `13:26:37.5 – 13:26:37.9` | `-0.0991 → -0.0748` | `-0.0962 → -0.0724` | Step **`+24.24 mN`** (`a3`) / **`+23.79 mN`** (`R1`) |
| Unloaded without spacer (quiet) | `60050.0 – 60140.0` | `13:27:17.6 – 13:28:47.6` | `-0.0770` | `-0.0746` | `90 s` rock-steady at `Fx = +2.015 N`; later desk/cable `Fx` shifts (`+2.01 ↔ +1.41 N`) cause `±13 mN` cross-talk in `Fz` |
| Pre-re-add quiet plateau (no spacer) | `60353.0 – 60366.0` | `13:32:20.6 – 13:32:33.6` | `-0.0758` | `-0.0734` | `Fx = +2.013 N` (matched lateral state!) |
| **Spacer re-added #1** | `60366.7` → `60367.0–60371.7` | `13:32:34.3 – 13:32:39.3` | **`-0.1010`** | **`-0.0982`** | Step **`-25.21 mN`** (`a3`) / **`-24.76 mN`** (`R1`) at constant `Fx = +2.015 N` |
| Spacer brief lift | `60372.4` → `60372.7–60374.7` | `13:32:40.0 – 13:32:42.3` | `-0.0778` | `-0.0754` | Step **`+23.18 mN`** (`a3`) / **`+22.77 mN`** (`R1`) at constant `Fx = +2.015 N` |
| **Spacer re-added #2 (final)** | `60375.3` → `60375.7–60377.5` | `13:32:42.9 – 13:32:45.1` | **`-0.1031`** | **`-0.1003`** | Step **`-25.25 mN`** (`a3`) / **`-24.86 mN`** (`R1`) at constant `Fx = +2.014 N` |
| End-of-run quiet plateau (spacer on) | `60422.0 – 60446.0` | `13:33:29.6 – 13:33:53.6` | `-0.0958` | `-0.0942` | `Fx = +1.673 N` (`-0.34 N` lateral cable shift accounts for `+5 mN` relative to `-101 mN`) |

### Step Height & Spacer Mass Verification

- **Load-on vs. load-off step height (exact matched spacer state):**
  - Frozen `a3` $6\times 6$: load-on **`-13.6094 N`** (`+1.51%` SF-50 scale factor relative to `-13.4067 N`), load-off **`+13.6148 N`** → **difference `+5.35 mN` (`+0.039%` of load)** after `16.66 h`!
  - Route-1 M2 FEM ($k_{\mathrm{R1}} = 22{,}818.58\,\mathrm{counts/N}$): load-on **`-13.4006 N`** (`-0.045%` vs truth), load-off **`+13.4045 N`** (`-0.017%` vs truth) → **difference `+3.85 mN` (`+0.029%` of load)**!
- **Inferred spacer mass (mean ± SD across 4 independent steps at matched `Fx = +2.014 N`):**
  - Raw `a3`: **`24.47 ± 0.98 mN`** (`2.50 ± 0.10 g`)
  - Gain-corrected `a3` (dividing by `1.0151` deadweight scale ratio): **`2.46 ± 0.10 g`** (`24.11 ± 0.96 mN`)
  - Route-1 M2 FEM: **`24.05 ± 0.98 mN`** (**`2.45 ± 0.10 g`**)
- **Initial reference sensitivity (`t_load_settled + Δt`, 5 s window):**
  - `+5 s` (`28.15 s`): `-13.6099 N` (`a3`), `-13.4011 N` (`R1`)
  - `+10 s` (`33.15 s`): `-13.6102 N` (`a3`), `-13.4014 N` (`R1`)
  - `+30 s` (`53.15 s`): `-13.6083 N` (`a3`), `-13.4000 N` (`R1`)
  - `+60 s` (`83.15 s`): `-13.6089 N` (`a3`), `-13.3992 N` (`R1`)
  - Total reference spread across `+5 s` to `+60 s` is `< 1.9 mN` (`0.014%` of load); canonical baseline uses the quiet window `28.0–33.5 s` ($F_{z,0} = -13.6098\,\mathrm{N}$, `a3`).

---

## 3. Multi-Hour Creep & Cross-Axis Drift Table (All 6 Axes & Raw Channels)

All deltas are relative to the settled initial hold (`t = 28.0–33.5 s`, `Fz0 = -13.6098 N` `a3` / `-13.4010 N` `R1`). Positive `% load` indicates increasing compressive magnitude ($-\Delta F_z > 0$).

| Hold Time | Local Time | $\Delta F_z$ (mN) | $\Delta F_z$ (% load) | $|\Delta F_z|$ (% 50 N / 80 N) | $\Delta F_x$ (N) | $\Delta F_y$ (N) | $\Delta M_x$ (mN·m) | $\Delta M_y$ (mN·m) | $\Delta M_z$ (mN·m) | $\Delta b_{\mathrm{T1}}$ (N-eq) | $\Delta b_{\mathrm{T2}}$ (N-eq) |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **5 min** | `20:51` | `-1.64` | `+0.012%` | `0.003 / 0.002%` | `+0.040` | `-0.008` | `+5.82` | `+1.33` | `-3.04` | `(-0.020, +0.050, -0.030)` | `(-0.038, -0.013, +0.005)` |
| **10 min** | `20:56` | `-6.26` | `+0.046%` | `0.013 / 0.008%` | `+0.067` | `-0.020` | `+7.23` | `-0.29` | `-4.10` | `(-0.012, +0.056, -0.048)` | `(-0.060, -0.012, +0.011)` |
| **15 min** | `21:01` | `-11.42` | `+0.084%` | `0.023 / 0.014%` | `+0.092` | `-0.022` | `+5.14` | `+0.16` | `-7.29` | `(-0.016, +0.043, -0.036)` | `(-0.088, -0.025, +0.008)` |
| **30 min** | `21:16` | **`-22.91`** | **`+0.168%`** | **`0.046 / 0.029%`** | `+0.158` | `-0.006` | `+3.12` | `-5.00` | `-14.26` | `(+0.017, +0.011, -0.049)` | `(-0.146, -0.062, +0.014)` |
| **1 h** | `21:46` | **`-27.43`** | **`+0.202%`** | **`0.055 / 0.034%`** | `+0.251` | `-0.018` | `+9.28` | `-6.12` | `-24.79` | `(+0.012, +0.058, -0.093)` | `(-0.245, -0.106, +0.011)` |
| **2 h** | `22:46` | `-25.21` | `+0.185%` | `0.050 / 0.032%` | `+0.438` | `-0.000` | `+15.12` | `-12.35` | `-41.38` | `(+0.040, +0.092, -0.153)` | `(-0.407, -0.193, +0.035)` |
| **4 h** | `00:46` | `-31.60` | `+0.232%` | `0.063 / 0.040%` | `+0.743` | `+0.014` | `+22.71` | `-21.57` | `-66.01` | `(+0.078, +0.136, -0.240)` | `(-0.667, -0.316, +0.081)` |
| **8 h** | `04:46` | `-59.92` | `+0.440%` | `0.120 / 0.075%` | `+1.251` | `+0.042` | `+36.76` | `-37.39` | `-103.67` | `(+0.136, +0.211, -0.399)` | `(-1.083, -0.508, +0.176)` |
| **12 h** | `08:46` | `-96.95` | `+0.712%` | `0.194 / 0.121%` | `+1.657` | `+0.069` | `+43.89` | `-48.29` | `-133.68` | `(+0.168, +0.243, -0.499)` | `(-1.414, -0.663, +0.253)` |
| **Peak (13.75 h)** | `10:32` | **`-122.19`** | **`+0.898%`** | **`0.244 / 0.153%`** | — | — | — | — | — | 60 s smoothed extremum | Midday warming begins after `11:46` |
| **End (16.66 h)** | `13:26` | **`-104.40`** | **`+0.767%`** | **`0.209 / 0.131%`** | **`+2.037`** | **`+0.131`** | **`+53.39`** | **`-62.25`** | **`-153.72`** | `(+0.230, +0.287, -0.613)` | `(-1.674, -0.792, +0.370)` |

*At end of hold (`16.66 h`), cross-axis drifts as `%` of the nominal M2 box half-widths (`40/40/80 N`, `3/3/5 N·m`) are: `|ΔFz| = 0.131%`, `|ΔFy| = 0.328%`, `|ΔMx| = 1.78%`, `|ΔMy| = 2.08%`, `|ΔMz| = 3.07%`, `|ΔFx| = 5.09%`. (Relative to `50 N / 3 N·m` FS: `|ΔFz| = 0.209%`, `|ΔFy| = 0.262%`, `|ΔFx| = 4.07%`, `|ΔMx| = 1.78%`, `|ΔMy| = 2.08%`, `|ΔMz| = 5.12%`.)*

---

## 4. Viscoelastic Model Fits & Physics Decomposition

### 4.1 First-Hour $F_z$ Creep Models (Before Overnight Diurnal Thermal Regime)

Fitted to compressive drift $y(t) = -(F_z(t) - F_{z,0})$ in `mN` (`t = 0` at settled load `23.15 s`):

| Window & Model | Formula | Fitted Parameters | $R^2$ | RMSE (mN) |
| --- | --- | --- | ---: | ---: |
| `0–30 min` Kelvin–Voigt (free) | $a + A(1 - e^{-t/\tau})$ | $a=-4.45\,\mathrm{mN},\; A=65.05\,\mathrm{mN},\; \tau=3197\,\mathrm{s}$ | **`0.9670`** | `1.49` |
| `0–30 min` Logarithmic (free) | $a + b\ln(1 + t/\tau)$ | $a=-4.37\,\mathrm{mN},\; b=55.55\,\mathrm{mN},\; \tau=2734\,\mathrm{s}$ | **`0.9664`** | `1.50` |
| `0–30 min` Findley (free) | $c_0 + c\,t^n$ | $c_0=-4.45\,\mathrm{mN},\; c=0.0421\,\mathrm{mN/s}^n,\; n=0.870$ | **`0.9637`** | `1.56` |
| `0–60 min` **Kelvin–Voigt (free)** | $a + A(1 - e^{-t/\tau})$ | $a=-6.26\,\mathrm{mN},\; A=37.37\,\mathrm{mN},\; \tau=1298\,\mathrm{s}\;(21.6\,\mathrm{min})$ | **`0.9743`** | **`1.55`** |
| `0–60 min` Kelvin–Voigt (zero-anchored) | $A(1 - e^{-t/\tau})$ | $A=36.10\,\mathrm{mN}\;(0.265\%\text{ load}),\; \tau=2075\,\mathrm{s}\;(34.6\,\mathrm{min})$ | **`0.9438`** | `2.29` |
| `0–60 min` Logarithmic (free) | $a + b\ln(1 + t/\tau)$ | $a=-6.88\,\mathrm{mN},\; b=15.87\,\mathrm{mN},\; \tau=379\,\mathrm{s}$ | **`0.9589`** | `1.95` |
| `0–60 min` Findley (free) | $c_0 + c\,t^n$ | $c_0=-14.77\,\mathrm{mN},\; c=2.122\,\mathrm{mN/s}^n,\; n=0.375$ | **`0.9439`** | `2.28` |
| `0–60 min` Burgers (free) | $a + A(1 - e^{-t/\tau}) + v t$ | $R^2 = 0.9790$, RMSE = `1.40 mN` (over-parameterized on 60 min) | `0.9790` | `1.40` |

### 4.2 Unloaded Tier-2 Bolt-Seat Relaxation Witness (Full `16.66 h`)

| Channel | Model | Fitted Parameters | $R^2$ | RMSE (mN-eq) |
| --- | --- | --- | ---: | ---: |
| `T2_1` (unloaded) | **Logarithmic** $a + b\ln(1+t/\tau)$ | $a=+41.0\,\mathrm{mN},\; b=1232.9\,\mathrm{mN},\; \mathbf{\tau = 5.97\,\mathrm{h}}$ | **`0.99947`** | **`10.5`** |
| `T2_1` (unloaded) | Findley $c_0 + c\,t^n$ | $c_0=-97.3\,\mathrm{mN},\; c=2.764,\; n=0.589$ | `0.99837` | `18.3` |
| `T2_2` (unloaded) | **Logarithmic** $a + b\ln(1+t/\tau)$ | $a=+13.6\,\mathrm{mN},\; b=580.2\,\mathrm{mN},\; \mathbf{\tau = 5.79\,\mathrm{h}}$ | **`0.99838`** | **`8.7`** |
| `T2_2` (unloaded) | Findley $c_0 + c\,t^n$ | $c_0=-55.0\,\mathrm{mN},\; c=1.425,\; n=0.583$ | `0.99771` | `10.4` |
| `T2_3` (unloaded) | Linear / Findley ($n=1.000$) | Steady rate $+21.8\,\mathrm{mN/h}$ | `0.99343` | `8.6` |

**Smoking-gun cross-session proof:** Comparing the unloaded `zero_mean` vectors recorded *before* the creep test even began:
- `a3` (`~19:27` local) → `a4` (`~20:38` local, **unloaded**): `T2_1 = +11,898 cnt` (`-0.521 N`), `T2_2 = +3,307 cnt` (`-0.145 N`), `T2_3 = -3,079 cnt` (`+0.135 N`).
- `a3` → `creep start` (`20:46` local, **unloaded, ~1.3 h**): `T2_1 = +14,688 cnt` (`-0.644 N`), `T2_2 = +2,399 cnt` (`-0.105 N`), `T2_3 = -4,344 cnt` (`+0.190 N`).
- `creep start` → `creep end` (`16.66 h`): `T2_1 = +37,515 cnt` (`-1.644 N`), `T2_2 = +18,050 cnt` (`-0.791 N`), `T2_3 = -8,557 cnt` (`+0.375 N`).

In classic polymer viscoelastic bolt-preload relaxation $\Delta\sigma(t) \propto \ln((t + t_{\mathrm{age}})/t_{\mathrm{age}}) = \ln(1 + t/t_{\mathrm{age}})$, the fitted time constant $\tau \approx 5.8\text{--}6.0\,\mathrm{h}$ on two independent lower-tier channels (`T2_1`, `T2_2`) directly reflects the **assembly age $t_{\mathrm{age}}$ of the freshly bolted M2 PLA sensor** at $t=0$! Because the lower tier forms a statically-indeterminate closed horizontal ring (Base ↔ 3 tangential load cells ↔ Mid-Plate), relaxing bolt preload and differential PLA/aluminum thermal expansion ($\Delta\alpha \approx 45\,\mathrm{ppm/K}$) couple directly into $F_x, F_y, M_z$. In contrast, on the vertically loaded upper tier, `T1_1` (`+0.230 N`), `T1_2` (`+0.287 N`), and `T1_3` (`-0.613 N`) drifted with **opposite signs**, partially canceling in $F_z$ (`-0.104 N`) while leaving the differential load-step sensitivity invariant to `0.039%`.

---

## 5. Post-Unload Zero-Return & Viscoelastic Recovery

| Recovery Window (relative to cylinders off at `60,008.8 s`) | Spacer State | Observed $F_z$ (`a3`, mN) | Matched-Spacer $F_z$ (`a3`, mN) | % of Applied Load | $F_x$ (N) |
| --- | --- | ---: | ---: | ---: | ---: |
| `t_off + 0.5 s` (`60008.85–60009.75 s`) | **On** (exact tare match) | **`-99.07`** | **`-99.07`** | **`0.728%`** | `+2.004` |
| `t_off + 2 s` (`60010.35–60012.50 s`) | Off (just removed) | `-74.82` | `-99.30` | `0.730%` | `+2.003` |
| `t_off + 10 s` (`60016.5–60021.5 s`) | Off | `-75.92` | `-100.40` | `0.738%` | `+1.941` |
| `t_off + 60 s` (`60064.0–60074.0 s`, quiet) | Off | `-76.58` | `-101.05` | `0.742%` | `+2.008` |
| `t_off + 120 s` (`60120.0–60138.0 s`, quiet) | Off | `-77.06` | `-101.54` | `0.746%` | `+2.019` |
| `t_off + 350 s` (`60353.0–60365.5 s`, pre-re-add) | Off | `-75.84` | `-100.31` | `0.737%` | `+2.013` |
| **`t_off + 360 s` (`60367.0–60371.7 s`, re-added #1)** | **On** (exact tare match) | **`-100.99`** | **`-100.99`** | **`0.742%`** | **`+2.015`** |
| `t_off + 368 s` (`60375.7–60377.5 s`, re-added #2) | **On** (exact tare match) | `-103.06` | `-103.06` | `0.757%` | `+2.014` |
| `t_off + 425 s` (`60422.0–60446.0 s`, final quiet) | **On** (exact tare match) | `-95.83` | `-95.83` | `0.704%` | `+1.673` |

*Note: Between `t_off + 16 s` and `t_off + 445 s`, discrete desk/cable handling perturbations shifted $F_x$ transiently between its undisturbed value (`+2.014 N`) and `+1.40–1.67 N`, producing a minor `~+5–13 mN` lateral-to-vertical cross-talk offset in $F_z$. All four spacer step measurements and the key zero-return checkpoints (`+0.5 s`, `+60 s`, `+350 s`, `+360 s`) were evaluated at identical undisturbed $F_x = +2.01 \pm 0.01\,\mathrm{N}$.*

---

## 6. Ready-to-Paste LaTeX Summary for Paper v1.3 (Table 4 & Section 3.2/4)

### Table 4 Entries (M2 Multi-Hour Creep & DAQ Stability)
```latex
Continuous DAQ streaming reliability & $16.79\,\mathrm{h}$, $5{,}200{,}788$ frames ($86.02\,\mathrm{Hz}$), $0$ gaps, $0$ \texttt{-1} glitches, $0$ faults, \texttt{read\_us} $=64\,\mu\mathrm{s}$ (max $70\,\mu\mathrm{s}$) \\
Unloaded 86 Hz noise SD ($C_{\mathrm{R2}}$, $15\,\mathrm{s}$) & $F_{x,y,z}: 5.4, 5.9, 6.8\,\mathrm{mN}$; $M_{x,y,z}: 0.73, 0.46, 0.58\,\mathrm{mN{\cdot}m}$ ($83\text{--}89$ counts median 1-s SD) \\
Sustained $F_z$ creep ($1367.1\,\mathrm{g}$ on $C_0$) & $0.168\%$ ($-22.9\,\mathrm{mN}$) at $30\,\mathrm{min}$; $0.202\%$ ($-27.4\,\mathrm{mN}$) at $1\,\mathrm{h}$; $0.767\%$ ($-104.4\,\mathrm{mN}$, peak $0.898\%$) at $16.66\,\mathrm{h}$ \\
Load-on vs.\ load-off step invariance ($16.66\,\mathrm{h}$) & $\Delta|\Delta F_z| = 5.35\,\mathrm{mN}$ ($0.039\%$ of load, $C_{\mathrm{R2}}$); $3.85\,\mathrm{mN}$ ($0.029\%$, Route-1 $H_{\mathrm{M2}}$) \\
Matched-spacer post-unload zero offset & $-99.1\,\mathrm{mN}$ ($+0.5\,\mathrm{s}$) / $-101.0\,\mathrm{mN}$ ($+6\,\mathrm{min}$, $0.74\%$ of load; $95\text{--}97\%$ persistent zero drift) \\
```

### Suggested Figure Caption (`paper/v1.3/figures/m2_creep_study.pdf`)
> **Figure X.** Overnight (`16.79 h`, `5.20 × 10⁶` frames at `86.02 Hz`, zero glitches/gaps) static creep and drift characterization of the assembled M2 PLA sensor under a centered `1367.1 g` (`Fz = -13.41 N`) deadweight on $C_0$. **(a)** Vertical force drift $\Delta F_z$ relative to the initial settled hold ($F_{z,0} = -13.61\,\mathrm{N}$ via frozen $C_{\mathrm{R2}}$): `0.17%` of load (`-22.9 mN`) at `30 min`, `0.20%` (`-27.4 mN`) at `1 h` (inset: Kelvin–Voigt fit, $R^2 = 0.974$), peaking at `0.90%` (`-122 mN`) at `10:32` before midday warming returns it to `0.77%` (`-104 mN`, `0.13%` of the `80 N` nominal box) at `16.66 h`. **(b)** Unloaded cross-axis drifts ($\Delta F_x \to +2.04\,\mathrm{N}$, $\Delta M_z \to -154\,\mathrm{mN{\cdot}m}$, $|\Delta M_{x,y}| \le 62\,\mathrm{mN{\cdot}m}$). **(c)** Channel-level physics decomposition into equivalent force drift $\Delta b_j$: unloaded lower-tier witness channels `T2_1–T2_3` drift `3×–7×` more than loaded upper-tier channels `T1_1–T1_3`, following logarithmic post-assembly bolt-seat relaxation ($R^2 = 0.9995$, $\tau = 6.0\,\mathrm{h}$ on `T2_1`), whereas `T1_1–T1_3` drift with opposing signs that partially cancel in $F_z$. **(d1)** Full-rate `86 Hz` two-cylinder loading transient (`-15.02 N` peak, settled in `0.85 s`). **(d2)** Post-unload `86 Hz` zero-return and spacer re-addition zoom, resolving the `24.5 mN` (`2.46 g`) spacer step across four transitions and confirming that the matched-spacer zero offset (`-99.1` to `-101.0 mN`) accounts for `95–97%` of the overnight $F_z$ shift while the load-on/load-off step height remains invariant to `0.039%`.
