# Experimental Bench Recordings (`bench/data/`)

All recordings stream synchronous 6-channel 24-bit HX711 frames (`>80 Hz` rate-link mode, `86.02 Hz` measured) from the dual-core ESP32 shared-clock firmware (`460,800 baud`).

## Primary Datasets (Recommended `610 g` Seat-Reinforced Housing & Six-Beam Batch)
- **`isolated_beams_a7/`** — Pre-assembly five-step cantilever deadweight characterization (`0 -> 486.1 g -> 972.2 g -> 486.1 g -> 0`; `4.767 N` and `9.534 N`, `30/30` captures accepted) of all six unmarked commercial $10\,\mathrm{kg}$ parallel-beam load cells paired with their dedicated HX711 channels (`CV = 1.27%`, `2.91%` peak-to-peak sensitivity spread).
- **`seat_reinforced_610g_a10/`** — Full guided multi-axis calibration and holdout validation on the recommended `609.5 g` seat-reinforced PLA housing equipped with the `2.09 mm` (`13.2 g`) central hub spacer:
  - `guided_bench_v2_run_2026-12-10T15-26-16-900Z.json` & `*_raw.csv` (`20,326` accepted frames across `125` captures: `15` independent multi-axis deadweight holdouts at $O$ and $R_{\mathrm{dw}} = 68.0\,\mathrm{mm}$ + hysteresis and $4\times$ reseating loops, `45` cardinal uniaxial force-gauge + live webcam-OCR calibration pushes across 15 stations, and `16` held-out $45^\circ$ diagonal check pushes).
  - `seat_reinforced_610g_calibration.json` — Ready-to-import calibration profile for `webapp/index.html`.
  - `benchmark_verification.json` — Strictly causal ($t_{\mathrm{zero}} \le t_{\mathrm{load}}$) accuracy, hysteresis, repeatability, and 1,000-trial protocol-matched Monte Carlo summary produced by `../scripts/verify_benchmark_metrics.py`.

## Secondary Datasets (`373.3 g` Sparse-Infill Housing & Endurance Log)
*(Directories prefixed `m2_*` were recorded on the secondary `373.3 g` sparse-infill housing prior to the 3MF internal modifier audit; see `../../cad/sensor_sparse_373g/` and `../../simulation/data/sparse_373g_fem_model.json`.)*
- **`m2_fixture_a6/`** — 15-step eccentric deadweight cradle schedule (`486.1 g` and `972.2 g` at $O$ and $R_{\mathrm{dw}} = 68.0\,\mathrm{mm}$) used alongside `seat_reinforced_610g_a10` for the bidirectional two-housing continuum-FEM coordinate-twist validation (`-25.23 deg -> -0.12 deg` twist cancellation, `7.63%` six-output Level-1 FEM error).
- **`m2_creep_16h/`** — Overnight `16.79 h` (`5,200,788` consecutive frames at `86.024 Hz`, **0** `-1` spikes, **0** sequence gaps) sustained centered deadweight test (`1,367.1 g = 13.41 N` applied load; `0.17%` drift at `30 min`, `0.77%` at `16.66 h`, `0.039%` load-on/load-off step invariance).
- **`m2_spider_a2/`, `m2_spider_a3/`, `m2_deadweight_a4/`, `m2_level_cord_a5/`, `pilot_dec04_2w15/`** — Exploratory unspaced spider, stacked deadweight, horizontal cord-pull, and early `2w/15%` pilot recordings.
