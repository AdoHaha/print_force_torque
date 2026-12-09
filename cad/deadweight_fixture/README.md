# Deadweight Centering Fixture Kit (Dimple Calibration Spider)

Support-free, 3D-printable PLA fixtures for repeatable (`< 0.1 mm`) placement of cylindrical calibration weights (`Ø40.27 mm` Cyl. A and `Ø43.86 mm` Cyl. B, alone or coaxially stacked) on `calibration_kit/print_stl/deck_cal_spider.stl`.

## Files
- `arm_dw_cradle.stl` / `.step` — Slip-on cardinal arm cradle (**`R_CoM = 68.00 mm`** on all 4 arms `±X, ±Y`; registers on `20.00 mm` arm width, `88.00 mm` end-face, and `72.00 mm` stiffening ring).
- `center_dw_cradle.stl` / `.step` — Center `C0` cradle (`(0, 0)`, locates via two `Ø3.80 mm` pins into Spider hub sockets at `(±22.0, 0.0)`, clears `0.80 mm` embossed labels by `0.725 mm`).
- `stack_ring_A_to_B.stl` / `.step` — Coaxial stacking adapter placing Cyl. B (`Ø43.86 mm`) concentrically on top of Cyl. A (`Ø40.27 mm`).
- `build_deadweight_fixtures.py` — Parametric Gmsh/OpenCASCADE generator + 3D Boolean interference audit + Slic3r audit + MuJoCo visual verification script.
- `deadweight_fixtures_preview.png` / `.pdf` — Visual assembly, print-bed orientation, cross-sections, and mass/time table.
- `deadweight_fixtures_audit.json` — Complete programmatic verification metrics (`0.00 mm³` interference across all configurations).

## Printing & Usage
- **Supports:** None (`0` supports, `0` bridges, max overhang `45.0°`).
- **Orientation:** Print `arm_dw_cradle` and `center_dw_cradle` **rim-down**; print `stack_ring_A_to_B` **upright**.
- **Material:** ~`29.2 g` PLA total at 25% infill (`11.7 g` + `9.9 g` + `7.6 g`).
- **Taring:** Seat the empty cradle on the Spider **before** clicking Tare/Capture Zero so the cradle mass cancels identically. When stacking `A + B`, weigh the printed `stack_ring_A_to_B` and add its mass (~`7.6 g`) to `1367.1 g`.

See [notes/m2-bench-calibration-2026-12-08.md](../../notes/m2-bench-calibration-2026-12-08.md) for the exact wrench table and full test protocol.
