# Compact 6-Axis TAL220 Sensor — Ready-to-Print M2 Project (4 Walls, 15% Grid + 100% Bolt-Seat Modifiers)

This folder contains the ready-to-print **M2** slicing project selected by the 29-case infill Pareto study (`paper/v1.1/infill_pareto_study.md`).

## Print Setup
- **Printer baseline**: Bambu Lab X1 Carbon, 0.4 mm nozzle (`0.20mm Standard @BBL X1C`), zero supports, no brim.
- **Global settings**: `4 wall loops`, `15% grid` sparse infill, `5 top / 3 bottom` shell layers (`0.20 mm` layer height), PLA.
- **Local `M2` modifiers**: `100% rectilinear` infill inside `R = 20 mm` (`Ø40 mm`) full-height vertical cylinders centered on all 18 load-cell seats and Base lugs (3 on Base, 9 on Mid-Plate, 6 on Deck).
- **Why M2**: Recovers **81–84% of full-solid stiffness** (`163.5–170.5 µm` full-box travel vs `137.7 µm` solid), lifts the first payload mode to **`63.6–65.0 Hz`**, and brings Base/Mid-Plate bolt-seat peak tensile stresses down to full-solid levels (`9.9 / 7.2 MPa`) while strictly dominating uniform `4 walls / 40%` infill.

## Verified Bambu Studio 02.07.01.62 Slicing Summary

| Plate | Part | M2 Modifiers | M2 Filament (g) | M2 Print Time | 4w/15% Control (g) | Added PLA (g) |
|---|---|---:|---:|---:|---:|---:|
| Plate 1 | `base.stl` | 3 × Ø40 mm | 182.8 | 3h 41m | 145.3 | +37.5 |
| Plate 2 | `mid_plate.stl` | 9 × Ø40 mm | 358.2 | 6h 52m | 221.9 | +136.2 |
| Plate 3 | `deck.stl` | 6 × Ø40 mm | 68.5 | 1h 37m | 51.7 | +16.8 |
| **Total** | **All 3 plates** | **18 cylinders** | **609.5** | **12h 11m** (`12.18 h`) | **418.9** | **+190.6** |

## Files
- **`compact_ft_sensor_M2_3plates_X1C.3mf`**: Open directly in Bambu Studio or OrcaSlicer (3 plates pre-configured and already verified by slicing; switch printer/filament preset if using a different Bambu/Klipper printer while keeping the per-part modifier tree).
- **`base_m2_modifiers.stl`, `mid_plate_m2_modifiers.stl`, `deck_m2_modifiers.stl`**: Standalone print-frame modifier meshes sharing the exact origin of `v2/cad/nested_2tier_compact/{base,mid_plate,deck}.stl` for PrusaSlicer / Cura (`Right-click part -> Add Modifier -> Load...`, set infill `100% rectilinear`).
- **`m2_slice_verification.png`**: Mid-height Bambu Studio G-code toolpath overlay confirming 4 perimeter loops, 15% grid bulk, and 100% rectilinear infill inside every modifier zone.
- **`m2_slice_summary.json`**: Machine-readable slicing audit and exact CAD/print-frame modifier coordinates.

## Reproducing
```bash
python3 paper/v1.1/scripts/build_m2_print_project.py
```
