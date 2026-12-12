# Seat-Reinforced 3D-Printed Housing (`610 g` Recommended Build)

Support-free three-plate FFF PLA structure ($\varnothing 180 \times 104.7\,\mathrm{mm}$) housing six commercial $10\,\mathrm{kg}$ parallel-beam load cells ($80 \times 12.7 \times 12.7\,\mathrm{mm}$).

## Recommended Multi-Plate Project
- **`R4H_compact_ft_sensor_M2_nominal_3plates_X1C.3mf`** — Ready-to-slice 3-plate Bambu Studio / OrcaSlicer project (`0.4 mm` nozzle, `0.20 mm` layers, **0 supports**, 4 perimeter wall loops solidifying the $2.3\,\mathrm{mm}$ radial-release leaf blades, $15\%$ grid bulk core, and 18 coaxial $R = 20\,\mathrm{mm}$ $100\%$-rectilinear bolt-seat modifier cylinders; `609.51 g` sliced PLA, `12.18 h` total print time). Per-object infill modifiers are locked to prevent slicer profile resets.
- `parts/{base,mid_plate,deck,assembly}.{stl,step}` — Standalone watertight plate STLs and STEP CAD solids for any printer with a $\ge 185 \times 185\,\mathrm{mm}$ build plate.
- `{base,mid_plate,deck}_m2_modifiers.stl` — Cylindrical $R = 20\,\mathrm{mm}$ local $100\%$-infill bolt-seat modifier volumes.
- `three_plate_slice_verification.png` & `R4H_m2_nominal_summary.json` — Verified sliced G-code toolpath cross-sections and mass/time breakdown across all three plates.
