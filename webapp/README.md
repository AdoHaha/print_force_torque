# Browser-Local Web Serial Acquisition & Calibration App (`webapp/`)

Zero-backend client-side ES module suite running directly in Chromium/Chrome over `HTTPS` (hosted live on GitHub Pages) or `http://localhost` via the Web Serial API (`460,800 baud`, `86.0 Hz` shared-clock readout):
- **Live Dashboard:** <https://adohaha.github.io/print_force_torque/>
- **Guided Calibration & Webcam OCR Wizard:** <https://adohaha.github.io/print_force_torque/guided-bench.html>

## Entry Points
- **`index.html`** — Main live six-axis readout dashboard, stream-health & polarity check (`'?'` on-demand query), unloaded baseline zeroing (`r_0`), precomputed continuum-FEM decoders, portable `.json` calibration profile import/export (`localStorage` auto-persistence), `.csv` raw logging, and interactive 6-DOF Docking Game.
- **`guided-bench.html`** — Step-by-step illustrated calibration & validation wizard:
  1. Isolated six-beam cantilever deadweight pre-calibration ($K_{\mathrm{beam}}$);
  2. Assembled multi-axis deadweight holdout, hysteresis, and reseating loops (with `$2.09 mm` central hub spacer elevation support);
  3. Full $6\times 6$ uniaxial force-gauge spider calibration ($C_{\mathrm{fit}}$) and $45^\circ$ diagonal station checks with live USB-webcam seven-segment LCD optical character recognition (OCR, median-absolute-deviation outlier filtering, and automatic hold quality control).
- **`profiles/seat_reinforced_610g_calibration.json`** — Ready-to-load calibrated profile for the `610 g` seat-reinforced sensor (`45` cardinal fit pushes + `15` deadweight & `16` diagonal holdouts).

---

# TAL220 Sensor Bench

A browser-local dashboard for the six-channel ESP32 HX711 stream. The app serves static files and keeps readings and calibration on this computer.

## Run locally

From the repository root, start the server and open http://127.0.0.1:8765/ in desktop Chrome or Edge.

```sh
python3 -m http.server 8765 --bind 127.0.0.1 --directory webapp
```

Click **Connect USB** and select the CP2102 USB-to-UART Bridge Controller. Close any serial monitor that already has the port open. The browser uses Web Serial over USB at 460800 baud. The host driver already exposes this board as a serial port. [Chrome Web Serial documentation](https://developer.chrome.com/docs/capabilities/serial/)

The first visit starts in **Demo mode**. A separate demo calibration makes it possible to practice with synthetic data. Use **Apply to demo** after entering a known wrench, then capture that load.

## Shuttle docking game

Open [Docking game](http://127.0.0.1:8765/#docking) in the bench. Click **Connect USB** if the sensor is disconnected, select the CP2102 adapter, and choose **TAL220 USB sensor** if needed. The game starts with the unloaded zero stored in the calibration. If the shuttle drifts at rest, release the fixture and click **Tare sensor** to measure a fresh zero.

Push along the fixture axes to translate the shuttle. Twist or tip the deck to rotate it about those same axes. Release the fixture to hold the current pose. Match the orange outline for each of the four targets and hold the alignment for about half a second. The axis panel shows the filtered wrench values and signed commands. **Sensitivity** changes the response to a given load, and **Dead zone** changes how much load it takes to start moving.

Drag the arena with a mouse or one finger to orbit the camera. You can also focus the arena and use the arrow keys. Use **Reset camera** to return to the starting view. The camera only changes the view. Flight controls use the same arena axes throughout.

The bundled decoder is the pull-corrected evening fit from 3 December 2026 for firmware mask `0x00`. **Calibration → Load calibration JSON** inside the game accepts a fitted hardware export from the bench. Changing the profile or reconnecting USB resets the game to the saved zero. The game has its own tare, and switching between bench tabs shares the existing serial connection. [Source calibration and its physical assumptions](../notes/spider-calibration-2026-12-03.md#evening-run-with-an-offset-pull)

Select **Keyboard** for a hardware-free run. Use **A/D**, **S/W**, **Q/E** for −/+ translation on X, Y, Z and **I/K**, **U/O**, **J/L** for −/+ rotation on X, Y, Z. [Control equations and MuJoCo replay](../notes/tal220-docking-game.md)

## Live view

- View raw ADC counts or relative bridge traces, select channels, and change the visible time window. **Tare display** averages the most recent 0.4 s and sets a temporary origin for relative counts and the calibrated wrench.
- The frame rate comes from ESP32 timestamps. Read burst duration comes from the firmware's `read_us` field. Device faults are firmware-reported events. Their summary identifies the affected channel and GPIO.
- **Pause** freezes the visible history while acquisition continues. **Export CSV** saves the selected window, up to 60 s. It includes the firmware sequence, device timestamp, burst duration, six raw counts, and the six wrench estimates when a fit is active.

## Check axes and polarity before calibration

Connect USB and open **Polarity check**. Select the mounted Spider or **Deck by hand**. Use the fixture's physical $+X$ axis at the `T1_1` radial sector and $+Y$ at 90° counterclockwise as viewed from above. Secure the Base and capture the unloaded fixture, a centered downward load, and four inward radial pushes around the fixture. The Dimple Spider uses center 0 and radial stations 1–4. The M6 Spider uses center 1 and radial ports 6–9. The map highlights the contact point and shows the push direction. The loads may have different magnitudes, and the camera can stay off.

The centered load checks upper-tier signs. The horizontal loads compare all lower-tier channel orders and polarities. The comparison uses the directions of $[F_x,F_y,M_z/(0.060\,\mathrm{m})]$ from the lower-tier bridge signals, since an in-line push has near-zero yaw. The results show the geometry decoder's current horizontal axis angle and the suggested channel mapping when the measured patterns give a clear match. The check assumes the upper-tier channel order and the physical axis marks are correct. Verify a suggested lower-tier swap against the wiring. **Apply geometry polarities** saves the sign corrections when the lower-tier order matches. The full wrench fit uses the raw channels and absorbs fixed inversions and permutations as long as wiring stays consistent throughout calibration.

For the pilot → firmware → calibration workflow, export the check CSV and use the proposed `-DBELKI_T_BRIDGE_POLARITY_MASK=…` flag when all six signs are resolved and the channel order matches. Update the [ESP32 build settings](../firmware/esp32-hx711/README.md), disconnect USB in the browser, and upload the new firmware. Reconnect and repeat the pilot to verify the direction and polarity. Calibration sessions and Geometry settings are saved separately by firmware polarity mask. Capture an unloaded zero with the final firmware before starting the full wrench fit.

In the ideal model, the three lower tangent directions $u_i$ satisfy $\sum_i u_i u_i^\top = \tfrac32 I$. For a centered horizontal force $F$, their ideal bridge response is $b_i = \tfrac23 u_i^\top F$. Reversing one bridge therefore gives $\widehat F = (I-\tfrac43u_i u_i^\top)F$. Reversing `T2_1` yields $\cos^{-1}(2/\sqrt7)\approx40.9^\circ$ between the decoded responses to perpendicular X and Y pushes. In the compact PLA and PETG MuJoCo assemblies, the same injected flip gives 40.2°. The check recovers the injected flip and gives 90.0° with the corrected signs. [Model geometry and channel convention](../notes/tal220-nested-2tier-compact.md)

## Geometry estimate before calibration

Select **Geometry forces** or **Geometry moments** and use **Tare display** with the fixture unloaded. This uses the compact Ø180 mm layout. Leave the common gain $k$ blank to see unscaled proxies, or calibrate a single common gain $k$ (counts/N) by taring unloaded, placing a known weight (e.g. `500 g`) on top of the Deck, and clicking **Set k from weight**. The estimate assumes equal channel gains. In **Geometry settings**, choose the decoder model and set channel polarity by applying loads with known directions. The positive defaults follow the model's bridge convention.

Three single-$k$ models are available:
- **PLA FEM (2.45 GPa)** *(default)* and **PETG FEM (1.11 GPa)**: precomputed inverses of the fine 408k-tet coupled 3D continuum-FEM response (`v2/cad/nested_2tier_compact/fem_convergence.json`). These capture the bolted TAL220 gauge-center lever shift, Mid-Plate flexure load shunting, and compliant shear-to-tipping coupling.
- **Rigid line-force**: ideal pin-port approximation below.

Let $b_i=s_i(r_i-r_{0,i})$ be the tared count for channel $i$, with polarity $s_i\in\{-1,1\}$. All lengths below are in metres. Let $(x_i,y_i)$ be an upper live port and $\phi_i$ a lower sector azimuth. Under the ideal rigid line-force model, the estimated wrench about the flange center is:

$$
\begin{aligned}
\widetilde F_z &= \sum_{i=1}^{3} b_i, &
\widetilde M_z &= 0.060\sum_{i=1}^{3} b_{i+3}, \\
\widetilde F_x &= -\sum_{i=1}^{3}\sin\phi_i\, b_{i+3}, &
\widetilde F_y &= \sum_{i=1}^{3}\cos\phi_i\, b_{i+3}, \\
\widetilde M_x &= \sum_{i=1}^{3} y_i b_i + d\widetilde F_y, &
\widetilde M_y &= -\sum_{i=1}^{3} x_i b_i - d\widetilde F_x.
\end{aligned}
$$

The upper ports are rotations of $(0.060,-0.035)$ through $0^\circ,120^\circ,240^\circ$. Lower azimuths are $60^\circ,180^\circ,300^\circ$. For the inverted lower tier, positive model bridge force is Base-on-cell along $-e_t$, so the corresponding applied-load direction is $+e_t$. The last two terms shift the tipping moment from the upper port plane to the flange, $d=0.010$ m above it. [Compact fixture geometry and axes](../notes/tal220-nested-2tier-compact.md)

Entering a common gain $k$ in counts/N (or using **Set k from weight** with a known mass on the Deck) divides each result by $k$ for approximate SI readout. Individual cell gain spread, real clamping/print stiffness, and assembly offsets still affect the result, so use a full 6×6 calibration when `< 1–2%` accuracy is needed. CSV exports in a geometry mode label the estimates with a `geometry_` prefix and the selected units.

For a model check, I tared each archived compact MuJoCo assembly at rest, applied twelve signed pure world-frame wrenches at its flange ($\pm(3,3,5)$ N·m and $\pm(40,40,80)$ N, 0.24 s settle per case), and passed the settled newton-equivalent bridge signals to the browser decoder (moment components divided by 0.080 m before taking norms):
- **Rigid line-force**: relative wrench error ranged from `0.51%` to `28.22%` for PLA and `0.65%` to `25.77%` for PETG (low end: centered $F_z$; high end: tipping moment).
- **Matched coupled FEM (`PLA FEM` / `PETG FEM`)**: relative wrench error dropped to `0.000%`–`0.019%` for PLA and `0.000%`–`0.039%` for PETG (`1.75%` RMS across all 64 rated corners even when applying `PLA FEM` to the 2.2× softer PETG model). Physical error also depends on real cell-to-cell gain spread and assembly. [MuJoCo models and inputs](../v2/cad/nested_2tier_compact/)

## Calibrate the assembled fixture

1. Connect the hardware and open **Calibration**. Let the unloaded fixture settle and select **Capture zero**. This six-channel average remains fixed for the captured loads. **Tare display** is a separate, temporary offset.
2. Apply a known load, enter all six signed wrench components about the unloaded flange center, and choose **Capture load**. Component order is $(M_x,M_y,M_z,F_x,F_y,F_z)$. Moments are in N·m and forces are in N. The weight helper computes $F = mg\hat{d}$ and $M = p \times F$, using $g = 9.80665\,\mathrm{m/s^2}$ and a lever position $p$ measured from the flange center. A vertical deadweight can excite $M_x,M_y,F_z$. Add other directions and a known $M_z$ load or couple to span all six axes.
3. Use at least six independent **Fit load** cases. Repeated cases at different magnitudes and both signs add redundancy. Add separate **Validation load** cases and inspect the per-axis held-out RMS errors after fitting. Captures save raw means, spreads, and frame counts. Saturation, interrupted timing, and reported device faults cancel active captures.
4. Choose **Fit calibration**, then choose **Forces** or **Moments** in the live view. Calibration sessions are saved in browser storage by source. **Export JSON** saves both the capture data and the fitted decoder for reuse. The JSON is portable through **Import JSON**.

The app fits $\widehat{W} = C(r-r_0)$, where $r$ contains the six bridge counts in firmware channel order and $r_0$ is the captured zero. The least-squares fit uses column-scaled bridge readings and an orthogonal decomposition. It requires full rank in both the applied wrenches and measured bridge directions. The displayed condition number describes the scaled bridge matrix. A high value calls for better independent excitation. A calibration with only the minimum fit loads can show very low training residuals, so use held-out loads to assess accuracy.

## Guided Spider calibration with the bistable trigger (no camera)

1. Print the [String-Pull Spider](../calibration_kit/bistable_trigger/print_stl/deck_cal_spider_string.stl) (zero supports, reuses the 6× M6 Deck holes; adds `Ø2.5 mm` radial and tangential through-bores alongside the existing `Ø3.2 mm` vertical bores) and one of the [v2 monolithic bistable triggers](../calibration_kit/bistable_trigger_v2/README.md).
2. Break in the trigger with 15–20 snaps, then measure its snap force 5–6 times against known weights or the SF-50 in **PEAK** mode using a steady **2–3 s** pull cadence.
3. Connect the TAL220 over USB, open **Spider calibration**, and leave **Method** set to **Bistable trigger (no camera)** and **Spider** set to **String-Pull Spider (0–8)**. Enter your calibrated force `F_trig` (or expand the pre-calibration helper and paste the 5–6 readings to compute `mean ± SD` and `CV%`).
4. Secure the sensor Base firmly to the workbench with the Spider's `+X` mark aligned to `T1_1`. Click **Capture unloaded zero** once.
5. Prepare a ~250 mm low-stretch braided cord (Dyneema / fishing line) with a stopper knot (or M3 washer) on one end and a loop on the other:
   - **5 vertical `+Z` stations (`0`, `1–4 top`):** thread the cord from **underneath** up through the vertical bore (knot/washer below) and pull straight **UP (`+Z`)**.
   - **4 radial outward stations (`1–4 radial`):** thread the cord from inside the Spider ring **outward** through the radial tip bore (knot/washer inside) and sight the 250 mm cord straight along the arm.
   - **8 tangential stations (`1–4 CCW/CW`):** thread the cord through the side-to-side bore across the arm tip (knot/washer on the back face) and sight the cord horizontally perpendicular to the arm.
   *(If you already have the regular Dimple Spider mounted without side bores, the 5 vertical bores are identical; for horizontal pulls you can wrap a snug slip-loop around the arm tip at `R = 80 mm`, `z = +6 mm`.)*
6. Slip the cord loop into the trigger's anti-slip J-hook (or closed `Ø3.2 mm` tie-eye), click **Arm trigger pull**, and pull smoothly over **2–3 s** until the trigger snaps. The bench automatically detects the sharp drop, freezes the waveform trace with the detected pre-cliff peak sample, and enables **Add & next station** to step through all **17 fit stations** (plus optional 8 diagonal `45°` validation stations).
7. Click **Review & fit** (top right) and then **Fit calibration** in the Calibration tab. You can also test the entire workflow in **Demo mode** using **Simulate snap pull**.

## Guided Spider calibration with the SF-50 camera

1. Connect the TAL220 over USB, open **Spider camera**, and click **Start camera**. Mount the webcam on the distancer with the LCD upright. Set the SF-50 to newtons in live mode and check that the unloaded gauge reads **0.00 N**. If needed, drag a tight box around the three visible digits at zero, leaving room for the tens digit to the left. [SF-series display and operating modes](https://en.wzztx.com/rally-series/sf-digital-display-push-pull-meter)
2. Mount the Spider with its **+X** mark aligned to the fixture. Select the kit and station, then follow the highlighted contact point and direction. **Capture unloaded zero** optionally records the unloaded bridge baseline to include in subsequent exports. [Dimple Spider](../calibration_kit/README.md), [M6 Spider](../calibration_kit/alternative_twist_in/README.md)
3. Choose **Push** or **Pull along the same line**, then click **Start capture** and follow the arrow. Pull uses the opposite direction at the same station. For a tether at a different offset or height, enter its actual load in **Wrench calibration**. **Stop and save** keeps the samples recorded so far. The bench keeps the latest recording in browser storage, including incomplete recordings. **Save LCD frame** exports the current camera image for decoder troubleshooting.
4. Choose **Add to Wrench calibration** to calculate and add points from the saved recording. You can accumulate loads before measuring the unloaded zero. The zero is needed when fitting the calibration. **Export capture CSV** keeps a copy for offline analysis, with every decoded camera value, rejected read, bridge count, and any saved unloaded zero. **Import JSON** in Wrench calibration adds processed Spider load packages to the current session.

The LCD reader runs locally in the browser. The default digit box comes from OpenCV inspection of the mounted C920 at 1280 × 720. The reader uses the decimal point to track framing shifts and checks which seven-segment digit patterns match the clear segments. For a partly lit hundredths digit it exports the range and its midpoint. The CSV also records the detected arrow for review.

For each station, the signed reference wrench about the unloaded flange center is $W = [p\times (f\hat u),\ f\hat u]$, where $p$ is the station position in metres, $\hat u$ is its specified push direction, and $f$ is the camera force in newtons. This assumes the probe follows the guided load line. The kit's MuJoCo verification and station data document the nominal reference loads. [Applied loads and MuJoCo verification](../calibration_kit/data/mujoco_verification.json)

The app estimates the offset between the ESP32 and browser clocks from the least delayed USB receipt near the recording and preserves ESP32 sample spacing through USB batches. The CSV keeps both original USB timestamps and the camera timing. Offline analysis can estimate LCD delay by fitting $r_i(t-\tau)=a_i+g_i f_{\rm LCD}(t)$ for each channel and group the aligned samples by force. The recording is saved regardless of the fit result. [Browser video-frame timing](https://wicg.github.io/video-rvfc/)

The acquisition adapter delivers newline-delimited records to the dashboard. A future Bluetooth adapter can feed the same records into the same visualization and calibration code.

Run the protocol and calibration checks with `node --test webapp/tests/*.test.mjs`.
