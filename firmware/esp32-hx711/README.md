# Six XFW-HX711 modules on one ESP32

This PlatformIO project targets a classic dual-core ESP32 Dev Module (ESP32-WROOM-32). It streams six signed bridge counts per frame, using Channel A at gain 128. The column order follows the [nested two-tier TAL220 fixture](../../notes/tal220-nested-2tier-revised.md).

## Wiring

![Wiring schematic for the photographed ESP-WROOM-32 dev board and six XFW-HX711 modules](wiring.svg)

[PNG schematic](wiring.png) · [Editable SVG](wiring.svg) · [KiCad schematic](kicad/tal220-hx711.kicad_sch)

The [LaTeX wiring note](../../notes/tal220-hx711-wiring.tex) and [compiled PDF](../../output/pdf/tal220-hx711-wiring.pdf) record the bench connections, rate and noise trade-off, and calibration convention. From the repository root, run `pdflatex -output-directory=/tmp notes/tal220-hx711-wiring.tex` twice to rebuild the note.

Open [the KiCad project](kicad/tal220-hx711.kicad_pro) in KiCad 9. Keep the schematic, project, and local symbol library together with `sym-lib-table`.

With the Micro-USB connector on the left as in the photo, all wires to the ESP32 go to the top header. Use `3V3` at the right end and the `GND` next to `G13`. The schematic inset rotates this view with USB at the bottom. The [compact fixture channel map](channel-map.png) identifies the corresponding load cells.

| Fixture channel | Beam in the revised v2 fixture | XFW-HX711 `DT` to ESP32 header |
| --- | --- | ---: |
| `T1_1` | Upper, 0° | `G14` |
| `T1_2` | Upper, 120° | `G27` |
| `T1_3` | Upper, 240° | `G26` |
| `T2_1` | Lower, 58° | `G25` |
| `T2_2` | Lower, 178° | `G32` |
| `T2_3` | Lower, 298° | `G34` |

- Connect **`G13` to `SCK` on all six modules** and place a 10 kΩ pull-down from `G13` to `GND`. Keep the six `DT` wires separate. Add a **10 kΩ pull-up from `G34` to `3V3`** so a disconnected module reads as unready. `G34` lacks an internal pull resistor. Use short clock and ground runs for the six-module fanout. [ESP32 DevKitC pinout](https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32/esp32-devkitc/user_guide.html) · [ESP32 GPIO guide](https://docs.espressif.com/projects/esp-idf/en/latest/esp32/api-reference/peripherals/gpio.html)
- For direct GPIO wiring, power the modules from a 3.3 V rail sized for all six modules and bridges. Connect each TAL220 to its own module's `E+`, `E−`, `A+`, and `A−`. The HT drawing gives red, black, green, and white respectively. Measure `E+` to `E−` and record the actual excitation. The TAL220 datasheet specifies 5–10 V excitation, so a 3.3 V module supply is a bench configuration whose noise and sensitivity should be characterized. A module powered at 5 V needs level translation on both `DT` and `SCK` before connecting to the ESP32. [HX711 datasheet](https://cdn.sparkfun.com/assets/b/f/5/a/e/hx711F_EN.pdf) · [TAL220 datasheet](https://cdn.sparkfun.com/datasheets/Sensors/ForceFlex/TAL220M4M5Update.pdf)
- For the fastest mode, configure the **80 Hz position on every module**. On the pictured XFW-HX711 revision, move the zero-ohm link from `10Hz` to `80Hz` with power off. Check your PCB revision and verify that HX711 pin 15 (`RATE`) is tied to `DVDD` for 80 SPS or ground for 10 SPS. One module left at 10 SPS limits the whole set to roughly 10 frames/s. The firmware works with either rate. [XFW-HX711 board photo and rate link](https://community.infineon.com/gfawx74859/attachments/gfawx74859/CodeExamples/546/7/HX711_v0_0_B.pdf#page=10) · [HX711 datasheet](https://cdn.sparkfun.com/assets/b/f/5/a/e/hx711F_EN.pdf)

## Build, upload, and read

Run these commands from the repository root with PlatformIO installed.

```sh
pio run -d firmware/esp32-hx711
pio run -d firmware/esp32-hx711 -t upload
pio device monitor -d firmware/esp32-hx711
```

The UART uses 460800 baud, 8N1. Open the monitor and reset the board to capture the CSV header.

```csv
seq,t_us,read_us,T1_1,T1_2,T1_3,T2_1,T2_2,T2_3
```

- `seq` starts at zero and advances for every acquired frame. A gap indicates a full output queue. The timestamp gap gives the time lost when a converter stalls or the group resets.
- `t_us` is the ESP32 boot-relative time just before the shared read burst. `read_us` measures the burst and its short software guards. Compute the delivered frame rate from consecutive `t_us` values or over a longer window.
- The six counts are signed 24-bit values. Fault lines start with `# t_us=` and use GPIO-numbered bit masks. A `ready_timeout` identifies inputs that stayed high. A `protocol_error` identifies inputs that stayed low after pulse 25. The driver waits without clocking on a timeout. After a protocol error it resets the group and discards the first conversion to reselect A/128.
- The firmware prints `# bridge_polarity=0x00` once right after the boot CSV header, and on demand whenever the host sends `?` (or `p`/`P`) over USB serial. During normal streaming, only pure CSV sample rows (and fault comment lines, if any) are emitted.

## Bridge polarity

Use the [bench polarity pilot](../../webapp/README.md#check-axes-and-polarity-before-calibration) to determine which channels run opposite to the fixture model. Put its proposed `-DBELKI_T_BRIDGE_POLARITY_MASK=…` flag in [platformio.ini](platformio.ini) before building. Bits 0–5 correspond to `T1_1`, `T1_2`, `T1_3`, `T2_1`, `T2_2`, and `T2_3`. For example, `0x0C` reverses `T1_3` and `T2_1`. The shipped setting is `0x00`.

A selected signed count $r$ is transmitted as $-1-r$. This swaps the two saturation codes and reverses the tared count difference exactly. Disconnect the bench's USB connection before uploading. After reconnecting with the chosen mask, verify the pushes and capture a fresh zero before fitting the full calibration.

## Transfer timing and bench checks

Each HX711 holds its result when `DOUT` falls. If the six ready times are $t_1,\ldots,t_6$, the earliest group read is at $\max_i t_i$. The acquisition task sleeps until a GPIO interrupt sees all six low. Two consecutive register reads capture both GPIO banks during each shared high pulse. The 24 data pulses and gain pulse use about 50 µs of programmed delay plus GPIO and software overhead, the same pulse count as one HX711. UART formatting runs on the other core through a nonblocking acquisition queue. [HX711 serial timing](https://cdn.sparkfun.com/assets/b/f/5/a/e/hx711F_EN.pdf) · [ESP32 GPIO registers](https://documentation.espressif.com/esp32_technical_reference_manual_en.pdf)

The converters use their own oscillators on stock boards. Shared `SCK` parallelizes readout, while the ready-edge spread $\max_i t_i-\min_i t_i$ still matters under rapidly changing loads. Expect group cadence near the slowest converter's nominal 80 SPS (12.5 ms) or 10 SPS (100 ms), with actual timing measured from the stream. The HX711 datasheet gives about 50 ms or 400 ms of settling after reset at 80 or 10 SPS, respectively. [HX711 datasheet](https://cdn.sparkfun.com/assets/b/f/5/a/e/hx711F_EN.pdf)

### Phase-wrap spike protection and ESP32 erratum immunity

Because each HX711's internal $\Sigma$-$\Delta$ modulator runs continuously on its own free-running RC oscillator (not reset by the 25 `SCK` pulses), the faster converters periodically lap the slowest converter in phase. Without protection, a faster converter sitting ready for $\sim 11.5\,\mathrm{ms}$ can begin an internal conversion update and drive `DOUT` HIGH right before or inside the $64\,\mu\mathrm{s}$ shared `SCK` burst—producing a single-frame all-ones readout (`0xFFFFFF` = `-1` raw, which appears as a large spike in relative counts) while still ending HIGH after pulse 25. In addition, Espressif erratum **GPIO-3.14** can drop edge-triggered (`NEGEDGE`) interrupts when multiple pins share an ESP32 GPIO bank (here 4 pins in bank 0, 2 in bank 1), and `volatile int64_t` timestamps shared between an ISR and task can tear on 32-bit Xtensa. See [formal/HX711_DATASHEET_AUDIT.md](formal/HX711_DATASHEET_AUDIT.md) and the TLA+/TLC specification in [formal/HX711SharedClock.tla](formal/HX711SharedClock.tla).

[src/main.cpp](src/main.cpp) resolves these hazards at the bus protocol level (no value-based filtering, so genuine loads crossing `-1` are unaffected):
1. **Zero GPIO edge interrupts & single-owner brackets (`updateObservers`):** Dedicated Core 0 polls both GPIO banks every $20\,\mu\mathrm{s}$ (after a $1\,\mathrm{ms}$ post-burst FreeRTOS idle yield while all `DOUT` lines are high), recording qualified `HIGH -> LOW` ready-edge brackets $[l_i, u_i]$ with zero ISR/task races and full immunity to `GPIO-3.14`. Unknown boot-low or post-recovery-low levels are never assumed ready until a genuine `HIGH -> LOW` transition is observed.
2. **Fail-closed deadline admission gate (`waitForQualifiedWindow`):** Before touching `PD_SCK`, every channel must satisfy both datasheet $T_1$ ($\text{now} \ge \max_i(u_i) + 1\,\mu\mathrm{s}$) and the refresh deadline ($\text{now} + 1.5\,\mathrm{ms} < \min_i(l_i + L_i)$, with automatic 80 SPS / 10 SPS period detection). If the monotonic attempt deadline expires without a qualified window, the driver fails closed (`ReadyTimeout`) rather than clocking stale data.
3. **Atomic pre-clock re-check & post-reset settling (`captureBits`, `acquire`):** Re-checks `readDataLevels() == 0` inside `portENTER_CRITICAL(&clockLock)` immediately before pulse 1 (aborting with zero `SCK` pulses if any line went high) and discards post-reset frames for $\ge 80\,\mathrm{ms}$ and $\ge 5$ frames to cover AVIA's $50\,\mathrm{ms}$ typical 80 SPS settling.

On 2026-12-08 live hardware bench verification (all six XFW-HX711 modules at 80 SPS on `/dev/ttyUSB0`), this reduced single-frame `0xFFFFFF` spikes from **11 / 2,560 frames** (30 s baseline across 5 channels) to **0 / 3,846 frames** (44.69 s verified capture at `86.04 frames/s`, `64 µs` median burst, `87.6–114.4` raw count SD across all six channels, 0 sequence gaps, 0 faults).

The readiness check verifies that all six DOUT lines are still low after masking their interrupts. If a line changes in that interval, the driver continues waiting within the original conversion deadline. In an unloaded bench trace from the older firmware, it reported two G14 timeouts and one G26 timeout, each followed by a consecutive sample within 0.11 ms. The longest sample interval was 11.73 ms. The web bench recognizes these legacy reports by checking the device timestamps and sequence before allowing a capture to continue.

On 2026-11-30, the top-header firmware produced 495 consecutive frames on the physical ESP32 with all six HX711s connected. The timestamp span was 5.746 s, giving 85.98 frames/s over 494 intervals. The firmware reported a median read time of 64 µs, with a 63–70 µs range. All six raw channels varied within range, and the capture had zero sequence gaps, ADC rail hits, or firmware fault lines. This was a streaming check. Calibrated loads and per-channel ready-edge timing require separate measurements.

1. Capture `SCK` and all six `DT` lines with a logic analyzer. After startup, look for 25 pulses per frame, beginning at least 0.1 µs after the last `DT` falls. Check that normal clock highs are 0.2–50 µs and lows are at least 0.2 µs. Compare ready-edge spread and `read_us` at 10 and 80 SPS.
2. Check the stream for frame gaps and compare unloaded RMS counts at both rates. Record the actual bridge excitation, rate setting, channel order, and timing with the data.
3. Tare the assembled fixture with no applied wrench after it settles. For raw vector $r$ and tare $r_0$, fit a physical calibration $\hat{W}=C(r-r_0)$ from known loads about the flange datum. Use the repository's moment-first order $(M_x,M_y,M_z,F_x,F_y,F_z)$, with N·m and N. The MuJoCo outputs provide a comparison in newton-equivalent bridge units. Fit $C$ in counts using the real assembly to capture its gains, wiring polarity and cross-talk.
