# Shared-clock HX711 firmware audit

The current patch blocks a DOUT-high transition that occurs **before** its last GPIO snapshot. A converter can still go high between that snapshot and the first PD_SCK edge, or during a burst if its unread result can be replaced while shifting. An unknown ready age and an expired 4 ms defer both allow the driver to start without a bound on either risk. There is also a separate, documented ESP32 limitation on using several edge-triggered GPIO interrupts in the same bank. The model reproduced the all-ones failure and checked a proposed deadline-based driver. Its zero-failure result is conditional on a measured converter and GPIO timing contract.

This audit uses the patched working-tree [main.cpp](../src/main.cpp) (SHA-256 `6b016534a9dc26ecb2a4a9d974dfb17e81d884dd8255e9bd32542468bf47902b`), its checked-in predecessor (blob `2511ac35a221fb6830ffb25df0c926009a0bde26`), [platformio.ini](../platformio.ini) and the [firmware README](../README.md). PlatformIO `espressif32@6.9.0` with `framework = arduino` resolves to Arduino-ESP32 2.0.17 and ESP-IDF 4.4.7. The local classic-ESP32 SDK also identifies itself as 4.4.7 and uses a 1 kHz FreeRTOS tick, a dual-core build and Arduino `loop()` on core 1. `acquire` runs at priority 3 on core 0. [PlatformIO 6.9.0 release](https://github.com/platformio/platform-espressif32/releases/tag/v6.9.0)

## HX711 contract and evidence

| Condition | AVIA specification | Implication for this board |
| --- | --- | --- |
| Data ready | PD_SCK is low while waiting. DOUT high means unready, and a falling DOUT signals data available. | Qualify all six inputs before sending a shared first pulse. |
| Data and gain | Rising edges shift 24 bits, MSB first. Pulse 25 brings DOUT high and selects A/128, 26 selects B/32, and 27 selects A/64. The selection applies to the **next** conversion. Keep each transaction to 25–27 pulses within one conversion period. | Generation and pulse count must agree on every chip. A final high is a necessary check for an ordinary 25-pulse transaction and can also be the level of an unready or disconnected chip. |
| T1 | Ready falling edge to first PD_SCK rise ≥ 0.1 µs. | Apply to each chip using the most recent physical ready edge. |
| T2 | PD_SCK rise to valid DOUT data ≤ 0.1 µs. | Sample after T2 plus GPIO, buffer, wire and sampling margin. |
| T3 | PD_SCK high 0.2–50 µs, 1 µs typical. | Budget every high pulse separately, including GPIO reads and preemption. |
| T4 | PD_SCK low ≥ 0.2 µs, 1 µs typical. No maximum listed in Fig. 2. | Keep normal lows long enough and still finish the burst within its conversion budget. |
| Power-down | PD_SCK held high **longer than 60 µs** enters power-down. The analog regulator also powers down the bridge when it supplies excitation. | A 51–60 µs pulse already violates T3. The 60 µs threshold is per contiguous high, distinct from the total duration of a burst. |
| Settling | RATE low gives 10 SPS and 400 ms typical settling. RATE at DVDD gives 80 SPS and 50 ms typical settling. The settling footnote covers power-up, reset and input/gain changes. | Treat these as typical elapsed times to stable data. The table gives no maximum or mandatory count of invalid DOUT-ready words. |

[AVIA HX711 V2.0, pp. 2–5, Tables 1–3 and Figs. 2–3](https://cdn.sparkfun.com/assets/b/f/5/a/e/hx711F_EN.pdf)

**Power-down and priming.** The V2.0 sheet distinguishes power-on reset from PD_SCK power-down. It says wake restores the previous setup, and a changed gain/channel setting should finish its conversion period before power-down to preserve it. An earlier AVIA English sheet describes wake as reset to A/128. Both support deliberately clocking 25 pulses to select A/128 for subsequent data. Verify wake behavior on the installed parts before treating `powerCycleConverters()` as a hard power-on reset. Its 100 µs high at lines 175–179 is a deliberate power-down request. A successful priming read selects A/128, but discarding it by itself establishes neither the conversion epoch of the next word nor that the bridge and filter have settled. The 750 ms wait is an upper deadline for readiness and can return immediately on all-low. If the device delays the first ready edge through settling, that first result may already be stable for the previous configuration. If it emits early edges, a discard count alone is insufficient. Use a separate elapsed settling gate from power-up/wake and the effective gain selection or supply recovery, based on a validated worst-case time. Discard samples acquired within that interval. Both typical settling values equal four nominal periods. A sinc⁴ filter can take four periods for a synchronous step and up to five output intervals with unsynchronized sample boundaries. AVIA does not identify the HX711 filter order or promise four or five discarded reads. [AVIA V2.0, Table 2 and Fig. 3](https://cdn.sparkfun.com/assets/b/f/5/a/e/hx711F_EN.pdf) · [Earlier AVIA HX711 sheet, p. 5](https://devzone.nordicsemi.com/cfs-file/__key/communityserver-discussions-components-files/4/2046.HX711.pdf#page=5) · [Analog Devices AN-1069, synchronous and asynchronous sinc⁴ step response](https://www.analog.com/en/resources/app-notes/an-1069.html)

**Conversion clocks.** Grounding `XI` selects the internal oscillator. The supplied rates are typical. AVIA gives no internal oscillator frequency tolerance, phase specification or basis for a universal ±5–10% RC specification. The 11.0592 MHz typical number and 1–20 MHz limits in Table 2 apply to **crystal/external** clocking. In that mode, $f_{10}=f_{XI}/1{,}105{,}920$ and $f_{80}=f_{XI}/138{,}240$. An external signal enters XI through 20 pF in the AVIA example and disables the internal oscillator. PD_SCK is a separate serial input. AVIA does not specify whether a normal 25-pulse transfer rephases conversion or how the converter arbitrates an unread word at a subsequent conversion boundary. The 11.0–11.6 ms at `main.cpp:20` and the timing inferred from the CSV describe bench-scale cadence. They do not measure each chip's physical DOUT period. [AVIA V2.0, pp. 3–4](https://cdn.sparkfun.com/assets/b/f/5/a/e/hx711F_EN.pdf)

**Unread results and evidence.** The serial figure illustrates a timely read. It does not specify the lifetime of an unread word, the existence or duration of a DOUT-high refresh window, whether a first edge freezes a word until pulse 25, or the result of clocking while high. A third-party timing investigation reports loss of the unread-ready window and a return to high on its hardware. That supports treating the behavior as a fault hypothesis, with the duration and serial consequences to be measured on each module revision. The model tests both a shifter that survives a refresh after a valid first edge and a shifter that becomes invalid. Silicon that holds an unread word indefinitely would have no unread-refresh race. The pre-start signature assumes the unready chip presents ones and remains high long enough for the final postcheck. Clocking a chip before ready is outside the specified acquisition sequence and the sheet does not guarantee this signature. [AVIA V2.0, serial interface and Fig. 2](https://cdn.sparkfun.com/assets/b/f/5/a/e/hx711F_EN.pdf#page=4) · [HX711_ADC issue #81, third-party timing report](https://github.com/olkal/HX711_ADC/issues/81)

The README records **11 / 2,560 frames across five channels** before the phase patch and **0 / 3,851** in the later 80 SPS run, at a reported 86.03 frames/s and 64 µs median `read_us`. The repository's separate 1,270-row diagnostic CSV contains `T2_3 = -1` at `seq=314`, `time_us=3759173`, `read_us=63`. These are records of transmitted words, with no simultaneous pin traces in those files. They support testing the pre-start and mid-burst explanations. They do not identify which converter was slowest or establish that five modules independently exhibited a measured mid-burst overwrite. `0xFFFFFF` represents genuine `-1` in two's complement. The rails are `0x800000` and `0x7FFFFF`. With an enabled polarity bit, an all-ones word streams as `0` after `-1-r`, so the polarity mask also matters when reviewing captures. [Bench summary](../README.md#transfer-timing-and-bench-checks) · [Raw diagnostic CSV](../../../measurements/raw_spike_diagnostic_2026-12-08.csv) · [AVIA V2.0, coding and saturation](https://cdn.sparkfun.com/assets/b/f/5/a/e/hx711F_EN.pdf#page=4)

## Why a synchronous model misses the failure

A round-based specification can enable a burst when every chip is `Ready` and complete it in one step. If `Ready` persists through that step, the model has removed all schedules that matter here. Under the refresh hypothesis let $r_{i,k}$ be the $k$-th ready edge of channel $i$, $P_i$ its conversion period and $W_i$ the high-window duration before the next ready edge. The current result can become unusable at $r_{i,k}+P_i-W_i$. Relative phase advances even with a common PD_SCK. For two fixed rates, waiting on successive slow edges advances the other channel's phase by $P_{\rm slow}\bmod P_{\rm fast}$ each slow period. The last channel to **become ready for a frame** can change. One low sample per channel at different times can also produce a synthetic all-low mask without an instant at which the whole group was low.

Three cases follow from the ordering of the first SCK edge and the opening of a refresh window.

1. A refresh **before a level check** can be seen as high. The previous firmware's last check was in `waitForReady`, before entering the critical section. The patch also checks inside `captureBits`, reducing the uncovered interval.
2. A refresh **after the last check and before pulse 1** defeats both checks. A host critical section does not pause the converter. If the chip stays high through the burst, the driver can accept 24 ones and see high at the postcheck.
3. A refresh **after pulse 1** can produce a valid prefix followed by altered bits if the active shifter can be overwritten. With a frozen shifter it can remain valid. A word's value or final high does not identify which case occurred. Pulses during an invalid transaction can also leave chips at different bit or gain states, or discard a ready result that arrives partway through the shared transaction. Treat the whole group as suspect after an aborted *partial* burst. An abort before any clock is different.

## Firmware findings

| Rank | Location | Finding and consequence |
| --- | --- | --- |
| **Critical** | `waitForReady:135–172`, `captureBits:215–246` | Readiness is a level observation with no validity horizon. After the last pin read there are CPU/APB, propagation and GPIO threshold delays. `readDataLevels()` reads GPIO 0–31 (four channels) and GPIO 32–39 (two channels) in separate operations. The two snapshots and the SCK write are not one hardware operation. A later DOUT fall can also invalidate the inference that the programmed 1 µs delay before the snapshot proves T1 from the latest edge. During a valid, stable high pulse, bank skew is harmless only if both reads fall within the actual data-valid interval. |
| **Critical** | `channelReadyUs:67–81`, `waitForReady:137–149`, `acquire:288–293` | `volatile int64_t` is two 32-bit memory operations on this target. The local patched ELF's ISR has separate `s32i.n …, 0` and `s32i.n …, 4` stores, separated by `memw`. A same-core ISR can interrupt a task-side load between halves. Pinning prevents simultaneous task/ISR execution but does not make the pair indivisible. A value spanning a low-half rollover (about 71.58 min) can produce an age error around 71.58 min. The latest ISR time also includes interrupt latency. A delayed or stale callback can make a genuinely old conversion look young. The success clear is normally outside active per-pin IRQ delivery because the pins are masked, but consumes timestamp history and is unsafe to extend to concurrent observers without an epoch/lock. `clockLock` protects the capture loop, with no corresponding protection around the timestamp scan or all timestamp writers. |
| **Critical** | `configureBus:110–118`, `setReadyInterrupts:121–126`, `waitForReady:129–168` | ESP32 erratum GPIO-3.14 affects all documented classic revisions. Multiple NEGEDGE inputs in one bank can lose interrupts when the bank's status registers are accessed. Here there are four in bank 0 and two in bank 1. Masking per pin, ISR status coalescing, late installation, and a fall while masked between captures can also leave a low input with `channelReadyUs[ch] == 0`. Re-enabling a falling-edge source cannot be relied on to replay an edge that already happened. A zero ready age is accepted at line 145. This gives a route to corruption even during an otherwise normal 80 SPS run. |
| **Critical** | `waitForReady:133–158` | The 9 ms cutoff has no relationship to a certified earliest refresh. At 10 SPS it often adds 4 ms despite a large genuine safety margin, yet also permits a start near a much later refresh. At 80 SPS the same absolute `deferStartUs` covers both chips when refreshes are staggered. A refresh can briefly make a pin high, a new edge can clear the first chip's age, and the second can still be stale at expiry. The 200 µs delay is a polling interval during all-low deferral and can skip narrow high windows. At expiry the code clocks anyway. A defer timeout must close the gate. |
| **Critical** | `captureBits:215–246` | The IRAM path, W1TS/W1TC writes, same-core GPIO ISR and FreeRTOS critical section reduce ordinary latency. Typical `read_us` of 64 µs and the reported 63–70 µs range are whole-call timings. They do not bound any SCK high. Task switches and interrupts up to the port mask level are suppressed on the local core. Higher-priority interrupts/NMI, debug stalls, peripheral/bus latency and any flash-resident code or data in the active call chain need separate treatment. The stock critical path has no other `clockLock` user and no normal spinlock contention. Holding a lock across the burst still delays that core's ISRs and tick. A single high beyond 50 µs is already outside T3, well before the interrupt WDT can trip. |
| **Major** | `waitForReady:128–173`, `acquire:272–324` | The notification is given only if the ISR sees all-low. A missed last event can leave the task asleep despite all inputs being low. The level test before `ulTaskNotifyTake` mitigates the ordinary check-to-sleep race if an ISR runs and gives a notification. After `ulTaskNotifyTake` times out, the final raw GPIO read can return zero and enter capture without the age or post-mask check. The stale loop bypasses the FreeRTOS timeout check while deferring. Each pre-clock abort gets a fresh deadline in `acquire`, allowing repeated short aborts without an end-to-end watchdog or diagnostic. FreeRTOS's tick/time-out bookkeeping is useful and can remain as a sleep bound with a separate absolute monotonic deadline. |
| **Major** | `configureBus:93–118`, `captureBits:228–242` | The programmed 1 µs high settle and low delay have comfortable nominal margins. Verify thresholds and propagation at each module: six-way fanout, branches, ringing, inadequate return paths and supply sequencing can create extra/missing edges, short effective highs/lows, or false DOUT transitions. A power-up clock pull-down is needed before software enables output, and a translated clock stage needs a defined low on the module side during reset/disable. Keep RF, flash operations, frequency changes and sleep out of the worst-case timing path or account for them explicitly. |
| **Major** | `acquire:265–324` | Recovery classifies final-low as `ProtocolError` and delays 250 ms before a shared power-down/wake. A permanently high or unplugged channel becomes a `ReadyTimeout` and can stall every channel indefinitely. Protocol-error recovery never clears/increments every timestamp epoch explicitly, and stale data can cross a new session. Faults, lost readiness, and a genuine missed frame need bounded and observable recovery. Intentional power-down must invalidate in-flight data, gain/settling state and timing estimates. Shared clock means one bad board can still remove acquisition availability. |
| **Major** | `platformio.ini`, `acquire:274–310`, README | RATE is a physical strap that firmware neither controls nor identifies. Verify each module's RATE to ground/DVDD, including jumper bridges, and declare the configuration at boot. Mixed rates create an asymmetric readiness/age budget and the group can wait on different channels. Selecting A/128 each read is correct. The group timestamp precedes serial transfer and does not identify each converter's sample/filter time. A six-axis calibration applied to samples with different ages can distort a dynamic wrench even when every digital word is valid. |
| **Minor** | `configureBus:112–125`, `setup:338–341`, `loop:344–365` | `ESP_ERROR_CHECK` catches install/configuration failures, including an already-installed ISR service. Per-pin runtime mask/unmask results are unchecked. Ensure exclusive PD_SCK ownership, check GPIO setup/IRQ status on changed hardware, and log the pinned build/SOC revision. The queue handles publication across cores and prevents UART backpressure from extending a burst. Sequence gaps expose dropped sample records but not silent aborts or words skipped by a converter. Fault reports share the bounded queue and are rate-limited. Export separate sampling, rejection, reset and queue-drop counters. |

[Espressif GPIO driver and bank semantics](https://docs.espressif.com/projects/esp-idf/en/v4.4.7/esp32/api-reference/peripherals/gpio.html) · [ESP32 Technical Reference Manual, GPIO registers](https://documentation.espressif.com/esp32_technical_reference_manual_en.pdf) · [ESP32 erratum GPIO-3.14 and level-trigger workaround](https://documentation.espressif.com/esp-chip-errata/en/latest/esp32/03-errata-description/esp32/gpio-edge-interrupts.html) · [ESP-IDF 4.4.7 GPIO ISR source](https://github.com/espressif/esp-idf/blob/v4.4.7/components/driver/gpio.c#L375-L436) · [ESP-IDF FreeRTOS SMP critical sections](https://docs.espressif.com/projects/esp-idf/en/v4.4.7/esp32/api-guides/freertos-smp.html) · [FreeRTOS notification and timeout APIs](https://docs.espressif.com/projects/esp-idf/en/v4.4.7/esp32/api-reference/system/freertos.html) · [Interrupt allocation and IRAM contract](https://docs.espressif.com/projects/esp-idf/en/v4.4.7/esp32/api-reference/system/intr_alloc.html) · [ESP timer resolution](https://docs.espressif.com/projects/esp-idf/en/v4.4.7/esp32/api-reference/system/esp_timer.html) · [Watchdogs](https://docs.espressif.com/projects/esp-idf/en/v4.4.7/esp32/api-reference/system/wdts.html)

The existing ELF places `captureBits`, `onDataFalling`, `esp_timer_get_time`, the GPIO ISR loop and the ISR notification routine in IRAM address ranges. The ISR reads data in internal DRAM. `ESP_INTR_FLAG_IRAM` requires the entire reachable ISR code/data path to remain cache-independent on future builds. The SDK enables the interrupt WDT at 300 ms and core-0 idle-task monitoring with a 5 s task WDT. A bounded 64 µs transaction is far below both. Recurring 4 ms busy defers, repeated failures or a long critical section can consume core-0 scheduling margin, and an ISR storm from any new level-trigger configuration can starve the idle task. A watchdog is not a pulse-width limiter. [ESP-IDF interrupt allocation](https://docs.espressif.com/projects/esp-idf/en/v4.4.7/esp32/api-reference/system/intr_alloc.html) · [ESP-IDF high-priority interrupts](https://docs.espressif.com/projects/esp-idf/en/v4.4.7/esp32/api-guides/hlinterrupts.html) · [ESP-IDF watchdogs](https://docs.espressif.com/projects/esp-idf/en/v4.4.7/esp32/api-reference/system/wdts.html)

### GPIO34 and XFW-HX711 supply

- **GPIO34.** It is input-only and lacks an internal pull resistor, so the README's external 10 kΩ pull-up to 3.3 V gives a defined unready state when the source is disconnected or high impedance. The ESP32's specified input-high threshold is $0.75V_{DD}$, about 2.48 V at 3.3 V. With only a passive pull-up from zero, the time to that threshold is $1.386RC$, or 1.39 µs at 10 kΩ and 100 pF. An actively driven DOUT or buffer rise is set primarily by its output impedance, wire and load. The passive calculation applies when the pull-up supplies the rising current. Slow edges can shorten the observed high window, cause false-low samples at the end of pulse 25, or make the ready observation late. Measure at the ESP32 and modules, including disconnected/unpowered conditions and any powered pull-up driving an unpowered module through its I/O. GPIO-3.11's special ADC-power glitch affects GPIO36/39. GPIO34's relevant edge-interrupt hazard is the bank erratum above. [Espressif GPIO guide](https://docs.espressif.com/projects/esp-idf/en/v4.4.7/esp32/api-reference/peripherals/gpio.html) · [ESP32 electrical specifications](https://documentation.espressif.com/esp32_datasheet_en.pdf) · [GPIO-3.11](https://documentation.espressif.com/esp-chip-errata/en/latest/esp32/03-errata-description/esp32/gpio-inputs-pulled-down.html)
- **Analog dropout at 3.3 V.** The photographed four-pin XFW board shows an external pass transistor and feedback-area markings consistent with 20 kΩ and 8.2 kΩ. The board and the AVIA reference circuit support the inference that VCC supplies VSUP and DVDD, with regulated AVDD supplying E+. PCB revisions can differ. Confirm continuity and loaded voltages on the actual six boards, including E− return. With the inferred divider and 1.25 V typical reference, the setpoint is $1.25(1+20/8.2)\approx4.30\,\mathrm{V}$. AVIA calls for a setpoint at least 100 mV below VSUP and makes dropout dependent on the pass transistor. At 3.3 V the stock regulator cannot reach 4.30 V. The saturated pass path can give a loaded AVDD below 3.3 V with degraded supply rejection, with the actual voltage depending on rail, transistor and bridge load. Check AVDD and DVDD against the 2.6 V table minima, VSUP against the stricter 2.7 V pin-table value, bridge common mode against AGND + 1.2 V to AVDD − 1.3 V, differential range against ±0.5 AVDD/gain, and E+–E− during boot, burst and power-down. A centered bridge on the same analog supply requires roughly AVDD ≥ 2.6 V just to reach the upper common-mode bound, before allowance for offset or noise. Dropout is an analog integrity risk and does not establish a digital phase-wrap cause. [Project board photo/electronics verification](../../../paper/v1.1/data/electronics_5v_verification.md) · [XFW board photo and RATE link](https://community.infineon.com/gfawx74859/attachments/gfawx74859/CodeExamples/546/7/HX711_v0_0_B.pdf#page=10) · [AVIA V2.0, Fig. 1 and Tables 1–2](https://cdn.sparkfun.com/assets/b/f/5/a/e/hx711F_EN.pdf)
- **5 V wiring.** At nominal 5 V, the inferred divider gets 0.70 V of headroom and the bridge gets about 4.30 V when AVDD is in regulation. A stock single-supply module's DOUT is then in the 5 V logic domain, outside the ESP32 input rating. Use a proper 5 V-side push-pull clock buffer and a 5 V-tolerant receiver powered at 3.3 V for DOUT, or use a designed split DVDD/VSUP board. Passive or weak-pull-up translation requires a measured timing budget in both directions. 4.30 V remains below the TAL220 specified 5–10 V excitation. Measure and report excitation with calibration. The project electronics note records 3.3 V bench acquisition and documents the proposed 5 V buffer circuit. A full-spec bridge can use an independently designed analog supply within the HX711 common-mode and voltage limits. [ESP32 electrical specifications](https://documentation.espressif.com/esp32_datasheet_en.pdf) · [TI SN74AHCT125](https://www.ti.com/product/SN74AHCT125) · [TI SN74LVC244A](https://www.ti.com/lit/ds/symlink/sn74lvc244a.pdf) · [AVIA supply options](https://cdn.sparkfun.com/assets/b/f/5/a/e/hx711F_EN.pdf#page=4) · [HT TAL220 datasheet](https://cdn.sparkfun.com/datasheets/Sensors/ForceFlex/TAL220M4M5Update.pdf)

## Ranked changes for the next implementation

### Critical

1. **Make the read admission check a deadline.** Acquire both edges with a bounded-latency observer independent of the raw NEGEDGE notification. Track an edge generation and interval $[l_i,u_i]$ containing the physical ready fall for every channel. On boot, an input already low has an unknown edge. Wait for a qualified fall or deliberately resynchronize. A level sample cannot set the ready time to `now`. On overflow, ambiguity, contradictory pin history, reset, or loss of observation, invalidate the interval and the period estimate. Reject the entire attempt before touching PD_SCK if any channel is unqualified or the burst will not fit.

   Let $L_i$ be a validated lower bound on the next period, $W_i^+$ a validated upper bound on the refresh window, $J$ the worst latency from the final gate to the first rising edge at any of the chips, and $B$ the worst time from that first edge to completion of the 25th pulse and the postcheck. Include threshold, synchronization, two-bank sampling and oscillator/timer uncertainty in those bounds. Apply the following gate to all six channels.

   $$
   t_{\rm first,earliest}\ge\max_i(u_i+T_1),\qquad
   t_{\rm gate}+J+B<\min_i(l_i+L_i-W_i^+).
   $$

   The right-hand inequality forces even the latest completion before the earliest possible overwrite. Keep the final DOUT level recheck for electrical faults and an explicit commit that associates the output to the same qualified epochs. A failed gate consumes zero pulses. Exit on one absolute attempt deadline with a named diagnostic and a bounded recovery policy. Reserve enough time to finish within that deadline before starting. Remove the 4 ms fail-open and the timeout-to-capture shortcut. Keeping a group pin high or missing a trusted edge can withhold output. The safety result is about emitted data under this contract, irrespective of how much corrupted data a failed bus might electrically present.
2. **Replace raw multi-pin NEGEDGE as the readiness authority.** Use independently captured pin transitions, or Espressif's level-interrupt workaround with per-pin state and an audited service bound. Another implementation is a periodic GPIO sampler with a guaranteed worst service gap below the minimum *observable* high window. Record the last high observation and the first low observation as a bracket. A sampler at the stock 1 kHz task tick is too slow to certify a 5–120 µs window. Ignore serial DOUT transitions for the entire transaction and reestablish the observer's phase after finishing. Level IRQs need prompt masking/re-arming so a persistent level does not make an interrupt storm. Use RTOS notifications only as wake hints with a level/deadline fallback. Ship a coherent DRAM snapshot using a short same-core IRQ mask or a common task/ISR `portMUX_TYPE` with the correct variant. An aligned lock-free 32-bit modular timestamp plus generation can work if the whole snapshot has a defined publication rule and comparisons occur within the signed half-range. A 64-bit C++ atomic is acceptable only if its built code is demonstrated lock-free and cache-safe in the ISR. [GPIO-3.14 workaround](https://documentation.espressif.com/esp-chip-errata/en/latest/esp32/03-errata-description/esp32/gpio-edge-interrupts.html) · [ESP-IDF FreeRTOS SMP](https://docs.espressif.com/projects/esp-idf/en/v4.4.7/esp32/api-guides/freertos-smp.html)
3. **Bound the physical waveform and the capture aperture.** Prefer a hardware-timed finite 25-pulse burst with idle-low output, and a synchronized way to acquire both DOUT banks after T2 and before the next change. RMT can emit the timing waveform, but does not sample six DOUT pins by itself. A guarantee requires an independently bounded input-sampling path or external parallel capture and safe abort handling. A software prototype needs an audited worst-case path including interrupt/cache/APB behavior, core contention, and all builds used on hardware. Scope highs and lows at the HX711 pins under load and during intentional faults. Use short critical sections for publication and fail safely if the platform cannot supply the timing during an operating mode. [ESP-IDF 4.4.7 RMT](https://docs.espressif.com/projects/esp-idf/en/v4.4.7/esp32/api-reference/peripherals/rmt.html) · [ESP32 Technical Reference Manual](https://documentation.espressif.com/esp32_technical_reference_manual_en.pdf)

### Major

- **Adapt periods with certified bounds.** If the observer proves two falls are consecutive and the next inter-fall interval cannot shorten by more than $D_i$, use $L_i=\max(L_{i,\rm class},\,l_{i,k}-u_{i,k-1}-D_i)$. A moving average, a median or nominal 10/80 SPS is not a lower bound. Missed intervals can look like multiples of the period and late ISR stamps can overstate remaining time. Validate period and high-window bounds across rate straps, temperature, supply and device lots. On loss of certainty use the coarse certified bound and refuse expired windows. Relearn after any reset, rate/gain change or power disturbance. The modeled observer directly sees every physical fall, and the 20 µs period margin is a sweep assumption.
- **Prove progress separately from safety.** A coarse 10% rate class can reject more than a sixth of each chip's cycle near the slow end. With six evenly staggered phases, those conservative exclusion windows can temporarily cover the entire group cycle even with healthy converters. Under a fixed-period bounded model, let $\ell_i$ bound the excluded length per period, including the reserved burst and worst observer/host delay. The time excluded by chip $i$ in any interval $H$ is bounded by $(H/P_i+2)\ell_i$. If the sum across chips is less than $H$, there is a start opportunity inside it, provided the admission observer can service it within its budget. This is a sufficient condition and also needs one available result per channel after the previous commit. It improves with a bounded per-channel period estimate. For uncharacterized or temporarily unavailable channels, return an explicit deadline fault or use physically independent acquisition. Avoid a retry loop that silently starts a new deadline every time.
- **Separate recovery and filter acceptance.** Count timeouts, deadline rejections, unknown edges, pulse errors, queue drops and resets separately. Persist a common attempt deadline through retries, then return a bounded failure. Use a new epoch across power-down/wake. Deliberately select A/128, and suppress unsettled samples by age since its effective selection and bridge-rail stabilization using a hardware-validated maximum. Scope SCK and all DOUTs on unloaded and loaded bridges at both rates with debugger disabled. First inhibit PD_SCK for several cycles to measure unread DOUT behavior, then sweep the position of pulse 1 and pulse 25 around those same conversion phases. Use a second timing reference or repeated acquisition with an observable phase marker to distinguish pre-start high from a mid-burst shifter change.
- **Verify the electrical implementation.** Check RATE, XI, AVDD, supply droop, grounds, clock level/edge count and DOUT timing at the actual pins under load for all modules. Verify GPIO34's external pull-up, module-side default clock low and level translation. Re-measure bridge excitation, noise and gain under the selected supply strategy. An acquisition proof requires these digital and analog assumptions as well as a scheduler bound.

### Minor

- Extend the CSV diagnostics or a separate trace stream with per-channel edge epochs, age bounds, ready spread, gate failure reason and clock timing maxima. Keep the signed ADC value and polarity transform independent of protocol status. In a dynamic wrench test, align or account for the per-channel acquisition time and filter delay. Clarify README language about both rates, wake/settling behavior and the scope of the zero-spike bench result.

| Design | Consequence for safety and availability |
| --- | --- |
| **Adaptive deadline, existing shared PD_SCK** | Preserves wiring and a parallel burst. Requires trustworthy per-channel edges, bounds on the period and refresh windows, and a measured clock/sample budget. Mixed rates and a faulty/missing board can still prevent group output. This is the algorithm checked below. |
| **Independent PD_SCK per converter** | Each early qualified fall can be served promptly without waiting for any other channel. A short local latency bound is easier to show at either rate. Costs five extra outputs or gates for six modules, readout scheduling, and timestamped buffering for the wrench frame. A missing channel can be isolated. Independent serial clocks still require local T1/T2/T3/T4 and power-down compliance and do not synchronize conversion/filter phase. |
| **External shared conversion clock into XI** | Removes relative frequency drift from independent oscillators when all modules use the same reference and rate divider. Stock XI-ground connections must be identified and modified, with fanout and coupling designed per AVIA. Common frequency does not specify common divider phase after reset or after a gain change. Capture ready-edge offsets after controlled startup and recovery and continue to guard bounded skew and read timing. Shared XI and separate per-channel SCK can be combined. If truly synchronous sampling is a measurement requirement, qualify this on the bench or select an ADC with an explicit synchronization interface. [AVIA clock options](https://cdn.sparkfun.com/assets/b/f/5/a/e/hx711F_EN.pdf#page=4) |

## Executable model and checks

[HX711SharedClock.tla](HX711SharedClock.tla) defines the timed transition system, [HX711SharedClock.cfg](HX711SharedClock.cfg) its seven-case TLC configuration, and [verify_hx711_model.py](verify_hx711_model.py) the executable finite sweep. Time is 0.1 µs per tick. The two versions use the same initialization, ADC, ISR, host and event advance rules. Simultaneous events process physical edges, IRQ deliveries, and then the host. A terminal TLC self-loop is omitted from the Python transition count. Otherwise the event jump skips only inert ticks. `NoCorruptRead` checks each accepted word's generation/provenance and bit content. Channel six supplies an intentional `0xFFFFFF` in six-chip cases. `NoMidBurstOverwrite` additionally prevents shifter invalidation even if the transfer would subsequently be rejected. `NoDeadlock` requires reaching the finite frame goal under fair execution. TLC additionally checks structural deadlock. Python asserts a strictly increasing time advance and a finite number of microsteps at each tick. A wait expiry, a timed progress failure and a structural deadlock are distinct outcomes.

The sweep enumerates every case in its declared finite grids for `original`, `patched`, and `improved`. Two-channel cases cover nominal and rounded ±10% **rate** bounds at 80 and 10 SPS, mixing the rate classes, startup phase grids and directed ages immediately before a refresh. Six-channel cases add all 64 choices of stale/fresh initial phase patterns, endpoint-staggered and nearly equal periods, and chosen missing-edge patterns. It exercises 5 and 120 µs refresh windows, 0 and 8 µs ready-ISR service delay, 2 and 10 µs confirm-to-gate delays, both shifter hypotheses, and a deliberately stretched normal pulse as a negative control. The original and patched episodes use a 250 ms conversion deadline. They end after the declared frame goal or the first rejected terminal protocol/recovery condition, and record a wait expiry even if a final level check then admits a frame. The proposed driver is modeled with a lossless fall observer independent of the lossy GPIO ISR, a validated upper clock-to-postcheck budget of 66 µs and an adaptive lower period bound after consecutive edges. Its bounded observer-to-wakeup contract holds in every case. The hardware implementation of those contracts remains to be verified.

The grids give exhaustive results for these finite initial states and schedules. The model fixes each converter's period per trace and uses discrete phases, a parameterized constant scheduler delay and per-channel masks for lost interrupts. It abstracts the six sequential IRQ enable/disable operations, ISR queue coalescing, tick rounding, two-bank pin skew, tearing, GPIO signal integrity and ADC startup/filter transients. The stretched-pulse case stops at accidental power-down. The T1 negative control records the attempted read and compares its synthetic bits, with no inference about the real ADC output after violating T1. This is a check of the protocol and candidate fault mechanisms, with no silicon claim about overwrite or its exact width. The trace times are simulated times relative to the start of an episode.

Run from this directory.

```sh
python3 verify_hx711_model.py
python3 verify_hx711_model.py --smoke
java -XX:+UseParallelGC -cp "$TLA2TOOLS_JAR" tlc2.TLC -workers 1 -config HX711SharedClock.cfg HX711SharedClock
```

### Reproduced traces and sweep summary

The output below is from the Python checker. `unknown` and `lost` are one-based channel numbers. The 4 ms examples use a modeled guard entry time of zero, with a separate internal sentinel for “no defer yet.” A live ESP32 uses boot-relative time and only enters the loop after setup/power-down. The warm-model starting state can be placed at any positive boot time without changing these relative timings.

```text

original pre-burst all ones [original]
  ticks: periods=(113640, 137000), ages=(112420, 10), width=1200, lag=20; unknown=(), lost=(), stretch=0
       1.0 us  waitForReady returns all-low with GPIO ISR masked
       2.0 us  CH1 refresh opens (DOUT high)
       3.2 us  pulse 1 while DOUT high on CH1
       3.2 us  pulse 1 begins
      67.9 us  postcheck accepts corrupt frame: 0xFFFFFF(-1) 0x000000(0)
  terminal=Done, frames=1, flags=corrupt,pre-start

patched guard catches pre-burst high [patched]
  ticks: periods=(113640, 137000), ages=(112420, 10), width=1200, lag=20; unknown=(1,), lost=(), stretch=0
       0.0 us  patched guard admits an unknown ready age
       1.0 us  waitForReady returns all-low with GPIO ISR masked
       2.0 us  CH1 refresh opens (DOUT high)
       3.0 us  pre-clock level/deadline guard aborts with zero pulses
     122.0 us  CH1 DOUT falls (IRQ pending)
     122.0 us  NEGEDGE ISR sees all-low and gives notification
     123.0 us  waitForReady returns all-low with GPIO ISR masked
     125.2 us  pulse 1 begins
     189.9 us  postcheck accepts valid frame: 0x800000(-8388608) 0x000000(0)
  terminal=Done, frames=1, flags=aborted,unknown-admitted

patched unknown age, refresh between guard and first rise [patched]
  ticks: periods=(113640, 137000), ages=(112409, 10), width=1200, lag=20; unknown=(1,), lost=(), stretch=0
       0.0 us  patched guard admits an unknown ready age
       1.0 us  waitForReady returns all-low with GPIO ISR masked
       3.1 us  CH1 refresh opens (DOUT high)
       3.2 us  pulse 1 while DOUT high on CH1
       3.2 us  pulse 1 begins
      67.9 us  postcheck accepts corrupt frame: 0xFFFFFF(-1) 0x000000(0)
  terminal=Done, frames=1, flags=corrupt,pre-start,unknown-admitted

patched unknown age, mid-burst refresh [patched]
  ticks: periods=(113640, 137000), ages=(112190, 10), width=1200, lag=20; unknown=(1,), lost=(), stretch=0
       0.0 us  patched guard admits an unknown ready age
       1.0 us  waitForReady returns all-low with GPIO ISR masked
       3.2 us  pulse 1 begins
      25.0 us  CH1 refresh opens (DOUT high)
      25.0 us  CH1 invalidated during pulse 9
      67.9 us  postcheck accepts corrupt frame: 0x00FFFF(65535) 0x000000(0)
  terminal=Done, frames=1, flags=corrupt,overwrite,unknown-admitted

patched staggered refreshes exhaust shared defer budget [patched]
  ticks: periods=(131000, 134000, 137000), ages=(91150, 92550, 10), width=1200, lag=20; unknown=(), lost=(), stretch=0
       0.0 us  patched 9 ms age guard starts deferring
    3865.0 us  CH1 refresh opens (DOUT high)
    3985.0 us  CH1 DOUT falls (IRQ pending)
    3985.0 us  NEGEDGE ISR sees all-low and gives notification
    4000.0 us  patched 4 ms cap permits stale start
    4001.0 us  waitForReady returns all-low with GPIO ISR masked
    4003.2 us  pulse 1 begins
    4025.0 us  CH2 refresh opens (DOUT high)
    4025.0 us  CH2 invalidated during pulse 9
    4067.9 us  postcheck accepts corrupt frame: 0x800000(-8388608) 0x00FFFF(65535) 0x000000(0)
  terminal=Done, frames=1, flags=corrupt,fail-open,overwrite

patched 10 SPS guard delays a safe read [patched]
  ticks: periods=(925000, 1060000), ages=(100000, 10), width=1200, lag=20; unknown=(), lost=(), stretch=0
       0.0 us  patched 9 ms age guard starts deferring
    4000.0 us  patched 4 ms cap permits stale start
    4001.0 us  waitForReady returns all-low with GPIO ISR masked
    4003.2 us  pulse 1 begins
    4067.9 us  postcheck accepts valid frame: 0x000000(0) 0x000000(0)
  terminal=Done, frames=1, flags=fail-open

patched 10 SPS mid-burst refresh after defer cap [patched]
  ticks: periods=(925000, 1060000), ages=(883550, 10), width=1200, lag=20; unknown=(), lost=(), stretch=0
       0.0 us  patched 9 ms age guard starts deferring
    4000.0 us  patched 4 ms cap permits stale start
    4001.0 us  waitForReady returns all-low with GPIO ISR masked
    4003.2 us  pulse 1 begins
    4025.0 us  CH1 refresh opens (DOUT high)
    4025.0 us  CH1 invalidated during pulse 9
    4067.9 us  postcheck accepts corrupt frame: 0x00FFFF(65535) 0x000000(0)
  terminal=Done, frames=1, flags=corrupt,fail-open,overwrite

patched lost wake despite all DOUT low [patched]
  ticks: periods=(925000, 1060000), ages=(100, -1000), width=1200, lag=20; unknown=(), lost=(1, 2), stretch=0
     100.0 us  CH2 DOUT falls (IRQ missed)
   92370.0 us  CH1 refresh opens (DOUT high)
   92490.0 us  CH1 DOUT falls (IRQ missed)
  105980.0 us  CH2 refresh opens (DOUT high)
  106100.0 us  CH2 DOUT falls (IRQ missed)
  184870.0 us  CH1 refresh opens (DOUT high)
  184990.0 us  CH1 DOUT falls (IRQ missed)
  211980.0 us  CH2 refresh opens (DOUT high)
  212100.0 us  CH2 DOUT falls (IRQ missed)
  250000.0 us  wait deadline expires; reread live levels
  250002.2 us  pulse 1 begins
  250066.9 us  postcheck accepts valid frame: 0x000000(0) 0x800000(-8388608)
  terminal=Done, frames=1, flags=wait-expired

original T1 violation at tied ready and rise [original]
  ticks: periods=(113640, 137000), ages=(113528, 10), width=50, lag=100; unknown=(), lost=(), stretch=0
       1.0 us  waitForReady returns all-low with GPIO ISR masked
       6.2 us  CH1 refresh opens (DOUT high)
      11.2 us  CH1 DOUT falls (IRQ masked)
      11.2 us  T1 ready-to-rise time too short
      11.2 us  pulse 1 begins
      75.9 us  postcheck accepts valid frame: 0x800000(-8388608) 0x000000(0)
  terminal=Done, frames=1, flags=T1

patched overlong normal high pulse [patched]
  ticks: periods=(113640, 137000), ages=(100, 10), width=1200, lag=20; unknown=(), lost=(), stretch=600
       1.0 us  waitForReady returns all-low with GPIO ISR masked
       3.2 us  pulse 1 begins
      64.5 us  T3 violated: high for 61.3 us
      64.5 us  unintended PD_SCK power-down threshold crossed; episode ends at recovery
  terminal=Failed, frames=0, flags=T3,power-down

Exhaustive finite sweep: 8808 cases per mode; bins count cases, not events.
original: transitions=3497470, accepted=17278, goal-not-reached=1368, strict-deadlocks=0; corrupt=1875, overwrite=1327, pre-start=2339, wait-expired=3, fail-open=0, unknown-admitted=0, aborted=0, protocol-error=1367, T1=1, T2=0, T3=1, T4=0, power-down=1, horizon=0
patched: transitions=3979481, accepted=18886, goal-not-reached=624, strict-deadlocks=0; corrupt=619, overwrite=947, pre-start=481, wait-expired=3, fail-open=3713, unknown-admitted=6977, aborted=267, protocol-error=623, T1=0, T2=0, T3=1, T4=0, power-down=1, horizon=0
improved: transitions=4440257, accepted=20644, goal-not-reached=0, strict-deadlocks=0; corrupt=0, overwrite=0, pre-start=0, wait-expired=0, fail-open=0, unknown-admitted=0, aborted=0, protocol-error=0, T1=0, T2=0, T3=0, T4=0, power-down=0, horizon=0
PASS: improved reaches its frame goal in every case with no violations or wait expiries.
```

### TLC cross-check

Found `tla2tools.jar` locally from the TLA+ 1.7.4 distribution. The bundled engine reported TLC2 2.19 (rev `5a47802`). The supplied config passed every invariant and `NoDeadlock` with **2,151 states generated, 2,144 distinct states and maximum depth 711**. The Python `--smoke` run matched those counts and depth. Native TLC deadlock checking was enabled.

For the negative checks, the config was narrowed to `OriginalCase` and `PatchedCase` with the corresponding mode and `NoCorruptRead` as the sole invariant, so TLC would run until the bad commit.

| TLC configuration | Observed | Final words in TLC |
| --- | --- | --- |
| `OriginalCase`, `original` | `Invariant NoCorruptRead is violated.` 159 distinct states to the witness. | `<<16777215, 0>>` (`0xFFFFFF`, `0x000000`) |
| `PatchedCase`, `patched` | `Invariant NoCorruptRead is violated.` 203 distinct states to the witness. | `<<8388608, 65535, 0>>` (`0x800000`, `0x00FFFF`, `0x000000`) |

Across the wider Python sweep, the current patch accepted a corrupt frame in **619 of 8,808** modeled cases and encountered mid-burst invalidation in **947**. The improved version completed all **8,808** cases, accepting **20,644** frames with zero corrupt reads, mid-burst invalidations, wait expiries or deadlocks. These case counts measure the enumerated model and do not estimate the incidence on the bench. Before a firmware change is treated as safe for either rate, measure the unread and active-shifter behavior, validate the period and window bounds, and show that the implemented observer and clock/sampling path meet them.
