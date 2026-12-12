/**
 * @file main.cpp
 * @brief Six-channel shared-clock HX711 acquisition firmware for ESP32-WROOM-32.
 *
 * Streams six signed 24-bit bridge counts (Channel A, gain 128) over USB UART
 * at 460800 baud using a dual-core split:
 *   - Core 0 (`acquire`): Deterministic HX711 bus observer, deadline admission
 *     gate, and IRAM-resident 25-pulse shared-SCK readout.
 *   - Core 1 (`loop`):    Non-blocking queue drain and CSV formatting so UART
 *     backpressure can never stretch an SCK high pulse.
 *
 * Design decisions grounded in AVIA HX711 V2.0 datasheet, Espressif ESP32
 * erratum GPIO-3.14, and formal TLC model checking
 * (`firmware/esp32-hx711/formal/HX711_DATASHEET_AUDIT.md`):
 *   1. Zero GPIO edge interrupts (Erratum GPIO-3.14 immunity): Classic ESP32
 *      can drop edge-triggered interrupts when multiple NEGEDGE pins share a
 *      GPIO bank (here 4 pins in bank 0, 2 in bank 1). Instead, dedicated
 *      Core 0 uses a single-threaded high-rate level-transition observer
 *      (20 us poll spacing after a 2 ms post-burst FreeRTOS idle yield).
 *   2. Zero torn 64-bit timestamps: All timestamps are owned exclusively by
 *      `acquire` on Core 0—no ISR/task shared 64-bit writes on 32-bit Xtensa.
 *   3. Qualified ready-edge brackets [l_i, u_i]: A channel is only marked
 *      ready after observing a genuine HIGH -> LOW transition (never guessed
 *      from a boot-low or post-recovery-low level). Any LOW -> HIGH refresh
 *      pulse immediately invalidates that channel until its next HIGH -> LOW.
 *   4. Fail-closed deadline admission gate: Before touching PD_SCK, every
 *      channel must satisfy both:
 *        - T1 readiness margin: now >= max_i(u_i) + 1 us  (datasheet >= 0.1 us)
 *        - Refresh deadline:    now + kBurstAndRefreshReserveUs < l_i + L_i
 *      where L_i is the certified lower bound on conversion period (defaults to
 *      10.5 ms for 80 SPS; automatically adapts to 85 ms if all six channels
 *      exhibit 10 SPS intervals). Unlike a fail-open defer timeout, an expired
 *      attempt deadline never clocks SCK—it reports ReadyTimeout cleanly.
 *   5. Atomic pre-clock re-check & post-burst check (`captureBits`): Re-verifies
 *      all six DOUT lines are still low inside `portENTER_CRITICAL(&clockLock)`
 *      immediately before pulse 1 (aborting with zero SCK pulses if any line
 *      went high) and checks all six lines returned high after pulse 25.
 *   6. Post-reset settling gate: After boot or protocol-error power-down,
 *      discards samples until both >= kSettlingTimeUs (80 ms, exceeding the
 *      50 ms typical 80 SPS datasheet settling) and >= kSettlingSamples (5)
 *      valid frames have elapsed.
 */

#include <Arduino.h>
#include <driver/gpio.h>
#include <esp_rom_sys.h>
#include <esp_timer.h>
#include <freertos/queue.h>
#include <freertos/task.h>
#include <inttypes.h>
#include <soc/gpio_reg.h>

namespace {

constexpr gpio_num_t kClockPin = GPIO_NUM_13;
constexpr uint32_t kClockMask = UINT32_C(1) << kClockPin;
constexpr uint64_t kExternalPullUpMask = UINT64_C(1) << GPIO_NUM_34;
constexpr uint32_t kBaudRate = 460800;
constexpr size_t kDataBits = 24;

// Timing & deadline constants (microseconds)
constexpr int64_t kStartupWaitUs = 750000;      // Max wait for first valid frame after reset
constexpr int64_t kConversionWaitUs = 250000;   // Single monotonic attempt deadline per frame
constexpr int64_t kPollIntervalUs = 20;         // Observer polling interval while waiting for edges
constexpr int64_t kWatchdogYieldUs = 50000;     // Max continuous spin before yielding 1 ms to Core 0 idle
constexpr int64_t kMinPeriod80SpsUs = 10500;    // Conservative lower bound for 80 SPS RC oscillators
constexpr int64_t kMinPeriod10SpsUs = 85000;    // Conservative lower bound if 10 SPS rate is detected
constexpr int64_t kTenSpsDetectUs = 60000;      // Observed inter-fall interval threshold for 10 SPS
constexpr int64_t kBurstAndRefreshReserveUs = 1500;  // Covers W_i^+ refresh + J latency + 65 us burst
constexpr int64_t kSettlingTimeUs = 80000;      // >= 80 ms post-reset settling (AVIA typical: 50 ms @ 80 SPS)
constexpr uint32_t kSettlingSamples = 5;        // Also discard at least 5 frames for sinc-filter settling
constexpr TickType_t kPostBurstIdleTicks = pdMS_TO_TICKS(1);  // 1 ms (< 1.5 ms reserve) yields Core 0 idle every frame while all DOUTs are high

struct Channel {
    const char* name;
    gpio_num_t pin;
};

constexpr Channel kChannels[] = {
    {"T1_1", GPIO_NUM_14}, {"T1_2", GPIO_NUM_27}, {"T1_3", GPIO_NUM_26},
    {"T2_1", GPIO_NUM_25}, {"T2_2", GPIO_NUM_32}, {"T2_3", GPIO_NUM_34},
};
constexpr size_t kChannelCount = sizeof(kChannels) / sizeof(kChannels[0]);

// Bit positions follow the stream columns, starting at T1_1.
#ifndef BELKI_T_BRIDGE_POLARITY_MASK
#define BELKI_T_BRIDGE_POLARITY_MASK 0x00
#endif
constexpr uint32_t kBridgePolarityMask = BELKI_T_BRIDGE_POLARITY_MASK;
static_assert(kBridgePolarityMask < (UINT32_C(1) << kChannelCount),
              "Polarity mask must contain only channel bits");

constexpr uint64_t dataMask(size_t channel = 0) {
    return channel == kChannelCount
        ? 0 : (UINT64_C(1) << kChannels[channel].pin) | dataMask(channel + 1);
}

constexpr uint64_t kDataMask = dataMask();
static_assert(__builtin_popcountll(kDataMask) == kChannelCount, "DOUT pins must be distinct");
static_assert((kClockMask & kDataMask) == 0, "SCK and DOUT pins must be distinct");

enum class RecordKind : uint8_t { Sample, ReadyTimeout, ProtocolError };

struct Record {
    int64_t timeUs;
    uint32_t sequence;
    uint32_t readUs;
    uint64_t faultMask;
    int32_t counts[kChannelCount];
    RecordKind kind;
};

enum class CaptureStatus : uint8_t {
    Ok,               // All channels stayed ready through entry and returned DOUT high after pulse 25.
    AbortedNotReady,  // A channel went high just before pulse 1; SCK was not clocked.
    ProtocolError,    // One or more channels stayed low after pulse 25 (bus/timing fault).
};

struct CaptureOutcome {
    CaptureStatus status;
    uint64_t faultMask;
};

/**
 * Per-channel level-transition observer state (owned exclusively by Core 0 `acquire`).
 * Tracks qualified HIGH -> LOW ready-edge brackets [readyLowerUs, readyUpperUs] and
 * a conservative period lower bound `minPeriodUs` for the fail-closed deadline gate.
 */
struct ChannelObserver {
    bool seenHigh;          // True once DOUT has been observed high since reset/commit
    bool readyKnown;        // True iff DOUT is low AND a genuine HIGH -> LOW edge was bracketed
    bool hasPrevFall;       // True once at least one prior qualified fall was recorded
    int64_t lastHighUs;     // Most recent timestamp where DOUT was observed high
    int64_t readyLowerUs;   // Lower bound l_i on physical falling edge (last observed HIGH)
    int64_t readyUpperUs;   // Upper bound u_i on physical falling edge (first observed LOW)
    int64_t prevFallLowerUs;// Previous qualified fall lower bound (for 10 SPS vs 80 SPS detection)
    int64_t minPeriodUs;    // Conservative period lower bound L_i used by the deadline gate
};

QueueHandle_t records;
portMUX_TYPE clockLock = portMUX_INITIALIZER_UNLOCKED;

// Read both ESP32 GPIO input banks (0-31 and 32-39) and mask to the six DOUT pins.
inline __attribute__((always_inline)) uint64_t readDataLevels() {
    const uint32_t lower = REG_READ(GPIO_IN_REG);
    const uint32_t upper = REG_READ(GPIO_IN1_REG);
    return (lower | (static_cast<uint64_t>(upper) << 32)) & kDataMask;
}

void resetObservers(ChannelObserver (&obs)[kChannelCount]) {
    for (size_t ch = 0; ch < kChannelCount; ++ch) {
        obs[ch] = ChannelObserver{
            false, false, false, 0, 0, 0, 0, kMinPeriod80SpsUs,
        };
    }
}

/**
 * Advance all six channel observers from a single GPIO snapshot `levels` at `nowUs`.
 * - HIGH level: records `lastHighUs`, sets `seenHigh = true`, and clears `readyKnown`.
 * - LOW level after `seenHigh`: brackets the HIGH -> LOW edge as [lastHighUs, nowUs]
 *   and detects 10 SPS operation if consecutive inter-fall spacing exceeds 60 ms.
 * - LOW level without `seenHigh` (e.g. boot-low): stays unqualified (`readyKnown = false`)
 *   so the deadline gate never assumes an unknown-age sample is safe to clock.
 */
void updateObservers(ChannelObserver (&obs)[kChannelCount], uint64_t levels, int64_t nowUs) {
    for (size_t ch = 0; ch < kChannelCount; ++ch) {
        const bool isHigh = ((levels >> kChannels[ch].pin) & 1U) != 0;
        ChannelObserver& o = obs[ch];
        if (isHigh) {
            o.seenHigh = true;
            o.readyKnown = false;
            o.lastHighUs = nowUs;
        } else if (!o.readyKnown && o.seenHigh) {
            o.readyLowerUs = o.lastHighUs;
            o.readyUpperUs = nowUs;
            o.readyKnown = true;
            if (o.hasPrevFall) {
                const int64_t dtUs = o.readyLowerUs - o.prevFallLowerUs;
                if (dtUs >= kTenSpsDetectUs && dtUs <= 150000) {
                    o.minPeriodUs = kMinPeriod10SpsUs;
                } else if (dtUs >= 8000 && dtUs < kTenSpsDetectUs) {
                    o.minPeriodUs = kMinPeriod80SpsUs;
                }
            }
            o.prevFallLowerUs = o.readyLowerUs;
            o.hasPrevFall = true;
        }
    }
}

void configureBus() {
    // Preload the output latch low before enabling SCK as an output.
    REG_WRITE(GPIO_OUT_W1TC_REG, kClockMask);
    gpio_config_t clock{};
    clock.pin_bit_mask = kClockMask;
    clock.mode = GPIO_MODE_OUTPUT;
    ESP_ERROR_CHECK(gpio_config(&clock));

    gpio_config_t data{};
    data.pin_bit_mask = kDataMask & ~kExternalPullUpMask;
    data.mode = GPIO_MODE_INPUT;
    data.pull_up_en = GPIO_PULLUP_ENABLE;  // An unplugged input reads high (unready).
    ESP_ERROR_CHECK(gpio_config(&data));

    // GPIO34 is input-only with no internal pull resistor; external 10 kOhm pull-up to 3V3 required.
    data.pin_bit_mask = kExternalPullUpMask;
    data.pull_up_en = GPIO_PULLUP_DISABLE;
    ESP_ERROR_CHECK(gpio_config(&data));
}

void powerCycleConverters() {
    // Hold PD_SCK high > 60 us (100 us) to enter HX711 power-down, then release low to wake.
    REG_WRITE(GPIO_OUT_W1TS_REG, kClockMask);
    esp_rom_delay_us(100);
    REG_WRITE(GPIO_OUT_W1TC_REG, kClockMask);
}

/**
 * Wait until all six converters satisfy the fail-closed deadline admission gate,
 * bounded by a single monotonic `deadlineUs`.
 *
 * Returns 0 when all six channels are simultaneously:
 *   1. Physically LOW (`levels == 0`),
 *   2. Qualified via a genuine observed HIGH -> LOW edge (`readyKnown == true`),
 *   3. Past datasheet T1 (`now >= max_i(u_i) + 1 us`), and
 *   4. Safely before the earliest refresh overwrite (`now + reserve < min_i(l_i + L_i)`).
 *
 * Returns a non-zero GPIO fault mask (channels that were high, unknown, or stale)
 * if `deadlineUs` expires—NEVER failing open to clock a stale or unknown channel.
 */
uint64_t waitForQualifiedWindow(ChannelObserver (&obs)[kChannelCount], int64_t deadlineUs) {
    int64_t lastYieldUs = esp_timer_get_time();

    for (;;) {
        const int64_t nowUs = esp_timer_get_time();
        const uint64_t levels = readDataLevels();
        updateObservers(obs, levels, nowUs);

        if (levels == 0) {
            bool allQualified = true;
            bool t1Satisfied = true;
            bool withinDeadline = true;
            for (size_t ch = 0; ch < kChannelCount; ++ch) {
                const ChannelObserver& o = obs[ch];
                if (!o.readyKnown) {
                    allQualified = false;
                    break;
                }
                if (nowUs < o.readyUpperUs + 1) {
                    t1Satisfied = false;
                }
                if (nowUs + kBurstAndRefreshReserveUs >= o.readyLowerUs + o.minPeriodUs) {
                    withinDeadline = false;
                }
            }
            if (allQualified && t1Satisfied && withinDeadline) {
                return 0;
            }
        }

        if (nowUs >= deadlineUs) {
            uint64_t faultMask = levels;
            if (faultMask == 0) {
                // Report whichever channels lacked a qualified edge or exceeded their deadline.
                for (size_t ch = 0; ch < kChannelCount; ++ch) {
                    const ChannelObserver& o = obs[ch];
                    if (!o.readyKnown || (nowUs + kBurstAndRefreshReserveUs >= o.readyLowerUs + o.minPeriodUs)) {
                        faultMask |= (UINT64_C(1) << kChannels[ch].pin);
                    }
                }
                if (faultMask == 0) faultMask = kDataMask;
            }
            return faultMask;
        }

        // Feed Core 0 idle task periodically if stalled (e.g. disconnected wire or 10 SPS wait).
        if (nowUs - lastYieldUs >= kWatchdogYieldUs) {
            vTaskDelay(1);
            lastYieldUs = esp_timer_get_time();
        } else {
            esp_rom_delay_us(kPollIntervalUs);
        }
    }
}

/**
 * Clock 24 data bits plus the 25th gain-128 selection pulse across all six HX711s.
 * Kept in IRAM with noinline so flash-cache misses cannot stretch an SCK high pulse
 * beyond the 50 us T3 limit / 60 us power-down threshold.
 */
CaptureOutcome IRAM_ATTR __attribute__((noinline)) captureBits(uint64_t (&bits)[kDataBits]) {
    portENTER_CRITICAL(&clockLock);
    esp_rom_delay_us(1);  // Extra T1 margin (>= 0.1 us required).

    // Atomic pre-clock re-check: abort with zero SCK pulses if any channel went high.
    const uint64_t notReady = readDataLevels();
    if (notReady != 0) {
        portEXIT_CRITICAL(&clockLock);
        return {CaptureStatus::AbortedNotReady, notReady};
    }

    for (size_t bit = 0; bit < kDataBits; ++bit) {
        REG_WRITE(GPIO_OUT_W1TS_REG, kClockMask);
        esp_rom_delay_us(1);
        const uint64_t levels = readDataLevels();
        REG_WRITE(GPIO_OUT_W1TC_REG, kClockMask);
        bits[bit] = levels;
        esp_rom_delay_us(1);
    }
    // The 25th pulse selects Channel A, gain 128, and returns every HX711 DOUT high.
    REG_WRITE(GPIO_OUT_W1TS_REG, kClockMask);
    esp_rom_delay_us(1);
    REG_WRITE(GPIO_OUT_W1TC_REG, kClockMask);
    esp_rom_delay_us(1);
    const uint64_t unexpectedlyLow = ~readDataLevels() & kDataMask;
    portEXIT_CRITICAL(&clockLock);
    if (unexpectedlyLow != 0) {
        return {CaptureStatus::ProtocolError, unexpectedlyLow};
    }
    return {CaptureStatus::Ok, 0};
}

constexpr int32_t signed24(uint32_t word) {
    return static_cast<int32_t>(word ^ UINT32_C(0x800000)) - INT32_C(0x800000);
}

static_assert(signed24(0x800000) == -8388608 && signed24(0xffffff) == -1 &&
              signed24(0) == 0 && signed24(0x7fffff) == 8388607,
              "HX711 readings are signed 24-bit two's complement");

// Complement swaps the two signed ADC rails and reverses the tared slope.
constexpr int32_t reversePolarity(int32_t count) {
    return -1 - count;
}

static_assert(reversePolarity(-8388608) == 8388607 && reversePolarity(8388607) == -8388608,
              "Changing polarity must preserve saturation detection");

void acquire(void*) {
    configureBus();
    ChannelObserver observers[kChannelCount];

    auto resetSession = [&](bool& settling, int64_t& settleUntilUs, uint32_t& settleCount) {
        powerCycleConverters();
        resetObservers(observers);
        settling = true;
        settleUntilUs = esp_timer_get_time() + kSettlingTimeUs;
        settleCount = 0;
    };

    bool settling = true;
    int64_t settleUntilUs = 0;
    uint32_t settleCount = 0;
    resetSession(settling, settleUntilUs, settleCount);

    uint32_t sequence = 0;
    int64_t nextFaultReportUs = 0;

    for (;;) {
        const int64_t attemptStartUs = esp_timer_get_time();
        const int64_t attemptDeadlineUs = attemptStartUs + (settling ? kStartupWaitUs : kConversionWaitUs);

        Record record{};
        CaptureOutcome outcome{CaptureStatus::ProtocolError, 0};

        // Bounded retry loop sharing ONE monotonic attempt deadline across pre-clock aborts.
        for (;;) {
            record.faultMask = waitForQualifiedWindow(observers, attemptDeadlineUs);
            record.timeUs = esp_timer_get_time();
            if (record.faultMask != 0) {
                record.kind = RecordKind::ReadyTimeout;
                break;
            }
            uint64_t bits[kDataBits];
            outcome = captureBits(bits);
            record.readUs = static_cast<uint32_t>(esp_timer_get_time() - record.timeUs);

            if (outcome.status == CaptureStatus::AbortedNotReady) {
                // Zero SCK pulses were emitted; feed the high lines back into observers and
                // keep waiting under the SAME monotonic `attemptDeadlineUs`.
                updateObservers(observers, outcome.faultMask, esp_timer_get_time());
                continue;
            }

            record.faultMask = outcome.faultMask;
            if (outcome.status == CaptureStatus::Ok) {
                // All six DOUT lines are verified HIGH after pulse 25. Mark them high now
                // so the next HIGH -> LOW falling edges are cleanly bracketed.
                const int64_t postBurstUs = esp_timer_get_time();
                updateObservers(observers, kDataMask, postBurstUs);

                if (settling) {
                    ++settleCount;
                    if (settleCount >= kSettlingSamples && postBurstUs >= settleUntilUs) {
                        settling = false;
                    }
                    // Yield briefly while all DOUT lines are high to keep Core 0 idle fed.
                    vTaskDelay(kPostBurstIdleTicks);
                    record.kind = RecordKind::Sample;  // Internal sentinel: handled without queueing
                    goto next_frame;
                }

                for (size_t channel = 0; channel < kChannelCount; ++channel) {
                    uint32_t word = 0;
                    for (const uint64_t levels : bits) {
                        const uint32_t bit = (levels >> kChannels[channel].pin) & 1U;
                        word = (word << 1) | bit;
                    }
                    const int32_t count = signed24(word);
                    record.counts[channel] = (kBridgePolarityMask & (UINT32_C(1) << channel))
                        ? reversePolarity(count) : count;
                }
                record.sequence = sequence++;
                record.kind = RecordKind::Sample;
                xQueueSend(records, &record, 0);  // Queue saturation leaves a sequence gap.

                // All six converters just restarted conversion (DOUT high for ~9-11 ms at 80 SPS).
                // Yielding 2 ms here feeds Core 0 idle/WDT cleanly on every frame while leaving
                // > 7 ms before the fastest chip's next falling edge.
                vTaskDelay(kPostBurstIdleTicks);
                goto next_frame;
            }

            record.kind = RecordKind::ProtocolError;
            break;
        }

        if (record.timeUs >= nextFaultReportUs && xQueueSend(records, &record, 0) == pdTRUE) {
            nextFaultReportUs = record.timeUs + 1000000;
        }
        if (record.kind == RecordKind::ProtocolError) {
            vTaskDelay(pdMS_TO_TICKS(250));
            resetSession(settling, settleUntilUs, settleCount);
        } else {
            // Brief yield after a ReadyTimeout before starting the next bounded attempt.
            vTaskDelay(pdMS_TO_TICKS(5));
        }

    next_frame:
        continue;
    }
}

}  // namespace

void setup() {
    Serial.setTxBufferSize(1024);
    Serial.begin(kBaudRate);
    Serial.print("seq,t_us,read_us");
    for (const Channel& channel : kChannels) {
        Serial.print(',');
        Serial.print(channel.name);
    }
    Serial.println();
    Serial.printf("# bridge_polarity=0x%02" PRIx32 "\r\n", kBridgePolarityMask);

    records = xQueueCreate(32, sizeof(Record));
    ESP_ERROR_CHECK(records ? ESP_OK : ESP_ERR_NO_MEM);
    const BaseType_t result = xTaskCreatePinnedToCore(acquire, "hx711", 4096, nullptr, 3, nullptr, 0);
    ESP_ERROR_CHECK(result == pdPASS ? ESP_OK : ESP_ERR_NO_MEM);
}

void loop() {
    // Emit `# bridge_polarity=0xXX` only once on boot (in setup) and on-demand when a host sends '?'/'p'/'P'.
    bool polarityRequested = false;
    while (Serial.available() > 0) {
        const int ch = Serial.read();
        if (ch == '?' || ch == 'p' || ch == 'P') {
            polarityRequested = true;
        }
    }
    if (polarityRequested) {
        Serial.printf("# bridge_polarity=0x%02" PRIx32 "\r\n", kBridgePolarityMask);
    }

    Record record;
    if (xQueueReceive(records, &record, pdMS_TO_TICKS(50)) != pdTRUE) {
        return;
    }
    if (record.kind == RecordKind::Sample) {
        Serial.printf("%" PRIu32 ",%" PRId64 ",%" PRIu32
                      ",%" PRId32 ",%" PRId32 ",%" PRId32 ",%" PRId32 ",%" PRId32 ",%" PRId32 "\r\n",
                      record.sequence, record.timeUs, record.readUs, record.counts[0],
                      record.counts[1], record.counts[2], record.counts[3], record.counts[4],
                      record.counts[5]);
    } else {
        const char* fault = record.kind == RecordKind::ReadyTimeout
            ? "ready_timeout,DOUT_high_gpio_mask" : "protocol_error,DOUT_low_gpio_mask";
        Serial.printf("# t_us=%" PRId64 ",%s=0x%09" PRIx64 "\r\n",
                      record.timeUs, fault, record.faultMask);
    }
}
