// Browser controller for the Unified 3-Tier Guided Bench & Calibration Wizard.
// Continuous Web Serial acquisition + sequence-fenced capture + Web Audio beeps +
// crash-proof IndexedDB persistence + built-in synthetic simulator.

import { CHANNELS, parseLine, queryPolarity, readUSB, requestUSB } from "./acquisition.mjs?v=6";
import { AXES } from "./calibration.mjs";
import { geometryMatrix } from "./geometry.mjs";
import { setupGaugeCamera } from "./gauge-camera.mjs?v=6";
import {
    DEFAULT_CONFIG,
    EXPECTED_HZ,
    buildProtocolSteps,
    buildRawCSV,
    buildSessionExport,
    computeLiveScorecard,
    decodePreMaskCounts,
    detectSerialReboot,
    evaluateCaptureWindow,
    geometryEstimatePerBeam,
    resolveBlockZero,
    spiderWrenchWithSpacer,
    summarizeOcrWindow,
} from "./guided-protocol.mjs?v=6";
import { renderStepIllustration } from "./guided-illustrations.mjs?v=6";

const DB_NAME = "belki_t_guided_bench_v2";
const STORE = "sessions";
const ACTIVE_KEY = "active_run";
const DRAIN_MS = 300; // Sequence-fenced drain after trigger (prevents stale USB FIFO frames)

// ── Simple IndexedDB persistence ─────────────────────────────────────────────
function openDb() {
    return new Promise((resolve, reject) => {
        const req = indexedDB.open(DB_NAME, 1);
        req.onupgradeneeded = () => req.result.createObjectStore(STORE);
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
    });
}

async function saveStateToDb(payload) {
    try {
        if (navigator.storage?.persist) navigator.storage.persist().catch(() => {});
        const db = await openDb();
        await new Promise((resolve, reject) => {
            const tx = db.transaction(STORE, "readwrite", { durability: "strict" });
            tx.objectStore(STORE).put(payload, ACTIVE_KEY);
            tx.oncomplete = resolve;
            tx.onerror = () => reject(tx.error);
        });
        db.close();
    } catch (err) {
        console.warn("IndexedDB save failed:", err);
    }
}

async function loadStateFromDb() {
    try {
        const db = await openDb();
        const data = await new Promise((resolve, reject) => {
            const tx = db.transaction(STORE, "readonly");
            const req = tx.objectStore(STORE).get(ACTIVE_KEY);
            req.onsuccess = () => resolve(req.result ?? null);
            req.onerror = () => reject(req.error);
        });
        db.close();
        return data;
    } catch {
        return null;
    }
}

// ── Web Audio Beeps ──────────────────────────────────────────────────────────
let audioCtx = null;
function beep(freq = 880, durMs = 110, vol = 0.14) {
    try {
        if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = "sine";
        osc.frequency.value = freq;
        gain.gain.value = vol;
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start();
        setTimeout(() => { osc.stop(); osc.disconnect(); }, durMs);
    } catch { /* Audio blocked or unavailable */ }
}

// ── App State ────────────────────────────────────────────────────────────────
const state = {
    runId: `run_${new Date().toISOString().replace(/[:.]/g, "-")}`,
    createdAt: new Date().toISOString(),
    config: structuredClone(DEFAULT_CONFIG),
    steps: buildProtocolSteps(DEFAULT_CONFIG),
    stepIdx: 0,
    attempts: [],
    polarityMask: null, // Must come from live handshake (or demo)
    lastConfirmedPolarityMask: null,
    bootEpoch: 0,
    lastSeq: null,
    connected: false,
    demoMode: false,
    usbHandle: null,
    demoTimer: null,
    demoSeq: 1,
    demoStartMs: 0,
    latestFrame: null,
    lastFrameHostMs: 0,
    recentFrames: [], // rolling 200-frame buffer for live UI & auto-hold
    totalGlitches: 0,
    rateWindow: [],
    capture: null, // { mode: 'draining'|'recording'|'armed', step, startHostMs, drainUntilMs, frames, sawUnloaded }
    pendingSf50Attempt: null,
    cameraActive: false,
    lastOcrReading: null,
    cachedScorecard: null,
    saveQueue: Promise.resolve(),
    saving: false,
};

// ── DOM References ───────────────────────────────────────────────────────────
const $ = (id) => document.getElementById(id);
const el = {
    btnConnect: $("btnConnect"),
    btnSim: $("btnSim"),
    pillStream: $("pillStream"),
    pillPolarity: $("pillPolarity"),
    pillGlitch: $("pillGlitch"),
    pillSave: $("pillSave"),
    btnExportJson: $("btnExportJson"),
    btnExportCsv: $("btnExportCsv"),
    btnImportJson: $("btnImportJson"),
    fileImport: $("fileImport"),
    btnReset: $("btnReset"),
    stepIndexBadge: $("stepIndexBadge"),
    stepBlockBadge: $("stepBlockBadge"),
    stepSpacerBadge: $("stepSpacerBadge"),
    stepTitle: $("stepTitle"),
    stepStatusPill: $("stepStatusPill"),
    quickSpacerMm: $("quickSpacerMm"),
    svgContainer: $("svgContainer"),
    stepInstruction: $("stepInstruction"),
    qcBanner: $("qcBanner"),
    chGrid: $("chGrid"),
    wrenchGrid: $("wrenchGrid"),
    liveModelTag: $("liveModelTag"),
    btnCapture: $("btnCapture"),
    btnCancelCap: $("btnCancelCap"),
    btnRedo: $("btnRedo"),
    btnPrev: $("btnPrev"),
    btnNext: $("btnNext"),
    captureProgress: $("captureProgress"),
    chkAutoHold: $("chkAutoHold"),
    chkAutoOcr: $("chkAutoOcr"),
    sf50Entry: $("sf50Entry"),
    sf50Input: $("sf50Input"),
    btnSf50Commit: $("btnSf50Commit"),
    btnSf50Discard: $("btnSf50Discard"),
    sf50Hint: $("sf50Hint"),
    cameraPanel: $("cameraPanel"),
    gaugeForce: $("gauge-force"),
    gaugeDirection: $("gauge-direction"),
    scoreBody: $("scoreBody"),
    scoreNotes: $("scoreNotes"),
    abBody: $("abBody"),
    abNotes: $("abNotes"),
    beamBody: $("beamBody"),
    revBody: $("revBody"),
    stepList: $("stepList"),
};

// ── Synthetic Demo Stream (for offline training & UI testing) ────────────────
function synthCountsForStep(step) {
    // True synthetic per-beam gains with realistic ±8% commodity spread around 22,800 cnt/N
    const trueGains = [22300, 23400, 22700, 24100, 21100, 22600];
    const baseZero = [110000, -85000, 42000, -130000, 64000, 19000];
    const noise = () => (Math.random() - 0.5) * 160;
    if (!step || step.kind === "zero_pre" || step.kind === "zero_post" || step.kind === "zero_mid" || step.kind === "noise_floor") {
        return baseZero.map(z => Math.round(z + noise()));
    }
    if (step.kind === "beam_load") {
        return baseZero.map((z, i) => Math.round(z + (i === step.channelIndex ? step.targetForceN * trueGains[i] : 0) + noise()));
    }
    // Assembled wrench -> invert PLA_M2_MATRIX (C_SI * (-dx / k) = w => dx = -k * H_M2 * w)
    let w = step.kind === "dw_load"
        ? step.wrench
        : spiderWrenchWithSpacer(step.spiderPoint, step.band ? 0.5 * (step.band.minN + step.band.maxN) : 15, step.spiderSpacerMm ?? 0);
    // In synthetic demo, simulate the predicted flush outer-lobe Mx/My attenuation (-14%) during Phase 1A Flush A/B
    if (step.stage === "p1_flush" && step.kind === "dw_load") {
        w = [w[0] * 0.88, w[1] * 0.895, w[2], w[3], w[4], w[5]];
    }
    const C = geometryMatrix(state.config.modelKey);
    // Solve C * f = w via tiny 6x6 Gaussian elimination
    const A = C.map((row, r) => [...row, w[r]]);
    for (let i = 0; i < 6; i++) {
        let piv = i;
        for (let r = i + 1; r < 6; r++) if (Math.abs(A[r][i]) > Math.abs(A[piv][i])) piv = r;
        [A[i], A[piv]] = [A[piv], A[i]];
        for (let r = i + 1; r < 6; r++) {
            const f = A[r][i] / A[i][i];
            for (let c = i; c < 7; c++) A[r][c] -= f * A[i][c];
        }
    }
    const fBeam = Array(6).fill(0);
    for (let i = 5; i >= 0; i--) {
        let s = A[i][6];
        for (let c = i + 1; c < 6; c++) s -= A[i][c] * fBeam[c];
        fBeam[i] = s / A[i][i];
    }
    return baseZero.map((z, i) => Math.round(z - fBeam[i] * trueGains[i] + noise()));
}

function toggleDemo() {
    if (state.demoMode) {
        clearInterval(state.demoTimer);
        state.demoTimer = null;
        state.demoMode = false;
        state.connected = false;
        el.btnSim.textContent = "Start Synthetic Demo";
        updateConnectionPills();
        return;
    }
    if (state.usbHandle) state.usbHandle.close();
    state.demoMode = true;
    state.connected = true;
    state.polarityMask = 0x00;
    state.demoStartMs = performance.now();
    el.btnSim.textContent = "Stop Demo";
    updateConnectionPills();
    state.demoTimer = setInterval(() => {
        const now = performance.now();
        const step = state.steps[state.stepIdx];
        const counts = synthCountsForStep(step);
        onFrame({
            type: "frame",
            seq: state.demoSeq++,
            timeUs: Math.round((now - state.demoStartMs) * 1000),
            readUs: 64,
            counts,
            receivedMs: now,
        });
    }, Math.round(1000 / EXPECTED_HZ));
}

function handleDeviceReboot(reason) {
    state.bootEpoch += 1;
    state.lastSeq = null;
    state.recentFrames = [];
    state.rateWindow = [];
    if (state.capture) {
        cancelCapture(`ESP32 rebooted mid-capture (${reason}) — capture cancelled cleanly; retry step.`);
    }
    const step = state.steps[state.stepIdx];
    const liveDevMs = state.latestFrame ? (state.latestFrame.timeUs / 1000) : null;
    const hasBlockZero = resolveBlockZero(state.attempts, step.blockId, liveDevMs, "causal", state.bootEpoch);
    if (hasBlockZero && step.kind !== "zero_pre") {
        setQc("warn", `ESP32 reboot detected (${reason})! Recommend redoing ${step.blockId}_z_pre if HX711 power-cycle shifted zero.`);
    }
}

// ── Web Serial Connection (continuous reader) ────────────────────────────────
async function connectUsb() {
    if (state.demoMode) toggleDemo();
    if (state.usbHandle) {
        await state.usbHandle.close();
        state.usbHandle = null;
        state.connected = false;
        state.latestFrame = null;
        state.recentFrames = [];
        state.rateWindow = [];
        updateConnectionPills();
        return;
    }
    try {
        const port = await requestUSB();
        state.connected = true;
        state.latestFrame = null;
        state.recentFrames = [];
        state.rateWindow = [];
        state.lastSeq = null;
        state.lastFrameHostMs = performance.now();
        // Reuse previously confirmed session polarity on reconnect while still listening for fresh banner
        state.polarityMask = state.lastConfirmedPolarityMask;
        updateConnectionPills();
        el.btnConnect.textContent = "Disconnect USB";
        state.usbHandle = readUSB(
            port,
            (line) => {
                const parsed = parseLine(line);
                if (!parsed) return;
                if (parsed.type === "header") {
                    const rebootReason = detectSerialReboot(parsed, state);
                    if (rebootReason) handleDeviceReboot(rebootReason);
                } else if (parsed.type === "polarity") {
                    // Firmware emits # bridge_polarity=0xXX every 1 s as a heartbeat;
                    // only treat a mask change as a reboot/configuration change.
                    const rebootReason = detectSerialReboot(parsed, state);
                    const changed = state.polarityMask !== parsed.mask;
                    state.polarityMask = parsed.mask;
                    state.lastConfirmedPolarityMask = parsed.mask;
                    if (rebootReason) handleDeviceReboot(rebootReason);
                    if (changed) updateConnectionPills();
                } else if (parsed.type === "fault") {
                    state.totalGlitches += 1;
                    const names = parsed.affected?.map(c => c.name).join(",") || `0x${parsed.mask}`;
                    setQc("warn", `HX711 ${parsed.reason} on ${names}`);
                } else if (parsed.type === "frame") {
                    parsed.receivedMs = performance.now();
                    onFrame(parsed);
                }
            },
            (err) => {
                state.connected = false;
                state.usbHandle = null;
                state.latestFrame = null;
                state.recentFrames = [];
                state.rateWindow = [];
                state.lastSeq = null;
                el.btnConnect.textContent = "Connect ESP32 USB";
                if (state.capture) {
                    cancelCapture("USB disconnected mid-capture — all prior steps are safely saved! Reconnect USB & retry this step.");
                } else if (err) {
                    setQc("warn", "USB connection dropped — all completed steps are safely saved in IndexedDB. Click 'Connect ESP32 USB' to resume.");
                }
                updateConnectionPills(err ? "USB lost — Reconnect" : "Disconnected");
            },
        );
        // Request one-off `# bridge_polarity=0xXX` response from firmware on connect
        queryPolarity(port).catch(() => {});
    } catch (err) {
        setQc("bad", `USB error: ${err.message}`);
    }
}

// ── Frame Handler (Continuous Stream + Auto-Hold + Sequence-Fenced Capture) ──
function onFrame(frame) {
    // Detect ESP32 mid-session reboot via backwards seq jump (ignoring valid 32-bit wrap near 0xFFFFFFFF)
    const rebootReason = detectSerialReboot(frame, state);
    if (rebootReason) handleDeviceReboot(rebootReason);
    state.lastSeq = frame.seq;
    state.latestFrame = frame;
    state.lastFrameHostMs = frame.receivedMs;
    state.recentFrames.push(frame);
    if (state.recentFrames.length > 200) state.recentFrames.shift();

    // Pre-mask -1 glitch monitor
    const pre = decodePreMaskCounts(frame.counts, state.polarityMask ?? 0);
    for (const v of pre) if (v === -1) state.totalGlitches++;

    // Estimate rate
    state.rateWindow.push(frame.receivedMs);
    while (state.rateWindow.length > 90) state.rateWindow.shift();

    // Handle active capture / armed auto-hold
    if (state.capture) {
        const cap = state.capture;
        if (cap.mode === "armed") {
            if (frame.receivedMs < cap.startHostMs + 500 || !cap.preZeroMean) return;
            const curDelta = Math.hypot(...frame.counts.map((c, i) => c - cap.preZeroMean[i]));
            if (!cap.sawUnloaded) {
                if (curDelta < 30000) cap.sawUnloaded = true;
                else return;
            }
            if (state.recentFrames.length >= 50) {
                const win = state.recentFrames.slice(-50);
                const deltas = win.map(f => f.counts.map((c, i) => c - cap.preZeroMean[i]));
                const normDelta = Math.hypot(...deltas[deltas.length - 1]);
                const chSds = Array(6).fill(0).map((_, ch) => {
                    const vals = deltas.map(d => d[ch]);
                    const m = vals.reduce((a, b) => a + b, 0) / vals.length;
                    return Math.sqrt(vals.reduce((a, v) => a + (v - m) ** 2, 0) / vals.length);
                });
                const maxSd = Math.max(...chSds);
                // Relax hand-tremor threshold when SF-50 camera OCR is active (OCR tracks gentle drift!)
                const sdLimit = state.cameraActive ? 28000 : 9500;
                if (normDelta > 45000 && maxSd < sdLimit) {
                    cap.mode = "recording";
                    cap.frames = [];
                    cap.ocrSamples = [];
                    cap.recordStartMs = frame.receivedMs;
                    cap.recordEndMs = frame.receivedMs + cap.step.durationS * 1000;
                    beep(880, 120);
                    setQc("warn", state.cameraActive
                        ? `Push detected — keep pushing for ${cap.step.durationS.toFixed(1)} s (camera tracking LCD)...`
                        : `Steady push detected — HOLD STILL for ${cap.step.durationS.toFixed(1)} s...`);
                }
            }
        } else if (cap.mode === "draining") {
            if (frame.receivedMs >= cap.drainUntilMs) {
                cap.mode = "recording";
                cap.frames = [];
                cap.ocrSamples = [];
                cap.recordStartMs = frame.receivedMs;
                cap.recordEndMs = frame.receivedMs + cap.step.durationS * 1000;
                beep(740, 80);
            }
        } else if (cap.mode === "recording") {
            cap.frames.push(frame);
            const pct = Math.min(100, ((frame.receivedMs - cap.recordStartMs) / (cap.step.durationS * 1000)) * 100);
            el.captureProgress.style.width = `${pct.toFixed(0)}%`;
            if (frame.receivedMs >= cap.recordEndMs) {
                finishCapture(cap);
            }
        }
    }
}

// ── Capture Lifecycle ────────────────────────────────────────────────────────
function startCapture() {
    if (state.pendingSf50Attempt) {
        setQc("warn", "Confirm [Enter] or Discard the captured SF-50 reading first!");
        el.sf50Input.focus();
        return;
    }
    if (!state.connected) {
        setQc("bad", "Connect ESP32 USB or click 'Start Synthetic Demo' first.");
        return;
    }
    if (!state.latestFrame || (performance.now() - state.lastFrameHostMs) > 1500) {
        setQc("bad", "No live frames arriving from ESP32 (>1.5 s silent) — check USB cable or reset ESP32.");
        return;
    }
    if (state.polarityMask === null) {
        setQc("warn", "No # bridge_polarity banner seen yet — reset ESP32 once OR press Space again to explicitly confirm polarity=0x00.");
        state.polarityMask = 0x00;
        state.lastConfirmedPolarityMask = 0x00;
        updateConnectionPills();
        return;
    }
    if (state.capture) return;

    const step = state.steps[state.stepIdx];
    const liveDevMs = state.latestFrame ? (state.latestFrame.timeUs / 1000) : null;
    const zBlock = resolveBlockZero(state.attempts, step.blockId, liveDevMs, "causal", state.bootEpoch);
    if ((step.kind === "beam_load" || step.kind === "dw_load" || step.kind === "sf50_push") && !zBlock) {
        setQc("bad", `Capture this block's Pre-Zero (${step.blockId}_z_pre) first!`);
        return;
    }

    el.captureProgress.style.width = "0%";
    const useAutoHold = (step.inputMode === "sf50") && el.chkAutoHold.checked;
    const now = performance.now();
    state.capture = {
        mode: useAutoHold ? "armed" : "draining",
        step,
        preZeroMean: zBlock?.mean ?? null,
        startHostMs: now,
        drainUntilMs: now + DRAIN_MS,
        sawUnloaded: false,
        frames: [],
        ocrSamples: [],
    };
    el.btnCapture.disabled = true;
    el.btnCancelCap.hidden = false;
    setQc("warn", useAutoHold
        ? `ARMED — start unloaded, then push into ${step.band.label} (${step.band.minN}–${step.band.maxN} N) and hold steady (Esc to cancel).`
        : `Draining USB FIFO (${DRAIN_MS} ms) then capturing ${step.durationS.toFixed(1)} s...`);
}

function cancelCapture(msg) {
    state.capture = null;
    el.btnCapture.disabled = false;
    el.btnCancelCap.hidden = true;
    el.captureProgress.style.width = "0%";
    if (msg) {
        beep(280, 180);
        setQc("bad", msg);
    }
}

function finishCapture(cap) {
    const { step, frames, preZeroMean, ocrSamples = [] } = cap;
    state.capture = null;
    el.btnCapture.disabled = false;
    el.btnCancelCap.hidden = true;
    el.captureProgress.style.width = "100%";
    beep(1180, 140);

    if (step.inputMode === "sf50") {
        const ocr = state.cameraActive ? summarizeOcrWindow(ocrSamples) : null;
        if (ocr?.ok) {
            const band = step.band;
            const inLooseBand = !band || (ocr.meanN >= 0.6 * band.minN && ocr.meanN <= 1.4 * band.maxN);
            const autoAccept = Boolean(el.chkAutoOcr?.checked) && inLooseBand && ocr.sdN <= 2.5 && ocr.usedCount >= 10;
            if (autoAccept) {
                commitAttempt(step, frames, preZeroMean, ocr.meanN, null, ocr, ocrSamples);
                return;
            }
        }
        state.pendingSf50Attempt = { step, frames, preZeroMean, ocr, ocrSamples };
        el.sf50Entry.classList.add("visible");
        el.sf50Input.value = ocr?.ok
            ? ocr.meanN.toFixed(2)
            : (state.demoMode ? (0.5 * (step.band.minN + step.band.maxN)).toFixed(1) : "");
        el.sf50Hint.textContent = ocr?.ok
            ? `Camera OCR: ${ocr.meanN.toFixed(2)} ± ${ocr.sdN.toFixed(2)} N (${ocr.usedCount}/${ocr.totalCount} frames, ${ocr.rejectedOutliers} outliers) · Band ${step.band.minN}–${step.band.maxN} N`
            : (ocr
                ? `OCR incomplete (${ocr.reason}) — type live SF-50 N · Band ${step.band.minN}–${step.band.maxN} N`
                : `Band: ${step.band.label} (${step.band.minN}–${step.band.maxN} N) · Captured ${frames.length} frames`);
        setQc(ocr?.ok ? "ok" : "warn", ocr?.ok
            ? `RELEASE PROBE! Camera decoded ${ocr.meanN.toFixed(2)} N — press Enter to confirm (or edit).`
            : "RELEASE PROBE! Type the live SF-50 reading (N) and press Enter.");
        el.sf50Input.focus();
        el.sf50Input.select();
        return;
    }

    commitAttempt(step, frames, preZeroMean, step.targetForceN ?? 0, step.wrench ?? null);
}

async function commitAttempt(step, frames, preZeroMean, forceN, wrenchOverride = null, ocrSummary = null, ocrSamples = null) {
    const scorecard = computeLiveScorecard(state.attempts, state.config, "causal");
    const stepSpacerMm = Number(step.spiderSpacerMm ?? 0);
    const wrenchRef = wrenchOverride ?? (step.spiderPoint ? spiderWrenchWithSpacer(step.spiderPoint, forceN, stepSpacerMm) : null);
    const qc = evaluateCaptureWindow(frames, step, {
        polarityMask: state.polarityMask ?? 0,
        preZeroMean,
        wrenchRef,
        signs: scorecard.beamPrecal.signs ?? state.config.defaultSigns,
        scalarGain: scorecard.kRoute1a ?? 22800,
        modelKey: state.config.modelKey,
    });

    const tMidMs = frames.length ? (frames[0].timeUs + frames[frames.length - 1].timeUs) / 2000 : 0;
    const attempt = {
        attemptId: `att_${String(state.attempts.length + 1).padStart(4, "0")}`,
        timestamp: new Date().toISOString(),
        bootEpoch: state.bootEpoch,
        deviceMidMs: Number(tMidMs.toFixed(2)),
        stepId: step.id,
        blockId: step.blockId,
        phase: step.phase,
        stage: step.stage ?? null,
        spiderSpacerMm: stepSpacerMm,
        kind: step.kind,
        role: step.role,
        branch: step.branch ?? null,
        fixture: step.fixture,
        guideType: step.guideType ?? step.fixture,
        stationId: step.stationId ?? null,
        channelIndex: step.channelIndex ?? null,
        referenceMethod: ocrSummary?.ok ? "sf50_ocr" : step.inputMode,
        referenceForceN: Number((forceN ?? 0).toFixed(4)),
        ocrSummary: ocrSummary ?? undefined,
        ocrSamples: ocrSamples?.length
            ? ocrSamples.map(r => ({ t: Math.round(r.hostMs ?? r.timeMs ?? 0), f: r.force, p: r.pushing ? 1 : 0 }))
            : undefined,
        wrench: wrenchRef,
        accepted: qc.accepted,
        rejectReasons: qc.rejectReasons,
        warnings: qc.warnings,
        capture: {
            mean: qc.mean,
            sd: qc.sd,
            samples: qc.samples,
            stats: qc.stats,
        },
        rawFrames: frames,
    };

    // If re-doing a previously accepted step, mark older accepted copies superseded (kept in audit log!)
    if (attempt.accepted) {
        for (const prev of state.attempts) {
            if (prev.stepId === step.id && prev.accepted) {
                prev.accepted = false;
                prev.rejectReasons = [...(prev.rejectReasons ?? []), "Superseded by newer accepted redo"];
            }
        }
    }

    // Warn if redoing a block's Pre-Zero after loads were already captured in this block
    const priorBlockLoads = (step.kind === "zero_pre")
        ? state.attempts.filter(a => a.accepted && a.blockId === step.blockId && a.kind !== "zero_pre" && a.kind !== "zero_post").length
        : 0;

    state.attempts.push(attempt);
    await persistAll();

    if (!qc.accepted) {
        beep(280, 220);
        setQc("bad", `REJECTED (logged for audit, excluded from fit): ${qc.rejectReasons.join(" | ")}`);
    } else if (priorBlockLoads > 0) {
        setQc("warn", `ACCEPTED Pre-Zero (${qc.samples} frames). Note: ${priorBlockLoads} loaded step(s) already exist in ${step.blockId} — redo them if the clip/cradle moved.`);
        advanceStep();
    } else if (qc.warnings.length) {
        setQc("warn", `ACCEPTED with note (${qc.samples} frames): ${qc.warnings.join(" | ")}`);
        advanceStep();
    } else {
        setQc("ok", `ACCEPTED (${qc.samples} frames, ${qc.stats.hz} Hz, 0 glitches, max read ${qc.stats.maxReadUs} µs).`);
        advanceStep();
    }
    renderAll();
}

function advanceStep() {
    if (state.stepIdx < state.steps.length - 1) state.stepIdx++;
}

function persistAll() {
    state.saving = true;
    el.pillSave.className = "pill warn";
    el.pillSave.textContent = "saving...";
    const snapshot = {
        runId: state.runId,
        createdAt: state.createdAt,
        config: state.config,
        stepIdx: state.stepIdx,
        polarityMask: state.polarityMask,
        lastConfirmedPolarityMask: state.lastConfirmedPolarityMask,
        bootEpoch: state.bootEpoch,
        attempts: state.attempts,
    };
    state.saveQueue = state.saveQueue
        .then(() => saveStateToDb(snapshot))
        .then(() => {
            state.saving = false;
            el.pillSave.className = "pill ok";
            el.pillSave.textContent = "saved ✓";
        })
        .catch(() => {
            state.saving = false;
            el.pillSave.className = "pill bad";
            el.pillSave.textContent = "SAVE FAILED — Export JSON!";
        });
    return state.saveQueue;
}

// ── Rendering ────────────────────────────────────────────────────────────────
function setQc(level, msg) {
    el.qcBanner.className = `qc-banner ${level}`;
    el.qcBanner.textContent = msg;
}

function updateConnectionPills(overrideText = null) {
    if (state.connected) {
        const hz = state.rateWindow.length >= 20
            ? ((state.rateWindow.length - 1) / ((state.rateWindow.at(-1) - state.rateWindow[0]) / 1000)).toFixed(1)
            : "--";
        el.pillStream.className = "pill ok";
        el.pillStream.textContent = state.demoMode ? `DEMO · ${hz} Hz` : `USB · ${hz} Hz`;
    } else {
        el.pillStream.className = "pill warn";
        el.pillStream.textContent = overrideText ?? "Disconnected";
    }
    el.pillPolarity.textContent = state.polarityMask === null
        ? "polarity: waiting"
        : `polarity: 0x${state.polarityMask.toString(16).padStart(2, "0")}`;
    el.pillPolarity.className = state.polarityMask === null ? "pill warn" : "pill ok";
    el.pillGlitch.textContent = `glitches: ${state.totalGlitches}`;
    el.pillGlitch.className = state.totalGlitches > 0 ? "pill bad" : "pill ok";
}

function renderLiveTelemetry() {
    // Stream-stall watchdog: auto-cancel capture if ESP32 goes silent for >1.5 s mid-capture!
    if (state.connected && state.capture && (state.capture.mode === "draining" || state.capture.mode === "recording")) {
        const silentMs = performance.now() - state.lastFrameHostMs;
        if (silentMs > 1500) {
            cancelCapture(`Stream stalled (${(silentMs / 1000).toFixed(1)} s without frames) — check ESP32/USB and retry.`);
        }
    }
    updateConnectionPills();
    const step = state.steps[state.stepIdx];
    const f = state.latestFrame;
    const zBlock = resolveBlockZero(state.attempts, step.blockId, f ? (f.timeUs / 1000) : null, "causal", state.bootEpoch);
    const tare = zBlock?.mean ?? null;

    el.chGrid.innerHTML = CHANNELS.map((ch, i) => {
        const raw = f ? f.counts[i] : null;
        const delta = (f && tare) ? Math.round(f.counts[i] - tare[i]) : null;
        const isTarget = step.phase === 0 && step.channelIndex === i;
        return `<div class="ch-cell ${isTarget ? "target" : ""}">
          <div class="ch-name" style="color:${ch.color}">${ch.name} (GPIO ${ch.gpio})</div>
          <div class="ch-val">${raw === null ? "--" : raw.toLocaleString()}</div>
          <div class="ch-sub">Δ: ${delta === null ? "--" : (delta >= 0 ? "+" : "") + delta.toLocaleString()}</div>
        </div>`;
    }).join("");

    // Use cached scorecard (computed only on renderAll, NOT 8x/sec!)
    const sc = state.cachedScorecard;
    let w = null;
    if (f && tare && sc) {
        const signs = sc.beamPrecal.signs ?? state.config.defaultSigns;
        if (sc.beamPrecal.allReady) {
            w = geometryEstimatePerBeam(f.counts, tare, signs, sc.beamPrecal.gains, state.config.modelKey);
            el.liveModelTag.textContent = "Route 1b (6-Beam K)";
        } else {
            const k = sc.kRoute1a ?? 22800;
            w = geometryEstimatePerBeam(f.counts, tare, signs, Array(6).fill(k), state.config.modelKey);
            el.liveModelTag.textContent = sc.kRoute1a ? `Route 1a (k=${sc.kRoute1a.toFixed(0)})` : "M2 FEM nominal";
        }
    }
    el.wrenchGrid.innerHTML = AXES.map((ax, i) => `
      <div class="w-cell">
        <div class="w-lbl">${ax.name} (${ax.unit})</div>
        <div class="w-val">${w ? (w[i] >= 0 ? "+" : "") + w[i].toFixed(i < 3 ? 3 : 2) : "--"}</div>
      </div>
    `).join("");
}

function renderAll() {
    const step = state.steps[state.stepIdx];
    const doneIds = new Set(state.attempts.filter(a => a.accepted).map(a => a.stepId));
    const rejIds = new Set(state.attempts.filter(a => !a.accepted).map(a => a.stepId));

    // Stage tabs progress (Phase 0, Phase 1A Flush, Phase 1B Spaced, Phase 2 Spaced)
    for (const st of ["p0", "p1_flush", "p1_spaced", "p2_spaced"]) {
        const stSteps = state.steps.filter(s => s.stage === st);
        const stDone = stSteps.filter(s => doneIds.has(s.id)).length;
        const tab = document.querySelector(`.phase-tab[data-stage="${st}"]`);
        if (tab) tab.classList.toggle("active", step.stage === st);
        const metaEl = $(`stageMeta_${st}`);
        if (metaEl) metaEl.textContent = `${stDone} / ${stSteps.length} accepted`;
    }

    el.stepIndexBadge.textContent = `Step ${state.stepIdx + 1} / ${state.steps.length}`;
    el.stepBlockBadge.textContent = step.blockId;
    if (step.stage === "p0") {
        el.stepSpacerBadge.className = "pill";
        el.stepSpacerBadge.textContent = "BARE BEAM";
    } else if (step.stage === "p1_flush") {
        el.stepSpacerBadge.className = "pill warn";
        el.stepSpacerBadge.textContent = "FLUSH · 0.0 mm";
    } else {
        el.stepSpacerBadge.className = "pill ok";
        el.stepSpacerBadge.textContent = `SPACED · +${Number(step.spiderSpacerMm ?? 0).toFixed(2)} mm`;
    }
    el.stepTitle.textContent = step.title;
    el.stepInstruction.textContent = step.instruction;
    el.svgContainer.innerHTML = renderStepIllustration(step);

    if (doneIds.has(step.id)) {
        el.stepStatusPill.className = "pill ok";
        el.stepStatusPill.textContent = "ACCEPTED";
    } else if (rejIds.has(step.id)) {
        el.stepStatusPill.className = "pill bad";
        el.stepStatusPill.textContent = "LAST REJECTED";
    } else {
        el.stepStatusPill.className = "pill";
        el.stepStatusPill.textContent = "PENDING";
    }

    el.btnCapture.textContent = step.inputMode === "sf50" && el.chkAutoHold.checked
        ? "Arm Auto-Hold [Space]"
        : `Capture ${step.durationS.toFixed(1)} s [Space]`;

    // Step list for active stage
    const curStageSteps = state.steps.filter(s => s.stage === step.stage);
    el.stepList.innerHTML = curStageSteps.map(s => {
        const cls = s.index === state.stepIdx ? "current" : (doneIds.has(s.id) ? "done" : (rejIds.has(s.id) ? "rejected" : ""));
        const mark = doneIds.has(s.id) ? "✓" : (rejIds.has(s.id) ? "!" : "·");
        return `<div class="step-item ${cls}" data-jump="${s.index}"><span>${mark} ${s.id}</span><span>${s.kind}</span></div>`;
    }).join("");

    // Scorecard (computed once here and cached for 120 ms live telemetry!)
    const sc = computeLiveScorecard(state.attempts, state.config, "causal");
    state.cachedScorecard = sc;
    const fmtPct = (o) => (o && o.rmsPct !== null) ? `${o.rmsPct.toFixed(2)}%` : "--";
    el.scoreBody.innerHTML = [
        ["Flush A/B Check (P1A, 0 mm)", sc.scores.flushAb],
        ["Spaced DW Holdout (P1B)", sc.scores.dwHoldout],
        ["Unguided Diagonals (P2)", sc.scores.diagHoldout],
        ["Spider Cardinal Fit (P2)", sc.scores.spiderFit],
    ].map(([lbl, row]) => `
      <tr>
        <td>${lbl}</td>
        <td>${fmtPct(row?.route1a)}</td>
        <td>${fmtPct(row?.route1b)}</td>
        <td>${fmtPct(row?.route2)}</td>
      </tr>
    `).join("");

    const ab = sc.flushVsSpaced;
    const fmtG = (v) => v == null ? "--" : v.toFixed(3);
    const fmtSigned = (v, unit) => v == null ? "--" : `${v >= 0 ? "+" : ""}${v.toFixed(2)}${unit}`;
    el.abBody.innerHTML = [
        ["Flush (0 mm)", ab.flush],
        [`Spaced (+${Number(state.config.spider_spacer_mm ?? 0).toFixed(2)} mm)`, ab.spaced],
    ].map(([lbl, s]) => `
      <tr>
        <td>${lbl}${s ? ` (${s.n})` : ""}</td>
        <td>${fmtG(s?.gainMx)}</td>
        <td>${fmtG(s?.gainMy)}</td>
        <td>${fmtG(s?.gainFz)}</td>
        <td>${fmtSigned(s?.twistDeg, "°")}</td>
        <td>${fmtSigned(s?.asymXPct, "%")}</td>
      </tr>
    `).join("");
    el.abNotes.textContent = (ab.deltaMxPp != null || ab.deltaMyPp != null)
        ? `Live Δ (Spaced − Flush): ΔMₓ = ${fmtSigned(ab.deltaMxPp, " pp")} · ΔMᵧ = ${fmtSigned(ab.deltaMyPp, " pp")} (Signorini FEM pred: +15.6 / +13.6 pp) · ${ab.decoder}`
        : `Signorini FEM predeclared jump (0 mm → 2 mm spacer): ΔMₓ = +15.6 pp, ΔMᵧ = +13.6 pp · ${ab.decoder}`;

    el.scoreNotes.textContent = [
        `Route 1a k_DW: ${sc.kRoute1a ?? "--"} cnt/N`,
        `Route 1b spread: ${sc.beamPrecal.p2pSpreadPct !== null ? sc.beamPrecal.p2pSpreadPct + "% p2p" : "--"}`,
        `Route 2 fit trials: ${sc.counts.fitTrials}/51 | cond(X): ${sc.route2Condition ?? "--"}`,
    ].join(" · ");

    el.beamBody.innerHTML = sc.beamPrecal.beams.map(b => `
      <tr>
        <td>${b.name}</td>
        <td>${b.ready ? b.gainCntPerN.toFixed(0) : "--"}</td>
        <td>${b.nonlinPct ?? "--"}</td>
        <td>${b.hystPct ?? "--"}</td>
        <td>${b.zeroRetPct ?? "--"}</td>
      </tr>
    `).join("");

    el.revBody.innerHTML = sc.reversals.length
        ? sc.reversals.map(r => `
            <tr>
              <td>${r.pair}</td>
              <td>${r.angleDeg?.toFixed(2) ?? "--"}°</td>
              <td>${r.closure?.toFixed(3) ?? "--"}</td>
              <td style="color:${r.pass ? "var(--ok)" : "var(--bad)"}">${r.pass ? "PASS" : "REDO"}</td>
            </tr>
          `).join("")
        : `<tr><td colspan="4" style="text-align:center;color:var(--muted);">Complete opposing R or T pairs in Phase 2 to populate</td></tr>`;
}

// ── Metadata Form Binding ────────────────────────────────────────────────────
function syncMetaInputs() {
    document.querySelectorAll("[data-cfg]").forEach(inp => {
        const k = inp.dataset.cfg;
        inp.value = state.config[k] ?? "";
    });
    document.querySelectorAll("[data-mass]").forEach(inp => {
        const k = inp.dataset.mass;
        inp.value = state.config.masses_g[k] ?? "";
    });
    if (el.quickSpacerMm) {
        el.quickSpacerMm.value = Number(state.config.spider_spacer_mm ?? DEFAULT_CONFIG.spider_spacer_mm).toFixed(2);
    }
}

function updateSpacerThickness(val) {
    const mm = Number.isFinite(val) && val >= 0 ? val : 0;
    const prev = state.config.spider_spacer_mm ?? 0;
    state.config.spider_spacer_mm = mm;
    state.steps = buildProtocolSteps(state.config);
    syncMetaInputs();
    const p2Count = state.attempts.filter(a => a.accepted && a.phase === 2 && a.kind === "sf50_push").length;
    if (p2Count > 0 && Math.abs(mm - prev) > 1e-4) {
        setQc("warn", `Spacer thickness updated to ${mm.toFixed(2)} mm — note ${p2Count} Phase 2 push(es) already recorded with prior height.`);
    }
    persistAll();
    renderAll();
}

if (el.quickSpacerMm) {
    el.quickSpacerMm.addEventListener("change", () => updateSpacerThickness(Number(el.quickSpacerMm.value)));
}

document.querySelectorAll("[data-cfg]").forEach(inp => {
    inp.addEventListener("change", () => {
        const k = inp.dataset.cfg;
        const val = inp.type === "number" ? (inp.value === "" ? null : Number(inp.value)) : inp.value;
        if (k === "spider_spacer_mm") { updateSpacerThickness(val ?? 0); return; }
        state.config[k] = val;
        state.steps = buildProtocolSteps(state.config);
        persistAll();
        renderAll();
    });
});
document.querySelectorAll("[data-mass]").forEach(inp => {
    inp.addEventListener("change", () => {
        const k = inp.dataset.mass;
        state.config.masses_g[k] = inp.value === "" ? null : Number(inp.value);
        persistAll();
    });
});

// ── File Download Helper ─────────────────────────────────────────────────────
function downloadText(filename, text, mime) {
    const blob = new Blob([text], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function canNavigate() {
    if (state.capture) {
        setQc("warn", "Cancel [Esc] or finish the active capture before changing steps.");
        return false;
    }
    if (state.pendingSf50Attempt) {
        setQc("warn", "Confirm [Enter] or Discard the captured SF-50 reading before changing steps.");
        el.sf50Input.focus();
        return false;
    }
    return true;
}

// ── Event Listeners ──────────────────────────────────────────────────────────
el.btnConnect.addEventListener("click", connectUsb);
el.btnSim.addEventListener("click", toggleDemo);
el.btnCapture.addEventListener("click", startCapture);
el.btnCancelCap.addEventListener("click", () => cancelCapture("Capture cancelled."));
el.btnRedo.addEventListener("click", startCapture);
el.btnPrev.addEventListener("click", () => { if (canNavigate() && state.stepIdx > 0) { state.stepIdx--; persistAll(); renderAll(); } });
el.btnNext.addEventListener("click", () => { if (canNavigate() && state.stepIdx < state.steps.length - 1) { state.stepIdx++; persistAll(); renderAll(); } });
el.chkAutoHold.addEventListener("change", renderAll);

el.btnSf50Commit.addEventListener("click", () => {
    if (!state.pendingSf50Attempt) return;
    const val = Number(el.sf50Input.value);
    if (!Number.isFinite(val) || val < 1.0 || val > 60.0) {
        setQc("bad", "Enter a valid positive SF-50 force in N (1.0 – 60.0 N).");
        return;
    }
    const { step, frames, preZeroMean, ocr, ocrSamples } = state.pendingSf50Attempt;
    state.pendingSf50Attempt = null;
    el.sf50Entry.classList.remove("visible");
    commitAttempt(step, frames, preZeroMean, val, null, ocr ?? null, ocrSamples ?? null);
});

el.btnSf50Discard.addEventListener("click", () => {
    state.pendingSf50Attempt = null;
    el.sf50Entry.classList.remove("visible");
    setQc("warn", "Discarded push — press Space to retry.");
});

el.sf50Input.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") { ev.preventDefault(); el.btnSf50Commit.click(); }
    else if (ev.key === "Escape") { ev.preventDefault(); el.btnSf50Discard.click(); }
});

document.querySelectorAll(".phase-tab").forEach(btn => {
    btn.addEventListener("click", () => {
        if (!canNavigate()) return;
        const st = btn.dataset.stage;
        const idx = state.steps.findIndex(s => s.stage === st);
        if (idx >= 0) { state.stepIdx = idx; persistAll(); renderAll(); }
    });
});

el.stepList.addEventListener("click", (ev) => {
    const item = ev.target.closest("[data-jump]");
    if (!item || !canNavigate()) return;
    state.stepIdx = Number(item.dataset.jump);
    persistAll();
    renderAll();
});

el.btnExportJson.addEventListener("click", () => {
    const exp = buildSessionExport({
        runId: state.runId,
        config: state.config,
        polarityMask: state.polarityMask ?? 0,
        attempts: state.attempts,
        createdAt: state.createdAt,
    });
    downloadText(`guided_bench_v2_${state.runId}.json`, JSON.stringify(exp, null, 2) + "\n", "application/json");
});

el.btnExportCsv.addEventListener("click", () => {
    const csv = buildRawCSV(state.attempts, state.polarityMask ?? 0);
    downloadText(`guided_bench_v2_${state.runId}_raw.csv`, csv, "text/csv");
});

el.btnImportJson.addEventListener("click", () => el.fileImport.click());
el.fileImport.addEventListener("change", async () => {
    const f = el.fileImport.files?.[0];
    if (!f) return;
    try {
        const data = JSON.parse(await f.text());
        if (data.schema !== "belki-t-guided-bench-v2") throw new Error("Unsupported JSON schema.");
        state.runId = data.runId ?? state.runId;
        state.createdAt = data.createdAt ?? state.createdAt;
        state.config = {
            ...structuredClone(DEFAULT_CONFIG),
            ...(data.config ?? {}),
            masses_g: { ...structuredClone(DEFAULT_CONFIG.masses_g), ...(data.config?.masses_g ?? {}) },
        };
        state.steps = buildProtocolSteps(state.config);
        state.attempts = data.attempts ?? [];
        const doneIds = new Set(state.attempts.filter(a => a.accepted).map(a => a.stepId));
        const firstPending = state.steps.findIndex(s => !doneIds.has(s.id));
        state.stepIdx = firstPending >= 0 ? firstPending : state.steps.length - 1;
        state.polarityMask = data.firmwarePolarityMask ?? 0;
        syncMetaInputs();
        await persistAll();
        renderAll();
        setQc("ok", `Loaded ${state.attempts.length} attempts from ${f.name}.`);
    } catch (err) {
        setQc("bad", `Import error: ${err.message}`);
    }
});

el.btnReset.addEventListener("click", async () => {
    if (!confirm("Start a brand-new guided session? (Export JSON/CSV first if you want to keep current data!)")) return;
    state.runId = `run_${new Date().toISOString().replace(/[:.]/g, "-")}`;
    state.createdAt = new Date().toISOString();
    state.attempts = [];
    state.stepIdx = 0;
    state.totalGlitches = 0;
    await persistAll();
    renderAll();
    setQc("ok", "Started clean session.");
});

window.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && state.capture) { ev.preventDefault(); cancelCapture("Capture cancelled (Esc)."); return; }
    if (document.activeElement && ["INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    if (ev.code === "Space") { ev.preventDefault(); startCapture(); }
    else if (ev.key === "r" || ev.key === "R") { ev.preventDefault(); startCapture(); }
    else if (ev.key === "ArrowLeft") { el.btnPrev.click(); }
    else if (ev.key === "ArrowRight") { el.btnNext.click(); }
});

window.addEventListener("beforeunload", (ev) => {
    if (state.saving || state.pendingSf50Attempt || state.capture) {
        ev.preventDefault();
        ev.returnValue = "";
    }
});

// ── SF-50 Webcam OCR Integration (shares digit-box with index.html!) ────────
const CAM_STORAGE_PREFIX = "belki-t.tal220";
setupGaugeCamera($, {
    active: () => true,
    loadBox: (id) => {
        try { return JSON.parse(localStorage.getItem(`${CAM_STORAGE_PREFIX}.camera.${id}.digit-box`)); }
        catch { return null; }
    },
    saveBox: (id, box) => {
        try { localStorage.setItem(`${CAM_STORAGE_PREFIX}.camera.${id}.digit-box`, JSON.stringify(box)); }
        catch { /* ignore storage errors */ }
    },
    downloadFrame: (blob) => {
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `sf50_lcd_${Date.now()}.png`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    },
    onReading: (reading) => {
        state.cameraActive = true;
        const stamped = { ...reading, hostMs: performance.now() };
        state.lastOcrReading = stamped;
        if (state.capture?.mode === "recording") {
            state.capture.ocrSamples.push(stamped);
        }
        if (el.gaugeForce) {
            el.gaugeForce.textContent = reading.force !== null ? `${reading.force.toFixed(2)} N` : "-- N";
            el.gaugeForce.style.color = reading.force !== null ? "var(--ok)" : "var(--warn)";
        }
        if (el.gaugeDirection) {
            el.gaugeDirection.textContent = reading.force !== null
                ? `${reading.direction || (reading.pushing ? "push" : "idle")}`
                : (reading.issue || "reading...");
        }
    },
    onStop: () => {
        state.cameraActive = false;
        state.lastOcrReading = null;
        if (el.gaugeForce) el.gaugeForce.textContent = "-- N";
        if (el.gaugeDirection) el.gaugeDirection.textContent = "Camera off";
    },
});

// ── Boot & Restore from IndexedDB ────────────────────────────────────────────
(async () => {
    const saved = await loadStateFromDb();
    if (saved) {
        state.runId = saved.runId ?? state.runId;
        state.createdAt = saved.createdAt ?? state.createdAt;
        state.config = {
            ...structuredClone(DEFAULT_CONFIG),
            ...(saved.config ?? {}),
            masses_g: { ...structuredClone(DEFAULT_CONFIG.masses_g), ...(saved.config?.masses_g ?? {}) },
        };
        state.steps = buildProtocolSteps(state.config);
        state.attempts = saved.attempts ?? [];
        const doneIds = new Set(state.attempts.filter(a => a.accepted).map(a => a.stepId));
        const savedIdx = Math.min(saved.stepIdx ?? 0, state.steps.length - 1);
        // If Phase 0 is complete (30/30) and saved index was at the old step 30 boundary, start cleanly at Phase 1A Flush A/B
        const firstPending = state.steps.findIndex(s => !doneIds.has(s.id));
        state.stepIdx = (savedIdx === 30 && firstPending === 30) ? 30 : savedIdx;
        state.bootEpoch = saved.bootEpoch ?? 0;
        state.lastConfirmedPolarityMask = saved.lastConfirmedPolarityMask ?? saved.polarityMask ?? null;
        if (state.attempts.length > 0) {
            setQc("ok", `Restored ${state.attempts.length} saved attempts from IndexedDB (step ${state.stepIdx + 1}).`);
        }
    }
    syncMetaInputs();
    renderAll();
    setInterval(renderLiveTelemetry, 120);
})();
