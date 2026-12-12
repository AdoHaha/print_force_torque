import { CHANNELS, RAW_HEADER, parseLine, queryPolarity, readUSB, requestUSB, saturated } from "./acquisition.mjs?v=4";
import {
    AXES, applyCalibration, deadweight, emptyCalibration, fitCalibration, isVector, summarizeCounts,
} from "./calibration.mjs";
import { drawChart } from "./chart.mjs";
import { GEOMETRY_MODELS, estimateGainFromTopWeight, geometryEstimate, geometryMatrix } from "./geometry.mjs";
import { setupGaugeCamera } from "./gauge-camera.mjs";
import { SPIDER_DRAIN_MS, SPIDER_POINTS, recordSpiderCapture, spiderCaptureCSV, spiderLoadPoint, spiderWrench } from "./spider.mjs";
import { PILOT_STEPS, checkWiring, firmwarePolaritySuggestion } from "./preflight.mjs";
import { renderSpiderMap } from "./spider-map.mjs";
import { mostCommonLCDIssue } from "./sf50.mjs";
import { setupDockingGame } from "./docking.mjs";
import {
    checkLiveTriggerAutoStop, detectTriggerSnap, parseTriggerReadings, triggerCaptureCSV, triggerPullTrial,
} from "./trigger-pull.mjs";

const byId = id => document.getElementById(id);
const STORAGE_KEY = "belki-t.tal220";
const QUIET_MS = 1400;
const READY_TIMEOUT_FLOOR_US = 200000;
const READY_RECOVERY_US = 25000;
const READY_RECOVERY_HOST_MS = 250;
const MAX_TRIALS = 200;
const rawNames = CHANNELS.map(channel => channel.name);
const axisNames = AXES.map(axis => axis.name);
let source = load("source", "demo") === "hardware" ? "hardware" : "demo";
let hardwareMask = load("hardware.last-polarity", 0);
let polarityWaitUntil = -Infinity;
let session = readSavedCalibration(source);
let fit = restoreFit(session);
let geometry = readGeometry(source);
let connection = null;
let opening = false;
let demoTimer = null;
let demoWrench = null;
let tab = "live";
let frames = [];
let paused = null;
let displayTare = null;
let streamZero = null;
let lastArrival = -Infinity;
let gaps = 0;
let faults = 0;
let capture = null;
let lastFault = "";
let lastFaultAt = -Infinity;
let pendingReady = null;
let legendMode = "";
let lastGauge = null;
let gaugeFrames = [];
let spiderResult = load(`${storageSource()}.spider.lastCapture`, null);
let triggerResult = null;
let triggerDemoTimer = null;
let addingSpider = false;
let checkCaptures = [];
let checkResult = null;
const hiddenTraces = new Set();
const signedCount = new Intl.NumberFormat("en", { maximumFractionDigits: 0 });

function node(tag, name, className) {
    const element = document.createElement(tag);
    if (name !== undefined) element.textContent = name;
    if (className) element.className = className;
    return element;
}

function setText(id, text) {
    const element = byId(id);
    const value = String(text);
    if (element.textContent !== value) element.textContent = value;
}

function load(key, fallback) {
    try { return JSON.parse(localStorage.getItem(`${STORAGE_KEY}.${key}`)) ?? fallback; }
    catch { return fallback; }
}

function save(key, value) {
    try {
        localStorage.setItem(`${STORAGE_KEY}.${key}`, JSON.stringify(value));
        return true;
    } catch { return false; }
}

function validateCapture(value, minSamples = 4) {
    return value && isVector(value.mean) && value.mean.every(count => count >= -8388608 && count <= 8388607) &&
        isVector(value.sd) && value.sd.every(deviation => deviation >= 0) &&
        Number.isSafeInteger(value.samples) && value.samples >= minSamples;
}

function validateTrial(trial) {
    return trial && ["fit", "check"].includes(trial.role) &&
        typeof trial.label === "string" && trial.label.length <= 60 &&
        isVector(trial.wrench) && validateCapture(trial.capture, trial.spider ? 1 : 4);
}

function validateSession(value) {
    return value && typeof value.fitted === "boolean" &&
        (value.zero === null || validateCapture(value.zero)) &&
        Array.isArray(value.trials) && value.trials.length <= MAX_TRIALS &&
        (value.zero !== null || !value.fitted) && value.trials.every(validateTrial);
}

function storageSource(mode = source) {
    return mode === "hardware" && hardwareMask ? `hardware.polarity-${hardwareMask}` : mode;
}

function readSavedCalibration(mode) {
    const stored = load(storageSource(mode), null);
    return validateSession(stored) ? stored : { ...emptyCalibration(), fitted: false };
}

function readGeometry(mode) {
    const stored = load(`${storageSource(mode)}.geometry`, null);
    // Standard unreversed hardware wiring (firmware mask 0x00) increases raw counts
    // under downward Tier-1 load and inward Tier-2 load, matching software sign -1
    // relative to the FEM upward/+et convention without rewiring or reflashing.
    const defaultSigns = mode === "hardware" && hardwareMask === 0
        ? CHANNELS.map(() => -1) : CHANNELS.map(() => 1);
    const signs = isVector(stored?.signs) && stored.signs.every(sign => sign === 1 || sign === -1)
        ? stored.signs : defaultSigns;
    const defaultModel = mode === "hardware" ? "pla_m2" : "pla";
    const model = stored?.model && Object.hasOwn(GEOMETRY_MODELS, stored.model) ? stored.model : defaultModel;
    return { signs, gain: Number.isFinite(stored?.gain) && stored.gain > 0 ? stored.gain : null, model };
}

function restoreFit(value) {
    try { return value.fitted ? fitCalibration(value) : null; }
    catch { return null; }
}

function notice(text = "", kind = "error") {
    byId("connection-message").hidden = !text;
    byId("connection-message").dataset.kind = kind;
    setText("connection-message", text);
}

function captureMessage(text, error = false) {
    byId("capture-status").dataset.error = error;
    setText("capture-status", text);
}

function saveSession() {
    if (!save(storageSource(), session)) captureMessage("Browser storage is unavailable. Export the calibration JSON to keep this session.", true);
}

function isFresh() {
    const now = performance.now();
    return (source === "demo" || (Boolean(connection) && now >= polarityWaitUntil)) && now - lastArrival < QUIET_MS;
}

function selectTab(name) {
    if (name !== "spider" && capture?.kind === "spider") finishSpiderCapture("Left Spider calibration.");
    if (name !== "spider" && capture?.kind === "trigger") finishTriggerCapture("Left Spider calibration.");
    if (name !== "preflight" && capture?.kind === "preflight") cancelCapture("Capture canceled when you left the polarity check.");
    tab = name;
    for (const id of ["live", "preflight", "calibration", "spider", "docking"]) {
        byId(id).hidden = id !== name;
        if (id === name) byId(`tab-${id}`).setAttribute("aria-current", "page");
        else byId(`tab-${id}`).removeAttribute("aria-current");
    }
    if (tab === "docking") {
        docking.show();
        if (location.hash !== "#docking") history.replaceState(null, "", "#docking");
    } else {
        docking.hide();
        if (location.hash === "#docking") history.replaceState(null, "", location.pathname + location.search);
    }
    if (tab === "preflight") updateCheck();
    render();
}

function selectSource(mode) {
    clearInterval(demoTimer);
    if (capture?.kind === "spider") finishSpiderCapture("Acquisition source changed.");
    if (capture?.kind === "trigger") finishTriggerCapture("Acquisition source changed.");
    cancelCapture();
    source = mode;
    save("source", mode);
    session = readSavedCalibration(mode);
    fit = restoreFit(session);
    geometry = readGeometry(mode);
    syncGeometrySettings();
    frames = [];
    paused = null;
    displayTare = null;
    streamZero = null;
    lastArrival = -Infinity;
    gaps = faults = 0;
    lastFault = "";
    lastFaultAt = -Infinity;
    pendingReady = null;
    demoWrench = null;
    spiderResult = load(`${storageSource()}.spider.lastCapture`, null);
    triggerResult = null;
    clearInterval(triggerDemoTimer);
    triggerDemoTimer = null;
    renderSpiderResult();
    spiderMessage("");
    resetCheck();
    hiddenTraces.clear();
    legendMode = "";
    notice();
    captureMessage("");
    renderCalibration();
}

function startDemo() {
    selectSource("demo");
    const start = performance.now();
    let seq = 0;
    const offset = [-75800, -114200, -74000, -66300, 166000, 192700];
    const response = [
        [8150, 1300, -1170, 260, 182, -326], [-1460, 7590, 980, -367, -325, 117],
        [1700, -930, 7630, 135, 476, 74], [1090, 1140, 950, 1590, -219, -146],
        [-900, -317, 1320, 141, 1560, 132], [980, 910, -1120, -125, 139, 1650],
    ];
    const tick = () => {
        const timeUs = Math.round((performance.now() - start) * 1000);
        const t = timeUs / 1e6;
        const wrench = demoWrench ?? [
            .18 * Math.sin(2.1 * t), .14 * Math.sin(3.2 * t + .8), .13 * Math.sin(4.4 * t + 2.5),
            .32 * Math.sin(5.1 * t + .5), .43 * Math.sin(3.3 * t + 1.1), .52 * Math.sin(2.75 * t + 1.7),
        ];
        const counts = response.map((row, i) => {
            const value = offset[i] + row.reduce((total, gain, j) => total + gain * wrench[j], 0);
            return Math.max(-8388608, Math.min(8388607, Math.round(value + (Math.random() - .5) * 140)));
        });
        receiveFrame({ seq: seq++, timeUs, readUs: 64 + (seq % 7 === 0 ? 2 : 0), counts });
    };
    tick();
    demoTimer = setInterval(tick, 12);
    render();
}

function receiveLine(line) {
    const reading = parseLine(line);
    if (reading?.type === "polarity") {
        polarityWaitUntil = -Infinity;
        if (reading.mask !== hardwareMask) {
            if (capture?.kind === "spider") finishSpiderCapture("Firmware polarity changed.");
            hardwareMask = reading.mask;
            save("hardware.last-polarity", hardwareMask);
            selectSource("hardware");
            notice(`Firmware reports bridge polarity ${maskText(hardwareMask)}. Loaded the matching calibration session.`, "info");
        }
    }
    if (reading?.type === "frame") receiveFrame(reading);
    if (reading?.type === "fault") {
        faults++;
        lastFaultAt = performance.now();
        const pins = reading.affected.map(({ name, gpio }) => `${name} (G${gpio})`).join(", ");
        const affected = pins || "GPIO mask 0x" + reading.mask;
        if (pendingReady) resolveReadyFault();
        const previous = frames.at(-1);
        const sinceSample = reading.timeUs - previous?.timeUs;
        if (reading.reason === "ready_timeout" && sinceSample >= 0 && sinceSample < READY_TIMEOUT_FLOOR_US) {
            // Legacy firmware could report a timeout after a brief DOUT fluctuation.
            // Wait for a consecutive, timely sample before treating it as recovered.
            pendingReady = { timeUs: reading.timeUs, receivedMs: performance.now(), affected };
            lastFault = `Checking ready signal · ${affected}`;
            return;
        }
        const detail = reading.reason === "ready_timeout" ? "Ready timeout" : "Protocol error";
        lastFault = `${detail} · ${affected}`;
        if (capture?.kind !== "spider") cancelCapture(`Capture stopped. ${lastFault}.`);
    }
}

function resolveReadyFault(frame, previous) {
    const { timeUs, affected } = pendingReady;
    pendingReady = null;
    const resumedAfter = frame?.timeUs - timeUs;
    const consecutive = frame && previous && ((frame.seq - previous.seq) >>> 0) === 1;
    if (consecutive && resumedAfter >= 0 && resumedAfter <= READY_RECOVERY_US) {
        lastFault = `Ready signal recovered · ${affected}`;
    } else {
        lastFault = `Ready signal interrupted · ${affected}`;
        if (capture?.kind !== "spider") cancelCapture(`Capture stopped. ${lastFault}.`);
    }
}

function receiveFrame(frame) {
    frame.receivedMs = performance.now();
    const last = frames.at(-1);
    if (last) {
        const distance = (frame.seq - last.seq) >>> 0;
        if (frame.timeUs < last.timeUs || distance > 0x80000000) {
            if (capture?.kind === "spider") finishSpiderCapture("Device restarted.");
            frames = [];
            paused = null;
            displayTare = null;
            streamZero = null;
            gaps = faults = 0;
            lastFault = "";
            lastFaultAt = -Infinity;
            pendingReady = null;
            cancelCapture("The device restarted. Capture this load again.");
            resetCheck("The device restarted. Start the polarity check again.");
        } else if (distance === 0 || frame.timeUs === last.timeUs) {
            return;
        } else {
            const interrupted = frame.timeUs - last.timeUs > 300000;
            frame.breakBefore = distance > 1 || interrupted;
            if (distance > 1) gaps += distance - 1;
            if (frame.breakBefore && capture?.kind !== "spider") {
                cancelCapture("The device stream was interrupted. Capture this load again.");
            }
        }
    }
    if (pendingReady) resolveReadyFault(frame, last);
    lastArrival = frame.receivedMs;
    streamZero ??= frame.counts;
    frames.push(frame);
    while (frames[0].timeUs < frame.timeUs - 60e6) frames.shift();
    if (capture) collect(frame);
}

function cancelCapture(message) {
    if (!capture) return;
    const spider = capture.kind === "spider" || capture.kind === "trigger";
    const spiderZero = capture.kind === "zero" && tab === "spider";
    const preflight = capture.kind === "preflight";
    capture = null;
    clearInterval(triggerDemoTimer);
    triggerDemoTimer = null;
    byId("capture-progress").hidden = true;
    if (message) {
        if (spider || spiderZero) spiderMessage(message, true);
        if (preflight) checkMessage(message, true);
        if (!spider && !preflight) captureMessage(message, true);
    }
}

function beginCapture(kind, wrench, role, label) {
    if (!isFresh() || capture) return;
    if (kind === "zero" && source === "demo") demoWrench = AXES.map(() => 0);
    const seconds = kind === "preflight" ? 1 : Number(byId("capture-duration").value);
    capture = { kind, wrench, role, label, durationUs: seconds * 1e6, firstUs: null, samples: [] };
    if (kind === "preflight") {
        capture.start = performance.now() + (checkCaptures.length ? 3000 : 0);
        render();
        return;
    }
    byId("capture-progress").value = 0;
    byId("capture-progress").hidden = false;
    captureMessage("Capturing. Keep the fixture steady.");
    render();
}

function collect(frame) {
    if (capture.kind === "spider") return;
    if (capture.kind === "trigger") {
        if (frame.counts.some(saturated)) {
            finishTriggerCapture("A bridge reached the ADC limit. Reduce load and repeat.");
            return;
        }
        capture.firstUs ??= frame.timeUs;
        const timeMs = capture.start + (frame.timeUs - capture.firstUs) / 1000;
        capture.samples.push({ timeMs, frame });
        const status = checkLiveTriggerAutoStop(capture.samples, session.zero?.mean ?? null);
        capture.peakNorm = status.peakNorm;
        capture.liveNorm = status.liveNorm;
        if (status.triggered || (frame.timeUs - capture.firstUs) >= capture.maxDurationUs) {
            finishTriggerCapture(status.triggered ? "" : "Capture window ended (15 s).");
        }
        return;
    }
    if (capture.kind === "preflight" && frame.receivedMs < capture.start) return;
    if (frame.counts.some(saturated)) {
        cancelCapture("A bridge reached the ADC limit. Reduce the load and capture it again.");
        return;
    }
    capture.firstUs ??= frame.timeUs;
    capture.samples.push(frame.counts);
    const elapsed = frame.timeUs - capture.firstUs;
    byId(capture.kind === "preflight" ? "check-progress" : "capture-progress").value = Math.min(1, elapsed / capture.durationUs);
    if (elapsed < capture.durationUs) return;
    const result = summarizeCounts(capture.samples);
    if (result.samples < 4) {
        cancelCapture("Too few frames. Try a longer capture.");
        return;
    }
    const { kind, wrench, role, label } = capture;
    cancelCapture();
    if (kind === "preflight") {
        checkCaptures.push(result);
        if (checkCaptures.length === 1) checkMessage("Unloaded baseline captured.");
        else if (checkCaptures.length === activeCheckSteps().length) checkMessage("Check complete. Release the load.");
        else checkMessage("Captured. Release the load before the next step.");
        updateCheck();
        render();
        return;
    }
    if (kind === "zero") {
        session.zero = result;
        session.fitted = false;
        displayTare = null;
        if (tab === "spider") spiderMessage(`Zero captured. ${result.samples} bridge frames averaged.`);
    } else {
        session.trials.push({ label, role, wrench, capture: result });
        if (role === "fit") session.fitted = false;
    }
    captureMessage(`${kind === "zero" ? "Zero" : label} captured. ${result.samples} frames averaged.`);
    fit = restoreFit(session);
    saveSession();
    renderCalibration();
}

const fields = AXES.map(axis => {
    const label = node("label", `${axis.name} (${axis.unit})`);
    const input = node("input");
    input.type = "number";
    input.step = "any";
    input.value = 0;
    input.required = true;
    label.append(input);
    byId("wrench-fields").append(label);
    return input;
});

function enteredWrench() {
    const values = fields.map(field => field.valueAsNumber);
    if (!isVector(values)) {
        captureMessage("Enter all six wrench components.", true);
        return null;
    }
    return values;
}

function effectiveTare() {
    return displayTare ?? session.zero?.mean ?? streamZero;
}

function geometryTare() {
    return displayTare ?? session.zero?.mean ?? null;
}

function isGeometryMode(mode) {
    return mode === "geometry-force" || mode === "geometry-moment";
}

function geometryMessage(text, error = false) {
    byId("geometry-status").dataset.error = error;
    setText("geometry-status", text);
}

function estimatedGeometry(frame) {
    const tare = geometryTare();
    return tare ? geometryEstimate(frame.counts, tare, geometry.signs, geometry.gain, geometry.model) : null;
}

function selectedFrames() {
    const available = paused ?? frames;
    const cutoff = (available.at(-1)?.timeUs ?? 0) - Number(byId("plot-window").value) * 1e6;
    return available.filter(frame => frame.timeUs >= cutoff);
}

function displayNumber(value) {
    if (Math.abs(value) >= 1e4 || (value !== 0 && Math.abs(value) < .001)) return value.toExponential(2);
    return value.toLocaleString("en", { maximumFractionDigits: 3 });
}

function wrenchPlot(moment, values, units, caption) {
    const labels = AXES.map((axis, i) => ({
        ...axis, detail: units[i < 3 ? 0 : 1], color: CHANNELS[i].color, index: i,
    }));
    return {
        traces: moment ? labels.slice(0, 3) : labels.slice(3),
        labels, unit: units[moment ? 0 : 1], values, caption, wrench: true,
    };
}

function plotConfig(mode) {
    if (isGeometryMode(mode)) {
        const units = geometry.gain ? ["N·m", "N"] : ["count·m", "counts"];
        return wrenchPlot(mode === "geometry-moment", estimatedGeometry, units, "Geometry estimate");
    }
    if (mode === "force" || mode === "moment") {
        return wrenchPlot(mode === "moment", frame => applyCalibration(frame.counts, effectiveTare(), fit.matrix),
            ["N·m", "N"], "Calibrated wrench");
    }
    const labels = CHANNELS.map((channel, index) => ({ ...channel, index, detail: `G${channel.gpio}` }));
    return {
        traces: labels, labels, unit: "Counts", caption: "Raw bridge counts",
        values: mode === "raw" ? frame => frame.counts :
            frame => frame.counts.map((count, i) => count - effectiveTare()[i]),
    };
}

function setupReadings(mode, config) {
    legendMode = mode;
    byId("legend").replaceChildren(...config.traces.map(trace => {
        const button = node("button");
        button.type = "button";
        button.setAttribute("aria-pressed", String(!hiddenTraces.has(trace.name)));
        const swatch = node("i", undefined, "swatch");
        swatch.style.setProperty("--series", trace.color);
        button.append(swatch, trace.name);
        button.onclick = () => {
            if (hiddenTraces.has(trace.name)) hiddenTraces.delete(trace.name);
            else hiddenTraces.add(trace.name);
            button.setAttribute("aria-pressed", String(!hiddenTraces.has(trace.name)));
            render();
        };
        return button;
    }));
    byId("readings").replaceChildren(...config.labels.map(label => {
        const row = node("div", undefined, "reading");
        const left = node("div");
        const title = node("div", undefined, "reading-label");
        const swatch = node("i", undefined, "swatch");
        swatch.style.setProperty("--series", label.color);
        title.append(swatch, label.name);
        left.append(title, node("div", label.detail, "reading-unit"));
        const value = node("div", "—", "reading-value");
        value.id = `reading-${label.index}`;
        row.append(left, value);
        return row;
    }));
    setText("readings-caption", config.caption);
}

let spiderLegendMode = "";

function setupSpiderSignalLegend(modeKey, config) {
    spiderLegendMode = modeKey;
    byId("spider-legend").replaceChildren(...config.traces.map(trace => {
        const button = node("button");
        button.type = "button";
        button.setAttribute("aria-pressed", String(!hiddenTraces.has(trace.name)));
        const swatch = node("i", undefined, "swatch");
        swatch.style.setProperty("--series", trace.color);
        button.append(swatch, trace.name);
        button.onclick = () => {
            if (hiddenTraces.has(trace.name)) hiddenTraces.delete(trace.name);
            else hiddenTraces.add(trace.name);
            button.setAttribute("aria-pressed", String(!hiddenTraces.has(trace.name)));
            render();
        };
        return button;
    }));
    byId("spider-live-values").replaceChildren(...config.labels.map(label => {
        const item = node("div", undefined, "spider-live-item");
        const title = node("div", undefined, "reading-label");
        const swatch = node("i", undefined, "swatch");
        swatch.style.setProperty("--series", label.color);
        title.append(swatch, label.name);
        const val = node("div", "—", "reading-value");
        val.id = `spider-live-val-${label.index}`;
        item.append(title, val);
        return item;
    }));
}

function renderSpiderSignals(fresh) {
    const modeEl = byId("spider-plot-mode");
    const mode = modeEl.value;
    const config = plotConfig(mode);
    const geometryMode = isGeometryMode(mode);
    const legendKey = `${mode}:${config.unit}`;
    if (spiderLegendMode !== legendKey) setupSpiderSignalLegend(legendKey, config);
    const seconds = Number(byId("spider-plot-window").value);
    const cutoff = (frames.at(-1)?.timeUs ?? 0) - seconds * 1e6;
    const samples = frames.filter(frame => frame.timeUs >= cutoff);
    const latest = samples.at(-1);
    const isWrench = config.wrench;
    const needsTare = geometryMode && !geometryTare();
    const latestValues = latest && (!needsTare ? (isWrench ? config.values(latest) : config.values(latest)) : null);
    for (const [i, item] of [...byId("spider-live-values").children].entries()) {
        const displayVal = !latestValues ? "—" : isWrench ? displayNumber(latestValues[i]) : signedCount.format(latestValues[i]);
        setText(`spider-live-val-${i}`, displayVal);
        const rail = !isWrench && latest && (saturated(latest.counts[i]) || latest.counts[i] === -1);
        item.dataset.saturated = Boolean(rail);
        item.title = latest && latest.counts[i] === -1 ? "0xFFFFFF (-1) readout glitch" : rail ? "ADC at full scale" : "";
    }
    const traces = config.traces.filter(trace => !hiddenTraces.has(trace.name));
    const plot = needsTare ? [] : samples.map(frame => ({
        timeUs: frame.timeUs, breakBefore: frame.breakBefore, values: config.values(frame),
    }));
    const empty = needsTare ? "Capture zero or click Tare display" :
        traces.length === 0 ? "Select a signal to plot" : "Waiting for samples";
    drawChart(byId("spider-chart"), plot, traces, seconds, empty);
    setText("spider-plot-units", config.unit);
    const reference = displayTare ? "Display tare" : session.zero ? "Calibration zero" : "Stream start";
    const modelLabel = (GEOMETRY_MODELS[geometry.model] ?? GEOMETRY_MODELS.pla).shortLabel;
    setText("spider-plot-reference", geometryMode ? `Compact Ø180 mm · ${modelLabel} · ${needsTare ? "Tare required" : reference}` :
        mode === "raw" ? "Signed 24-bit ADC output" : `Relative to ${reference.toLowerCase()}`);
    setText("spider-history-caption", `${samples.length.toLocaleString()} frames in ${seconds} s window${latest ? ` · #${latest.seq}` : ""}`);
    byId("spider-tare-button").disabled = !fresh;
}

function renderLive() {
    const plotMode = byId("plot-mode");
    const mode = plotMode.value;
    const config = plotConfig(mode);
    const geometryMode = isGeometryMode(mode);
    const legendKey = `${mode}:${config.unit}`;
    if (legendMode !== legendKey) setupReadings(legendKey, config);
    byId("geometry-settings").hidden = !geometryMode;
    const samples = selectedFrames();
    const latest = samples.at(-1);
    const isWrench = config.wrench;
    const latestValues = latest && (isWrench ? config.values(latest) : latest.counts);
    for (const [i, row] of [...byId("readings").children].entries()) {
        setText(`reading-${i}`, !latestValues ? "—" : isWrench ? displayNumber(latestValues[i]) : signedCount.format(latestValues[i]));
        const rail = !isWrench && latest && saturated(latest.counts[i]);
        row.dataset.saturated = Boolean(rail);
        row.title = rail ? "ADC at full scale" : "";
    }
    const traces = config.traces.filter(trace => !hiddenTraces.has(trace.name));
    const needsTare = geometryMode && !geometryTare();
    const plot = needsTare ? [] : samples.map(frame => ({
        timeUs: frame.timeUs, breakBefore: frame.breakBefore, values: config.values(frame),
    }));
    const seconds = Number(byId("plot-window").value);
    const empty = needsTare ? "Tare the unloaded fixture" :
        traces.length === 0 ? "Select a signal to plot" : "Waiting for samples";
    drawChart(byId("chart"), plot, traces, seconds, empty);
    setText("plot-units", config.unit);
    const reference = displayTare ? "Display tare" : session.zero ? "Calibration zero" : "Stream start";
    const modelLabel = (GEOMETRY_MODELS[geometry.model] ?? GEOMETRY_MODELS.pla).shortLabel;
    setText("plot-reference", geometryMode ? `Compact Ø180 mm · ${modelLabel} · ${needsTare ? "Tare required" : reference}` :
        mode === "raw" ? "Signed 24-bit ADC output" : `Relative to ${reference.toLowerCase()}`);
    byId("geometry-set-gain").disabled = !isFresh() || needsTare;
    setText("history-caption", `${paused ? "Paused · " : ""}${samples.length.toLocaleString()} frames in window`);
    setText("frame-id", latest ? `#${latest.seq}` : "—");
    const age = Math.max(0, (performance.now() - lastArrival) / 1000);
    setText("sample-recent", latest ? isFresh() ? paused ? "Display paused" : "Receiving frames" :
        `Last frame ${Math.floor(age)} s ago` : "Waiting for samples");
}

function render() {
    const fresh = isFresh();
    if (pendingReady && performance.now() - pendingReady.receivedMs >= READY_RECOVERY_HOST_MS) resolveReadyFault();
    if (capture && capture.kind !== "spider" && !fresh) cancelCapture("No fresh samples. Check the connection and capture again.");
    if (capture?.kind === "spider" && performance.now() >= capture.end + SPIDER_DRAIN_MS) finishSpiderCapture();
    const connectionState = source === "demo" ? "demo" : !connection ? "offline" : fresh ? "streaming" : "waiting";
    byId("source-status").dataset.state = connectionState;
    setText("source-label", {
        demo: "Demo mode", offline: "USB disconnected", streaming: "USB streaming", waiting: "USB waiting for data",
    }[connectionState]);
    setText("usb-button", opening ? "Connecting…" : connection ? "Disconnect USB" : "Connect USB");
    byId("usb-button").disabled = opening;
    byId("demo-button").hidden = source === "demo";
    byId("demo-button").disabled = opening;
    setText("live-subtitle", source === "demo" ? "Simulated six-channel bridge readings" : "ESP32 · six HX711 bridge channels");
    setText("cal-subtitle", source === "demo" ? "Demo capture session" : "Hardware capture session");
    byId("tare-button").disabled = !fresh;
    byId("pause-button").disabled = frames.length === 0;
    byId("pause-button").setAttribute("aria-pressed", String(Boolean(paused)));
    setText("pause-button", paused ? "Resume" : "Pause");
    byId("export-data").disabled = frames.length === 0;
    byId("capture-zero").disabled = !fresh || Boolean(capture) || (Boolean(session.zero) && session.trials.length > 0);
    byId("capture-trial").disabled = !fresh || Boolean(capture) || !session.zero || session.trials.length >= MAX_TRIALS;
    byId("capture-duration").disabled = Boolean(capture);
    byId("apply-demo").hidden = source !== "demo";
    byId("unload-demo").hidden = source !== "demo";
    byId("apply-demo").disabled = byId("unload-demo").disabled = Boolean(capture);
    byId("cancel-capture").hidden = !capture;
    byId("import-cal").disabled = Boolean(capture);
    byId("reset-cal").disabled = byId("spider-reset-cal").disabled = Boolean(capture) || (!session.zero && !session.trials.length);
    byId("fit-button").disabled = Boolean(capture) || !session.zero || session.trials.filter(trial => trial.role === "fit").length < AXES.length;

    const recent = frames.slice(-80);
    const period = recent.at(-1)?.timeUs - recent[0]?.timeUs;
    setText("rate", fresh && period > 0 ? ((recent.length - 1) * 1e6 / period).toFixed(1) : "—");
    const readTimes = recent.map(frame => frame.readUs).sort((a, b) => a - b);
    const center = Math.floor(readTimes.length / 2);
    const middle = readTimes.length % 2 ? readTimes[center] : (readTimes[center - 1] + readTimes[center]) / 2;
    setText("burst", fresh && readTimes.length ? middle : "—");
    setText("gaps", gaps);
    setText("faults", faults);
    setText("fault-caption", lastFault || "reported since connect");
    if (tab === "live") renderLive();
    if (tab === "spider") renderSpider(fresh);
    if (tab === "preflight") renderCheckControls(fresh);
}

function renderCalibration(fitMessage) {
    const training = session.trials.filter(trial => trial.role === "fit").length;
    const validation = session.trials.length - training;
    const zero = session.zero;
    setText("zero-state", zero ? "Captured" : "Required");
    byId("zero-state").dataset.ready = Boolean(zero);
    setText("zero-detail", zero ? `${zero.samples} frames averaged` +
        (session.trials.length ? " · zero fixed for these loads" : "") : "Averaged over the capture duration.");
    byId("export-cal").disabled = !zero && session.trials.length === 0;
    setText("fit-count", training);
    setText("check-count", validation);
    setText("condition", fit ? displayNumber(fit.condition) : "—");
    let message = "Capture known loads spanning all six wrench axes.";
    if (fit) {
        message = fit.condition > 1000 ? "Fit is poorly conditioned. Add more independent loads." :
            validation ? "Calibration applied. Check the held-out errors below." : "Calibration applied. Capture independent validation loads to check it.";
    } else if (!zero && training) {
        message = "Capture the unloaded zero to fit the saved loads.";
    } else if (training >= 6) {
        message = "Ready to check rank and fit the calibration.";
    }
    setText("fit-status", fitMessage ?? message);
    byId("error-table").hidden = !fit;
    byId("errors").replaceChildren(...(fit ? AXES.map((axis, i) => {
        const row = node("tr");
        row.append(node("td", `${axis.name} (${axis.unit})`), node("td", displayNumber(fit.fitRms[i])),
            node("td", fit.checkRms ? displayNumber(fit.checkRms[i]) : "—"));
        return row;
    }) : []));
    byId("trial-table").hidden = session.trials.length === 0;
    byId("no-trials").hidden = session.trials.length > 0;
    byId("trials").replaceChildren(...session.trials.map((trial, index) => {
        const row = node("tr");
        row.append(node("td", trial.label), node("td", trial.role === "fit" ? "Fit" : "Validation"),
            ...trial.wrench.map(value => node("td", displayNumber(value))),
            node("td", trial.capture.samples));
        const action = node("td");
        const remove = node("button", "Remove", "button subtle");
        remove.type = "button";
        remove.setAttribute("aria-label", `Remove ${trial.label}`);
        remove.onclick = () => {
            if (capture) return;
            session.trials.splice(index, 1);
            if (trial.role === "fit") session.fitted = false;
            fit = restoreFit(session);
            saveSession();
            renderCalibration();
        };
        action.append(remove);
        row.append(action);
        return row;
    }));
    for (const id of ["plot-mode", "spider-plot-mode"]) {
        const mode = byId(id);
        for (const option of mode.options) if (["force", "moment"].includes(option.value)) option.disabled = !fit;
        if (mode.selectedOptions[0].disabled) mode.value = "relative";
    }
    if (tab === "spider") renderStations();
    render();
}

function download(contents, name, type) {
    const url = URL.createObjectURL(new Blob([contents], { type }));
    const link = node("a");
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function fileName(extension, timestamp = new Date().toISOString()) {
    return `tal220-${source}-${timestamp.replaceAll(":", "-")}.${extension}`;
}

byId("tab-live").onclick = () => selectTab("live");
byId("tab-preflight").onclick = () => selectTab("preflight");
byId("check-spider").onclick = () => selectTab("spider");
byId("tab-calibration").onclick = () => selectTab("calibration");
byId("tab-spider").onclick = () => selectTab("spider");
function currentGeometryProfile() {
    if (!geometry.gain || !Number.isFinite(geometry.gain) || geometry.gain <= 0) return null;
    const info = GEOMETRY_MODELS[geometry.model] ?? GEOMETRY_MODELS.pla_m2;
    const base = geometryMatrix(geometry.model);
    const matrix = base.map(row => row.map((coeff, j) => coeff * geometry.signs[j] / geometry.gain));
    const zero = geometryTare() ?? CHANNELS.map(() => 0);
    return {
        matrix,
        zero,
        mask: source === "hardware" ? hardwareMask : 0,
        name: `1-weight ${info.shortLabel} (k=${Math.round(geometry.gain).toLocaleString("en")})`,
    };
}

const docking = setupDockingGame(byId("docking"), () => ({
    frames,
    connected: Boolean(connection),
    ready: performance.now() >= polarityWaitUntil,
    mask: hardwareMask,
    faultAt: lastFaultAt,
    geometryProfile: currentGeometryProfile(),
}));
byId("tab-docking").onclick = () => selectTab("docking");
byId("spider-review").onclick = () => selectTab("calibration");
byId("plot-mode").onchange = render;
byId("plot-window").onchange = render;
byId("spider-plot-mode").onchange = render;
byId("spider-plot-window").onchange = render;
byId("spider-tare-button").onclick = () => byId("tare-button").click();
byId("pause-button").onclick = () => { paused = paused ? null : frames.slice(); render(); };

const signChecks = CHANNELS.map((channel, i) => {
    const label = node("label");
    const input = node("input");
    input.type = "checkbox";
    input.onchange = () => {
        geometry.signs[i] = input.checked ? -1 : 1;
        save(`${storageSource()}.geometry`, geometry);
        render();
    };
    label.append(input, channel.name);
    byId("geometry-signs").append(label);
    return input;
});

function defaultGeometryStatus() {
    const info = GEOMETRY_MODELS[geometry.model] ?? GEOMETRY_MODELS.pla;
    return `${info.description} Tare unloaded, place a known top weight, and click Set k from weight.`;
}

function syncGeometrySettings() {
    byId("geometry-model").value = geometry.model;
    byId("geometry-gain").value = geometry.gain ?? "";
    signChecks.forEach((input, i) => { input.checked = geometry.signs[i] < 0; });
    geometryMessage(defaultGeometryStatus());
}

byId("geometry-model").onchange = () => {
    const selected = byId("geometry-model").value;
    geometry.model = Object.hasOwn(GEOMETRY_MODELS, selected) ? selected : "pla";
    syncGeometrySettings();
    save(`${storageSource()}.geometry`, geometry);
    render();
};

byId("geometry-gain").onchange = () => {
    const input = byId("geometry-gain");
    const value = input.valueAsNumber;
    geometry.gain = Number.isFinite(value) && value > 0 ? value : null;
    syncGeometrySettings();
    save(`${storageSource()}.geometry`, geometry);
    render();
};

byId("geometry-set-gain").onclick = () => {
    const tare = geometryTare();
    if (!isFresh() || !tare) {
        geometryMessage("Click Tare display while the fixture is unloaded first.", true);
        return;
    }
    const end = frames.at(-1).timeUs;
    const samples = frames.filter(frame => frame.timeUs >= end - 400000).map(frame => frame.counts);
    if (samples.length < 4 || samples.some(values => values.some(saturated))) {
        geometryMessage("Need four or more recent unsaturated frames to measure k.", true);
        return;
    }
    const massGrams = byId("geometry-weight-g").valueAsNumber;
    try {
        const mean = summarizeCounts(samples).mean;
        let result = estimateGainFromTopWeight(mean, tare, geometry.signs, massGrams, geometry.model);
        let autoMatchedSign = false;
        // Accommodate unreversed physical wiring automatically in software: if all three
        // Tier-1 cells moved uniformly opposite to −Fz, flip the software sign convention
        // (all six if still at uniform +1/+1 default, otherwise Tier 1) without requiring
        // any hardware rewiring or firmware polarity change.
        if (result.invertedFz && !result.mixedTier1Signs) {
            const allSame = geometry.signs.every(sign => sign === geometry.signs[0]);
            const indices = allSame ? [0, 1, 2, 3, 4, 5] : [0, 1, 2];
            for (const i of indices) geometry.signs[i] = -geometry.signs[i];
            signChecks.forEach((input, i) => { input.checked = geometry.signs[i] < 0; });
            result = estimateGainFromTopWeight(mean, tare, geometry.signs, massGrams, geometry.model);
            autoMatchedSign = true;
        }
        geometry.gain = Number(result.gain.toPrecision(6));
        byId("geometry-gain").value = geometry.gain;
        save(`${storageSource()}.geometry`, geometry);
        const warnings = [];
        if (result.mixedTier1Signs) warnings.push("Tier-1 channels moved in mixed directions — verify individual T1_1–T1_3 leads.");
        const signNote = autoMatchedSign ? " Software sign matched automatically for current wiring (downward load → −Fz)." : "";
        const summary = `Set k = ${geometry.gain.toLocaleString("en", { maximumFractionDigits: 2 })} counts/N from ${massGrams} g (${result.expectedFz.toFixed(3)} N, ${samples.length} frames).${signNote}`;
        geometryMessage(warnings.length ? `${summary} ${warnings.join(" ")}` : summary, warnings.length > 0);
        render();
    } catch (error) {
        geometryMessage(error.message, true);
    }
};

byId("tare-button").onclick = () => {
    if (!isFresh()) return;
    const end = frames.at(-1).timeUs;
    const samples = frames.filter(frame => frame.timeUs >= end - 400000).map(frame => frame.counts);
    if (samples.length < 4 || samples.some(values => values.some(saturated))) {
        notice("Display tare needs four or more recent frames within ADC range.");
        return;
    }
    displayTare = summarizeCounts(samples).mean;
    if (byId("plot-mode").value === "raw") byId("plot-mode").value = "relative";
    notice();
    render();
};

byId("demo-button").onclick = async () => {
    if (opening) return;
    opening = true;
    render();
    try {
        if (connection) await connection.close();
        startDemo();
    } finally {
        opening = false;
        render();
    }
};

byId("usb-button").onclick = async () => {
    if (opening) return;
    opening = true;
    notice();
    render();
    try {
        if (connection) {
            await connection.close();
        } else {
            const port = await requestUSB();
            if (capture?.kind === "spider") finishSpiderCapture("USB connected.");
            hardwareMask = 0;
            save("hardware.last-polarity", hardwareMask);
            polarityWaitUntil = performance.now() + 1200;
            selectSource("hardware");
            connection = readUSB(port, receiveLine, (error, intentional) => {
                connection = null;
                pendingReady = null;
                if (capture?.kind !== "spider") cancelCapture("USB disconnected during capture.");
                if (!intentional) {
                    notice(error ? `USB stream ended. ${error.message}` : "USB disconnected.");
                }
                render();
            });
            queryPolarity(port).catch(() => {});
        }
    } catch (error) {
        if (error.name !== "NotFoundError") {
            notice(`USB could not open. ${error.message} Close other serial monitors and try again.`);
        }
    } finally {
        opening = false;
        render();
    }
};

const cancelButton = node("button", "Cancel capture", "button subtle");
cancelButton.type = "button";
cancelButton.id = "cancel-capture";
cancelButton.hidden = true;
cancelButton.onclick = () => { cancelCapture(); captureMessage("Capture canceled."); render(); };
byId("unload-demo").after(cancelButton);
byId("capture-zero").onclick = () => beginCapture("zero");
byId("apply-demo").onclick = () => {
    const wrench = enteredWrench();
    if (wrench) { demoWrench = wrench; captureMessage("Wrench applied to the demo stream."); }
};
byId("unload-demo").onclick = () => { demoWrench = AXES.map(() => 0); captureMessage("Demo fixture unloaded."); };
byId("fill-weight").onclick = () => {
    const mass = byId("weight-mass").valueAsNumber;
    const position = ["x", "y", "z"].map(axis => byId(`weight-${axis}`).valueAsNumber);
    if (!Number.isFinite(mass) || mass <= 0 || !position.every(Number.isFinite)) {
        captureMessage("Enter a positive mass and all three lever coordinates.", true);
        return;
    }
    const [axis, sign] = byId("weight-direction").value.split(",").map(Number);
    const wrench = deadweight(mass, position, axis, sign);
    if (!isVector(wrench)) { captureMessage("The computed wrench exceeds numerical range.", true); return; }
    wrench.forEach((value, i) => { fields[i].value = Number(value.toPrecision(10)); });
    captureMessage("Known wrench filled from weight and position.");
};
byId("load-form").onsubmit = event => {
    event.preventDefault();
    if (!session.zero || session.trials.length >= MAX_TRIALS || capture) return;
    const wrench = enteredWrench();
    if (!wrench) return;
    const role = byId("trial-role").value;
    if (role === "fit" && wrench.every(value => value === 0)) {
        captureMessage("Enter a nonzero fit load. Use Capture zero for the unloaded fixture.", true);
        return;
    }
    const label = byId("trial-label").value.trim() || `Load ${session.trials.length + 1}`;
    beginCapture("trial", wrench, role, label);
};
byId("fit-button").onclick = () => {
    try {
        fit = fitCalibration(session);
        session.fitted = true;
        saveSession();
        renderCalibration();
    } catch (error) {
        renderCalibration(error.message);
    }
};
byId("export-data").onclick = () => {
    const selected = selectedFrames();
    if (selected.length === 0) return;
    const useGeometry = isGeometryMode(byId("plot-mode").value);
    const exportWrench = useGeometry ? Boolean(geometryTare()) : Boolean(fit);
    const axes = exportWrench ? AXES.map((axis, i) => {
        if (useGeometry && !geometry.gain) return `geometry_${axis.name}_${i < 3 ? "count_m" : "counts"}`;
        return `${useGeometry ? "geometry_" : ""}${axis.name}_${i < 3 ? "Nm" : "N"}`;
    }) : [];
    const rows = selected.map(frame => [frame.seq, frame.timeUs, frame.readUs, ...frame.counts,
        ...(exportWrench ? useGeometry ? estimatedGeometry(frame) :
            applyCalibration(frame.counts, effectiveTare(), fit.matrix) : [])].join(","));
    download([[...RAW_HEADER, ...axes].join(","), ...rows, ""].join("\n"), fileName("csv"), "text/csv");
};
byId("export-cal").onclick = () => {
    const exportData = {
        version: 1, source, channels: rawNames, axes: axisNames, units: AXES.map(axis => axis.unit),
        firmwarePolarity: source === "hardware" ? hardwareMask : 0,
        datum: "Unloaded flange center", session, solution: fit,
    };
    download(JSON.stringify(exportData, null, 2) + "\n", fileName("json"), "application/json");
};
byId("import-cal").onclick = () => byId("import-file").click();
byId("import-file").onchange = async () => {
    const field = byId("import-file");
    const file = field.files[0];
    field.value = "";
    if (!file || capture) return;
    try {
        if (file.size > 2e6) throw new Error("The calibration file exceeds 2 MB.");
        const value = JSON.parse(await file.text());
        if (capture) return;
        if (value.version !== 1 || !["demo", "hardware"].includes(value.source) ||
            value.channels?.join(",") !== rawNames.join(",") || value.axes?.join(",") !== axisNames.join(",")) {
            throw new Error("The file does not match the TAL220 calibration format.");
        }
        if (connection && value.source !== source) throw new Error("Disconnect USB to open a demo calibration.");
        if (value.source === "hardware" && (value.firmwarePolarity ?? 0) !== hardwareMask) {
            throw new Error("Connect hardware with the same firmware polarity setting before importing this calibration.");
        }
        if (value.kind === "spider-loads") {
            if (value.source !== "hardware" || !Array.isArray(value.trials) || !value.trials.length || !value.trials.every(trial =>
                validateTrial(trial) && trial.spider && Object.hasOwn(SPIDER_POINTS, trial.spider.kit) &&
                SPIDER_POINTS[trial.spider.kit].some(point => point.id === trial.spider.point) &&
                typeof trial.spider.capturedAt === "string")) {
                throw new Error("The file does not contain valid Spider loads.");
            }
            if (source !== value.source) selectSource(value.source);
            captureMessage(appendSpiderTrials(value.trials));
            return;
        }
        if (!validateSession(value.session)) throw new Error("The file does not match the TAL220 calibration format.");
        const existing = value.source === source ? session : readSavedCalibration(value.source);
        if ((existing.zero || existing.trials.length) && !window.confirm(`Replace the ${value.source} calibration with this file?`)) return;
        const importedFit = value.session.fitted ? fitCalibration(value.session) : null;
        if (source !== value.source) {
            if (value.source === "demo") startDemo();
            else selectSource("hardware");
        }
        session = value.session;
        fit = importedFit;
        displayTare = null;
        captureMessage("Calibration imported.");
        saveSession();
        renderCalibration();
    } catch (error) {
        captureMessage(error.message, true);
    }
};
function clearCalibration() {
    if ((!session.zero && !session.trials.length) || capture ||
        !window.confirm(`Clear the unloaded zero, captured loads, and fitted calibration for the ${source} session?`)) return;
    session = { ...emptyCalibration(), fitted: false };
    fit = null;
    displayTare = null;
    const saved = save(storageSource(), session);
    const message = saved ? "Calibration cleared." :
        "Calibration cleared for this visit. Browser storage could not save the change.";
    captureMessage(message, !saved);
    spiderMessage(message, !saved);
    renderSpiderResult();
    renderCalibration();
}

byId("reset-cal").onclick = byId("spider-reset-cal").onclick = clearCalibration;

function checkMessage(text, error = false) {
    byId("check-status").dataset.error = error;
    setText("check-status", text);
}

function maskText(mask) {
    return `0x${mask.toString(16).padStart(2, "0").toUpperCase()}`;
}

function activeCheckSteps() {
    return PILOT_STEPS[byId("check-fixture").value];
}

function resetCheck(message = "") {
    checkCaptures = [];
    checkMessage(message);
    updateCheck();
}

function renderCheckControls(fresh) {
    const hardwareReady = source === "hardware" && fresh;
    const complete = checkCaptures.length === activeCheckSteps().length;
    const running = capture?.kind === "preflight";
    byId("check-capture").disabled = !hardwareReady || Boolean(capture) || complete;
    byId("check-cancel").hidden = !running;
    byId("check-repeat").hidden = byId("check-reset").hidden = Boolean(capture) || !checkCaptures.length;
    byId("check-progress").hidden = !running;
    byId("check-apply").disabled = !hardwareReady || Boolean(capture);
    byId("check-fixture").disabled = Boolean(capture);
    if (running) {
        const remaining = Math.ceil((capture.start - performance.now()) / 1000);
        checkMessage(remaining > 0 ? `Apply the indicated load. Capture starts in ${remaining} s.` :
            "Recording. Keep the load steady.");
    }
}

function updateCheck() {
    const kit = byId("check-fixture").value;
    const steps = activeCheckSteps();
    const step = steps[checkCaptures.length];
    setText("check-step", step ? step.name : "Check complete");
    setText("check-instruction", step?.instruction ?? "Review the channel suggestions and release the load.");
    byId("check-map").hidden = kit === "deck";
    if (kit !== "deck") renderSpiderMap(byId("check-map"), kit, step?.point);
    byId("check-raw").hidden = checkCaptures.length === 0;
    const zero = checkCaptures[0]?.mean;
    byId("check-raw-rows").replaceChildren(...checkCaptures.map((entry, i) => {
        const row = node("tr");
        row.append(node("td", steps[i].name), ...entry.mean.map((value, j) => node("td", signedCount.format(value - zero[j]))));
        return row;
    }));

    checkResult = step ? null : checkWiring(checkCaptures, geometry.signs, geometry.model, steps);
    byId("check-result").hidden = !checkResult;
    setText("check-result-description", checkResult ? `${GEOMETRY_MODELS[geometry.model].shortLabel} decoder` :
        "Complete the six captures to compare the wiring with the geometry model.");
    if (!checkResult) return;
    const { upperSigns, weakLower, weakLoads, current, best } = checkResult;
    const angleText = current.separation === null ? "The current horizontal axis angle is unresolved." :
        `Current lower-tier decoding gives ${current.separation.toFixed(0)}° between the responses to perpendicular pushes.`;
    setText("check-angle", angleText + (best?.separation != null ? ` Suggested mapping gives ${best.separation.toFixed(0)}°.` : ""));
    const inputs = [0, 1, 2, ...(best ? best.order.map(i => i + 3) : [3, 4, 5])];
    const signs = [...upperSigns, ...(best?.signs ?? [null, null, null])];
    const reordered = inputs.some((input, i) => input !== i);
    const headings = node("tr");
    headings.append(...["Fixture channel", "USB column", "Polarity"].map(text => node("th", text)));
    const head = node("thead");
    const body = node("tbody");
    head.append(headings);
    body.append(...CHANNELS.map((channel, i) => {
        const row = node("tr");
        const input = CHANNELS[inputs[i]];
        const polarity = signs[i] === null ? "Unconfirmed" : signs[i] < 0 ? "Reverse" : "Normal";
        const lowerUnknown = i >= 3 && !best;
        row.append(node("td", channel.name), node("td", lowerUnknown ? "—" : `${input.name} (G${input.gpio})`), node("td", polarity));
        return row;
    }));
    const table = node("table");
    table.setAttribute("aria-label", "Suggested bridge channel mapping and polarity");
    table.append(head, body);
    byId("check-channels").replaceChildren(table);
    const needsChange = signs.some((sign, i) => sign !== null && sign !== geometry.signs[i]);
    byId("check-apply").hidden = !best || reordered || !needsChange;
    const suggestedMask = firmwarePolaritySuggestion(hardwareMask, checkResult);
    byId("check-firmware").hidden = suggestedMask === null;
    if (suggestedMask !== null) setText("check-firmware-flag", `-DBELKI_T_BRIDGE_POLARITY_MASK=${maskText(suggestedMask)}`);
    const uncertainUpper = upperSigns.includes(null) ? " Repeat the centered downward load for the unconfirmed upper channels." : "";
    let advice;
    if (best) {
        advice = reordered ? "The best match suggests a different lower-tier wiring order. Check the physical leads against the suggested USB columns before applying polarity." :
            needsChange ? "The lower-tier order matches. Apply the suggested polarities to the Geometry decoder." :
                "The measured polarities match the current Geometry settings.";
    } else {
        const weak = weakLower.flatMap((value, i) => value ? [CHANNELS[i + 3].name] : []);
        advice = weak.length ? `Weak response on ${weak.join(", ")}. Check those channels and repeat the pushes.` :
            weakLoads.some(Boolean) ? "Some pushes were too weak or unsteady. Repeat the check with steady loads." :
                "No clear lower-tier match. Confirm the +X mark and repeat the pushes along the two perpendicular axes.";
    }
    setText("check-recommendation", advice + uncertainUpper + " The centered load checks upper polarity and assumes the upper-tier channel order.");
}

byId("check-capture").onclick = () => {
    if (byId("check-capture").disabled) return;
    byId("check-progress").value = 0;
    beginCapture("preflight");
};
byId("check-cancel").onclick = () => {
    cancelCapture();
    checkMessage("Capture canceled.");
    render();
};
byId("check-repeat").onclick = () => {
    checkCaptures.pop();
    checkMessage("Repeat the indicated step.");
    updateCheck();
    render();
};
byId("check-reset").onclick = () => { resetCheck(); render(); };
byId("check-fixture").onchange = () => { resetCheck(); render(); };
byId("check-apply").onclick = () => {
    const { upperSigns, best } = checkResult;
    geometry.signs = [...upperSigns.map((sign, i) => sign ?? geometry.signs[i]), ...best.signs];
    const saved = save(`${storageSource()}.geometry`, geometry);
    syncGeometrySettings();
    updateCheck();
    checkMessage(saved ? "Geometry polarities saved." : "Geometry polarities applied for this visit. Browser storage is unavailable.", !saved);
    render();
};
byId("check-export").onclick = () => {
    const header = ["step", ...rawNames.map(name => `${name}_delta`), ...rawNames.map(name => `${name}_sd`),
        "samples", "firmware_polarity", "fixture", "station"];
    const zero = checkCaptures[0].mean;
    const steps = activeCheckSteps();
    const rows = checkCaptures.map(({ mean, sd, samples }, i) => [
        steps[i].name, ...mean.map((value, j) => value - zero[j]), ...sd,
        samples, maskText(hardwareMask), byId("check-fixture").value, steps[i].point?.id ?? "",
    ].join(","));
    download([header.join(","), ...rows, ""].join("\n"), fileName("polarity.csv"), "text/csv");
};

function spiderMessage(text, error = false) {
    byId("spider-status").dataset.error = error;
    setText("spider-status", text);
}

function spiderMethod() {
    return byId("spider-method").value;
}

function spiderKit() {
    return byId("spider-kit").value;
}

function triggerForceN() {
    const val = Number(byId("trigger-force-n").value);
    return Number.isFinite(val) && val > 0 ? val : 0;
}

function selectedPoint() {
    return SPIDER_POINTS[spiderKit()].find(point => point.id === byId("spider-point").value);
}

function effectiveSpiderMode() {
    if (spiderMethod() === "trigger") return "trigger";
    if (spiderKit() === "string") return "pull";
    return byId("spider-load-mode").value;
}

function capturedPointIds(kit) {
    return new Set(session.trials.filter(trial => trial.spider?.kit === kit).map(trial => trial.spider.point));
}

function updateSpiderMethodUI() {
    const isTrigger = spiderMethod() === "trigger";
    const kit = spiderKit();
    byId("trigger-panel").hidden = !isTrigger;
    byId("camera-panel").hidden = isTrigger;
    byId("spider-camera-controls").hidden = isTrigger;
    byId("spider-load-mode-label").hidden = isTrigger || kit === "string";
    setText("spider-capture", isTrigger ? "Arm trigger pull" : "Start capture");
    setText("spider-subtitle", isTrigger
        ? "Camera-free bistable trigger calibration: thread cord, arm pull, pull 2–3 s until snap."
        : "Record the SF-50 webcam and bridge readings.");
}

function renderStations(preferred = byId("spider-point").value) {
    const kit = spiderKit();
    const points = SPIDER_POINTS[kit];
    const captured = capturedPointIds(kit);
    const fitPoints = points.filter(p => p.role === "fit");
    const fitDone = fitPoints.filter(p => captured.has(p.id)).length;
    setText("trigger-progress-tag", `${fitDone} / ${fitPoints.length} fit`);
    const picker = byId("spider-point");
    picker.replaceChildren(...points.map(point => new Option(
        `${captured.has(point.id) ? "✓ " : ""}${point.name}${point.role === "check" ? " · validation" : ""}`, point.id,
    )));
    picker.value = points.some(point => point.id === preferred) ? preferred :
        (points.find(point => !captured.has(point.id)) ?? points[0]).id;
    renderStation();
}

function renderStation() {
    updateSpiderMethodUI();
    const kit = spiderKit();
    const mode = effectiveSpiderMode();
    const point = spiderLoadPoint(selectedPoint(), mode, kit);
    setText("spider-instruction", point.instruction);
    const wrench = triggerForceN() > 0 && spiderMethod() === "trigger"
        ? spiderWrench(point, triggerForceN())
        : null;
    const wrenchNote = wrench
        ? ` · at ${triggerForceN().toFixed(2)} N: F=(${wrench.slice(3).map(v => v.toFixed(1)).join(", ")}) N, M=(${wrench.slice(0, 3).map(v => v.toFixed(2)).join(", ")}) N·m`
        : "";
    setText("spider-datum", `${point.role === "fit" ? "Fit load" : "Held-out validation"} · (${point.position.join(", ")}) mm from flange${wrenchNote}`);
    renderSpiderMap(byId("spider-map"), kit, point, mode, capturedPointIds(kit));
}

function drawTriggerTrace(samples, detected = null) {
    const canvas = byId("trigger-trace");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0e1722";
    ctx.fillRect(0, 0, w, h);

    if (!samples || samples.length < 2) {
        ctx.fillStyle = "#7f96ad";
        ctx.font = "13px system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("Click 'Arm trigger pull' (or 'Simulate snap pull' in Demo mode), then pull smoothly until snap.", w / 2, h / 2);
        return;
    }

    const t0 = samples[0].timeMs;
    const tEnd = Math.max(t0 + 500, samples.at(-1).timeMs);
    let norms = detected?.norms;
    if (!norms || norms.length !== samples.length) {
        const base = samples.slice(0, Math.min(5, samples.length));
        const z = [0, 1, 2, 3, 4, 5].map(i => base.reduce((s, r) => s + r.frame.counts[i], 0) / base.length);
        norms = samples.map(s => Math.hypot(...s.frame.counts.map((c, i) => c - z[i])));
    }
    const maxN = Math.max(1000, ...norms) * 1.12;
    const padL = 44, padR = 14, padT = 16, padB = 24;
    const pw = w - padL - padR;
    const ph = h - padT - padB;
    const xOf = ms => padL + ((ms - t0) / (tEnd - t0)) * pw;
    const yOf = val => padT + ph - (val / maxN) * ph;

    // Subtle grid
    ctx.strokeStyle = "#1f3042";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
        const y = padT + (ph * g) / 4;
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    }

    // Trace curve
    ctx.strokeStyle = "#47d7bc";
    ctx.lineWidth = 2;
    ctx.beginPath();
    samples.forEach((s, i) => {
        const x = xOf(s.timeMs), y = yOf(norms[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Detected peak & cliff overlay
    if (detected?.ok) {
        const px = xOf(samples[detected.peakIdx].timeMs);
        const py = yOf(norms[detected.peakIdx]);
        ctx.strokeStyle = "rgba(249, 138, 159, 0.45)";
        ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, h - padB); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "#ff5c7c";
        ctx.beginPath(); ctx.arc(px, py, 5, 0, 2 * Math.PI); ctx.fill();
        ctx.fillStyle = "#e6eef8";
        ctx.font = "11px monospace";
        ctx.textAlign = px > w * 0.7 ? "right" : "left";
        ctx.fillText(`PEAK (${detected.rampS.toFixed(2)}s ramp, -${detected.dropPct.toFixed(0)}%)`, px + (px > w * 0.7 ? -8 : 8), Math.max(padT + 12, py - 6));
    }

    // Axes labels
    ctx.fillStyle = "#8ea3b8";
    ctx.font = "10px monospace";
    ctx.textAlign = "right";
    ctx.fillText(`${Math.round(maxN / 1000)}k`, padL - 6, padT + 8);
    ctx.fillText("0", padL - 6, h - padB);
    ctx.textAlign = "right";
    ctx.fillText(`${((tEnd - t0) / 1000).toFixed(1)} s`, w - padR, h - 7);
}

function spiderUSBState() {
    return !connection ? "disconnected" : isFresh() ? "streaming" : "waiting";
}

function renderSpider(fresh) {
    const hardware = source === "hardware" && fresh;
    const streamReady = fresh && frames.length > 0;
    const isTrigger = spiderMethod() === "trigger";
    const now = performance.now();
    const zero = session.zero;
    const busy = Boolean(capture);
    const runningCam = capture?.kind === "spider";
    const runningTrig = capture?.kind === "trigger";

    const usb = spiderUSBState();
    const bridgeCountsText = streamReady ? frames.at(-1).counts.join(" / ") : "—";
    const usbStatus = hardware ? `USB frame #${frames.at(-1).seq} · T1_1 to T2_3` :
        source === "demo" ? `Demo stream #${frames.at(-1)?.seq ?? 0} · T1_1 to T2_3` :
            usb === "disconnected" ? "USB disconnected" : lastFault || "USB connected. Waiting for bridge samples.";

    if (isTrigger) {
        setText("trigger-bridge", bridgeCountsText);
        setText("trigger-bridge-state", usbStatus);
        if (runningTrig) {
            drawTriggerTrace(capture.samples, null);
            const elapsedS = capture.firstUs != null ? ((capture.samples.at(-1).frame.timeUs - capture.firstUs) / 1e6) : 0;
            byId("spider-progress").value = Math.min(1, elapsedS / (capture.maxDurationUs / 1e6));
            setText("trigger-peak-readout", `Armed · ${Math.round(capture.liveNorm || 0).toLocaleString()} cnt`);
            setText("trigger-peak-detail", capture.peakNorm > 2500 ? "Pull detected — waiting for snap cliff…" : "Pull smoothly over 2–3 s until trigger snaps…");
            spiderMessage("Armed — pull smoothly over 2–3 s until the trigger snaps (auto-stops after drop).");
        } else if (triggerResult?.detected?.ok) {
            const d = triggerResult.detected;
            drawTriggerTrace(triggerResult.samples, d);
            setText("trigger-peak-readout", `${triggerResult.forceN.toFixed(2)} N @ ${d.rampS.toFixed(2)} s`);
            setText("trigger-peak-detail", `${d.cliffDetected ? "Pre-cliff peak" : "Max sample"} · drop ${d.dropPct.toFixed(0)}% in ${d.dropMs.toFixed(0)} ms · norm ${Math.round(d.peakNorm).toLocaleString()}`);
        } else {
            drawTriggerTrace(triggerResult?.samples ?? null, null);
            setText("trigger-peak-readout", "—");
            setText("trigger-peak-detail", "Arm pull, then pull steadily over 2–3 s until snap.");
        }
        byId("spider-zero").disabled = !streamReady || busy;
        byId("spider-capture").disabled = busy || !streamReady || triggerForceN() <= 0;
        byId("trigger-demo-snap").hidden = source !== "demo";
        byId("trigger-demo-snap").disabled = busy || !streamReady || triggerForceN() <= 0;
        byId("spider-cancel").hidden = !runningTrig && capture?.kind !== "zero";
        setText("spider-cancel", runningTrig ? "Stop & find peak" : "Cancel zero");
    } else {
        const gauge = lastGauge && now - lastGauge.timeMs < 350 ? lastGauge : null;
        const approximate = gauge?.minForce !== undefined;
        setText("gauge-force", gauge ? `${approximate ? "≈ " : ""}${gauge.force.toFixed(approximate ? 1 : 2)} N` : "—");
        const direction = !gauge ? "Waiting for a readable LCD" : gauge.force === 0 ? "Unloaded gauge" :
            gauge.direction === "push" ? "Push detected" : gauge.direction === "pull" ? "Pull detected" :
                "Arrow unclear · using station direction";
        setText("gauge-direction", approximate ? `${direction} · ${gauge.minForce.toFixed(2)}–${gauge.maxForce.toFixed(2)} N` : direction);
        const recentGaugeFrames = gaugeFrames.filter(reading => now - reading.timeMs <= 1000);
        const readable = recentGaugeFrames.filter(reading => reading.force !== null).length;
        const issue = mostCommonLCDIssue(recentGaugeFrames);
        setText("gauge-quality", recentGaugeFrames.length ?
            `${readable}/${recentGaugeFrames.length} LCD frames read${issue ? ` · skipped for ${issue}` : ""}` : "");
        setText("spider-bridge", hardware ? frames.at(-1).counts.join(" / ") : "—");
        setText("spider-bridge-state", usbStatus);
        byId("spider-zero").disabled = !hardware || busy;
        byId("spider-capture").disabled = busy || (!connection && byId("gauge-viewfinder").hidden);
        byId("trigger-demo-snap").hidden = true;
        byId("spider-cancel").hidden = !runningCam && capture?.kind !== "zero";
        setText("spider-cancel", runningCam ? "Stop and save" : "Cancel zero");
        if (runningCam) {
            if (now >= capture.start) capture.usbAtStart ??= usb;
            byId("spider-progress").value = Math.max(0, Math.min(1, (now - capture.start) / (capture.end - capture.start)));
            const status = now < capture.start ? `Apply the ${capture.mode} now. Capture starts in ${Math.ceil((capture.start - now) / 1000)} s.` :
                "Recording.";
            spiderMessage(usb === "streaming" ? status : `${status} ${usbStatus}`);
        }
    }

    setText("spider-zero-state", capture?.kind === "zero" ? "Capturing zero…" : zero ? "Zero captured" : "Needed when fitting");
    for (const id of ["spider-method", "spider-kit", "spider-point", "spider-load-mode", "spider-duration", "trigger-force-n"]) {
        byId(id).disabled = busy;
    }
    byId("spider-progress").hidden = !busy;
    if (capture?.kind === "zero") {
        byId("spider-progress").value = byId("capture-progress").value;
    }
    renderSpiderSignals(fresh);
}

function renderSpiderResult() {
    const isTrigger = spiderMethod() === "trigger";
    if (isTrigger) {
        byId("spider-result").hidden = !triggerResult;
        if (!triggerResult) return;
        const { point, kit, capturedAt, forceN, detected, samples } = triggerResult;
        const key = spiderRecordingKey({ kit, point: point.id, capturedAt });
        const count = session.trials.filter(trial => trial.spider && spiderRecordingKey(trial.spider) === key).length;
        const added = count ? " · added to calibration" : "";
        const peakTxt = detected?.ok
            ? `${forceN.toFixed(2)} N · ${detected.cliffDetected ? "snap cliff" : "max"} (${detected.rampS.toFixed(2)} s ramp, −${detected.dropPct.toFixed(0)}%)`
            : detected?.issue || "No peak detected";
        setText("spider-summary", `${point.name} · ${peakTxt} · ${samples.length} bridge frames${added}`);
        const canAdd = !capture && Boolean(detected?.ok) && count === 0;
        byId("spider-add-next").hidden = false;
        byId("spider-add-next").disabled = !canAdd;
        byId("spider-add").disabled = !canAdd;
        return;
    }
    byId("spider-add-next").hidden = true;
    byId("spider-result").hidden = !spiderResult;
    if (!spiderResult) return;
    const { point, kit, capturedAt, diagnose, mode } = spiderResult;
    const key = spiderRecordingKey({ kit, point: point.id, capturedAt });
    const count = session.trials.filter(trial => trial.spider && spiderRecordingKey(trial.spider) === key).length;
    const added = count ? ` · ${count} added to calibration` : "";
    const loadMode = mode === "pull" ? " · Pull" : "";
    setText("spider-summary", `${point.name}${loadMode} · ${diagnose.decodedFrames}/${diagnose.lcdFrames} LCD frames read · ${diagnose.bridgeFrames} bridge samples${added}`);
    byId("spider-add").disabled = Boolean(capture) || addingSpider || count > 0;
}

function spiderRecordingKey({ kit, point, capturedAt }) {
    return JSON.stringify([kit, point, capturedAt]);
}

function appendSpiderTrials(trials, advanceNext = false) {
    const existing = new Set(session.trials.filter(trial => trial.spider).map(trial => spiderRecordingKey(trial.spider)));
    const added = trials.filter(trial => !existing.has(spiderRecordingKey(trial.spider)));
    if (!added.length) return "These Spider loads are already in Wrench calibration.";
    if (session.trials.length + added.length > MAX_TRIALS) throw new Error("The calibration session is full.");
    session.trials.push(...added);
    if (added.some(trial => trial.role === "fit")) session.fitted = false;
    fit = restoreFit(session);
    const saved = save(storageSource(), session);
    renderStations(advanceNext ? "" : byId("spider-point").value);
    renderSpiderResult();
    renderCalibration();
    return `Added ${added.length} Spider ${added.length === 1 ? "load" : "loads"}.${saved ? "" : " Export JSON to keep this session."}`;
}

function finishTriggerCapture(interruption = "") {
    if (capture?.kind !== "trigger") return;
    const { point, kit, start, samples, forceN } = capture;
    cancelCapture();
    if (source === "demo") demoWrench = null;
    const capturedAt = new Date().toISOString();
    const detected = detectTriggerSnap(samples, session.zero?.mean ?? null);
    triggerResult = {
        kit, point, forceN, start, samples, detected, capturedAt, zero: session.zero?.mean ?? null,
    };
    renderSpiderResult();
    drawTriggerTrace(samples, detected);
    if (!detected.ok) {
        spiderMessage([interruption, detected.issue].filter(Boolean).join(" "), true);
    } else {
        const msg = [
            interruption,
            `Snap peak captured (${forceN.toFixed(2)} N, ${detected.rampS.toFixed(2)} s ramp, −${detected.dropPct.toFixed(0)}% drop).`,
            ...detected.warnings,
        ].filter(Boolean).join(" ");
        spiderMessage(msg, detected.warnings.length > 0);
    }
    render();
}

function finishSpiderCapture(interruption = "") {
    const { point, kit, start, end, optical, mode, usbAtStart } = capture;
    cancelCapture();
    const capturedAt = new Date().toISOString();
    const hardware = source === "hardware";
    const recording = recordSpiderCapture(optical, hardware ? frames : [], start, end, hardware ? session.zero?.mean : undefined);
    const diagnose = { ...recording.diagnose, usbAtStart, usbAtEnd: spiderUSBState(), usbFault: lastFault || null };
    spiderResult = {
        ...recording, diagnose, kit, point, mode, capturedAt, interruption,
    };
    const saved = save(`${storageSource()}.spider.lastCapture`, spiderResult);
    session.lastSpiderCapture = {
        capturedAt, kit, point: point.id, mode, outcome: "recorded", interruption, ...diagnose,
    };
    save(storageSource(), session);
    renderSpiderResult();
    const message = saved ? "Recording saved." :
        "Recording complete. Export capture CSV before leaving this page.";
    const issues = [];
    if (!diagnose.bridgeFrames) {
        issues.push(diagnose.usbAtEnd === "disconnected" ? "USB was disconnected at the end of the recording." :
            diagnose.bridgeReceipts ? "USB frames arrived outside the aligned capture window." :
                `No bridge samples received.${diagnose.usbFault ? ` ${diagnose.usbFault}.` : ""}`);
    }
    if (!diagnose.decodedFrames) {
        issues.push(diagnose.lcdIssue ? `LCD decode failed. Most skipped frames showed ${diagnose.lcdIssue}.` :
            "No force reading decoded.");
    }
    const mismatched = mode === "pull" ? diagnose.confirmedPushes : diagnose.confirmedPulls;
    if (mismatched) issues.push("The LCD arrow disagreed with the selected load direction.");
    spiderMessage([interruption, message, ...issues].filter(Boolean).join(" "), !saved || issues.length > 0);
}

function armTriggerPull() {
    const fTrig = triggerForceN();
    if (fTrig <= 0) {
        spiderMessage("Enter your calibrated trigger snap force (N) first.", true);
        return;
    }
    const kit = spiderKit();
    const point = spiderLoadPoint(selectedPoint(), "trigger", kit);
    triggerResult = null;
    capture = {
        kind: "trigger",
        start: performance.now(),
        firstUs: null,
        maxDurationUs: 15 * 1e6,
        point,
        kit,
        forceN: fTrig,
        samples: [],
        peakNorm: 0,
        liveNorm: 0,
    };
    renderSpiderResult();
    render();
}

function addTriggerResult(advanceNext) {
    if (capture || !triggerResult?.detected?.ok) return;
    try {
        const trial = triggerPullTrial(triggerResult);
        const message = appendSpiderTrials([trial], advanceNext);
        if (advanceNext) {
            const fitPts = SPIDER_POINTS[triggerResult.kit].filter(p => p.role === "fit");
            const done = fitPts.filter(p => capturedPointIds(triggerResult.kit).has(p.id)).length;
            spiderMessage(`${message} (${done}/${fitPts.length} fit stations complete — ${done >= fitPts.length ? "ready to Review & fit!" : "ready for next station."})`);
            triggerResult = null;
            renderSpiderResult();
            render();
        } else {
            selectTab("calibration");
            captureMessage(message);
        }
    } catch (error) {
        spiderMessage(error.message, true);
    }
}

byId("spider-method").value = load("spider.method", "trigger");
byId("trigger-force-n").value = String(load("spider.triggerForceN", 33.5));
byId("spider-method").onchange = () => {
    save("spider.method", spiderMethod());
    if (spiderMethod() === "trigger" && spiderKit() === "dimple") byId("spider-kit").value = "string";
    renderStations("");
    renderSpiderResult();
    render();
};
byId("trigger-force-n").oninput = () => {
    if (triggerForceN() > 0) save("spider.triggerForceN", triggerForceN());
    renderStation();
};
byId("trigger-apply-mean").onclick = () => {
    const parsed = parseTriggerReadings(byId("trigger-readings").value);
    if (!parsed) {
        setText("trigger-readings-stats", "Enter positive force values in N (e.g. 33.4, 33.6, 33.5).");
        return;
    }
    byId("trigger-force-n").value = parsed.mean.toFixed(2);
    save("spider.triggerForceN", Number(parsed.mean.toFixed(2)));
    setText("trigger-readings-stats", `n=${parsed.count} · mean ${parsed.mean.toFixed(2)} N ± ${parsed.sd.toFixed(2)} N (CV ${parsed.cvPct.toFixed(2)}%)`);
    renderStation();
};
byId("spider-kit").onchange = () => renderStations("");
byId("spider-point").onchange = renderStation;
byId("spider-load-mode").onchange = renderStation;
byId("tab-spider").addEventListener("click", () => {
    renderStations();
    renderSpiderResult();
    render();
});
byId("spider-zero").onclick = () => {
    spiderMessage("Unload the fixture and keep it steady while zero is measured.");
    beginCapture("zero");
};
byId("spider-cancel").onclick = () => {
    if (capture?.kind === "spider") finishSpiderCapture();
    else if (capture?.kind === "trigger") finishTriggerCapture();
    else {
        cancelCapture();
        spiderMessage("Zero capture canceled.");
    }
    render();
};
byId("spider-capture").onclick = () => {
    if (byId("spider-capture").disabled) return;
    if (spiderMethod() === "trigger") {
        armTriggerPull();
        return;
    }
    const start = performance.now() + 3000;
    const durationMs = Number(byId("spider-duration").value) * 1000;
    const mode = effectiveSpiderMode();
    capture = {
        kind: "spider", start, end: start + durationMs, point: spiderLoadPoint(selectedPoint(), mode, spiderKit()),
        kit: spiderKit(), mode, optical: [],
    };
    renderSpiderResult();
    render();
};
byId("trigger-demo-snap").onclick = () => {
    if (byId("trigger-demo-snap").disabled || source !== "demo") return;
    armTriggerPull();
    const { point, forceN } = capture;
    const unitW = spiderWrench(point, 1);
    const tStart = performance.now();
    const baseMs = 450;
    const rampMs = 2300;
    clearInterval(triggerDemoTimer);
    triggerDemoTimer = setInterval(() => {
        if (capture?.kind !== "trigger") {
            clearInterval(triggerDemoTimer);
            triggerDemoTimer = null;
            demoWrench = null;
            return;
        }
        const dt = performance.now() - tStart;
        if (dt < baseMs) {
            demoWrench = [0, 0, 0, 0, 0, 0];
        } else if (dt < baseMs + rampMs) {
            const f = forceN * ((dt - baseMs) / rampMs);
            demoWrench = unitW.map(v => v * f);
        } else {
            // Instant snap drop to 0 N!
            demoWrench = [0, 0, 0, 0, 0, 0];
        }
    }, 15);
};
byId("spider-add-next").onclick = () => addTriggerResult(true);
byId("spider-add").onclick = async () => {
    if (spiderMethod() === "trigger") {
        addTriggerResult(false);
        return;
    }
    if (capture || addingSpider || !spiderResult) return;
    const recording = spiderResult;
    const calibration = session;
    addingSpider = true;
    renderSpiderResult();
    try {
        const { summarizeSpiderCapture, spiderTrials } = await import("./spider-regression.mjs?v=5");
        if (capture || recording !== spiderResult || calibration !== session) return;
        const summary = summarizeSpiderCapture(recording);
        if (!summary.points.length) {
            spiderMessage(summary.fitIssue, true);
            return;
        }
        const message = appendSpiderTrials(spiderTrials(summary));
        selectTab("calibration");
        captureMessage(message);
    } catch (error) {
        spiderMessage(error.message, true);
    } finally {
        addingSpider = false;
        renderSpiderResult();
    }
};
byId("spider-export").onclick = () => {
    if (spiderMethod() === "trigger" && triggerResult) {
        download(triggerCaptureCSV(triggerResult), fileName("trigger-pull.csv", triggerResult.capturedAt), "text/csv");
        return;
    }
    if (spiderResult) {
        download(spiderCaptureCSV(spiderResult), fileName("spider.csv", spiderResult.capturedAt), "text/csv");
    }
};

setupGaugeCamera(byId, {
    active: () => tab === "spider",
    downloadFrame: blob => download(blob, fileName("lcd.png"), "image/png"),
    onReading(reading) {
        gaugeFrames.push(reading);
        while (gaugeFrames[0].timeMs < reading.timeMs - 1000) gaugeFrames.shift();
        if (reading.force !== null) lastGauge = reading;
        if (capture?.kind === "spider" && reading.timeMs >= capture.start && reading.timeMs < capture.end) {
            capture.optical.push(reading);
        }
    },
    onStop() {
        lastGauge = null;
        gaugeFrames = [];
        if (capture?.kind === "spider") finishSpiderCapture("Camera stopped.");
        if (tab === "spider") render();
    },
    loadBox: id => load(`camera.${id}.digit-box`, null),
    saveBox: (id, box) => save(`camera.${id}.digit-box`, box),
});

if (source === "demo") startDemo();
else {
    syncGeometrySettings();
    renderCalibration();
}
renderStations();
renderSpiderResult();
if (location.hash === "#docking") selectTab("docking");
setInterval(render, 100);
