import { summarizeCounts } from "./calibration.mjs";
import { spiderWrench } from "./spider.mjs";

const MIN_DELAY_MS = -150;
const MAX_DELAY_MS = 650;
const DELAY_STEP_MS = 10;
const MAX_LEVELS = 5;
const MIN_POINT_SAMPLES = 4;
const MAX_RELATIVE_ERROR = .6;
const MAX_TIMING_FORCE_ERROR_N = .5;

const forceValues = reading => [reading.force, reading.minForce ?? reading.force, reading.maxForce ?? reading.force];
const countsOf = sample => sample.frame.counts;

function interpolate(samples, timeMs, valuesOf) {
    if (timeMs < samples[0].timeMs || timeMs > samples.at(-1).timeMs) return null;
    let left = 0;
    let right = samples.length - 1;
    while (right - left > 1) {
        const middle = Math.floor((left + right) / 2);
        if (samples[middle].timeMs > timeMs) right = middle;
        else left = middle;
    }
    const before = valuesOf(samples[left]);
    const after = valuesOf(samples[right]);
    const width = samples[right].timeMs - samples[left].timeMs;
    const fraction = width > 0 ? (timeMs - samples[left].timeMs) / width : 0;
    return before.map((value, i) => value + fraction * (after[i] - value));
}

// A force change along one fixed load line should produce proportional
// changes in the six bridges. The centered fit is independent of the tare.
function delayError(camera, bridge, delayMs, zero) {
    const raw = camera.map(reading => interpolate(bridge, reading.timeMs - delayMs, countsOf));
    if (raw.some(values => !values)) return Infinity;
    const { mean, sd } = summarizeCounts(raw);
    const reference = zero ?? mean;
    const forceOffset = zero ? 0 : camera.reduce((sum, reading) => sum + reading.force, 0) / camera.length;
    const forces = camera.map(reading => reading.force - forceOffset);
    const forceEnergy = forces.reduce((sum, force) => sum + force ** 2, 0);
    if (!forceEnergy) return Infinity;
    const deltas = raw.map(row => row.map((value, i) => value - reference[i]));
    const gains = reference.map((_, i) => {
        let cross = 0;
        for (const [j, force] of forces.entries()) cross += force * deltas[j][i];
        return cross / forceEnergy;
    });
    const variation = sd.reduce((sum, value) => sum + value ** 2, 0) * camera.length;
    let residual = 0;
    for (const [j, delta] of deltas.entries()) {
        for (const [i, value] of delta.entries()) residual += (value - forces[j] * gains[i]) ** 2;
    }
    return variation > 0 ? Math.sqrt(residual / variation) : Infinity;
}

function bestDelay(scores) {
    const best = scores.reduce((lowest, score) => score.error < lowest.error ? score : lowest, { error: Infinity });
    const near = scores.filter(score => score.error <= best.error + .02);
    return { best, near };
}

function estimateDelay(camera, bridge, zero) {
    // Compare every proposed lag on the same camera frames so a candidate
    // cannot look better just by trimming off a difficult part of the trace.
    const common = camera.filter(({ timeMs }) => timeMs >= bridge[0].timeMs + MAX_DELAY_MS &&
        timeMs <= bridge.at(-1).timeMs + MIN_DELAY_MS);
    if (common.length < MIN_POINT_SAMPLES) {
        return { issue: "overlap" };
    }
    const scores = [];
    for (let delayMs = MIN_DELAY_MS; delayMs <= MAX_DELAY_MS; delayMs += DELAY_STEP_MS) {
        scores.push({ delayMs, error: delayError(common, bridge, delayMs) });
    }
    const { best, near } = bestDelay(scores);
    if (best.error > MAX_RELATIVE_ERROR) {
        return { issue: "response", error: Number.isFinite(best.error) ? best.error : null };
    }
    const lags = near.map(({ delayMs }) => delayMs);
    if (!zero) return { ...best, lags };

    // A straight ramp can explain the same changes at several delays.
    // Compare those delays with the unloaded datum as well.
    const anchored = bestDelay(lags.map(delayMs => ({
        delayMs, error: delayError(common, bridge, delayMs, zero),
    })));
    if (anchored.best.error > MAX_RELATIVE_ERROR) {
        return { ...best, lags, zeroError: anchored.best.error, issue: "zero" };
    }
    const compatible = anchored.near.filter(({ error }) => error <= MAX_RELATIVE_ERROR);
    const centered = compatible.find(({ delayMs }) => delayMs === best.delayMs);
    const { delayMs, error: zeroError } = centered ?? anchored.best;
    return {
        delayMs, error: delayError(common, bridge, delayMs), zeroError,
        lags: compatible.map(({ delayMs }) => delayMs),
    };
}

export function fitSpiderLoadLevels(camera, calibrationBridge, zero) {
    // Use the exported hold window so a recording can be replayed.
    const { lags, ...estimate } = estimateDelay(camera, calibrationBridge, zero);
    if (!lags) return { points: [], bridge: calibrationBridge, ...estimate };
    const bridge = calibrationBridge.map(sample => ({
        ...sample, estimatedForce: interpolate(camera, sample.timeMs + estimate.delayMs, forceValues),
    }));
    const minDelayMs = lags[0];
    const maxDelayMs = lags.at(-1);
    const result = { points: [], bridge, minDelayMs, maxDelayMs, ...estimate };
    const first = camera[0].timeMs;
    const last = camera.at(-1).timeMs;
    const loaded = bridge.filter(sample => sample.estimatedForce?.[0] > 0);
    if (!loaded.length) return { ...result, issue: result.issue ?? "levels" };
    const minN = Math.min(...loaded.map(sample => sample.estimatedForce[0]));
    const maxN = Math.max(...loaded.map(sample => sample.estimatedForce[0]));
    const width = Math.max(.25, (maxN - minN) / MAX_LEVELS);
    const bins = Array.from({ length: MAX_LEVELS }, () => []);
    for (const sample of loaded) {
        const index = Math.min(MAX_LEVELS - 1, Math.floor((sample.estimatedForce[0] - minN) / width));
        bins[index].push(sample);
    }
    const populated = bins.filter(bin => bin.length >= MIN_POINT_SAMPLES);
    if (!populated.length) return { ...result, issue: result.issue ?? "levels" };

    // Keep the same ADC samples in each bin while checking how a different
    // plausible lag would change the reference force assigned to that bin.
    let timingForceErrorN = null;
    const points = populated.map(bin => {
        const forceN = bin.reduce((sum, sample) => sum + sample.estimatedForce[0], 0) / bin.length;
        const common = bin.filter(({ timeMs }) => timeMs + minDelayMs >= first && timeMs + maxDelayMs <= last);
        const baseline = common.reduce((sum, sample) => sum + sample.estimatedForce[0], 0) / common.length;
        for (const lag of lags) {
            if (!common.length) break;
            const alternateN = common.reduce((sum, { timeMs }) =>
                sum + interpolate(camera, timeMs + lag, forceValues)[0], 0) / common.length;
            timingForceErrorN = Math.max(timingForceErrorN ?? 0, Math.abs(baseline - alternateN));
        }
        return { forceN, counts: summarizeCounts(bin.map(countsOf)) };
    });
    const issue = result.issue ?? (timingForceErrorN > MAX_TIMING_FORCE_ERROR_N ? "timing" : null);
    return { ...result, points, timingForceErrorN, issue };
}

export function summarizeSpiderCapture(recording) {
    const { start, camera, bridge, diagnose, zero } = recording;
    if (!camera.length) return { ...recording, fitIssue: "No force reading decoded." };
    if (!bridge.length) return { ...recording, fitIssue: "No bridge samples received." };

    const sharedStart = Math.max(camera[0].timeMs, bridge[0].timeMs);
    const sharedEnd = Math.min(camera.at(-1).timeMs, bridge.at(-1).timeMs);
    const inSharedWindow = ({ timeMs }) => timeMs >= sharedStart && timeMs <= sharedEnd;
    const sharedCamera = camera.filter(inSharedWindow);
    if (!sharedCamera.length) return { ...recording, fitIssue: "No force reading overlapped the bridge samples." };

    const sharedBridge = bridge.filter(inSharedWindow);
    const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
    const forceN = mean(sharedCamera.map(reading => reading.force));
    const lower = reading => reading.minForce ?? reading.force;
    const upper = reading => reading.maxForce ?? reading.force;
    const minN = Math.min(...camera.map(lower));
    const maxN = Math.max(...camera.map(upper));

    let result = { points: [], bridge: sharedBridge };
    if (sharedBridge.length >= 2 && maxN - minN > .5) {
        result = fitSpiderLoadLevels(sharedCamera, sharedBridge, zero);
    }
    const useMean = !result.points.length && forceN > 0;
    if (useMean) {
        // A sparse recording can still contribute one point. If the LCD
        // instant falls between ADC samples, use the nearest recorded count.
        const center = mean(sharedCamera.map(reading => reading.timeMs));
        const closest = bridge.reduce((nearest, sample) =>
            Math.abs(sample.timeMs - center) < Math.abs(nearest.timeMs - center) ? sample : nearest);
        const samples = sharedBridge.length ? sharedBridge : [closest];
        result.points = [{ forceN, counts: summarizeCounts(samples.map(({ frame }) => frame.counts)) }];
    }
    const estimates = new Map(result.bridge.map(sample => [sample.frame, sample]));
    return {
        ...recording,
        bridge: bridge.map(sample => estimates.get(sample.frame) ?? sample),
        points: result.points, fitIssue: result.points.length ? "" : "The recorded force was 0 N.",
        reference: {
            method: useMean || result.delayMs === undefined ? "shared_window" : "estimated_lcd_delay",
            lcdDelayMs: result.delayMs ?? null, alignmentError: result.error ?? null, zeroError: result.zeroError ?? null,
            minLcdDelayMs: result.minDelayMs ?? null, maxLcdDelayMs: result.maxDelayMs ?? null,
            timingForceErrorN: result.timingForceErrorN ?? null, alignmentIssue: result.issue ?? null,
            sharedStartMs: sharedStart - start, sharedEndMs: sharedEnd - start,
            forceN, minN, maxN, opticalFrames: diagnose.lcdFrames, decodedFrames: camera.length, bridgeFrames: bridge.length,
            unclearUnderLoad: diagnose.unclearUnderLoad,
            cameraSamples: sharedCamera.length, meanMinN: mean(sharedCamera.map(lower)), meanMaxN: mean(sharedCamera.map(upper)),
            uncertainCameraSamples: sharedCamera.filter(reading => reading.minForce !== undefined).length,
            cameraTimestamp: [...new Set(sharedCamera.map(reading => reading.clock))].join(" / "),
        },
    };
}

export function spiderTrials({ point, kit, capturedAt, points, reference, mode = "push" }) {
    return points.map(({ forceN, counts }) => ({
        label: `${point.name} · ${forceN.toFixed(2)} N${mode === "pull" ? " pull" : ""}`,
        role: point.role,
        wrench: spiderWrench(point, forceN),
        capture: counts,
        spider: { kit, point: point.id, mode, ...reference, levelN: forceN, capturedAt },
    }));
}
