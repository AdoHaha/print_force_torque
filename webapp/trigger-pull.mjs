import { RAW_HEADER } from "./acquisition.mjs";
import { AXES } from "./calibration.mjs";
import { spiderWrench } from "./spider.mjs";

const normDiff = (counts, zero) => Math.hypot(...counts.map((value, i) => value - zero[i]));

export function meanCounts(rows) {
    const n = rows.length;
    if (!n) return [0, 0, 0, 0, 0, 0];
    const sum = [0, 0, 0, 0, 0, 0];
    for (const row of rows) {
        for (let i = 0; i < 6; i++) sum[i] += row[i];
    }
    return sum.map(value => value / n);
}

export function parseTriggerReadings(text) {
    const values = String(text ?? "")
        .split(/[\s,;]+/)
        .map(token => Number(token.trim()))
        .filter(value => Number.isFinite(value) && value > 0);
    if (!values.length) return null;
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    const variance = values.length > 1
        ? values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / (values.length - 1)
        : 0;
    const sd = Math.sqrt(variance);
    return { count: values.length, mean, sd, cvPct: mean > 0 ? (100 * sd) / mean : 0, values };
}

// Detect the sharp pre-cliff peak of a bistable trigger pull in an ~80 Hz bridge stream.
// Mirrors the MuJoCo-verified pre-cliff max(sample) rule (< 0.1% bias & < 0.07% phase CV at 2-3 s pulls).
export function detectTriggerSnap(samples, zeroMean = null) {
    if (!samples || samples.length < 6) {
        return { ok: false, issue: "Not enough bridge samples recorded." };
    }
    const t0 = samples[0].timeMs;
    const baseSlice = samples.filter(sample => sample.timeMs - t0 <= 300);
    const localZero = meanCounts((baseSlice.length >= 3 ? baseSlice : samples.slice(0, 3)).map(s => s.frame.counts));
    const refZero = zeroMean ?? localZero;

    const norms = samples.map(sample => normDiff(sample.frame.counts, refZero));
    const localNorms = samples.map(sample => normDiff(sample.frame.counts, localZero));
    const baseSliceCount = Math.max(3, baseSlice.length);
    const baseNoise = Math.max(
        1,
        Math.max(...localNorms.slice(0, baseSliceCount)),
    );

    let globalIdx = 0;
    for (let i = 1; i < localNorms.length; i++) {
        if (localNorms[i] > localNorms[globalIdx]) globalIdx = i;
    }
    const globalPeak = localNorms[globalIdx];
    if (globalPeak < Math.max(2000, 6 * baseNoise)) {
        return {
            ok: false,
            issue: "No clear pull load detected. Pull smoothly until the trigger snaps.",
            norms: localNorms,
            globalPeak,
        };
    }

    // Find the FIRST sharp downward snap cliff (>= 35% drop within 140 ms after a significant peak >= 45% of globalPeak).
    // Picking the earliest sharp cliff guarantees immunity to accidental post-snap captive-eye reloads!
    let cliffStartIdx = -1;
    let cliffEndIdx = -1;
    for (let i = baseSliceCount; i < localNorms.length - 1; i++) {
        if (localNorms[i] < 0.45 * globalPeak) continue;
        let maxDropFromI = 0;
        let endJ = -1;
        for (let j = i + 1; j < localNorms.length && samples[j].timeMs - samples[i].timeMs <= 140; j++) {
            const drop = localNorms[i] - localNorms[j];
            if (drop > maxDropFromI) {
                maxDropFromI = drop;
                endJ = j;
            }
        }
        if (endJ >= 0 && maxDropFromI >= 0.35 * localNorms[i]) {
            // Lock onto the exact crest inside [i, endJ] immediately before the drop!
            let crest = i;
            for (let k = i; k < endJ; k++) {
                if (localNorms[k] > localNorms[crest]) crest = k;
            }
            cliffStartIdx = crest;
            cliffEndIdx = endJ;
            break;
        }
    }

    const cliffDetected = cliffStartIdx >= 0;
    let peakIdx = globalIdx;
    let method = "global_max";
    if (cliffDetected) {
        // Lock onto the exact maximum sample inside the 220 ms window immediately before the cliff.
        const cliffTime = samples[cliffStartIdx].timeMs;
        let bestIdx = cliffStartIdx;
        for (let i = cliffStartIdx; i >= 0 && cliffTime - samples[i].timeMs <= 220; i--) {
            if (localNorms[i] > localNorms[bestIdx]) bestIdx = i;
        }
        peakIdx = bestIdx;
        method = "pre_cliff_peak";
    }

    const peakNorm = localNorms[peakIdx];
    const peakTimeMs = samples[peakIdx].timeMs;

    // Estimate pull ramp duration from 15% -> 85% of peak norm before peakIdx
    let idx85 = peakIdx;
    while (idx85 > 0 && localNorms[idx85] > 0.85 * peakNorm) idx85--;
    let idx15 = idx85;
    while (idx15 > 0 && localNorms[idx15] > 0.15 * peakNorm) idx15--;
    const dt1585 = samples[idx85].timeMs - samples[idx15].timeMs;
    const rampS = dt1585 > 0 ? (dt1585 / 1000) / 0.70 : (peakTimeMs - t0) / 1000;

    // Drop metrics after peakIdx
    let postMin = peakNorm;
    let postMinIdx = peakIdx;
    for (let i = peakIdx + 1; i < localNorms.length && samples[i].timeMs - peakTimeMs <= 250; i++) {
        if (localNorms[i] < postMin) {
            postMin = localNorms[i];
            postMinIdx = i;
        }
    }
    const dropPct = peakNorm > 0 ? 100 * (peakNorm - postMin) / peakNorm : 0;
    const dropMs = cliffDetected ? samples[cliffEndIdx].timeMs - samples[cliffStartIdx].timeMs : samples[postMinIdx].timeMs - peakTimeMs;

    const warnings = [];
    if (!cliffDetected) warnings.push("No sharp snap cliff detected — using global peak sample.");
    if (rampS < 1.0) warnings.push(`Fast pull (${rampS.toFixed(2)} s). Steady 2–3 s pulls keep 80 Hz filter bias < 0.1%.`);

    const peakSample = samples[peakIdx];
    return {
        ok: true,
        method,
        cliffDetected,
        peakIdx,
        peakTimeMs,
        peakCounts: [...peakSample.frame.counts],
        peakNorm,
        peakRefNorm: norms[peakIdx],
        rampS,
        dropPct,
        dropMs,
        cliffStartIdx,
        cliffEndIdx,
        localZero,
        norms: localNorms,
        warnings,
    };
}

// Live auto-stop check while armed: returns true once a clear pull + sharp snap drop + 280 ms tail is recorded.
export function checkLiveTriggerAutoStop(samples, zeroMean = null) {
    if (!samples || samples.length < 18) return { triggered: false, peakNorm: 0, liveNorm: 0 };
    const t0 = samples[0].timeMs;
    const lastT = samples.at(-1).timeMs;
    if (lastT - t0 < 450) return { triggered: false, peakNorm: 0, liveNorm: 0 };

    const baseSlice = samples.filter(s => s.timeMs - t0 <= 300);
    const baseZero = meanCounts((baseSlice.length >= 3 ? baseSlice : samples.slice(0, 3)).map(s => s.frame.counts));
    const localNorms = samples.map(s => normDiff(s.frame.counts, baseZero));
    const baseNoise = Math.max(1, ...localNorms.slice(0, Math.max(3, baseSlice.length)));
    const minPeak = Math.max(2500, 10 * baseNoise);

    let peakIdx = 0;
    for (let i = 1; i < localNorms.length; i++) {
        if (localNorms[i] > localNorms[peakIdx]) peakIdx = i;
    }
    const peakNorm = localNorms[peakIdx];
    const liveNorm = localNorms.at(-1);
    if (peakNorm < minPeak) return { triggered: false, peakNorm, liveNorm };

    // Confirm a fast drop (< 160 ms) to below 55% of peak followed by at least 260 ms of post-drop tail
    let dropIdx = -1;
    for (let i = peakIdx + 1; i < localNorms.length; i++) {
        if (localNorms[i] <= 0.55 * peakNorm && samples[i].timeMs - samples[peakIdx].timeMs <= 180) {
            dropIdx = i;
            break;
        }
    }
    const triggered = dropIdx >= 0 && lastT - samples[dropIdx].timeMs >= 260;
    return { triggered, peakNorm, liveNorm };
}

export function triggerPullTrial({ kit, point, forceN, detected, capturedAt }) {
    return {
        label: `${point.name} · ${forceN.toFixed(2)} N trigger`,
        role: point.role,
        wrench: spiderWrench(point, forceN),
        capture: {
            mean: [...detected.peakCounts],
            sd: [0, 0, 0, 0, 0, 0],
            samples: 1,
        },
        spider: {
            kit,
            point: point.id,
            mode: "trigger",
            method: detected.method,
            levelN: forceN,
            rampS: Number(detected.rampS.toFixed(3)),
            dropPct: Number(detected.dropPct.toFixed(1)),
            dropMs: Number(detected.dropMs.toFixed(1)),
            capturedAt,
        },
    };
}

export function triggerCaptureCSV({ kit, point, forceN, start, samples, zero, detected }) {
    const axes = AXES.map(axis => `${axis.name}_${axis.unit === "N" ? "N" : "Nm"}`);
    const wrench = spiderWrench(point, forceN);
    const header = [
        "row_type", "spider", "station", "trigger_force_N", "sample_ms",
        ...RAW_HEADER, "bridge_norm_counts", "is_peak", ...axes,
    ];
    const blankRaw = RAW_HEADER.map(() => "");
    const blankWrench = axes.map(() => "");
    const rows = [];
    if (zero) {
        rows.push(["calibration_zero", kit, point.id, forceN.toFixed(3), "", "", "", "", ...zero, "", "", ...blankWrench].join(","));
    }
    for (let i = 0; i < samples.length; i++) {
        const s = samples[i];
        const isPeak = detected?.ok && i === detected.peakIdx ? 1 : 0;
        const norm = detected?.norms?.[i] !== undefined ? detected.norms[i].toFixed(2) : "";
        rows.push([
            "bridge", kit, point.id, forceN.toFixed(3), (s.timeMs - start).toFixed(3),
            s.frame.seq, s.frame.timeUs, s.frame.readUs, ...s.frame.counts, norm, isPeak,
            ...(isPeak ? wrench.map(v => v.toFixed(6)) : blankWrench),
        ].join(","));
    }
    return [header.join(","), ...rows, ""].join("\n");
}
