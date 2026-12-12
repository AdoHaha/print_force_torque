// Unified 3-Tier Guided Bench & Calibration Protocol Core (DOM-free, unit-tested).
// Implements the Codex-audited procedure from notes/m2-nominal-calibration-protocol.md
// and notes/beam-precalibration-guide.md:
//   Phase 0: Pre-assembly 6-beam deadweight pre-calibration (Route 1b: K = diag(k_1..k_6))
//   Phase 1: Dedicated C0 Route-1a gain + 22-step centered deadweight benchmark (zero typing)
//   Phase 2: Human-friendly V2-collimated 6-axis Spider sweep + untouched diagonal checks (Route 2)

import { CHANNELS, RAW_HEADER, saturated } from "./acquisition.mjs";
import { AXES, applyCalibration, deadweight, fitCalibration, summarizeCounts } from "./calibration.mjs";
import { GEOMETRY_MODELS, geometryMatrix } from "./geometry.mjs";
import { SPIDER_POINTS, spiderWrench } from "./spider.mjs";

export const SCHEMA_VERSION = "belki-t-guided-bench-v2";
export const GRAVITY = 9.80665;
export const L_STAR = 0.08; // 80 mm characteristic lever arm
export const SCALE_VEC = [1 / L_STAR, 1 / L_STAR, 1 / L_STAR, 1, 1, 1]; // Exact paper D_L scaling (matches analyze_m2_bench.py)
export const EXPECTED_HZ = 86.02;

export const DEFAULT_CONFIG = {
    modelKey: "pla_m2",
    w1_g: 486.1,
    w2_g: 486.1,
    r_arm_mm: 68.0,
    spider_spacer_mm: 2.0, // Caliper-measured Hub Spacer thickness (mm) installed for Phase 1B & Phase 2
    center_cradle_g: 11.5,
    arm_cradle_g: 13.3,
    defaultSigns: [-1, -1, -1, -1, -1, -1],
    deadweightCaptureS: 2.5,
    zeroCaptureS: 2.0,
    sf50CaptureS: 1.5,
    noiseCaptureS: 10.0,
    masses_g: {
        base_plate: null,
        mid_plate: null,
        deck_plate: null,
        assembled_no_spider: null,
        spider: null,
        hub_spacer: null,
        assembled_with_spider: null,
        clip_center_v2: null,
        clip_top_z_v2: null,
        clip_radial_v2: null,
        clip_tangential_v2: null,
    },
    hours_since_assembly: null,
    operator: "",
    unit_id: "M2-nominal-01",
    notes: "",
};

export function spiderWrenchWithSpacer(pt, forceN, spacerMm = 0) {
    if (!pt) return null;
    const dz = Number(spacerMm) || 0;
    if (dz === 0) return spiderWrench(pt, forceN);
    const [x, y, z] = pt.position;
    return spiderWrench({ ...pt, position: [x, y, z + dz] }, forceN);
}

/**
 * Robustly summarize SF-50 webcam OCR frames captured during a Phase 2 push window.
 * Uses MAD outlier rejection so single-frame 7-segment misreads (e.g. 18.4 -> 88.4)
 * cannot corrupt the time-matched mean force, even if the user's hand drifts smoothly.
 */
export function summarizeOcrWindow(ocrSamples, opts = {}) {
    const minSamples = opts.minSamples ?? 8;
    const minForceN = opts.minForceN ?? 0.5;
    const all = Array.isArray(ocrSamples) ? ocrSamples : [];
    const valid = all.filter(r => r && Number.isFinite(r.force) && r.force >= minForceN);
    if (valid.length < minSamples) {
        return {
            ok: false,
            meanN: null,
            medianN: null,
            sdN: null,
            usedCount: valid.length,
            totalCount: all.length,
            rejectedOutliers: 0,
            pushFrac: valid.length ? valid.filter(r => r.pushing).length / valid.length : 0,
            reason: `Too few valid SF-50 OCR frames (${valid.length}/${minSamples} min)`,
        };
    }
    const sorted = valid.map(r => r.force).sort((a, b) => a - b);
    const med = sorted.length % 2 === 1
        ? sorted[(sorted.length - 1) >> 1]
        : 0.5 * (sorted[(sorted.length >> 1) - 1] + sorted[sorted.length >> 1]);
    const absDevs = sorted.map(v => Math.abs(v - med)).sort((a, b) => a - b);
    const mad = absDevs.length % 2 === 1
        ? absDevs[(absDevs.length - 1) >> 1]
        : 0.5 * (absDevs[(absDevs.length >> 1) - 1] + absDevs[absDevs.length >> 1]);
    const gate = Math.max(1.5, 3.5 * 1.4826 * mad);
    const kept = valid.filter(r => Math.abs(r.force - med) <= gate);
    const rejectedOutliers = valid.length - kept.length;
    if (kept.length < minSamples) {
        return {
            ok: false,
            meanN: null,
            medianN: Number(med.toFixed(3)),
            sdN: null,
            usedCount: kept.length,
            totalCount: all.length,
            rejectedOutliers,
            pushFrac: 0,
            reason: `Too many OCR outliers (${kept.length} kept < ${minSamples})`,
        };
    }
    const vals = kept.map(r => r.force);
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    const sd = Math.sqrt(vals.reduce((a, v) => a + (v - mean) ** 2, 0) / vals.length);
    const pushFrac = kept.filter(r => r.pushing).length / kept.length;
    return {
        ok: true,
        meanN: Number(mean.toFixed(3)),
        medianN: Number(med.toFixed(3)),
        sdN: Number(sd.toFixed(3)),
        usedCount: kept.length,
        totalCount: all.length,
        rejectedOutliers,
        pushFrac: Number(pushFrac.toFixed(3)),
        reason: null,
    };
}

const DIMPLE_BY_ID = Object.fromEntries(SPIDER_POINTS.dimple.map(p => [p.id, p]));

export function decodePreMaskCounts(counts, polarityMask = 0) {
    // Firmware flips channel i with (-1 - raw) when (polarityMask & (1 << i)) != 0.
    // Decoding recovers the raw pre-mask ADC word so the legacy -1 glitch check stays exact.
    return counts.map((v, i) => ((polarityMask & (1 << i)) ? (-1 - v) : v));
}

export function seqDelta32(prevSeq, nextSeq) {
    return ((nextSeq - prevSeq) >>> 0);
}

/**
 * Detect a genuine ESP32 firmware reboot from a parsed serial line.
 * Note: firmware/esp32-hx711/src/main.cpp intentionally emits `# bridge_polarity=0xXX`
 * every 1,000,000 us as a periodic heartbeat, so a repeating polarity line with the
 * same mask MUST NOT be treated as a reboot. Genuine reboots emit the CSV `header`
 * (printed once in setup()), reset `seq` backwards, or change the polarity mask.
 */
export function detectSerialReboot(parsed, { lastSeq, lastConfirmedPolarityMask } = {}) {
    if (!parsed || lastSeq === null || lastSeq === undefined) return null;
    if (parsed.type === "header") return "firmware boot header";
    if (parsed.type === "polarity") {
        if (
            lastConfirmedPolarityMask !== null &&
            lastConfirmedPolarityMask !== undefined &&
            parsed.mask !== lastConfirmedPolarityMask
        ) {
            const prevHex = lastConfirmedPolarityMask.toString(16).padStart(2, "0");
            const nextHex = parsed.mask.toString(16).padStart(2, "0");
            return `firmware polarity changed 0x${prevHex} → 0x${nextHex}`;
        }
        return null;
    }
    if (parsed.type === "frame") {
        if (parsed.seq < lastSeq && (lastSeq - parsed.seq) < 0x80000000) {
            return `seq reset ${lastSeq} → ${parsed.seq}`;
        }
    }
    return null;
}

export function geometryEstimatePerBeam(counts, tare, signs, gainsPerChannel, modelKey = "pla_m2") {
    const mat = geometryMatrix(modelKey);
    const signals = counts.map((c, i) => signs[i] * (c - tare[i]) / gainsPerChannel[i]);
    return mat.map(row => row.reduce((acc, coeff, i) => acc + coeff * signals[i], 0));
}

export function matrixRoute1a(signs, scalarGain, modelKey = "pla_m2") {
    const mat = geometryMatrix(modelKey);
    return mat.map(row => row.map((coeff, i) => coeff * signs[i] / scalarGain));
}

export function matrixRoute1b(signs, gainsPerChannel, modelKey = "pla_m2") {
    const mat = geometryMatrix(modelKey);
    return mat.map(row => row.map((coeff, i) => coeff * signs[i] / gainsPerChannel[i]));
}

export function scaledRmsPct(preds, truths) {
    // Matches analyze_m2_bench.py scaled_rms(): relative scaled RMS (% of applied load in box-scaled units)
    if (!preds.length) return { rmsPct: null, perAxisRms: null };
    const n = preds.length;
    const sqAxis = Array(6).fill(0);
    let sqErr = 0;
    let sqRef = 0;
    for (let k = 0; k < n; k++) {
        for (let a = 0; a < 6; a++) {
            const err = preds[k][a] - truths[k][a];
            sqAxis[a] += err * err;
            const se = err * SCALE_VEC[a];
            const sr = truths[k][a] * SCALE_VEC[a];
            sqErr += se * se;
            sqRef += sr * sr;
        }
    }
    return {
        rmsPct: sqRef > 1e-18 ? Math.sqrt(sqErr / sqRef) * 100 : null,
        perAxisRms: sqAxis.map(v => Math.sqrt(v / n)),
    };
}

export function computeReversalMetric(wPlus, fPlus, wMinus, fMinus) {
    // Full 6-vector opposition check with characteristic length L* = 0.08 m:
    //   a_± = D_L * w_± / f_±, where D_L = diag(1/L*, 1/L*, 1/L*, 1, 1, 1)
    // Perfect opposition gives angleDeg = 0 and closure = 0.
    const scale = [1 / L_STAR, 1 / L_STAR, 1 / L_STAR, 1, 1, 1];
    const aP = wPlus.map((v, i) => (v * scale[i]) / fPlus);
    const aM = wMinus.map((v, i) => (v * scale[i]) / fMinus);
    const nP = Math.hypot(...aP);
    const nM = Math.hypot(...aM);
    if (nP <= 1e-12 || nM <= 1e-12) return { angleDeg: null, closure: null };
    const dotVal = aP.reduce((s, v, i) => s + v * aM[i], 0);
    const cosVal = Math.max(-1, Math.min(1, -dotVal / (nP * nM)));
    const angleDeg = Math.acos(cosVal) * (180 / Math.PI);
    const sumNorm = Math.hypot(...aP.map((v, i) => v + aM[i]));
    const closure = (2 * sumNorm) / (nP + nM);
    return { angleDeg, closure };
}

export function buildProtocolSteps(config = DEFAULT_CONFIG) {
    const cfg = { ...DEFAULT_CONFIG, ...config };
    const w1N = (cfg.w1_g / 1000) * GRAVITY;
    const w2N = ((cfg.w1_g + cfg.w2_g) / 1000) * GRAVITY;
    const rMm = cfg.r_arm_mm;
    const steps = [];

    const add = (step) => steps.push({ index: steps.length, ...step });

    // =========================================================================
    // PHASE 0: Pre-Assembly 6-Beam Deadweight Pre-Calibration (Route 1b)
    // =========================================================================
    for (let ch = 0; ch < 6; ch++) {
        const chInfo = CHANNELS[ch];
        const blockId = `P0_${chInfo.name}`;
        const common = {
            phase: 0,
            stage: "p0",
            phaseName: "Phase 0 · 6-Beam Pre-Cal (Route 1b)",
            blockId,
            channelIndex: ch,
            channelName: chInfo.name,
            channelGpio: chInfo.gpio,
            fixture: "beam_cal_jig",
            inputMode: "deadweight",
            role: "beam_precal",
            spiderSpacerMm: 0,
        };
        add({
            ...common,
            id: `${blockId}_z_pre`,
            kind: "zero_pre",
            targetMassG: 0,
            targetForceN: 0,
            durationS: cfg.zeroCaptureS,
            title: `${chInfo.name} (GPIO ${chInfo.gpio}) — Pre-Zero`,
            instruction: `Mount beam labeled ${chInfo.name} in beam_cal_stand (M5 fixed end, Arrow DOWN) with empty beam_cal_pan on M4 free end. Wait 2 s, then capture Pre-Zero.`,
        });
        add({
            ...common,
            id: `${blockId}_1w_up`,
            kind: "beam_load",
            branch: "up",
            targetMassG: cfg.w1_g,
            targetForceN: w1N,
            durationS: cfg.deadweightCaptureS,
            title: `${chInfo.name} — 1w Ascending (${cfg.w1_g.toFixed(1)} g)`,
            instruction: `Place 1 weight (${cfg.w1_g.toFixed(1)} g = ${w1N.toFixed(3)} N) onto beam_cal_pan on ${chInfo.name}. Wait 2 s to settle, then press Space.`,
        });
        add({
            ...common,
            id: `${blockId}_2w`,
            kind: "beam_load",
            branch: "peak",
            targetMassG: cfg.w1_g + cfg.w2_g,
            targetForceN: w2N,
            durationS: cfg.deadweightCaptureS,
            title: `${chInfo.name} — 2w Peak (${(cfg.w1_g + cfg.w2_g).toFixed(1)} g)`,
            instruction: `Stack 2nd weight (total ${(cfg.w1_g + cfg.w2_g).toFixed(1)} g = ${w2N.toFixed(3)} N) onto beam_cal_pan on ${chInfo.name}. Wait 2 s, press Space.`,
        });
        add({
            ...common,
            id: `${blockId}_1w_dn`,
            kind: "beam_load",
            branch: "down",
            targetMassG: cfg.w1_g,
            targetForceN: w1N,
            durationS: cfg.deadweightCaptureS,
            title: `${chInfo.name} — 1w Descending (${cfg.w1_g.toFixed(1)} g)`,
            instruction: `Remove top weight, leaving 1 weight (${cfg.w1_g.toFixed(1)} g) on ${chInfo.name}. Wait 2 s, press Space.`,
        });
        add({
            ...common,
            id: `${blockId}_z_post`,
            kind: "zero_post",
            targetMassG: 0,
            targetForceN: 0,
            durationS: cfg.zeroCaptureS,
            title: `${chInfo.name} — Post-Zero`,
            instruction: `Remove weight from ${chInfo.name} (empty pan). Wait 2 s, press Space to verify zero return.`,
        });
    }

    const spacerMm = Number(cfg.spider_spacer_mm ?? DEFAULT_CONFIG.spider_spacer_mm) || 0;

    // Reusable deadweight block builder (supports both Flush A/B 0 mm and Spaced +t_sp)
    const dwBlock = (blockId, stationId, armLabel, posMm, fixture, stepsSpec, opts = {}) => {
        const stage = opts.stage ?? "p1_spaced";
        const phaseName = opts.phaseName ?? "Phase 1B · Spaced Deadweight & Route-1a";
        const stepSpacerMm = opts.spiderSpacerMm ?? spacerMm;
        for (const s of stepsSpec) {
            const massG = s.nW === 0 ? 0 : (s.nW === 1 ? cfg.w1_g : cfg.w1_g + cfg.w2_g);
            const forceN = (massG / 1000) * GRAVITY;
            const adjPos = [posMm[0], posMm[1], posMm[2] + stepSpacerMm];
            const wrench = s.nW === 0 ? [0, 0, 0, 0, 0, 0] : deadweight(massG / 1000, adjPos, 2, -1);
            add({
                phase: 1,
                stage,
                phaseName,
                blockId,
                id: `${blockId}_${s.suffix}`,
                kind: s.kind,
                role: s.role,
                fixture,
                stationId,
                armLabel,
                posMm: adjPos,
                spiderSpacerMm: stepSpacerMm,
                nWeights: s.nW,
                branch: s.branch ?? null,
                inputMode: "deadweight",
                targetMassG: massG,
                targetForceN: forceN,
                wrench,
                durationS: s.nW === 0 ? cfg.zeroCaptureS : cfg.deadweightCaptureS,
                title: s.title,
                instruction: s.instruction,
            });
        }
    };

    // =========================================================================
    // PHASE 1A: Quick Flush A/B Baseline (0 mm — NO Hub Spacer yet! ~4 min)
    // =========================================================================
    // Compares 609.5 g M2 flush vs archival 373 g flush (6.4 deg twist check) AND
    // provides the "before" half of the Signorini Flush-vs-Spaced A/B (+15.6/+13.6 pp Mx/My).
    const flushOpts = {
        stage: "p1_flush",
        phaseName: "Phase 1A · Flush A/B Baseline (0 mm Spacer)",
        spiderSpacerMm: 0,
    };
    dwBlock("P1F_C0", "C0_dn", "C0", [0, 0, 12], "center_dw_cradle", [
        { suffix: "z_pre", kind: "zero_pre", role: "flush_ab", nW: 0,
            title: "FLUSH (0 mm) · C0 Pre-Zero",
            instruction: "NO HUB SPACER YET (Spider bolted flush on Deck). Clamp Base firmly ONCE and do NOT move clamps again! Seat empty center_dw_cradle on C0, wait 2 s, press Space." },
        { suffix: "2w", kind: "dw_load", role: "flush_ab", nW: 2, branch: "flush",
            title: `FLUSH (0 mm) · C0 2w (${(cfg.w1_g + cfg.w2_g).toFixed(1)} g)`,
            instruction: `Place 2 weights (${(cfg.w1_g + cfg.w2_g).toFixed(1)} g = ${w2N.toFixed(3)} N) in center_dw_cradle on C0 (Spider flush, 0 mm). Wait 3 s, press Space.` },
        { suffix: "z_post", kind: "zero_post", role: "flush_ab", nW: 0,
            title: "FLUSH (0 mm) · C0 Post-Zero",
            instruction: "Remove both weights (empty center_dw_cradle). Wait 2 s, press Space for Post-Zero." },
    ], flushOpts);

    for (const [bTag, stId, armLabel, num, posMm] of [
        ["P1F_pX", "Z_pX_dn", "+X", 1, [rMm, 0, 12]],
        ["P1F_mX", "Z_mX_dn", "−X", 3, [-rMm, 0, 12]],
        ["P1F_pY", "Z_pY_dn", "+Y", 2, [0, rMm, 12]],
        ["P1F_mY", "Z_mY_dn", "−Y", 4, [0, -rMm, 12]],
    ]) {
        dwBlock(bTag, stId, armLabel, posMm, "arm_dw_cradle", [
            { suffix: "z_pre", kind: "zero_pre", role: "flush_ab", nW: 0,
                title: `FLUSH (0 mm) · Arm ${num} (${armLabel}) Pre-Zero`,
                instruction: `Spider FLUSH (0 mm). Seat empty arm_dw_cradle snug against Arm ${num} (${armLabel}) outer stop (R_CoM = ${rMm.toFixed(1)} mm). Wait 2 s, press Space.` },
            { suffix: "2w", kind: "dw_load", role: "flush_ab", nW: 2, branch: "flush",
                title: `FLUSH (0 mm) · Arm ${num} (${armLabel}) 2w`,
                instruction: `Place 2 weights (${(cfg.w1_g + cfg.w2_g).toFixed(1)} g) on Arm ${num} (${armLabel}) cradle (Spider flush, 0 mm). Wait 3 s, press Space.` },
            { suffix: "z_post", kind: "zero_post", role: "flush_ab", nW: 0,
                title: `FLUSH (0 mm) · Arm ${num} (${armLabel}) Post-Zero`,
                instruction: `Remove both weights (empty cradle on Arm ${num} ${armLabel}). Wait 2 s, press Space.` },
        ], flushOpts);
    }

    // =========================================================================
    // PHASE 1B: Spaced (+t_sp) Pre-Flight, Route-1a Gain & Deadweight Holdout
    // =========================================================================
    add({
        phase: 1,
        stage: "p1_spaced",
        phaseName: `Phase 1B · Spaced DW & Route-1a (+${spacerMm.toFixed(1)} mm)`,
        blockId: "P1_noise",
        id: "P1_noise_floor",
        kind: "noise_floor",
        role: "preflight",
        fixture: "bare_spider",
        stationId: "C0_dn",
        spiderSpacerMm: spacerMm,
        inputMode: "deadweight",
        targetMassG: 0,
        targetForceN: 0,
        wrench: [0, 0, 0, 0, 0, 0],
        durationS: cfg.noiseCaptureS,
        title: `Install ${spacerMm.toFixed(1)} mm Hub Spacer · Noise Floor Audit (10 s)`,
        instruction: `INSTALL the ${spacerMm.toFixed(2)} mm Hub Spacer between Deck & Spider now (DO NOT move Base clamps! Enter caliper thickness in 'Spacer (mm)' above, tighten 6× M6 in star pattern, confirm ~2 mm air gap over all 3 Deck lobes). Spider bare & untouched — press Space for 10 s noise audit.`,
    });

    dwBlock("P1_0_kcal_C0", "C0_dn", "C0", [0, 0, 12], "center_dw_cradle", [
        { suffix: "z_pre", kind: "zero_pre", role: "route1a_gain", nW: 0,
            title: "Route-1a Gain — C0 Cradle Pre-Zero",
            instruction: "Seat center_dw_cradle cleanly on C0 hub (empty). Wait 2 s, press Space to capture Pre-Zero." },
        { suffix: "2w_gain", kind: "dw_load", role: "route1a_gain", nW: 2, branch: "gain",
            title: `Route-1a Dedicated Gain — C0 2w (${(cfg.w1_g + cfg.w2_g).toFixed(1)} g)`,
            instruction: `Place 2 weights (${(cfg.w1_g + cfg.w2_g).toFixed(1)} g = ${w2N.toFixed(3)} N) in center_dw_cradle. Wait 3 s, press Space. (Reserved strictly for Route-1a gain k_DW.)` },
        { suffix: "z_post", kind: "zero_post", role: "route1a_gain", nW: 0,
            title: "Route-1a Gain — C0 Post-Zero",
            instruction: "Remove both weights from center_dw_cradle. Wait 2 s, press Space for Post-Zero." },
    ]);

    dwBlock("P1_1_C0_loop", "C0_dn", "C0", [0, 0, 12], "center_dw_cradle", [
        { suffix: "z_pre", kind: "zero_pre", role: "dw_holdout", nW: 0,
            title: "C0 Hysteresis Loop — Pre-Zero",
            instruction: "Leave empty center_dw_cradle on C0. Press Space for Pre-Zero." },
        { suffix: "1w_up", kind: "dw_load", role: "dw_holdout", nW: 1, branch: "up",
            title: `C0 Loop — 1w Ascending (${cfg.w1_g.toFixed(1)} g)`,
            instruction: `Place 1 weight (${cfg.w1_g.toFixed(1)} g) in center_dw_cradle on C0. Wait 3 s, press Space.` },
        { suffix: "2w_peak", kind: "dw_load", role: "dw_holdout", nW: 2, branch: "peak",
            title: `C0 Loop — 2w Peak (${(cfg.w1_g + cfg.w2_g).toFixed(1)} g)`,
            instruction: `Stack 2nd weight (total ${(cfg.w1_g + cfg.w2_g).toFixed(1)} g) on C0. Wait 3 s, press Space.` },
        { suffix: "1w_dn", kind: "dw_load", role: "dw_holdout", nW: 1, branch: "down",
            title: `C0 Loop — 1w Descending (${cfg.w1_g.toFixed(1)} g)`,
            instruction: `Remove top weight, leaving 1 weight (${cfg.w1_g.toFixed(1)} g) on C0. Wait 3 s, press Space.` },
        { suffix: "z_post", kind: "zero_post", role: "dw_holdout", nW: 0,
            title: "C0 Loop — Post-Zero",
            instruction: "Remove weight (empty center_dw_cradle). Wait 2 s, press Space for Post-Zero." },
    ]);

    dwBlock("P1_2_pX_loop", "Z_pX_dn", "+X", [rMm, 0, 12], "arm_dw_cradle", [
        { suffix: "z_pre", kind: "zero_pre", role: "dw_holdout", nW: 0,
            title: "Arm 1 (+X) Loop — Cradle Pre-Zero",
            instruction: `Remove center_dw_cradle. Seat arm_dw_cradle snug against Arm 1 (+X) outer stop (R_CoM = ${rMm.toFixed(1)} mm). Press Space for Pre-Zero.` },
        { suffix: "1w_up", kind: "dw_load", role: "dw_holdout", nW: 1, branch: "up",
            title: "Arm 1 (+X) — 1w Ascending",
            instruction: `Place 1 weight (${cfg.w1_g.toFixed(1)} g) in arm_dw_cradle on Arm 1 (+X). Wait 3 s, press Space.` },
        { suffix: "2w_rep1", kind: "dw_load", role: "dw_holdout", nW: 2, branch: "peak",
            title: "Arm 1 (+X) — 2w Peak / Rep 1",
            instruction: `Stack 2nd weight on Arm 1 (+X) (My = +${(rMm / 1000 * w2N).toFixed(3)} N·m). Wait 3 s, press Space.` },
        { suffix: "1w_dn", kind: "dw_load", role: "dw_holdout", nW: 1, branch: "down",
            title: "Arm 1 (+X) — 1w Descending",
            instruction: "Remove top weight, leaving 1 weight on Arm 1 (+X). Wait 3 s, press Space." },
        { suffix: "z_mid", kind: "zero_mid", role: "dw_holdout", nW: 0,
            title: "Arm 1 (+X) — Loop Zero-Return",
            instruction: "Remove weight (empty cradle on +X). Wait 2 s, press Space for zero-return check." },
        { suffix: "2w_rep2", kind: "dw_load", role: "dw_holdout", nW: 2, branch: "rep",
            title: "Arm 1 (+X) — Re-Seat Repeatability 2/4",
            instruction: "Place both weights (2w) fresh onto Arm 1 (+X) cradle. Wait 3 s, press Space." },
        { suffix: "2w_rep3", kind: "dw_load", role: "dw_holdout", nW: 2, branch: "rep",
            title: "Arm 1 (+X) — Re-Seat Repeatability 3/4",
            instruction: "Lift BOTH weights completely off, then re-seat 2w onto Arm 1 (+X). Wait 3 s, press Space." },
        { suffix: "2w_rep4", kind: "dw_load", role: "dw_holdout", nW: 2, branch: "rep",
            title: "Arm 1 (+X) — Re-Seat Repeatability 4/4",
            instruction: "Lift BOTH weights completely off, then re-seat 2w onto Arm 1 (+X). Wait 3 s, press Space." },
        { suffix: "z_post", kind: "zero_post", role: "dw_holdout", nW: 0,
            title: "Arm 1 (+X) — Post-Zero",
            instruction: "Remove both weights (empty cradle on +X). Wait 2 s, press Space for Post-Zero." },
    ]);

    for (const [bTag, stId, armLabel, num, posMm] of [
        ["P1_3_mX", "Z_mX_dn", "−X", 3, [-rMm, 0, 12]],
        ["P1_4_pY", "Z_pY_dn", "+Y", 2, [0, rMm, 12]],
        ["P1_5_mY", "Z_mY_dn", "−Y", 4, [0, -rMm, 12]],
    ]) {
        dwBlock(bTag, stId, armLabel, posMm, "arm_dw_cradle", [
            { suffix: "z_pre", kind: "zero_pre", role: "dw_holdout", nW: 0,
                title: `Arm ${num} (${armLabel}) — Cradle Pre-Zero`,
                instruction: `Move arm_dw_cradle onto Arm ${num} (${armLabel}), flush against outer stop. Wait 2 s, press Space for Pre-Zero.` },
            { suffix: "1w", kind: "dw_load", role: "dw_holdout", nW: 1, branch: "holdout",
                title: `Arm ${num} (${armLabel}) — 1w Holdout`,
                instruction: `Place 1 weight (${cfg.w1_g.toFixed(1)} g) on Arm ${num} (${armLabel}). Wait 3 s, press Space.` },
            { suffix: "2w", kind: "dw_load", role: "dw_holdout", nW: 2, branch: "holdout",
                title: `Arm ${num} (${armLabel}) — 2w Holdout`,
                instruction: `Stack 2nd weight (2w) on Arm ${num} (${armLabel}). Wait 3 s, press Space.` },
            { suffix: "z_post", kind: "zero_post", role: "dw_holdout", nW: 0,
                title: `Arm ${num} (${armLabel}) — Post-Zero`,
                instruction: `Remove both weights (empty cradle on Arm ${num} ${armLabel}). Wait 2 s, press Space for Post-Zero.` },
        ]);
    }

    // =========================================================================
    // PHASE 2: Human-Friendly V2-Collimated 6-Axis Spider Sweep + Untouched V_Q
    // =========================================================================
    // Every clip placement has its own z_pre and z_post (Codex P0 clip-weight tare!).
    // Bands are broad and human-friendly (no exact target N required!).
    const addSpiderBlock = (blockId, stationId, clipType, orientation, bands, role = "fit", extraNote = "") => {
        const pt = DIMPLE_BY_ID[stationId];
        const blockTitle = `${pt.name} (${clipType})`;
        add({
            phase: 2,
            stage: "p2_spaced",
            phaseName: role === "fit" ? `Phase 2 · V2-Collimated Spider Fit (+${spacerMm.toFixed(1)} mm)` : `Phase 2 · Untouched Diagonal Validation (+${spacerMm.toFixed(1)} mm)`,
            blockId,
            id: `${blockId}_z_pre`,
            kind: "zero_pre",
            role,
            fixture: clipType,
            guideType: clipType === "bare_spider" ? "unguided_diagonal" : clipType,
            orientation,
            stationId,
            spiderPoint: pt,
            spiderSpacerMm: spacerMm,
            inputMode: "deadweight",
            targetForceN: 0,
            wrench: [0, 0, 0, 0, 0, 0],
            durationS: cfg.zeroCaptureS,
            title: `${blockTitle} — Pre-Zero`,
            instruction: clipType === "bare_spider"
                ? `Remove all clips (bare Spider, +${spacerMm.toFixed(2)} mm spacer installed). ${extraNote} Press Space to capture Pre-Zero.`
                : `Snap ${clipType} onto ${pt.name} (verify snug spring lock; +${spacerMm.toFixed(2)} mm spacer installed). Withdraw probe completely. ${extraNote} Press Space to capture Pre-Zero (tares clip weight!).`,
        });

        for (const [bIdx, band] of bands.entries()) {
            add({
                phase: 2,
                stage: "p2_spaced",
                phaseName: role === "fit" ? `Phase 2 · V2-Collimated Spider Fit (+${spacerMm.toFixed(1)} mm)` : `Phase 2 · Untouched Diagonal Validation (+${spacerMm.toFixed(1)} mm)`,
                blockId,
                id: `${blockId}_b${bIdx + 1}_${band.tag}`,
                kind: "sf50_push",
                role,
                fixture: clipType,
                guideType: clipType === "bare_spider" ? "unguided_diagonal" : clipType,
                orientation,
                stationId,
                spiderPoint: pt,
                spiderSpacerMm: spacerMm,
                band,
                inputMode: "sf50",
                durationS: cfg.sf50CaptureS,
                title: `${pt.name} — ${band.label} (${band.minN}–${band.maxN} N)`,
                instruction: `SF-50 in TRACK mode (N), +${spacerMm.toFixed(2)} mm hub spacer active. ${pt.instruction} Push comfortably into the ${band.label} band (${band.minN}–${band.maxN} N — exact N doesn't matter!), keep annular halo clear, hold ~1.5 s, release, and enter the live N value you read.`,
            });
        }

        add({
            phase: 2,
            stage: "p2_spaced",
            phaseName: role === "fit" ? `Phase 2 · V2-Collimated Spider Fit (+${spacerMm.toFixed(1)} mm)` : `Phase 2 · Untouched Diagonal Validation (+${spacerMm.toFixed(1)} mm)`,
            blockId,
            id: `${blockId}_z_post`,
            kind: "zero_post",
            role,
            fixture: clipType,
            guideType: clipType === "bare_spider" ? "unguided_diagonal" : clipType,
            orientation,
            stationId,
            spiderPoint: pt,
            spiderSpacerMm: spacerMm,
            inputMode: "deadweight",
            targetForceN: 0,
            wrench: [0, 0, 0, 0, 0, 0],
            durationS: cfg.zeroCaptureS,
            title: `${blockTitle} — Post-Zero`,
            instruction: `Keep ${clipType === "bare_spider" ? "Spider bare" : clipType + " seated"} with probe withdrawn. Wait 1.5 s, press Space for Post-Zero.`,
        });
    };

    const B_C0 = [
        { tag: "light", label: "Light", minN: 10, maxN: 16 },
        { tag: "med", label: "Medium", minN: 18, maxN: 26 },
        { tag: "firm", label: "Firm", minN: 28, maxN: 38 },
    ];
    const B_ARM_Z = [
        { tag: "light", label: "Light", minN: 8, maxN: 15 },
        { tag: "med", label: "Medium", minN: 16, maxN: 24 },
        { tag: "firm", label: "Firm", minN: 25, maxN: 34 },
    ];
    const B_HORIZ = [
        { tag: "light", label: "Light", minN: 8, maxN: 14 },
        { tag: "med", label: "Medium", minN: 15, maxN: 22 },
        { tag: "firm", label: "Firm", minN: 23, maxN: 30 },
    ];

    // Block 2A: Vertical cardinal fit (5 stations)
    addSpiderBlock("P2A_C0", "C0_dn", "collimator_center_v2", "vertical", B_C0, "fit",
        "FIRST press ZERO on SF-50 held vertically off-contact!");
    for (const id of ["Z_pX_dn", "Z_mX_dn", "Z_pY_dn", "Z_mY_dn"]) {
        addSpiderBlock(`P2A_${id}`, id, "collimator_top_z_v2", "vertical", B_ARM_Z, "fit");
    }

    // Block 2B: Radial horizontal shear fit (4 stations)
    addSpiderBlock("P2B_R_pX_in", "R_pX_in", "collimator_radial_v2", "horizontal", B_HORIZ, "fit",
        "IMPORTANT: Press ZERO on SF-50 held HORIZONTALLY off-contact before pushing!");
    for (const id of ["R_mX_in", "R_pY_in", "R_mY_in"]) {
        addSpiderBlock(`P2B_${id}`, id, "collimator_radial_v2", "horizontal", B_HORIZ, "fit");
    }

    // Block 2C: Tangential yaw fit (8 stations, paired CCW/CW per arm for immediate reversal QC!)
    for (const arm of ["pX", "mX", "pY", "mY"]) {
        addSpiderBlock(`P2C_T_${arm}_ccw`, `T_${arm}_ccw`, "collimator_tangential_v2", "horizontal", B_HORIZ, "fit");
        addSpiderBlock(`P2C_T_${arm}_cw`, `T_${arm}_cw`, "collimator_tangential_v2", "horizontal", B_HORIZ, "fit",
            "Flip collimator_tangential_v2 onto the opposite side face of the same arm.");
    }

    // Block 2D: Untouched unguided diagonal checks (8 stations x 2 bands = 16 checks; bare Spider block!)
    const B_DIAG = [
        { tag: "light", label: "Light", minN: 10, maxN: 17 },
        { tag: "med", label: "Medium", minN: 18, maxN: 28 },
    ];
    // Put all 4 diagonal Z checks in one bare-Spider vertical block, and 4 diagonal R checks in one horizontal block
    add({
        phase: 2, stage: "p2_spaced", spiderSpacerMm: spacerMm,
        phaseName: `Phase 2 · Untouched Diagonal Validation (+${spacerMm.toFixed(1)} mm)`,
        blockId: "P2D_diag_Z", id: "P2D_diag_Z_z_pre", kind: "zero_pre", role: "check",
        fixture: "bare_spider", guideType: "unguided_diagonal", orientation: "vertical",
        stationId: "V_Q1_dn", spiderPoint: DIMPLE_BY_ID["V_Q1_dn"], inputMode: "deadweight",
        targetForceN: 0, wrench: [0, 0, 0, 0, 0, 0], durationS: cfg.zeroCaptureS,
        title: "Untouched Diagonal Z (5–8) — Pre-Zero",
        instruction: `Remove all clips (bare Spider, +${spacerMm.toFixed(2)} mm spacer installed). Re-ZERO SF-50 vertically off-contact. Press Space for Pre-Zero.`,
    });
    for (const q of [1, 2, 3, 4]) {
        const pt = DIMPLE_BY_ID[`V_Q${q}_dn`];
        for (const [bIdx, band] of B_DIAG.entries()) {
            add({
                phase: 2, stage: "p2_spaced", spiderSpacerMm: spacerMm,
                phaseName: `Phase 2 · Untouched Diagonal Validation (+${spacerMm.toFixed(1)} mm)`,
                blockId: "P2D_diag_Z", id: `P2D_V_Q${q}_dn_b${bIdx + 1}`, kind: "sf50_push", role: "check",
                fixture: "bare_spider", guideType: "unguided_diagonal", orientation: "vertical",
                stationId: pt.id, spiderPoint: pt, band, inputMode: "sf50", durationS: cfg.sf50CaptureS,
                title: `Diagonal ${pt.name} (Unguided) — ${band.label}`,
                instruction: `Bare Spider (+${spacerMm.toFixed(2)} mm spacer, unguided diagonal check). Seat probe vertically in dimple ${q + 4}, hold ${band.label} (${band.minN}–${band.maxN} N) for ~1.5 s, enter live N.`,
            });
        }
    }
    add({
        phase: 2, stage: "p2_spaced", spiderSpacerMm: spacerMm,
        phaseName: `Phase 2 · Untouched Diagonal Validation (+${spacerMm.toFixed(1)} mm)`,
        blockId: "P2D_diag_Z", id: "P2D_diag_Z_z_post", kind: "zero_post", role: "check",
        fixture: "bare_spider", guideType: "unguided_diagonal", orientation: "vertical",
        stationId: "V_Q4_dn", spiderPoint: DIMPLE_BY_ID["V_Q4_dn"], inputMode: "deadweight",
        targetForceN: 0, wrench: [0, 0, 0, 0, 0, 0], durationS: cfg.zeroCaptureS,
        title: "Untouched Diagonal Z — Post-Zero",
        instruction: "Withdraw probe (bare Spider). Wait 1.5 s, press Space for Post-Zero.",
    });

    add({
        phase: 2, stage: "p2_spaced", spiderSpacerMm: spacerMm,
        phaseName: `Phase 2 · Untouched Diagonal Validation (+${spacerMm.toFixed(1)} mm)`,
        blockId: "P2D_diag_R", id: "P2D_diag_R_z_pre", kind: "zero_pre", role: "check",
        fixture: "bare_spider", guideType: "unguided_diagonal", orientation: "horizontal",
        stationId: "V_Q1_in", spiderPoint: DIMPLE_BY_ID["V_Q1_in"], inputMode: "deadweight",
        targetForceN: 0, wrench: [0, 0, 0, 0, 0, 0], durationS: cfg.zeroCaptureS,
        title: "Untouched Diagonal Radial (5–8) — Pre-Zero",
        instruction: `Bare Spider (+${spacerMm.toFixed(2)} mm spacer installed). Re-ZERO SF-50 HORIZONTALLY off-contact! Press Space for Pre-Zero.`,
    });
    for (const q of [1, 2, 3, 4]) {
        const pt = DIMPLE_BY_ID[`V_Q${q}_in`];
        for (const [bIdx, band] of B_DIAG.entries()) {
            add({
                phase: 2, stage: "p2_spaced", spiderSpacerMm: spacerMm,
                phaseName: `Phase 2 · Untouched Diagonal Validation (+${spacerMm.toFixed(1)} mm)`,
                blockId: "P2D_diag_R", id: `P2D_V_Q${q}_in_b${bIdx + 1}`, kind: "sf50_push", role: "check",
                fixture: "bare_spider", guideType: "unguided_diagonal", orientation: "horizontal",
                stationId: pt.id, spiderPoint: pt, band, inputMode: "sf50", durationS: cfg.sf50CaptureS,
                title: `Diagonal ${pt.name} (Unguided) — ${band.label}`,
                instruction: `Bare Spider (+${spacerMm.toFixed(2)} mm spacer, unguided diagonal check). Sight horizontally toward hub on outer pad ${q + 4}, hold ${band.label} (${band.minN}–${band.maxN} N) for ~1.5 s, enter live N.`,
            });
        }
    }
    add({
        phase: 2, stage: "p2_spaced", spiderSpacerMm: spacerMm,
        phaseName: `Phase 2 · Untouched Diagonal Validation (+${spacerMm.toFixed(1)} mm)`,
        blockId: "P2D_diag_R", id: "P2D_diag_R_z_post", kind: "zero_post", role: "check",
        fixture: "bare_spider", guideType: "unguided_diagonal", orientation: "horizontal",
        stationId: "V_Q4_in", spiderPoint: DIMPLE_BY_ID["V_Q4_in"], inputMode: "deadweight",
        targetForceN: 0, wrench: [0, 0, 0, 0, 0, 0], durationS: cfg.zeroCaptureS,
        title: "Untouched Diagonal Radial — Post-Zero",
        instruction: "Withdraw probe (bare Spider). Wait 1.5 s, press Space for Post-Zero.",
    });

    return steps;
}

export function evaluateCaptureWindow(frames, step, opts = {}) {
    const polarityMask = opts.polarityMask ?? 0;
    const expectedHz = opts.expectedHz ?? EXPECTED_HZ;
    const minCoverage = opts.minCoverage ?? 0.80;
    const rejectReasons = [];
    const warnings = [];

    if (!frames || frames.length < 10) {
        return {
            accepted: false,
            rejectReasons: [`Too few frames (${frames?.length ?? 0} < 10)`],
            warnings,
            samples: frames?.length ?? 0,
            mean: null,
            sd: null,
            stats: null,
        };
    }

    const expectedSamples = Math.max(10, Math.round(step.durationS * expectedHz));
    const coverage = frames.length / expectedSamples;
    if (coverage < minCoverage) {
        rejectReasons.push(`Incomplete capture (${frames.length}/${expectedSamples} frames, ${(coverage * 100).toFixed(0)}%)`);
    }

    let preMaskMinusOne = 0;
    let satCount = 0;
    let seqGaps = 0;
    let maxReadUs = 0;
    for (let i = 0; i < frames.length; i++) {
        const f = frames[i];
        if (f.readUs > maxReadUs) maxReadUs = f.readUs;
        const pre = decodePreMaskCounts(f.counts, polarityMask);
        for (let ch = 0; ch < 6; ch++) {
            if (pre[ch] === -1) preMaskMinusOne++;
            if (saturated(f.counts[ch])) satCount++;
        }
        if (i > 0) {
            const d = seqDelta32(frames[i - 1].seq, f.seq);
            if (d !== 1) seqGaps++;
        }
    }

    if (preMaskMinusOne > 0) rejectReasons.push(`${preMaskMinusOne} pre-mask -1 HX711 glitches detected`);
    if (satCount > 0) rejectReasons.push(`${satCount} saturated ADC counts (±8388608)`);
    if (seqGaps > 0) rejectReasons.push(`${seqGaps} sequence gaps inside capture window`);

    const summary = summarizeCounts(frames.map(f => f.counts));
    const t0 = frames[0].timeUs / 1e6;
    const tEnd = frames[frames.length - 1].timeUs / 1e6;
    const durationS = Math.max(1e-3, tEnd - t0);

    // Compute per-channel linear slope (counts/s) to catch ramp/settling leaks
    const ts = frames.map(f => f.timeUs / 1e6 - t0);
    const tMean = ts.reduce((a, b) => a + b, 0) / ts.length;
    const tVar = ts.reduce((a, t) => a + (t - tMean) ** 2, 0) || 1;
    const slopePerSec = Array(6).fill(0).map((_, ch) => {
        const m = summary.mean[ch];
        let cov = 0;
        for (let i = 0; i < frames.length; i++) cov += (ts[i] - tMean) * (frames[i].counts[ch] - m);
        return cov / tVar;
    });

    // Stability checks: stricter on zero/deadweight, human-friendly on SF-50 pushes
    const maxSd = Math.max(...summary.sd);
    const maxSlope = Math.max(...slopePerSec.map(Math.abs));
    const isHumanPush = step.inputMode === "sf50";
    if (!isHumanPush) {
        if (maxSd > 3500) rejectReasons.push(`Unstable deadweight/zero capture (max ch SD = ${maxSd.toFixed(0)} cnt)`);
        else if (maxSd > 1200) warnings.push(`Elevated noise/vibration (max ch SD = ${maxSd.toFixed(0)} cnt)`);
        if (maxSlope > 2500) warnings.push(`Drift/settling slope detected (${maxSlope.toFixed(0)} cnt/s)`);
    } else {
        // Human hand-held SF-50 push: generous ~1.2 N SD ceiling (1.2 * 22800 / 3 ~ 9000 cnt)
        if (maxSd > 18000) rejectReasons.push(`Push moved too much during hold (max ch SD = ${maxSd.toFixed(0)} cnt)`);
        else if (maxSd > 8000) warnings.push(`Moderate hand tremor during push (max ch SD = ${maxSd.toFixed(0)} cnt)`);
    }

    // Channel-isolation check for Phase 0 single-beam pre-calibration
    if (step.kind === "beam_load" && opts.preZeroMean) {
        const deltas = summary.mean.map((v, i) => v - opts.preZeroMean[i]);
        const targetAbs = Math.abs(deltas[step.channelIndex]);
        const sumAbs = deltas.reduce((a, v) => a + Math.abs(v), 0) || 1;
        const frac = targetAbs / sumAbs;
        const maxOtherIdx = deltas
            .map((v, i) => (i === step.channelIndex ? 0 : Math.abs(v)))
            .reduce((bi, v, i, arr) => v > arr[bi] ? i : bi, 0);
        const maxOtherAbs = maxOtherIdx === step.channelIndex ? 0 : Math.abs(deltas[maxOtherIdx]);
        if (maxOtherAbs > 20000 && frac < 0.85) {
            rejectReasons.push(`Wrong channel moved! Expected ${step.channelName}, saw signal on ${CHANNELS[maxOtherIdx].name} (${(frac * 100).toFixed(0)}% on target)`);
        } else if (targetAbs < 20000) {
            rejectReasons.push(`Target channel ${step.channelName} barely moved (${targetAbs.toFixed(0)} cnt) — check wiring/slot!`);
        }
    }

    // Sign sanity check against H_M2^-1 for assembled SF-50 & deadweight loads
    if ((step.kind === "sf50_push" || step.kind === "dw_load") && opts.preZeroMean && opts.wrenchRef) {
        const signs = opts.signs ?? DEFAULT_CONFIG.defaultSigns;
        const kEst = opts.scalarGain ?? 22800;
        const wPred = geometryEstimatePerBeam(summary.mean, opts.preZeroMean, signs, Array(6).fill(kEst), opts.modelKey ?? "pla_m2");
        const wRef = opts.wrenchRef;
        // Dot product in scaled box units should be strongly positive (cos > 0.5)
        const aP = wPred.map((v, i) => v * SCALE_VEC[i]);
        const aR = wRef.map((v, i) => v * SCALE_VEC[i]);
        const nP = Math.hypot(...aP), nR = Math.hypot(...aR);
        if (nP > 1e-6 && nR > 1e-6) {
            const cosSim = aP.reduce((s, v, i) => s + v * aR[i], 0) / (nP * nR);
            if (cosSim < 0.35) {
                const domIdx = (arr) => arr.reduce((bi, v, i) => Math.abs(v) > Math.abs(arr[bi]) ? i : bi, 0);
                const iP = domIdx(aP), iR = domIdx(aR);
                const fmtA = (idx, vec) => `${AXES[idx].name}=${vec[idx] >= 0 ? "+" : ""}${vec[idx].toFixed(idx < 3 ? 2 : 1)}${AXES[idx].unit}`;
                rejectReasons.push(`Wrench direction mismatch vs M2 FEM (cos=${cosSim.toFixed(2)}; saw ${fmtA(iP, wPred)}, expected ${fmtA(iR, wRef)}) — check dimple/clip!`);
            } else if (cosSim < 0.75) {
                warnings.push(`Off-axis loading detected (cos=${cosSim.toFixed(2)} vs M2 FEM) — check probe coaxiality in sight-ring.`);
            }
        }
    }

    return {
        accepted: rejectReasons.length === 0,
        rejectReasons,
        warnings,
        samples: frames.length,
        mean: summary.mean,
        sd: summary.sd,
        stats: {
            durationS: Number(durationS.toFixed(3)),
            hz: Number((frames.length / durationS).toFixed(2)),
            coverage: Number(coverage.toFixed(3)),
            preMaskMinusOne,
            satCount,
            seqGaps,
            maxReadUs,
            slopePerSec: slopePerSec.map(v => Number(v.toFixed(1))),
        },
    };
}

export function resolveBlockZero(attempts, blockId, captureTimeOrAttempt = null, policy = "causal", targetBootEpoch = null) {
    const isObj = captureTimeOrAttempt !== null && typeof captureTimeOrAttempt === "object";
    const captureTimeMs = isObj ? Number(captureTimeOrAttempt.deviceMidMs) : captureTimeOrAttempt;
    const epoch = isObj ? (captureTimeOrAttempt.bootEpoch ?? 0) : targetBootEpoch;
    const hasTime = Number.isFinite(captureTimeMs);
    const sameEpoch = (a) => (epoch === null || epoch === undefined) || ((a.bootEpoch ?? 0) === epoch);
    const causalOk = (a) => !hasTime || !Number.isFinite(Number(a.deviceMidMs)) || Number(a.deviceMidMs) <= captureTimeMs;

    const blockAccepted = attempts.filter(a => a.accepted && a.blockId === blockId);
    const post = blockAccepted.filter(a => a.kind === "zero_post" && sameEpoch(a)).at(-1)
        ?? blockAccepted.filter(a => a.kind === "zero_post").at(-1)
        ?? null;

    if (policy === "causal") {
        // 1. Accepted zero_pre in the same block occurring <= target capture in same bootEpoch
        const pre = blockAccepted.filter(a => a.kind === "zero_pre" && sameEpoch(a) && causalOk(a)).at(-1);
        if (pre) {
            return { mean: pre.capture.mean, preId: pre.attemptId, postId: post?.attemptId ?? null, alpha: 0, source: "accepted_block_zero_pre" };
        }
        // 2. Clean preceding zero_pre in the same block & bootEpoch that was only superseded by a later redo after the capture
        const sup = attempts.filter(a =>
            a.blockId === blockId
            && a.kind === "zero_pre"
            && sameEpoch(a)
            && causalOk(a)
            && Array.isArray(a.rejectReasons)
            && a.rejectReasons.length > 0
            && a.rejectReasons.every(r => String(r).includes("Superseded"))
        ).at(-1);
        if (sup) {
            return { mean: sup.capture.mean, preId: sup.attemptId, postId: post?.attemptId ?? null, alpha: 0, source: "preceding_superseded_block_zero_pre" };
        }
        // 3. Latest preceding accepted zero_* of any block in the same bootEpoch
        const prevAny = attempts
            .filter(a => a.accepted && String(a.kind ?? "").startsWith("zero_") && sameEpoch(a) && causalOk(a))
            .sort((x, y) => Number(x.deviceMidMs) - Number(y.deviceMidMs))
            .at(-1);
        if (prevAny) {
            return { mean: prevAny.capture.mean, preId: prevAny.attemptId, postId: null, alpha: 0, source: "latest_preceding_accepted_zero" };
        }
        return null;
    }

    const pre = blockAccepted.filter(a => a.kind === "zero_pre").at(-1) ?? null;
    if (!pre) return null;
    if (!post || !hasTime) {
        return { mean: pre.capture.mean, preId: pre.attemptId, postId: post?.attemptId ?? null, alpha: 0 };
    }
    // Never bracket across an ESP32 reboot where deviceMidMs reset to 0!
    if ((pre.bootEpoch ?? 0) !== (post.bootEpoch ?? 0)) {
        return { mean: pre.capture.mean, preId: pre.attemptId, postId: post.attemptId, alpha: 0 };
    }
    const t0 = pre.deviceMidMs;
    const t1 = post.deviceMidMs;
    const alpha = (t1 > t0) ? Math.max(0, Math.min(1, (captureTimeMs - t0) / (t1 - t0))) : 0;
    return {
        mean: pre.capture.mean.map((v, i) => (1 - alpha) * v + alpha * post.capture.mean[i]),
        preId: pre.attemptId,
        postId: post.attemptId,
        alpha: Number(alpha.toFixed(4)),
    };
}

export function computeBeamPrecalSummary(attempts) {
    // Phase 0: compute individual beam gain k_i (cnt/N), sign, nonlinearity %, hysteresis %, zero-return %
    const beams = [];
    for (let ch = 0; ch < 6; ch++) {
        const name = CHANNELS[ch].name;
        const blockId = `P0_${name}`;
        const acc = attempts.filter(a => a.accepted && a.blockId === blockId);
        const zPre = acc.filter(a => a.kind === "zero_pre").at(-1);
        const zPost = acc.filter(a => a.kind === "zero_post").at(-1);
        const loads = acc.filter(a => a.kind === "beam_load");
        if (!zPre || loads.length === 0) {
            beams.push({ channel: ch, name, ready: false });
            continue;
        }
        const z0 = zPre.capture.mean[ch];
        // Fit y = k * F through origin on all loaded points
        let num = 0, den = 0;
        for (const a of loads) {
            const dy = a.capture.mean[ch] - z0;
            const F = a.referenceForceN;
            num += dy * F;
            den += F * F;
        }
        const signedGain = den > 0 ? num / den : 0;
        const rawSign = signedGain >= 0 ? 1 : -1;
        const gainCntPerN = Math.abs(signedGain);
        const peak = loads.find(a => a.branch === "peak");
        const up1 = loads.find(a => a.branch === "up");
        const dn1 = loads.find(a => a.branch === "down");
        const peakF = peak ? peak.referenceForceN : Math.max(...loads.map(a => a.referenceForceN));
        const peakY = peak ? Math.abs(peak.capture.mean[ch] - z0) : gainCntPerN * peakF;
        let nonlinPct = null, hystPct = null, zeroRetPct = null;
        if (up1 && peakY > 0) {
            const yPred = gainCntPerN * up1.referenceForceN;
            nonlinPct = (Math.abs(Math.abs(up1.capture.mean[ch] - z0) - yPred) / peakY) * 100;
        }
        if (up1 && dn1 && peakY > 0) {
            hystPct = (Math.abs(up1.capture.mean[ch] - dn1.capture.mean[ch]) / peakY) * 100;
        }
        if (zPost && peakY > 0) {
            zeroRetPct = (Math.abs(zPost.capture.mean[ch] - z0) / peakY) * 100;
        }
        beams.push({
            channel: ch,
            name,
            ready: true,
            gainCntPerN: Number(gainCntPerN.toFixed(2)),
            rawSign,
            nonlinPct: nonlinPct === null ? null : Number(nonlinPct.toFixed(4)),
            hystPct: hystPct === null ? null : Number(hystPct.toFixed(4)),
            zeroRetPct: zeroRetPct === null ? null : Number(zeroRetPct.toFixed(4)),
        });
    }
    const allReady = beams.every(b => b.ready);
    const gains = allReady ? beams.map(b => b.gainCntPerN) : null;
    // Use majority Phase-0 rawSign as the reference orientation so testing all 6 beams
    // either arrow-down OR arrow-up preserves assembled defaultSigns, while still catching
    // any individual beam whose A+/A- wiring is flipped relative to the other 5!
    let signs = null;
    if (allReady) {
        const maj = beams.reduce((acc, b) => acc + b.rawSign, 0) >= 0 ? 1 : -1;
        signs = beams.map((b, i) => (b.rawSign === maj ? DEFAULT_CONFIG.defaultSigns[i] : -DEFAULT_CONFIG.defaultSigns[i]));
    }
    const meanGain = gains ? gains.reduce((a, b) => a + b, 0) / 6 : null;
    const p2pSpreadPct = gains ? ((Math.max(...gains) - Math.min(...gains)) / meanGain) * 100 : null;
    return {
        allReady,
        beams,
        gains,
        signs,
        meanGain: meanGain ? Number(meanGain.toFixed(2)) : null,
        p2pSpreadPct: p2pSpreadPct ? Number(p2pSpreadPct.toFixed(2)) : null,
    };
}

export function summarizeDwSet(rows, allAttempts, C, zeroPolicy = "causal") {
    if (!C || !rows.length) return null;
    const preds = [], truths = [], byStation = {};
    for (const a of rows) {
        const z = resolveBlockZero(allAttempts, a.blockId, a, zeroPolicy);
        if (!z || !a.wrench) continue;
        const p = applyCalibration(a.capture.mean, z.mean, C);
        preds.push(p);
        truths.push(a.wrench);
        if (a.stationId) {
            (byStation[a.stationId] ??= []).push({ p, t: a.wrench });
        }
    }
    if (!preds.length) return null;
    const rms = scaledRmsPct(preds, truths);

    // Fz OLS gain
    let fzNum = 0, fzDen = 0;
    // 2x2 OLS for [Mx, My] = A @ [Mx_ref, My_ref]
    let sxx = 0, sxy = 0, syy = 0, px_tx = 0, px_ty = 0, py_tx = 0, py_ty = 0;
    for (let i = 0; i < preds.length; i++) {
        const p = preds[i], t = truths[i];
        fzNum += p[5] * t[5];
        fzDen += t[5] * t[5];
        sxx += t[0] * t[0];
        sxy += t[0] * t[1];
        syy += t[1] * t[1];
        px_tx += p[0] * t[0];
        px_ty += p[0] * t[1];
        py_tx += p[1] * t[0];
        py_ty += p[1] * t[1];
    }
    const gainFz = fzDen > 1e-9 ? fzNum / fzDen : null;
    let gainMx = null, gainMy = null, twistDeg = null;
    const det = sxx * syy - sxy * sxy;
    if (det > 1e-12) {
        const a00 = (syy * px_tx - sxy * px_ty) / det;
        const a01 = (-sxy * px_tx + sxx * px_ty) / det;
        const a10 = (syy * py_tx - sxy * py_ty) / det;
        const a11 = (-sxy * py_tx + sxx * py_ty) / det;
        gainMx = a00;
        gainMy = a11;
        twistDeg = Math.atan2(a10 - a01, a00 + a11) * (180 / Math.PI);
    } else {
        if (sxx > 1e-9) gainMx = px_tx / sxx;
        if (syy > 1e-9) gainMy = py_ty / syy;
    }

    // Along-arm -X vs +X CoP asymmetry (%)
    let asymXPct = null;
    const meanCopX = (arr) => {
        const vals = arr.filter(r => Math.abs(r.p[5]) > 1.0).map(r => (-r.p[1] / r.p[5]) * 1000);
        return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
    };
    if (byStation.Z_pX_dn?.length && byStation.Z_mX_dn?.length) {
        const xp = meanCopX(byStation.Z_pX_dn);
        const xm = meanCopX(byStation.Z_mX_dn);
        if (xp !== null && xm !== null && Math.abs(xp) > 1.0) {
            asymXPct = ((Math.abs(xm) / Math.abs(xp)) - 1) * 100;
        }
    }

    return {
        n: preds.length,
        rmsPct: rms.rmsPct,
        gainMx: gainMx === null ? null : Number(gainMx.toFixed(4)),
        gainMy: gainMy === null ? null : Number(gainMy.toFixed(4)),
        gainFz: gainFz === null ? null : Number(gainFz.toFixed(4)),
        twistDeg: twistDeg === null ? null : Number(twistDeg.toFixed(2)),
        asymXPct: asymXPct === null ? null : Number(asymXPct.toFixed(2)),
    };
}

export function computeLiveScorecard(attempts, config = DEFAULT_CONFIG, zeroPolicy = "causal") {
    const modelKey = config.modelKey ?? "pla_m2";
    const accepted = attempts.filter(a => a.accepted);
    const beamPrecal = computeBeamPrecalSummary(accepted);
    const signs = beamPrecal.signs ?? config.defaultSigns ?? DEFAULT_CONFIG.defaultSigns;

    // 1. Dedicated Route-1a scalar gain k_DW from Block 1.0 (strictly excluded from holdout!)
    const kcal = accepted.filter(a => a.role === "route1a_gain" && a.kind === "dw_load").at(-1);
    let kRoute1a = null;
    if (kcal) {
        const z = resolveBlockZero(attempts, kcal.blockId, kcal, zeroPolicy);
        if (z) {
            const wUnit = geometryEstimatePerBeam(kcal.capture.mean, z.mean, signs, Array(6).fill(1), modelKey);
            kRoute1a = Math.abs(wUnit[5] / kcal.wrench[5]);
        }
    }

    const C_r1a = kRoute1a ? matrixRoute1a(signs, kRoute1a, modelKey) : null;
    const C_r1b = beamPrecal.allReady ? matrixRoute1b(signs, beamPrecal.gains, modelKey) : null;

    // 2. Fit Route 2 (6x6 C_fit) strictly on Phase 2 role === "fit" SF-50 accepted trials
    const fitTrials = accepted.filter(a => a.phase === 2 && a.role === "fit" && a.kind === "sf50_push");
    let route2 = null;
    if (fitTrials.length >= 6) {
        try {
            // Convert each fit trial to delta counts using its own strictly causal block zero, then pass synthetic zero=0 to fitCalibration
            const deltaTrials = fitTrials.map(a => {
                const z = resolveBlockZero(attempts, a.blockId, a, zeroPolicy);
                if (!z) throw new Error(`Missing pre-zero for block ${a.blockId}`);
                return {
                    role: "fit",
                    wrench: a.wrench,
                    capture: { mean: a.capture.mean.map((v, i) => v - z.mean[i]) },
                };
            });
            route2 = fitCalibration({ zero: { mean: [0, 0, 0, 0, 0, 0] }, trials: deltaTrials });
        } catch (err) {
            route2 = { error: err.message };
        }
    }
    const C_r2 = route2?.matrix ?? null;

    // 3. Helper to score any matrix C on a set of accepted loaded attempts
    const scoreSet = (rows, C) => {
        if (!C || !rows.length) return null;
        const preds = [], truths = [];
        for (const a of rows) {
            const z = resolveBlockZero(attempts, a.blockId, a, zeroPolicy);
            if (!z) continue;
            preds.push(applyCalibration(a.capture.mean, z.mean, C));
            truths.push(a.wrench);
        }
        return scaledRmsPct(preds, truths);
    };

    const flushAb = accepted.filter(a => a.phase === 1 && a.role === "flush_ab" && a.kind === "dw_load");
    const dwHoldout = accepted.filter(a => a.phase === 1 && a.role === "dw_holdout" && a.kind === "dw_load");
    const diagHoldout = accepted.filter(a => a.phase === 2 && a.role === "check" && a.kind === "sf50_push");

    // 4. True full-wrench reversal QC pairs (R_+X/-X, R_+Y/-Y, and same-arm T_ccw/cw)
    const reversalPairs = [
        ["R_pX_in", "R_mX_in"],
        ["R_pY_in", "R_mY_in"],
        ["T_pX_ccw", "T_pX_cw"],
        ["T_mX_ccw", "T_mX_cw"],
        ["T_pY_ccw", "T_pY_cw"],
        ["T_mY_ccw", "T_mY_cw"],
    ];
    const evalC = C_r2 ?? C_r1b ?? C_r1a ?? matrixRoute1a(signs, 22800, modelKey);
    // For Flush-vs-Spaced A/B, always evaluate with fixed FEM decoder (R1b preferred, else R1a/nominal)
    const abC = C_r1b ?? C_r1a ?? matrixRoute1a(signs, 22886.1, modelKey);
    const flushSum = summarizeDwSet(flushAb, attempts, abC, zeroPolicy);
    const spacedSum = summarizeDwSet(dwHoldout, attempts, abC, zeroPolicy);
    const flushVsSpaced = {
        decoder: C_r1b ? "Route 1b (Phase 0 + M2 FEM)" : (C_r1a ? "Route 1a (k_DW + M2 FEM)" : "Nominal M2 FEM"),
        flush: flushSum,
        spaced: spacedSum,
        deltaMxPp: (flushSum?.gainMx != null && spacedSum?.gainMx != null)
            ? Number(((spacedSum.gainMx - flushSum.gainMx) * 100).toFixed(2)) : null,
        deltaMyPp: (flushSum?.gainMy != null && spacedSum?.gainMy != null)
            ? Number(((spacedSum.gainMy - flushSum.gainMy) * 100).toFixed(2)) : null,
        deltaTwistDeg: (flushSum?.twistDeg != null && spacedSum?.twistDeg != null)
            ? Number((spacedSum.twistDeg - flushSum.twistDeg).toFixed(2)) : null,
    };
    const reversals = [];
    for (const [idA, idB] of reversalPairs) {
        const rowsA = fitTrials.filter(a => a.stationId === idA);
        const rowsB = fitTrials.filter(a => a.stationId === idB);
        if (!rowsA.length || !rowsB.length) continue;
        // Average unit-normalized predicted wrenches per station
        const avgUnit = (rows) => {
            const accW = Array(6).fill(0);
            let n = 0;
            for (const a of rows) {
                const z = resolveBlockZero(attempts, a.blockId, a, zeroPolicy);
                if (!z || !a.referenceForceN) continue;
                const w = applyCalibration(a.capture.mean, z.mean, evalC);
                for (let i = 0; i < 6; i++) accW[i] += w[i] / a.referenceForceN;
                n++;
            }
            return n ? accW.map(v => v / n) : null;
        };
        const uA = avgUnit(rowsA), uB = avgUnit(rowsB);
        if (uA && uB) {
            const rev = computeReversalMetric(uA, 1, uB, 1);
            reversals.push({
                pair: `${idA} vs ${idB}`,
                angleDeg: rev.angleDeg === null ? null : Number(rev.angleDeg.toFixed(2)),
                closure: rev.closure === null ? null : Number(rev.closure.toFixed(4)),
                pass: rev.angleDeg !== null && rev.angleDeg <= 5.0,
            });
        }
    }

    return {
        zeroPolicy,
        beamPrecal,
        kRoute1a: kRoute1a ? Number(kRoute1a.toFixed(2)) : null,
        counts: {
            fitTrials: fitTrials.length,
            flushAb: flushAb.length,
            dwHoldout: dwHoldout.length,
            diagHoldout: diagHoldout.length,
        },
        matrices: { route1a: C_r1a, route1b: C_r1b, route2: C_r2 },
        route2Condition: route2?.condition ? Number(route2.condition.toFixed(3)) : null,
        route2Error: route2?.error ?? null,
        flushVsSpaced,
        scores: {
            flushAb: {
                route1a: scoreSet(flushAb, C_r1a),
                route1b: scoreSet(flushAb, C_r1b),
                route2: scoreSet(flushAb, C_r2),
            },
            dwHoldout: {
                route1a: scoreSet(dwHoldout, C_r1a),
                route1b: scoreSet(dwHoldout, C_r1b),
                route2: scoreSet(dwHoldout, C_r2),
            },
            diagHoldout: {
                route1a: scoreSet(diagHoldout, C_r1a),
                route1b: scoreSet(diagHoldout, C_r1b),
                route2: scoreSet(diagHoldout, C_r2),
            },
            spiderFit: {
                route1a: scoreSet(fitTrials, C_r1a),
                route1b: scoreSet(fitTrials, C_r1b),
                route2: scoreSet(fitTrials, C_r2),
            },
        },
        reversals,
    };
}

export function buildSessionExport({ runId, config, polarityMask, attempts, createdAt }) {
    const scorecardCausal = computeLiveScorecard(attempts, config, "causal");
    const scorecardBracket = computeLiveScorecard(attempts, config, "bracketed");
    const accepted = attempts.filter(a => a.accepted);
    const firstZero = accepted.find(a => a.kind === "zero_pre" && a.phase >= 1) ?? accepted.find(a => a.kind === "zero_pre") ?? null;

    // Strip raw frames from JSON (they go to the paired raw CSV) while keeping all metadata & stats
    const cleanAttempts = attempts.map(({ rawFrames, ...rest }) => rest);

    // Legacy-compatible session.trials projection (for any tool expecting webapp format)
    const legacyTrials = accepted
        .filter(a => a.phase >= 1 && (a.kind === "sf50_push" || a.kind === "dw_load"))
        .map(a => ({
            label: a.stepId,
            role: a.role === "fit" ? "fit" : "check",
            wrench: a.wrench,
            capture: a.capture,
            blockId: a.blockId,
            spider: a.stationId ? { point: a.stationId, guide: a.guideType ?? a.fixture } : undefined,
        }));

    return {
        schema: SCHEMA_VERSION,
        runId,
        createdAt,
        exportedAt: new Date().toISOString(),
        firmwarePolarityMask: polarityMask,
        config,
        scorecard: {
            causal: { ...scorecardCausal, matrices: undefined },
            bracketed: { ...scorecardBracket, matrices: undefined },
        },
        matrices: scorecardCausal.matrices,
        attempts: cleanAttempts,
        // Legacy compatibility envelope:
        session: {
            zero: firstZero ? firstZero.capture : null,
            trials: legacyTrials,
        },
    };
}

export function buildRawCSV(attempts, polarityMask = 0) {
    const header = ["attempt_id", "step_id", "block_id", "phase", "kind", "accepted",
        "polarity_mask", "host_ms", ...RAW_HEADER];
    const lines = [header.join(",")];
    for (const a of attempts) {
        const frames = a.rawFrames ?? [];
        for (const f of frames) {
            lines.push([
                a.attemptId, a.stepId, a.blockId, a.phase, a.kind, a.accepted ? 1 : 0,
                polarityMask, Math.round(f.receivedMs ?? 0),
                f.seq, f.timeUs, f.readUs, ...f.counts,
            ].join(","));
        }
    }
    return lines.join("\n") + "\n";
}
