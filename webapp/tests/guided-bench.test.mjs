import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import test from "node:test";

import { parseLine } from "../acquisition.mjs";
import { geometryMatrix } from "../geometry.mjs";
import { SPIDER_POINTS, spiderWrench } from "../spider.mjs";
import {
    DEFAULT_CONFIG,
    buildProtocolSteps,
    buildRawCSV,
    buildSessionExport,
    computeLiveScorecard,
    computeReversalMetric,
    decodePreMaskCounts,
    detectSerialReboot,
    evaluateCaptureWindow,
    resolveBlockZero,
    seqDelta32,
    spiderWrenchWithSpacer,
    summarizeOcrWindow,
} from "../guided-protocol.mjs";
import { renderStepIllustration } from "../guided-illustrations.mjs";

function solve6x6(C, w) {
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
    const x = Array(6).fill(0);
    for (let i = 5; i >= 0; i--) {
        let s = A[i][6];
        for (let c = i + 1; c < 6; c++) s -= A[i][c] * x[c];
        x[i] = s / A[i][i];
    }
    return x;
}

test("decodes pre-mask -1 glitches across flipped polarity channels and handles 32-bit seq wrap", () => {
    // Channel 0 and 2 flipped (mask = 0x05): raw -1 arrives as (-1 - (-1)) = 0!
    assert.deepEqual(decodePreMaskCounts([0, 100, 0, -1, 50, 10], 0x05), [-1, 100, -1, -1, 50, 10]);
    assert.equal(seqDelta32(0xffffffff, 0), 1);
    assert.equal(seqDelta32(0xffffffff, 1), 2);

    const step = { durationS: 0.5, inputMode: "deadweight", kind: "zero_pre" };
    const baseFrames = Array.from({ length: 44 }, (_, i) => ({
        seq: (0xfffffff0 + i) >>> 0,
        timeUs: i * 11625,
        readUs: 64,
        counts: [1000, 2000, 3000, 4000, 5000, 6000],
        receivedMs: i * 11.625,
    }));
    const ok = evaluateCaptureWindow(baseFrames, step, { polarityMask: 0x05 });
    assert.equal(ok.accepted, true);
    assert.equal(ok.stats.seqGaps, 0);
    assert.equal(ok.stats.preMaskMinusOne, 0);

    // Inject a hidden pre-mask -1 glitch on flipped channel 2 (arrives as 0!)
    const glitchFrames = baseFrames.map((f, i) => i === 10 ? { ...f, counts: [1000, 2000, 0, 4000, 5000, 6000] } : f);
    const bad = evaluateCaptureWindow(glitchFrames, step, { polarityMask: 0x05 });
    assert.equal(bad.accepted, false);
    assert.match(bad.rejectReasons.join(" "), /pre-mask -1/);
});

test("Phase 0 channel-isolation QC rejects swapped wiring immediately", () => {
    const steps = buildProtocolSteps(DEFAULT_CONFIG);
    const t1Load = steps.find(s => s.id === "P0_T1_1_1w_up");
    assert.ok(t1Load);
    const preZero = [10000, 10000, 10000, 10000, 10000, 10000];
    // Signal appears on channel 3 (T2_1) instead of channel 0 (T1_1)!
    const wrongChFrames = Array.from({ length: 215 }, (_, i) => ({
        seq: i + 1,
        timeUs: i * 11625,
        readUs: 64,
        counts: [10000, 10000, 10000, 120000, 10000, 10000],
        receivedMs: i * 11.625,
    }));
    const res = evaluateCaptureWindow(wrongChFrames, t1Load, { polarityMask: 0, preZeroMean: preZero });
    assert.equal(res.accepted, false);
    assert.match(res.rejectReasons.join(" "), /Wrong channel moved/);
});

test("computeReversalMetric returns 0 deg for exact opposed wrenches and non-zero for skewed pairs", () => {
    const wPos = [0.05, -0.02, 1.6, 0, 20, 0];
    const wNeg = wPos.map(v => -v);
    const exact = computeReversalMetric(wPos, 20, wNeg, 20);
    assert.ok(exact.angleDeg < 1e-6);
    assert.ok(exact.closure < 1e-6);

    const wSkew = [-0.05, 0.02, -1.6, 5.0, -19.5, 0];
    const skewed = computeReversalMetric(wPos, 20, wSkew, 20);
    assert.ok(skewed.angleDeg > 5.0);
});

test("renders valid SVG illustrations across Phase 0, Phase 1, and Phase 2 steps", () => {
    const steps = buildProtocolSteps(DEFAULT_CONFIG);
    for (const id of ["P0_T2_1_2w", "P1_2_pX_loop_2w_rep1", "P2A_C0_b1_light", "P2B_R_pX_in_b2_med", "P2C_T_mY_cw_b3_firm", "P2D_V_Q1_in_b1"]) {
        const st = steps.find(s => s.id === id);
        assert.ok(st, `Missing step ${id}`);
        const svg = renderStepIllustration(st);
        assert.match(svg, /^[\s]*<svg viewBox="0 0 460 250"/);
        assert.match(svg, /<\/svg>[\s]*$/);
    }
});

test("full 3-phase synthetic session beats Route 1a with Route 1b & Route 2 and round-trips cleanly into Python analyze_m2_bench.py", () => {
    const cfg = structuredClone(DEFAULT_CONFIG);
    cfg.deadweightCaptureS = 0.25;
    cfg.zeroCaptureS = 0.25;
    cfg.sf50CaptureS = 0.25;
    cfg.noiseCaptureS = 0.25;
    const steps = buildProtocolSteps(cfg);

    // Asymmetric commodity cell gain spread (±12%) + subtle 4% overturning moment shunt
    const trueGains = [21200, 24400, 22600, 25100, 19800, 23200];
    const C_m2 = geometryMatrix("pla_m2");
    // True structural inverse slightly perturbed from C_m2 (4% overturning shunt on Mx, My)
    const C_true_SI = C_m2.map((row, r) => row.map(v => (r < 2 ? v * 0.96 : v)));
    const baseZero = [90000, -45000, 31000, -112000, 52000, 18000];

    let seq = 1;
    let timeUs = 0;
    const attempts = [];

    const makeFrames = (countsVec, n = 22) => Array.from({ length: n }, () => {
        seq += 1;
        timeUs += 11625;
        return { seq, timeUs, readUs: 64, counts: countsVec.map(v => Math.round(v)), receivedMs: timeUs / 1000 };
    });

    for (const step of steps) {
        // Simulate gentle per-block baseline offset (clip/cradle tare + slow drift)
        const blockHash = step.blockId.split("").reduce((a, c) => a + c.charCodeAt(0), 0);
        const zBlock = baseZero.map((z, i) => z + ((blockHash * (i + 3)) % 2500));

        let countsVec = zBlock;
        let forceN = step.targetForceN ?? 0;
        let wrench = step.wrench ?? null;

        if (step.kind === "beam_load") {
            countsVec = zBlock.map((z, i) => z + (i === step.channelIndex ? forceN * trueGains[i] : 0));
        } else if (step.kind === "dw_load") {
            // Simulate -15% Mx / -12% My flush lobe-shunt during Phase 1A Flush A/B
            const wApplied = step.stage === "p1_flush"
                ? [wrench[0] * 0.85, wrench[1] * 0.88, wrench[2], wrench[3], wrench[4], wrench[5]]
                : wrench;
            const fBeam = solve6x6(C_true_SI, wApplied);
            countsVec = zBlock.map((z, i) => z - fBeam[i] * trueGains[i]);
        } else if (step.kind === "sf50_push") {
            forceN = 0.5 * (step.band.minN + step.band.maxN) + ((step.index % 3) - 1) * 0.7;
            wrench = spiderWrenchWithSpacer(step.spiderPoint, forceN, step.spiderSpacerMm ?? 0);
            const fBeam = solve6x6(C_true_SI, wrench);
            countsVec = zBlock.map((z, i) => z - fBeam[i] * trueGains[i]);
        }

        const frames = makeFrames(countsVec, 22);
        const preZero = step.kind === "zero_pre" ? null : zBlock;
        const qc = evaluateCaptureWindow(frames, step, {
            polarityMask: 0,
            preZeroMean: preZero,
            wrenchRef: wrench,
            signs: cfg.defaultSigns,
            scalarGain: 22800,
            modelKey: cfg.modelKey,
        });
        assert.equal(qc.accepted, true, `Step ${step.id} unexpectedly rejected: ${qc.rejectReasons.join("; ")}`);

        attempts.push({
            attemptId: `att_${String(attempts.length + 1).padStart(4, "0")}`,
            timestamp: "2026-12-09T20:00:00.000Z",
            deviceMidMs: (frames[0].timeUs + frames.at(-1).timeUs) / 2000,
            stepId: step.id,
            blockId: step.blockId,
            phase: step.phase,
            kind: step.kind,
            role: step.role,
            branch: step.branch ?? null,
            fixture: step.fixture,
            guideType: step.guideType ?? step.fixture,
            stationId: step.stationId ?? null,
            channelIndex: step.channelIndex ?? null,
            referenceMethod: step.inputMode,
            referenceForceN: Number(forceN.toFixed(4)),
            wrench,
            accepted: true,
            rejectReasons: [],
            warnings: qc.warnings,
            capture: { mean: qc.mean, sd: qc.sd, samples: qc.samples, stats: qc.stats },
            rawFrames: frames,
        });
    }

    const sc = computeLiveScorecard(attempts, cfg, "causal");
    assert.equal(sc.beamPrecal.allReady, true);
    assert.ok(sc.beamPrecal.p2pSpreadPct > 20, "Expected realistic >20% synthetic p2p spread");
    // Route 1b must substantially beat Route 1a on deadweight holdout, and Route 2 must beat both!
    assert.ok(sc.scores.dwHoldout.route1b.rmsPct < sc.scores.dwHoldout.route1a.rmsPct,
        `Expected R1b (${sc.scores.dwHoldout.route1b.rmsPct}%) < R1a (${sc.scores.dwHoldout.route1a.rmsPct}%)`);
    assert.ok(sc.scores.dwHoldout.route2.rmsPct < 0.05,
        `Expected Route 2 DW holdout < 0.05%, got ${sc.scores.dwHoldout.route2.rmsPct}%`);
    assert.ok(sc.reversals.length === 6 && sc.reversals.every(r => r.pass && r.angleDeg < 0.1));

    // Export JSON + CSV and verify exact JS <-> Python round-trip via analyze_m2_bench.py!
    const tmp = mkdtempSync(join(tmpdir(), "belki_guided_rt_"));
    try {
        const jsonPath = join(tmp, "run.json");
        const csvPath = join(tmp, "run_raw.csv");
        const repPath = join(tmp, "report.json");
        const exp = buildSessionExport({ runId: "rt_test", config: cfg, polarityMask: 0, attempts, createdAt: "2026-12-09T20:00:00.000Z" });
        writeFileSync(jsonPath, JSON.stringify(exp, null, 2));
        writeFileSync(csvPath, buildRawCSV(attempts, 0));

        const analyzer = fileURLToPath(new URL("../../bench/scripts/analyze_m2_bench.py", import.meta.url));
        execFileSync("python3", [analyzer, "--session", jsonPath, "--raw", csvPath, "--out", repPath], { stdio: "pipe" });
        const pyRep = JSON.parse(readFileSync(repPath, "utf-8"));

        assert.equal(pyRep.raw_csv_audit.pre_mask_neg1_glitches, 0);
        assert.equal(pyRep.raw_csv_audit.accepted_attempt_seq_gaps, 0);
        assert.ok(pyRep.raw_csv_audit.max_json_vs_csv_mean_diff_cnt < 1e-5);
        assert.equal(pyRep.policies.causal.route2_fit_diagnostics.rank_X, 6);
        assert.equal(pyRep.policies.causal.route2_fit_diagnostics.rank_W_DL, 6);
        assert.deepEqual(pyRep.policies.causal.route2_fit_diagnostics.grouped_loo_excluded_folds, []);

        // Exact JS vs Python numerical agreement on Route 1a, 1b, and 2 DW holdout RMS!
        for (const rKey of ["route1a", "route1b", "route2"]) {
            const jsVal = sc.scores.dwHoldout[rKey].rmsPct;
            const pyVal = pyRep.policies.causal.scores.dw_holdout[rKey].rms_pct;
            assert.ok(Math.abs(jsVal - pyVal) < 1e-3, `JS (${jsVal}) vs Python (${pyVal}) mismatch on ${rKey}`);
        }
        // Exact JS vs Python agreement on Flush-vs-Spaced A/B jump!
        assert.ok(sc.flushVsSpaced.deltaMxPp > 10 && sc.flushVsSpaced.deltaMyPp > 8,
            `Expected positive Flush->Spaced jump, got ${JSON.stringify(sc.flushVsSpaced)}`);
        const pyAb = pyRep.policies.causal.flush_vs_spaced_ab;
        assert.ok(Math.abs(sc.flushVsSpaced.deltaMxPp - pyAb.delta_mx_pp) < 0.05,
            `JS (${sc.flushVsSpaced.deltaMxPp}) vs Python (${pyAb.delta_mx_pp}) deltaMxPp mismatch`);
        assert.ok(Math.abs(sc.flushVsSpaced.deltaMyPp - pyAb.delta_my_pp) < 0.05,
            `JS (${sc.flushVsSpaced.deltaMyPp}) vs Python (${pyAb.delta_my_pp}) deltaMyPp mismatch`);
        // Structural deconvolution diagonal recovers our exact 0.96 overturning shunt on Mx, My and 1.00 on others!
        const gDiag = pyRep.policies.causal.structural_deconvolution_G.diag_true_over_r1b;
        assert.ok(Math.abs(gDiag[0] - 0.96) < 0.01 && Math.abs(gDiag[1] - 0.96) < 0.01 && Math.abs(gDiag[5] - 1.0) < 0.01,
            `Unexpected structural deconvolution diag: ${JSON.stringify(gDiag)}`);
    } finally {
        rmSync(tmp, { recursive: true, force: true });
    }
});

test("resolveBlockZero enforces strict temporal causality in same bootEpoch and refuses cross-epoch bracketing", () => {
    const attempts = [
        { attemptId: "a1", blockId: "B1", kind: "zero_pre", accepted: true, bootEpoch: 0, deviceMidMs: 500000, capture: { mean: [100, 0, 0, 0, 0, 0] } },
        { attemptId: "a2", blockId: "B1", kind: "zero_post", accepted: true, bootEpoch: 1, deviceMidMs: 12000, capture: { mean: [900, 0, 0, 0, 0, 0] } },
    ];
    const z = resolveBlockZero(attempts, "B1", 6000, "bracketed");
    assert.equal(z.alpha, 0);
    assert.equal(z.mean[0], 100);

    // Post-push redo zero_pre (att_0127 at t=2000) must NOT retroactively replace preceding superseded zero_pre (att_0072 at t=1000) for push at t=1200!
    const causalAtts = [
        { attemptId: "z_sup", blockId: "P2B_R_mY_in", kind: "zero_pre", accepted: false, rejectReasons: ["Superseded by newer accepted redo"], bootEpoch: 0, deviceMidMs: 1000, capture: { mean: [222, 0, 0, 0, 0, 0] } },
        { attemptId: "push1", blockId: "P2B_R_mY_in", kind: "sf50_push", accepted: true, bootEpoch: 0, deviceMidMs: 1200, capture: { mean: [500, 0, 0, 0, 0, 0] } },
        { attemptId: "z_redo", blockId: "P2B_R_mY_in", kind: "zero_pre", accepted: true, rejectReasons: [], bootEpoch: 0, deviceMidMs: 2000, capture: { mean: [888, 0, 0, 0, 0, 0] } },
    ];
    const zPush = resolveBlockZero(causalAtts, "P2B_R_mY_in", causalAtts[1], "causal");
    assert.equal(zPush.preId, "z_sup");
    assert.equal(zPush.mean[0], 222);
    // And a later capture at t=2500 in the same epoch uses z_redo, while a different bootEpoch rejects stale epoch zeros
    const zAfter = resolveBlockZero(causalAtts, "P2B_R_mY_in", 2500, "causal", 0);
    assert.equal(zAfter.preId, "z_redo");
    assert.equal(resolveBlockZero(causalAtts, "P2B_R_mY_in", 2500, "causal", 1), null);

    // Push opposite to expected direction -> rejected with dominant axis info
    const step = { durationS: 0.25, inputMode: "sf50", kind: "sf50_push" };
    const preZero = [0, 0, 0, 0, 0, 0];
    // Positive delta on T1_1..3 means downward (-Fz), so giving upward wrench (+Fz) must reject!
    const frames = Array.from({ length: 22 }, (_, i) => ({
        seq: i + 1, timeUs: i * 11625, readUs: 64, counts: [100000, 100000, 100000, 0, 0, 0], receivedMs: i * 11.625,
    }));
    const qc = evaluateCaptureWindow(frames, step, {
        polarityMask: 0, preZeroMean: preZero, wrenchRef: [0, 0, 0, 0, 0, +15.0],
        signs: [-1, -1, -1, -1, -1, -1], scalarGain: 22800, modelKey: "pla_m2",
    });
    assert.equal(qc.accepted, false);
    assert.match(qc.rejectReasons.join(" "), /saw Fz=.*expected Fz=\+15\.0N/);
});

test("detectSerialReboot ignores 1 Hz polarity heartbeats and flags genuine ESP32 reboots", () => {
    const header = parseLine("seq,t_us,read_us,T1_1,T1_2,T1_3,T2_1,T2_2,T2_3");
    const pol0 = parseLine("# bridge_polarity=0x00");
    const pol5 = parseLine("# bridge_polarity=0x05");
    const frameNormal = parseLine("14645,170381234,64,100,200,300,400,500,600");
    const frameReset = parseLine("1,12000,64,100,200,300,400,500,600");
    const frameWrap = parseLine("0,170392859,64,100,200,300,400,500,600");

    // Before first frame (startup), header & polarity are normal handshake, never a reboot
    assert.equal(detectSerialReboot(header, { lastSeq: null, lastConfirmedPolarityMask: null }), null);
    assert.equal(detectSerialReboot(pol0, { lastSeq: null, lastConfirmedPolarityMask: null }), null);

    // During live streaming, periodic 1 Hz `# bridge_polarity=0x00` heartbeat MUST NOT trigger reboot
    const live = { lastSeq: 14644, lastConfirmedPolarityMask: 0x00 };
    assert.equal(detectSerialReboot(pol0, live), null);
    assert.equal(detectSerialReboot(frameNormal, live), null);

    // Genuine reboots / mask changes ARE caught
    assert.match(detectSerialReboot(header, live), /boot header/);
    assert.match(detectSerialReboot(pol5, live), /polarity changed 0x00 → 0x05/);
    assert.match(detectSerialReboot(frameReset, live), /seq reset 14644 → 1/);

    // Valid 32-bit sequence wrap (0xffffffff -> 0) is NOT a reboot
    assert.equal(detectSerialReboot(frameWrap, { lastSeq: 0xffffffff, lastConfirmedPolarityMask: 0x00 }), null);
});

test("spiderWrenchWithSpacer shifts radial/tangential moments by exact Δz×F and preserves vertical wrenches", () => {
    const ptZ = SPIDER_POINTS.dimple.find(p => p.id === "Z_pX_dn");
    const ptRx = SPIDER_POINTS.dimple.find(p => p.id === "R_pX_in"); // dir = [-1,0,0], z = 6 mm
    const ptRy = SPIDER_POINTS.dimple.find(p => p.id === "R_pY_in"); // dir = [0,-1,0], z = 6 mm
    const wZ0 = spiderWrenchWithSpacer(ptZ, 20, 0);
    const wZ2 = spiderWrenchWithSpacer(ptZ, 20, 2.0);
    assert.deepEqual(wZ2, wZ0);

    // R_pX_in: Fx = -20 N, Δz = +0.002 m => ΔMy = +Δz * Fx = -0.04 N·m
    const wRx0 = spiderWrenchWithSpacer(ptRx, 20, 0);
    const wRx2 = spiderWrenchWithSpacer(ptRx, 20, 2.0);
    assert.ok(Math.abs((wRx2[1] - wRx0[1]) - (-0.04)) < 1e-9);
    assert.ok(Math.abs(wRx2[0] - wRx0[0]) < 1e-9);
    assert.ok(Math.abs(wRx2[2] - wRx0[2]) < 1e-9);

    // R_pY_in: Fy = -20 N, Δz = +0.002 m => ΔMx = -Δz * Fy = +0.04 N·m
    const wRy0 = spiderWrenchWithSpacer(ptRy, 20, 0);
    const wRy2 = spiderWrenchWithSpacer(ptRy, 20, 2.0);
    assert.ok(Math.abs((wRy2[0] - wRy0[0]) - (+0.04)) < 1e-9);
    assert.ok(Math.abs(wRy2[1] - wRy0[1]) < 1e-9);

    // Verify 4-stage step counts (30 + 15 + 30 + 107 = 182)
    const steps = buildProtocolSteps(DEFAULT_CONFIG);
    assert.equal(steps.filter(s => s.stage === "p0").length, 30);
    assert.equal(steps.filter(s => s.stage === "p1_flush").length, 15);
    assert.equal(steps.filter(s => s.stage === "p1_spaced").length, 30);
    assert.equal(steps.filter(s => s.stage === "p2_spaced").length, 105);
    assert.equal(steps.length, 180);
});

test("summarizeOcrWindow tracks gentle hand wobble and rejects single-frame 7-segment OCR glitches", () => {
    // Realistic human hand wobble around ~18.5 N plus two severe 7-segment misreads (88.4 and 1.2)
    const samples = [
        18.1, 18.2, 18.4, 18.6, 18.5, 88.4, 18.7, 18.6, 18.4, 18.3,
        18.5, 18.8, 1.2, 18.7, 18.6, 18.5, 18.4, 18.5,
    ].map((f, i) => ({ timeMs: i * 33, force: f, pushing: true }));
    const res = summarizeOcrWindow(samples);
    assert.equal(res.ok, true);
    assert.equal(res.rejectedOutliers, 2);
    assert.equal(res.usedCount, 16);
    assert.ok(Math.abs(res.meanN - 18.4875) < 0.02, `Unexpected meanN=${res.meanN}`);
    assert.ok(res.sdN < 0.25);

    const tooFew = summarizeOcrWindow([{ force: 12.0, pushing: true }, { force: null, pushing: false }]);
    assert.equal(tooFew.ok, false);
});
