import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { fitCalibration } from "../calibration.mjs";
import { SPIDER_POINTS, spiderWrench } from "../spider.mjs";
import {
    checkLiveTriggerAutoStop,
    detectTriggerSnap,
    parseTriggerReadings,
    triggerCaptureCSV,
    triggerPullTrial,
} from "../trigger-pull.mjs";

test("all 25 String-Pull Spider stations reproduce string_pull_calibration_points.csv unit wrenches", () => {
    const rows = readFileSync(
        new URL("../../cad/calibration_spider/string_pull_calibration_points.csv", import.meta.url),
        "utf8",
    ).trim().split(/\r?\n/).slice(1).map(line => line.split(","))
        .filter(row => row[1] === "fit" || row[1] === "check");

    assert.equal(SPIDER_POINTS.string.length, rows.length);
    for (const row of rows) {
        const point = SPIDER_POINTS.string.find(p => p.id === row[0]);
        assert.ok(point, `Missing station ${row[0]}`);
        assert.equal(point.role, row[1]);
        const expected = row.slice(8, 14).map(Number);
        const actual = spiderWrench(point, 1);
        actual.forEach((value, i) => {
            assert.ok(Math.abs(value - expected[i]) < 1e-6,
                `${point.id} axis ${i} mismatch: ${value} vs ${expected[i]}`);
        });
    }
});

test("detectTriggerSnap finds pre-cliff peak, ramp duration, and ignores post-snap reload", () => {
    const zero = [-75800, -114200, -74000, -66300, 166000, 192700];
    const gains = [900, -400, 1200, -850, 650, 320];
    const dtMs = 12.5; // 80 Hz HX711
    const samples = [];
    // 0.4 s unloaded baseline + 2.5 s smooth ramp to 33.5 N + sharp 12.5 ms drop to 0 N + 0.4 s tail
    for (let k = 0; k < 270; k++) {
        const t = k * dtMs;
        let force = 0;
        if (t >= 400 && t <= 2900) force = 33.5 * ((t - 400) / 2500);
        else if (t > 2900 && t <= 2925) force = 33.5 * 0.1;
        else if (t > 3050 && t <= 3120) force = 36.0; // Simulate accidental post-snap captive-eye reload!
        else force = 0;
        const counts = zero.map((z, i) => Math.round(z + gains[i] * force));
        samples.push({ timeMs: 1000 + t, frame: { seq: k, timeUs: Math.round(t * 1000), readUs: 60, counts } });
    }

    const res = detectTriggerSnap(samples, zero);
    assert.equal(res.ok, true);
    assert.equal(res.cliffDetected, true);
    assert.equal(res.method, "pre_cliff_peak");
    assert.ok(Math.abs(res.rampS - 2.5) < 0.25, `Expected ~2.5 s ramp, got ${res.rampS}`);
    assert.ok(res.dropPct > 85, `Expected >85% drop, got ${res.dropPct}`);
    // Verify it locked onto the 33.5 N pre-cliff peak rather than the 36.0 N post-snap reload!
    const expectedPeak = zero.map((z, i) => Math.round(z + gains[i] * 33.5));
    res.peakCounts.forEach((c, i) => assert.ok(Math.abs(c - expectedPeak[i]) <= 250));

    // Verify CSV export includes calibration zero + exact peak marker
    const csv = triggerCaptureCSV({
        kit: "string", point: SPIDER_POINTS.string[0], forceN: 33.5,
        start: 1000, samples, zero, detected: res,
    });
    const lines = csv.trim().split("\n");
    const header = lines[0].split(",");
    assert.equal(lines.filter(l => l.startsWith("calibration_zero,")).length, 1);
    const peakRows = lines.slice(1).map(l => l.split(",")).filter(cols => cols[header.indexOf("is_peak")] === "1");
    assert.equal(peakRows.length, 1);
    assert.equal(Number(peakRows[0][header.indexOf("Fz_N")]), 33.5);
});

test("checkLiveTriggerAutoStop triggers only after ramp + cliff + settle tail", () => {
    const zero = [1000, -2000, 3000, -4000, 5000, -6000];
    const dtMs = 12.5;
    const makeSeries = (nSteps) => Array.from({ length: nSteps }, (_, k) => {
        const t = k * dtMs;
        const f = t < 400 ? 0 : t <= 2400 ? 33.0 * ((t - 400) / 2000) : 0;
        const counts = zero.map((z, i) => Math.round(z + (i + 1) * 500 * f));
        return { timeMs: t, frame: { seq: k, timeUs: Math.round(t * 1000), readUs: 60, counts } };
    });
    assert.equal(checkLiveTriggerAutoStop(makeSeries(150), zero).triggered, false); // still ramping
    assert.equal(checkLiveTriggerAutoStop(makeSeries(196), zero).triggered, false); // just dropped (<260 ms tail)
    assert.equal(checkLiveTriggerAutoStop(makeSeries(220), zero).triggered, true);  // dropped + >=260 ms tail!
});

test("parseTriggerReadings computes mean, SD, and CV%", () => {
    const res = parseTriggerReadings("33.4, 33.6, 33.5, 33.3, 33.7");
    assert.equal(res.count, 5);
    assert.ok(Math.abs(res.mean - 33.5) < 1e-9);
    assert.ok(res.cvPct > 0.4 && res.cvPct < 0.5);
    assert.equal(parseTriggerReadings("invalid"), null);
});

test("end-to-end 17-station String-Pull trigger calibration recovers exact 6x6 matrix", () => {
    const zero = [-75800, -114200, -74000, -66300, 166000, 192700];
    const H = [
        [8150, 1300, -1170, 260, 182, -326],
        [-1460, 7590, 980, -367, -325, 117],
        [1700, -930, 7630, 135, 476, 74],
        [1090, 1140, 950, 1590, -219, -146],
        [-900, -317, 1320, 141, 1560, 132],
        [980, 910, -1120, -125, 139, 1650],
    ];
    const forceN = 33.5;
    const fitStations = SPIDER_POINTS.string.filter(p => p.role === "fit");
    assert.equal(fitStations.length, 17);

    const trials = fitStations.map((point, idx) => {
        const wUnit = spiderWrench(point, 1);
        const samples = [];
        for (let k = 0; k < 240; k++) {
            const t = k * 12.5;
            const f = t < 350 ? 0 : t <= 2350 ? forceN * ((t - 350) / 2000) : 0;
            const counts = zero.map((z, r) => Math.round(z + H[r].reduce((acc, hij, c) => acc + hij * wUnit[c] * f, 0)));
            samples.push({ timeMs: t, frame: { seq: k, timeUs: Math.round(t * 1000), readUs: 60, counts } });
        }
        const detected = detectTriggerSnap(samples, zero);
        assert.equal(detected.ok, true, `Failed snap detect on ${point.id}`);
        assert.equal(detected.cliffDetected, true);
        return triggerPullTrial({ kit: "string", point, forceN, detected, capturedAt: `2026-12-08T13:00:${String(idx).padStart(2, "0")}Z` });
    });

    const fitted = fitCalibration({
        zero: { mean: zero, sd: [0, 0, 0, 0, 0, 0], samples: 80 },
        trials,
    });
    assert.ok(fitted.condition < 10, `Unexpectedly high condition number: ${fitted.condition}`);
    fitted.fitRms.forEach((rms, i) => {
        assert.ok(rms < 0.005, `Axis ${i} fit RMS too high: ${rms}`);
    });
});
