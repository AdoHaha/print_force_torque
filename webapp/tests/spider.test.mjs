import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { readSF50 } from "../sf50.mjs";
import { fitSpiderLoadLevels, spiderTrials, summarizeSpiderCapture } from "../spider-regression.mjs";
import { SPIDER_POINTS, recordSpiderCapture, spiderCaptureCSV, spiderLoadPoint, spiderWrench } from "../spider.mjs";

const capture = (...args) => summarizeSpiderCapture(recordSpiderCapture(...args));

// Centers measured on a full 1280×720 C920 frame downsampled by two.
// A translated copy exercises alignment after the distancer moves.
function gaugeImage(text, { dx = 0, dy = 0, push = true, dot = true, faint = "", lastPattern = null } = {}) {
    const width = 640;
    const height = 360;
    const data = new Uint8ClampedArray(width * height * 4).fill(148);
    function ink(cx, cy, halfWidth, halfHeight, brightness = 20) {
        for (let y = cy - halfHeight + dy; y <= cy + halfHeight + dy; y++) {
            for (let x = cx - halfWidth + dx; x <= cx + halfWidth + dx; x++) data[(y * width + x) * 4 + 1] = brightness;
        }
    }
    const glyphs = ["abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abcf", "abcdefg", "abcdfg"];
    const geometry = [[271, 157, 20, 7], [295, 202, 9, 29], [286, 298, 9, 29], [254, 348, 20, 7],
        [230, 298, 9, 29], [239, 202, 9, 29], [263, 252, 19, 7]];
    [...text.padStart(4)].forEach((character, i) => {
        if (character === " ") return;
        const pattern = i === 3 && lastPattern !== null ? lastPattern : glyphs[Number(character)];
        for (const segment of pattern) {
            const [x, y, w, h] = geometry["abcdefg".indexOf(segment)];
            ink(x + 108 * (i - 1), y, w, h, faint === `${i}${segment}` ? 105 : 20);
        }
    });
    if (dot) ink(309, 348, 7, 7);
    if (push !== null) ink(82, push ? 293 : 199, 7, 25);
    return { data, width, height };
}

test("reads SF-50 digits, a displaced decimal point and the push arrow", () => {
    assert.deepEqual(readSF50(gaugeImage("000", { push: false })), { force: 0, pushing: false, direction: "pull" });
    assert.deepEqual(readSF50(gaugeImage("477", { dy: -10 })), { force: 4.77, pushing: true, direction: "push" });
    assert.deepEqual(readSF50(gaugeImage("3524", { dy: -10 })), { force: 35.24, pushing: true, direction: "push" });
    assert.deepEqual(readSF50(gaugeImage("501", { push: false })), { force: 5.01, pushing: false, direction: "pull" });
    assert.deepEqual(readSF50(gaugeImage("2447", { dx: 16, dy: -28, push: null })), { force: 24.47, pushing: false, direction: "unclear" });
    assert.equal(readSF50(gaugeImage("5023")).issue, "range");
    assert.equal(readSF50(gaugeImage("477", { dot: false })).issue, "decimal");
    assert.equal(readSF50(gaugeImage("477", { faint: "2a" })).force, 4.77);
    assert.equal(readSF50(gaugeImage("499", { faint: "2b" })).issue, "prefix");
    assert.deepEqual(readSF50(gaugeImage("459", { faint: "3b" })), {
        force: 4.57, minForce: 4.55, maxForce: 4.59, pushing: true, direction: "push",
    });
    const mixed = readSF50(gaugeImage("459", { lastPattern: "afg" }));
    assert.equal(mixed.minForce, 4.50);
    assert.equal(mixed.maxForce, 4.59);
    assert.equal(readSF50(gaugeImage("459", { lastPattern: "" })).issue, "last-pattern");
});

test("all push stations reproduce the kit's unit wrenches at the flange", () => {
    const dimple = readFileSync(new URL("../../cad/calibration_spider/sf50_calibration_points.csv", import.meta.url), "utf8")
        .trim().split(/\r?\n/).slice(1).map(line => line.split(",")).filter(row => row[2] === "push");
    const twist = readFileSync(new URL("../../cad/calibration_spider/sf50_twist_in_points.csv", import.meta.url), "utf8")
        .trim().split(/\r?\n/).slice(1).map(line => line.split(","));
    assert.equal(SPIDER_POINTS.dimple.length, dimple.length);
    assert.equal(SPIDER_POINTS.twist.length, twist.length);
    function compare(point, expected) {
        assert.ok(point);
        spiderWrench(point, 1).forEach((value, i) => assert.ok(Math.abs(value - Number(expected[i])) < 1e-6,
            `${point.id} component ${i} differs from the kit: ${value} vs ${expected[i]}`));
    }
    for (const row of dimple) {
        const point = SPIDER_POINTS.dimple.find(point => point.id === row[0]);
        compare(point, row.slice(9, 15));
        assert.equal(point.role, row[1]);
    }
    for (const row of twist) compare(SPIDER_POINTS.twist.find(point => point.id === row[1]), row.slice(8, 14));
});

test("a pull on the same station reverses force and moment in export and calibration", () => {
    const push = SPIDER_POINTS.dimple.find(point => point.id === "T_mY_ccw");
    const point = spiderLoadPoint(push, "pull");
    const recording = {
        kit: "dimple", point, mode: "pull", start: 1000, bridge: [],
        camera: [{ timeMs: 1200, force: 10, direction: "pull", clock: "capture" }],
        diagnose: { usbAtStart: "disconnected", usbAtEnd: "disconnected", bridgeReceipts: 0 },
    };
    const [header, fields] = spiderCaptureCSV(recording).trim().split("\n").map(line => line.split(","));
    const row = Object.fromEntries(header.map((name, i) => [name, fields[i]]));
    assert.equal(row.load_mode, "pull");
    assert.equal(row.usb_at_end, "disconnected");
    assert.equal(row.Fx_N, "-10");
    assert.equal(Number(row.Mz_Nm), -.8);
    const [trial] = spiderTrials({ ...recording, points: [{ forceN: 10, counts: {} }] });
    assert.equal(trial.spider.mode, "pull");
    assert.equal(trial.wrench[3], -10);
    assert.equal(trial.wrench[2], -.8);
    assert.equal(spiderWrench(push, 10)[3], 10);
});

test("records every sample and saves a point even when the streams have gaps or the arrow is wrong", () => {
    const start = 1000;
    const end = 2000;
    const readings = Array.from({ length: 20 }, (_, i) => ({
        timeMs: 1020 + 50 * i, force: 25 + .05 * (i % 3), pushing: true, clock: "capture",
    }));
    const frames = Array.from({ length: 10 }, (_, i) => ({
        timeUs: 1015000 + 100000 * i, receivedMs: 1015 + 100 * i, counts: [i, 0, 0, 0, 0, 0],
    }));
    const result = capture(readings, frames, start, end);
    assert.equal(result.camera.length, 20);
    assert.equal(result.bridge.length, 10);
    assert.equal(result.points.length, 1);
    assert.equal(result.points[0].counts.mean[0], 5);
    assert.ok(result.reference.forceN > 25 && result.reference.forceN < 25.1);
    const reversed = capture(readings.map(reading => ({ ...reading, pushing: false, direction: "pull" })), frames, start, end);
    assert.equal(reversed.points.length, 1);
    assert.equal(reversed.diagnose.confirmedPulls, readings.length);
    const unclear = capture(readings.map(reading => ({ ...reading, pushing: false, direction: "unclear" })), frames, start, end);
    assert.equal(unclear.points.length, 1);
    assert.equal(unclear.diagnose.unclearUnderLoad, readings.length);
    assert.equal(capture(readings, frames.slice(5), start, end).points.length, 1);
    assert.equal(capture(readings.filter((_, i) => i < 7 || i > 14), frames, start, end).points.length, 1);
    const changed = readings.map((reading, i) => i === 9 ? { ...reading, force: 29 } : reading);
    const ambiguous = capture(changed, frames, start, end, [0, 0, 0, 0, 0, 0]);
    assert.equal(ambiguous.points.length, 1);
    assert.equal(ambiguous.reference.method, "shared_window");
    assert.equal(ambiguous.camera.length, result.camera.length);
    assert.equal(ambiguous.bridge.length, result.bridge.length);
});

test("keeps a steady capture with intermittent LCD decodes and identifies the stream that is short", () => {
    const readings = Array.from({ length: 30 }, (_, i) => ({
        timeMs: 16 + 33 * i, force: i % 3 === 0 ? 17.45 : null, pushing: i % 3 === 0, clock: "capture",
    }));
    const frames = Array.from({ length: 10 }, (_, i) => ({
        timeUs: 22000 + 100000 * i, receivedMs: 22 + 100 * i, counts: [i, 0, 0, 0, 0, 0],
    }));
    const result = capture(readings, frames, 0, 1000);
    assert.equal(result.camera.length, 10);
    assert.equal(result.bridge.length, 10);
    assert.equal(result.reference.decodedFrames, 10);
    assert.equal(result.reference.opticalFrames, 30);
    const cameraOnly = capture(readings, [], 0, 1000);
    assert.equal(cameraOnly.points.length, 0);
    assert.equal(cameraOnly.camera.length, 10);
    assert.equal(capture([], frames, 0, 1000).bridge.length, 10);
    const single = capture([{ ...readings[3], force: .2 }], frames, 0, 1000);
    assert.equal(single.points[0].forceN, .2);
    assert.equal(single.points[0].counts.samples, 1);
    const undecoded = capture(readings.map(reading => ({ ...reading, force: null, issue: "prefix" })), frames, 0, 1000);
    assert.equal(undecoded.diagnose.decodedFrames, 0);
    assert.equal(undecoded.skippedCamera.length, 30);
    const csv = spiderCaptureCSV({ ...undecoded, kit: "dimple", point: SPIDER_POINTS.dimple[0] });
    const [header, ...rows] = csv.trim().split("\n").map(line => line.split(","));
    assert.equal(rows.filter(row => row[0] === "camera_rejected" && row[header.indexOf("camera_issue")] === "prefix").length, 30);

    const bounded = readings.map(reading => reading.force === null ? reading :
        { ...reading, force: 17.45, minForce: 17.42, maxForce: 17.48 });
    const reference = capture(bounded, frames, 0, 1000).reference;
    assert.equal(reference.uncertainCameraSamples, 9);
    assert.ok(Math.abs(reference.meanMinN - 17.42) < 1e-10);
    assert.ok(Math.abs(reference.meanMaxN - 17.48) < 1e-10);
});

test("a 5 s hold keeps 80 LCD readings and 430 ESP32 samples delivered in tied USB batches", () => {
    const start = 10000;
    const end = 15000;
    const offsetMs = 3210;
    const deviceTimeUs = i => Math.round((start - offsetMs + (i + .5) * 5000 / 430) * 1000);
    const sampleTime = i => deviceTimeUs(i) / 1000 + offsetMs;
    const makeBridge = (i, receivedMs, count) => ({
        seq: 100 + i, timeUs: deviceTimeUs(i), receivedMs, readUs: 64, counts: [count, 0, 0, 0, 0, 0],
    });
    const frames = [
        makeBridge(-1, sampleTime(-1), 90000),
        ...Array.from({ length: 430 }, (_, i) => {
            const batchLast = Math.floor(i / 5) * 5 + 4;
            const receivedMs = i >= 425 ? end + 140 : sampleTime(batchLast) + 35;
            return makeBridge(i, receivedMs, i);
        }),
        makeBridge(430, end + 140, 90000),
    ];
    const first = sampleTime(0);
    const last = sampleTime(429);
    const cameraFrames = Array.from({ length: 80 }, (_, i) => ({
        timeMs: i === 79 ? last : first + i * (last - first) / 79,
        force: 32, pushing: true, clock: "capture",
    }));
    const result = capture(cameraFrames, frames, start, end);
    assert.equal(result.camera.length, 80);
    assert.equal(result.bridge.length, 430);
    assert.equal(result.points[0].counts.mean[0], 214.5);
    assert.ok(Math.abs(result.points[0].counts.sd[0] - Math.sqrt((430 ** 2 - 1) / 12)) < 1e-10);
    assert.equal(result.reference.forceN, 32);
    assert.equal(result.bridge.at(-1).frame.receivedMs, end + 140);
    assert.equal(result.bridge.at(-1).timeMs, last);

    const csv = spiderCaptureCSV({ kit: "dimple", point: SPIDER_POINTS.dimple[0], start,
        camera: result.camera, bridge: result.bridge });
    const [header, ...lines] = csv.trim().split("\n").map(line => line.split(","));
    const rows = lines.map(line => Object.fromEntries(header.map((name, i) => [name, line[i]])));
    assert.ok(lines.every(line => line.length === header.length));
    assert.equal(rows.filter(row => row.stream === "camera" && row.reference_N === "32" && row.T1_1 === "").length, 80);
    assert.equal(rows.filter(row => row.stream === "bridge" && row.reference_N === "").length, 430);
    assert.equal(rows.find(row => row.seq === "529").usb_received_ms_from_hold_start, "5140.000");
    const gap = capture(cameraFrames, frames.filter(frame => frame.seq < 250 || frame.seq > 290), start, end);
    assert.equal(gap.points.length, 1);
    assert.equal(gap.bridge.length, 389);
});

test("changing force across a capture yields five regression points and a measured LCD delay", () => {
    const start = 10000;
    const end = 15000;
    const delay = 170;
    const zero = [20012, 340, -593, 2073, 1253, -1208];
    const gains = [500, -140, 16, -350, 130, 270];
    const force = t => 13 + 6 * Math.sin((t - start) / 570) + 2 * Math.cos((t - start) / 220);
    const cameraFrames = Array.from({ length: 150 }, (_, i) => ({
        timeMs: start + 8 + 33 * i, force: Math.round(force(start + 8 + 33 * i - delay) * 100) / 100,
        pushing: true, clock: "capture",
    }));
    const frames = Array.from({ length: 535 }, (_, i) => {
        const timeMs = start - 780 + 11 * i;
        const receivedMs = start - 780 + 11 * (i + 3 - i % 4) + 12;
        const counts = zero.map((value, j) => Math.round(value + gains[j] * force(timeMs)));
        return { seq: i, timeUs: Math.round((timeMs + 650) * 1000), receivedMs, readUs: 64, counts };
    });
    const result = capture(cameraFrames, frames, start, end, zero);
    assert.equal(result.fitIssue, "");
    assert.ok(Math.abs(result.reference.lcdDelayMs - (delay - 12)) <= 5);
    assert.equal(result.points.length, 5);
    assert.ok(result.points.at(-1).forceN - result.points[0].forceN > 10);
    for (const point of result.points) {
        for (const [i, average] of point.counts.mean.entries()) {
            assert.ok(Math.abs(average - (zero[i] + gains[i] * point.forceN)) < 6);
        }
    }
    const csv = spiderCaptureCSV({ ...result, kit: "dimple", point: SPIDER_POINTS.dimple[0], start });
    const [header, ...lines] = csv.trim().split("\n").map(line => line.split(","));
    const rows = lines.map(line => Object.fromEntries(header.map((name, i) => [name, line[i]])));
    assert.ok(rows.some(row => row.stream === "bridge" && Number(row.estimated_reference_N) > 15 && row.reference_N === ""));
    assert.ok(rows.every(row => Number(row.lcd_delay_estimate_ms) === result.reference.lcdDelayMs));
    const exportedZero = rows.find(row => row.stream === "calibration_zero");
    assert.deepEqual(["T1_1", "T1_2", "T1_3", "T2_1", "T2_2", "T2_3"].map(key => Number(exportedZero[key])), zero);
    assert.ok(rows.every(row => Number(row.timing_force_error_N) <= .5));

    const staleZero = zero.map((value, i) => value + 13000 * (i + 1));
    const stale = capture(cameraFrames, frames, start, end, staleZero);
    assert.equal(stale.reference.lcdDelayMs, result.reference.lcdDelayMs);
    assert.equal(stale.points.length, 5);
    assert.equal(stale.reference.alignmentIssue, "zero");
    assert.ok(stale.bridge.some(sample => sample.estimatedForce));
});

test("timing ambiguity and a mismatched zero stay in the diagnostics while the ramp contributes points", () => {
    const zero = [20012, 340, -593, 2073, 1253, -1208];
    const gains = [500, -140, 16, -350, 130, 270];
    const ramp = slope => {
        const force = timeMs => 14 + timeMs * slope;
        const camera = Array.from({ length: 100 }, (_, i) => ({
            timeMs: 25 + i * 50, force: Math.round(force(25 + i * 50 - 120) * 100) / 100,
        }));
        const bridge = Array.from({ length: 430 }, (_, i) => ({
            timeMs: i * 11.6,
            frame: { counts: zero.map((tare, j) => Math.round(tare + gains[j] * force(i * 11.6))) },
        }));
        return { camera, bridge };
    };

    const slow = ramp(.0007);
    const usable = fitSpiderLoadLevels(slow.camera, slow.bridge);
    assert.ok(usable.maxDelayMs - usable.minDelayMs > 150);
    assert.ok(usable.timingForceErrorN <= .5);
    assert.equal(usable.points.length, 5);

    const fast = ramp(.004);
    const ambiguous = fitSpiderLoadLevels(fast.camera, fast.bridge);
    assert.equal(ambiguous.issue, "timing");
    assert.ok(ambiguous.timingForceErrorN > .5);
    assert.equal(ambiguous.points.length, 5);
    assert.ok(ambiguous.bridge.some(sample => sample.estimatedForce));

    const anchored = fitSpiderLoadLevels(fast.camera, fast.bridge, zero);
    assert.ok(Math.abs(anchored.delayMs - 120) <= 10);
    assert.equal(anchored.points.length, 5);
    const stale = fitSpiderLoadLevels(fast.camera, fast.bridge, zero.map(tare => tare + 13000));
    assert.equal(stale.issue, "zero");
    assert.equal(stale.points.length, 5);
    assert.ok(stale.bridge.some(sample => sample.estimatedForce));
});
