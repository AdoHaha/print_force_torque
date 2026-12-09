import assert from "node:assert/strict";
import { test } from "node:test";
import { checkWiring, firmwarePolaritySuggestion, PILOT_STEPS } from "../preflight.mjs";

// Ideal bridge responses from the compact fixture's three lower tangents.
const lowerX = [-1155, 0, 1155];
const lowerY = [667, -1333, 667];
const origin = [12, 340, -593, 2073, 1253, -1208];
const trials = [
    [0, 0, 0, 0, 0, 0], [-1310, -1280, -1300, 0, 0, 0],
    [40, -20, -20, ...lowerX], [0, 40, -40, ...lowerY],
    [-31, 16, 15, ...lowerX.map(value => -.8 * value)],
    [0, -52, 52, ...lowerY.map(value => -1.3 * value)],
];
const signs = [1, 1, 1, 1, 1, 1];

function captures(order = [0, 1, 2, 3, 4, 5], polarity = signs, gain = signs) {
    return trials.map(trial => ({
        mean: order.map((input, i) => origin[i] + polarity[i] * gain[i] * trial[input]),
        sd: [5, 5, 8, 8, 6, 8], samples: 40,
    }));
}

test("recovers a polarity flip that makes perpendicular pushes look about 40 degrees apart", () => {
    const polarity = [1, 1, -1, -1, 1, 1];
    const result = checkWiring(captures(undefined, polarity), signs, "pla");
    assert.deepEqual(result.upperSigns, [1, 1, -1]);
    assert.deepEqual(result.best.order, [0, 1, 2]);
    assert.deepEqual(result.best.signs, [-1, 1, 1]);
    assert.ok(result.current.separation > 38 && result.current.separation < 44);
    assert.ok(Math.abs(result.best.separation - 90) < 3);
});

test("distinguishes a lower channel swap from signs and reports weak or inconsistent captures", () => {
    const order = [0, 1, 2, 5, 4, 3];
    const result = checkWiring(captures(order, [1, 1, 1, 1, -1, -1], [1, 1, 1, .9, 1.1, 1]), signs, "rigid");
    assert.deepEqual(result.best.order, [2, 1, 0]);
    assert.deepEqual(result.best.signs, [-1, -1, 1]);
    const weak = checkWiring(captures(undefined, signs, [1, 0, 1, 1, 1, 0]), signs, "pla");
    assert.deepEqual(weak.upperSigns, [1, null, 1]);
    assert.deepEqual(weak.weakLower, [false, false, true]);
    assert.equal(weak.best, null);
    const inconsistent = captures();
    inconsistent[4] = inconsistent[2];
    assert.equal(checkWiring(inconsistent, signs, "pla").best, null);
});

test("the M6 radial pilot recovers multiple polarity flips relative to the firmware mask", () => {
    const steps = PILOT_STEPS.twist;
    assert.deepEqual(steps.slice(1).map(step => step.point.id),
        ["P01_C0_Z", "P08_R225", "P09_R315", "P06_R45", "P07_R135"]);
    const polarity = [-1, 1, -1, 1, -1, -1];
    const samples = captures(undefined, polarity).slice(0, 2);
    for (const { direction: [x, y] } of steps.slice(2)) {
        const lower = lowerX.map((value, i) => value * x + lowerY[i] * y);
        samples.push({ mean: origin.map((value, i) => i < 3 ? value : value + polarity[i] * lower[i - 3]),
            sd: [5, 5, 8, 8, 6, 8], samples: 40 });
    }
    const result = checkWiring(samples, signs, "rigid", steps);
    assert.deepEqual(result.best.order, [0, 1, 2]);
    assert.equal(firmwarePolaritySuggestion(0x01, result), 0x34);
    assert.equal(firmwarePolaritySuggestion(0x01, { ...result, best: { ...result.best, order: [0, 2, 1] } }), null);
});
