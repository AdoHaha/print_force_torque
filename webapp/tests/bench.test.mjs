import assert from "node:assert/strict";
import { test } from "node:test";
import { parseLine, RAW_HEADER } from "../acquisition.mjs";
import { applyCalibration, deadweight, fitCalibration } from "../calibration.mjs";
import { estimateGainFromTopWeight, GEOMETRY_MODELS, geometryEstimate, geometryMatrix } from "../geometry.mjs";

test("reads the firmware protocol and GPIO masks above 32 bits", () => {
    assert.equal(parseLine(RAW_HEADER.join(",")).type, "header");
    const frame = parseLine("0,109205,64,-75818,-114226,-73993,-66326,165895,192617");
    assert.deepEqual(frame.counts, [-75818, -114226, -73993, -66326, 165895, 192617]);
    const fault = parseLine("# t_us=72912,ready_timeout,DOUT_high_gpio_mask=0x500000000");
    assert.equal(fault.timeUs, 72912);
    assert.deepEqual(fault.affected.map(channel => channel.name), ["T2_2", "T2_3"]);
    assert.equal(parseLine("0,109205,62,1,2,3,4,5,8388608"), null);
    assert.deepEqual(parseLine("# bridge_polarity=0x2d"), { type: "polarity", mask: 45 });
    assert.equal(parseLine("# bridge_polarity=0x40"), null);
});

test("computes signed wrench from a weight and its offsets in mm", () => {
    assert.deepEqual(deadweight(1, [100, 200, 0], 2, -1), [-1.96133, .980665, 0, 0, 0, -9.80665]);
});

test("maps the compact fixture's sums, moment arms and signs without a gain", () => {
    const tare = [13, -20, 42, -4, 17, -35];
    const estimate = (delta, gain, signs = [1, 1, 1, 1, 1, 1]) =>
        geometryEstimate(tare.map((value, i) => value + delta[i]), tare, signs, gain);
    const equal = (actual, expected) => actual.forEach((value, i) =>
        assert.ok(Math.abs(value - expected[i]) < 1e-10, `component ${i}: ${value} vs ${expected[i]}`));
    equal(estimate([100, 100, 100, 0, 0, 0]), [0, 0, 0, 0, 0, 300]);
    equal(estimate([0, 0, 0, 100, 100, 100]), [0, 0, 18, 0, 0, 0]);
    equal(estimate([100, 0, 0, 0, 0, 0]), [-3.5, -6, 0, 0, 0, 100]);
    equal(estimate([0, 0, 0, 100, 0, 0]), [.5, Math.sqrt(3) / 2, 6, -50 * Math.sqrt(3), 50, 0]);
    equal(estimate([100, 0, 0, 0, 0, 0], 10, [-1, 1, 1, 1, 1, 1]), [.35, .6, 0, 0, 0, -10]);
});

test("recovers single-k FEM wrenches and estimates k from a 500 g top weight", () => {
    const tare = [-75800, -114200, -74000, -66300, 166000, 192700];
    const signs = [1, -1, 1, -1, 1, 1];
    const trueK = 21850;
    // Fine-mesh PLA H_central row-scaled by trueK under a 500 g centered deadweight (-4.903325 N)
    const b500N = [-1.64007, -1.64804, -1.62903, -0.00772, -0.00729, -0.00748];
    const counts500 = tare.map((z, i) => z + signs[i] * trueK * b500N[i]);

    const est = estimateGainFromTopWeight(counts500, tare, signs, 500, "pla");
    assert.ok(Math.abs(est.gain - trueK) / trueK < 5e-4, `estimated k=${est.gain} vs ${trueK}`);
    assert.equal(est.invertedFz, false);
    assert.equal(est.mixedTier1Signs, false);

    const decoded = geometryEstimate(counts500, tare, signs, est.gain, "pla");
    assert.ok(Math.abs(decoded[5] - (-0.5 * 9.80665)) < 1e-6);

    // Detect inverted Tier-1 polarity and mixed Tier-1 signs
    const inverted = estimateGainFromTopWeight(counts500, tare, [-1, 1, -1, -1, 1, 1], 500, "pla");
    assert.equal(inverted.invertedFz, true);
    assert.equal(inverted.mixedTier1Signs, false);

    const mixed = estimateGainFromTopWeight(counts500, tare, [-1, -1, 1, -1, 1, 1], 500, "pla");
    assert.equal(mixed.mixedTier1Signs, true);

    assert.throws(() => estimateGainFromTopWeight(tare, tare, signs, 500, "pla"), /too small/i);
    assert.throws(() => estimateGainFromTopWeight(counts500, tare, signs, 0, "pla"), /positive/i);

    // Every registered geometry model provides a finite 6x6 matrix
    for (const key of Object.keys(GEOMETRY_MODELS)) {
        const m = geometryMatrix(key);
        assert.equal(m.length, 6);
        assert.ok(m.every(row => row.length === 6 && row.every(Number.isFinite)));
    }
});

test("recovers a coupled calibration and checks independent measurements", () => {
    const offset = [1000, -100, 1210, 301, -402, 1234567];
    const forward = [
        [13, 4, 0, 1, -1, 0], [4, 32, -1, 3, 7, 0], [-3, 1, 71, 10, 9, 0],
        [4, 2, 2, 17, 0, 1], [1, -2, 7, -4, 20, 3], [2, 1, -2, -1, 0, -15],
    ];
    const counts = wrench => offset.map((zero, i) =>
        forward[i].reduce((sum, gain, j) => sum + gain * wrench[j], zero),
    );
    const axes = [0, 1, 2, 3, 4, 5];
    const trials = axes.flatMap(axis => [-2, 3].map(magnitude => {
        const wrench = axes.map(i => i === axis ? magnitude : 0);
        return { wrench, role: "fit", capture: { mean: counts(wrench) } };
    }));
    const check = [-.1, .24, 7.25, -3, -5, 2];
    trials.push({ wrench: check, role: "check", capture: { mean: counts(check) } });
    const zero = { mean: offset };
    const fit = fitCalibration({ zero, trials });
    assert.equal(fit.training, 12);
    assert.equal(fit.validation, 1);
    assert.ok(fit.fitRms.every(error => error < 1e-10));
    assert.ok(fit.checkRms.every(error => error < 1e-10));
    const estimate = applyCalibration(counts(check), offset, fit.matrix);
    assert.ok(estimate.every((value, i) => Math.abs(value - check[i]) < 1e-10));
    assert.throws(() => fitCalibration({ zero, trials: Array(6).fill(trials[0]) }), /span 1 of 6/);
    const constant = trials.map(trial => ({ ...trial, capture: { mean: offset } }));
    assert.throws(() => fitCalibration({ zero, trials: constant }), /span 0 of 6/);
});

for (const [model, exported] of [["pla_2w15", "pla_2w15_mid"], ["pla_m2", "pla_m2_mid"]]) {
    test(`${model} recovers the top-weight gain and all 64 FEM wrenches`, async () => {
        const { readFile } = await import("node:fs/promises");
        const url = new URL("../../simulation/data/m2_midpoint_model.json", import.meta.url);
        const { assumptions, models } = JSON.parse(await readFile(url, "utf8"));
        const { H, C_SI } = models[exported];
        assert.deepEqual(geometryMatrix(model), C_SI);
        const tare = [10352, -4211, 35231, 919, -8771, -3240];
        const signs = [-1, 1, -1, 1, -1, 1];
        const gain = 21850;
        const counts = wrench => H.map((row, i) => tare[i] + signs[i] * gain *
            row.reduce((sum, h, j) => sum + h * wrench[j] / assumptions.scale[j], 0));
        const top = counts([0, 0, 0, 0, 0, -.5 * 9.80665]);
        const estimated = estimateGainFromTopWeight(top, tare, signs, 500, model);
        assert.equal(estimated.invertedFz, false);
        assert.equal(estimated.mixedTier1Signs, false);
        assert.ok(Math.abs(estimated.gain - gain) < 1e-8);
        assert.equal(assumptions.corners_SI.length, 64);
        for (const wrench of assumptions.corners_SI) {
            const decoded = geometryEstimate(counts(wrench), tare, signs, estimated.gain, model);
            decoded.forEach((value, i) => assert.ok(Math.abs(value - wrench[i]) < 1e-10));
        }
    });
}
