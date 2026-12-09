import { geometryMatrix } from "./geometry.mjs";
import { SPIDER_POINTS } from "./spider.mjs";

export const CHECK_STEPS = [
    { name: "Unloaded", instruction: "Remove the load and let the assembled fixture settle." },
    { name: "Down (−Z)", instruction: "Press straight down at the center of the Deck, or place a weight there." },
    { name: "+X", instruction: "From the −X side, push horizontally toward the Deck center along the X axis.", direction: [1, 0] },
    { name: "+Y", instruction: "From the −Y side, push horizontally toward the Deck center along the Y axis.", direction: [0, 1] },
    { name: "−X", instruction: "From the +X side, push horizontally toward the Deck center along the X axis.", direction: [-1, 0] },
    { name: "−Y", instruction: "From the +Y side, push horizontally toward the Deck center along the Y axis.", direction: [0, -1] },
];

export const PILOT_STEPS = {
    deck: CHECK_STEPS,
    dimple: makePilot("dimple", ["C0_dn", "R_mX_in", "R_mY_in", "R_pX_in", "R_pY_in"]),
    twist: makePilot("twist", ["P01_C0_Z", "P08_R225", "P09_R315", "P06_R45", "P07_R135"],
        ["Toward 45°", "Toward 135°", "Toward 225°", "Toward 315°"]),
};

function makePilot(kit, ids, names = CHECK_STEPS.slice(2).map(step => step.name)) {
    return [CHECK_STEPS[0], ...ids.map((id, i) => {
        const point = SPIDER_POINTS[kit].find(station => station.id === id);
        return { name: i === 0 ? CHECK_STEPS[1].name : names[i - 1], instruction: `${point.name}. ${point.instruction}`,
            point, direction: point.direction.slice(0, 2) };
    })];
}

const ORDERS = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
const SIGN_COMBINATIONS = Array.from({ length: 8 }, (_, mask) => [0, 1, 2].map(bit => mask & (1 << bit) ? -1 : 1));
const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
const unit = values => {
    const norm = Math.hypot(...values);
    return norm > 0 ? values.map(value => value / norm) : values;
};
const angle = cosine => Math.acos(Math.max(-1, Math.min(1, cosine))) * 180 / Math.PI;
const axisDifference = (a, b) => unit(a.map((value, i) => value - b[i]));

export function checkWiring(captures, currentSigns, model, steps = CHECK_STEPS) {
    const tare = captures[0];
    const differences = captures.slice(1).map(capture => capture.mean.map((value, i) => value - tare.mean[i]));
    const noise = captures.slice(1).map(capture => capture.sd.map((value, i) => Math.hypot(value, tare.sd[i])));
    const vertical = differences[0].slice(0, 3);
    const minVerticalResponse = Math.max(10, .1 * Math.max(...vertical.map(Math.abs)));
    const upperSigns = vertical.map((value, i) => Math.abs(value) > Math.max(minVerticalResponse, 6 * noise[0][i]) ?
        -Math.sign(value) : null);
    const horizontal = differences.slice(1).map(delta => delta.slice(3));
    const horizontalNoise = noise.slice(1).map(row => row.slice(3));
    const weakLoads = horizontal.map((row, i) => Math.hypot(...row) <= Math.max(10, 6 * Math.hypot(...horizontalNoise[i])));
    const maxHorizontal = Math.max(...horizontal.flat().map(Math.abs));
    const weakLower = [0, 1, 2].map(i => horizontal.every((row, j) =>
        Math.abs(row[i]) <= Math.max(10, .1 * maxHorizontal, 6 * horizontalNoise[j][i])));
    const matrix = geometryMatrix(model);
    const rows = [matrix[3].slice(3), matrix[4].slice(3), matrix[2].slice(3).map(value => value / .060)];
    const targets = steps.slice(2).map(step => [...step.direction, 0]);

    function compare(order, signs) {
        const estimates = horizontal.map(sample => {
            const corrected = order.map((input, i) => signs[i] * sample[input]);
            return rows.map(row => dot(row, corrected));
        });
        const errors = estimates.map((estimate, i) => angle(dot(unit(estimate), targets[i])));
        const plane = estimates.map(estimate => unit(estimate.slice(0, 2)));
        const x = axisDifference(plane[0], plane[2]);
        const y = axisDifference(plane[1], plane[3]);
        const separation = Math.hypot(...x) && Math.hypot(...y) ? angle(dot(x, y)) : null;
        return { order, signs, errors, separation, rmsError: Math.hypot(...errors) / Math.sqrt(errors.length) };
    }

    const current = compare(ORDERS[0], currentSigns.slice(3));
    const candidates = ORDERS.flatMap(order => SIGN_COMBINATIONS.map(signs => compare(order, signs)));
    candidates.sort((a, b) => a.rmsError - b.rmsError);
    const [best, alternative] = candidates;
    const lowerClear = !weakLower.some(Boolean) && !weakLoads.some(Boolean) &&
        Math.max(...best.errors) <= 25 && alternative.rmsError - best.rmsError >= 10;
    return { upperSigns, weakLower, weakLoads, current, best: lowerClear ? best : null };
}

export function firmwarePolaritySuggestion(currentMask, { upperSigns, best }) {
    if (!best || upperSigns.includes(null) || best.order.some((input, i) => input !== i)) return null;
    return [...upperSigns, ...best.signs].reduce((mask, sign, i) => sign < 0 ? mask ^ (1 << i) : mask, currentMask);
}
