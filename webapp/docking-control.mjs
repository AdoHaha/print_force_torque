import { CHANNELS } from "./acquisition.mjs";
import { AXES, isVector } from "./calibration.mjs";

const sameOrder = (actual, expected) => Array.isArray(actual) && actual.length === expected.length &&
    expected.every((value, i) => value === actual[i]);
const clamp = (x, limit) => Math.max(-limit, Math.min(limit, x));

export const TRAVEL = [3.8, 3.8, 2.4];
export const HOME = { position: [-2.4, -1.6, -.65], orientation: [1, 0, 0, 0] };
export const POSITION_TOLERANCE = .40;
export const ANGLE_TOLERANCE = 12 * Math.PI / 180;
export const HOLD_SECONDS = .55;
export const TARE_SECONDS = .45;
export const STALE_MS = 250;

// All vectors use the calibration convention: moments first, then forces.
const DEADBAND = [.035, .035, .035, .30, .30, .30];
const FULL_SCALE = [.45, .45, .45, 7, 7, 7];
const FILTER_SECONDS = .075;
const SPEED = 2.5;
const ANGULAR_SPEED = 1.65;

export function decodeProfile(data) {
    const zero = data?.session?.zero?.mean;
    const matrix = data?.solution?.matrix;
    const mask = data?.firmwarePolarity ?? 0;
    if (data?.version !== 1 || data.source !== "hardware" ||
        !sameOrder(data.channels, CHANNELS.map(channel => channel.name)) ||
        !sameOrder(data.axes, AXES.map(axis => axis.name)) ||
        !sameOrder(data.units, AXES.map(axis => axis.unit)) ||
        !Number.isInteger(mask) || mask < 0 || mask > 0x3f) {
        throw new Error("Choose a TAL220 hardware calibration with the six firmware channels and SI axes.");
    }
    if (data.session?.fitted !== true || !isVector(zero) || !Array.isArray(matrix) ||
        matrix.length !== 6 || !matrix.every(isVector)) {
        throw new Error("Fit and export a complete six-axis calibration in the bench first.");
    }
    return { matrix, mask, zero };
}

export function wrenchCommand(wrench, sensitivity = 1, deadbandScale = 1) {
    return wrench.map((value, i) => {
        const deadband = DEADBAND[i] * deadbandScale;
        const span = FULL_SCALE[i] - DEADBAND[i];
        return clamp(Math.sign(value) * Math.max(Math.abs(value) - deadband, 0) * sensitivity / span, 1);
    });
}

export function filterWrench(previous, next, dt) {
    const blend = -Math.expm1(-dt / FILTER_SECONDS);
    return next.map((value, i) => previous[i] + blend * (value - previous[i]));
}

const dot = (a, b) => a.reduce((total, x, i) => total + x * b[i], 0);
const cross = ([x, y, z], [u, v, w]) => [y * w - z * v, z * u - x * w, x * v - y * u];

function multiply([w, x, y, z], [s, u, v, t]) {
    return [
        w * s - x * u - y * v - z * t,
        w * u + x * s + y * t - z * v,
        w * v - x * t + y * s + z * u,
        w * t + x * v - y * u + z * s,
    ];
}

function rotation(vector) {
    const angle = Math.hypot(...vector);
    const scale = angle > 0 ? Math.sin(angle / 2) / angle : .5;
    return [Math.cos(angle / 2), ...vector.map(x => x * scale)];
}

export function rotate([w, ...axis], vector) {
    const turn = cross(axis, vector).map(x => 2 * x);
    const correction = cross(axis, turn);
    return vector.map((value, i) => value + w * turn[i] + correction[i]);
}

function cappedVector(vector) {
    const norm = Math.max(1, Math.hypot(...vector));
    return vector.map(value => value / norm);
}

export function advancePose(pose, command, dt) {
    const angular = cappedVector(command.slice(0, 3));
    const linear = cappedVector(command.slice(3));
    const delta = rotation(angular.map(value => value * ANGULAR_SPEED * dt));
    // Left multiplication keeps the rotation axes fixed in the sensor/world frame.
    const orientation = multiply(delta, pose.orientation);
    const norm = Math.hypot(...orientation);
    return {
        orientation: orientation.map(value => value / norm),
        position: pose.position.map((value, i) => clamp(value + SPEED * linear[i] * dt, TRAVEL[i])),
    };
}

export function poseError(pose, target) {
    return {
        distance: Math.hypot(...pose.position.map((value, i) => value - target.position[i])),
        angle: 2 * Math.acos(Math.min(1, Math.abs(dot(pose.orientation, target.orientation)))),
    };
}

export const TARGETS = [
    { position: [1.65, 1.55, .50], orientation: rotation([0, 0, .90]) },
    { position: [-1.6, 2.35, 1.25], orientation: rotation([.70, -.55, .25]) },
    { position: [.50, -2.35, .15], orientation: rotation([-.9, .65, -.55]) },
    { position: [2.4, .45, 1.35], orientation: rotation([.55, .85, 1.25]) },
];
