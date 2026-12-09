export const AXES = [
    { name: "Mx", unit: "N·m" }, { name: "My", unit: "N·m" }, { name: "Mz", unit: "N·m" },
    { name: "Fx", unit: "N" }, { name: "Fy", unit: "N" }, { name: "Fz", unit: "N" },
];

const SIZE = AXES.length;

export function isVector(vector) {
    return Array.isArray(vector) && vector.length === SIZE && vector.every(Number.isFinite);
}

export function emptyCalibration() {
    return { zero: null, trials: [] };
}

export function summarizeCounts(samples) {
    const mean = Array(SIZE).fill(0);
    const squared = Array(SIZE).fill(0);
    for (const [index, counts] of samples.entries()) {
        for (let channel = 0; channel < SIZE; channel++) {
            const residual = counts[channel] - mean[channel];
            mean[channel] += residual / (index + 1);
            squared[channel] += residual * (counts[channel] - mean[channel]);
        }
    }
    return {
        mean, sd: squared.map(total => Math.sqrt(Math.max(0, total / samples.length))),
        samples: samples.length,
    };
}

export function deadweight(mass, positionMm, axis, sign) {
    const [x, y, z] = positionMm.map(value => value / 1000);
    const force = [0, 0, 0];
    force[axis] = sign * mass * 9.80665;
    const [fx, fy, fz] = force;
    return [y * fz - z * fy, z * fx - x * fz, x * fy - y * fx, fx, fy, fz];
}

function dot(a, b) {
    return a.reduce((total, x, i) => total + x * b[i], 0);
}

function columns(matrix) {
    return Array.from({ length: SIZE }, (_, index) => matrix.map(row => row[index]));
}

// Orthogonalize the columns directly. This avoids squaring the condition number with XᵀX.
function jacobi(matrix) {
    const work = columns(matrix);
    const rotation = columns(AXES.map((_, i) => AXES.map((_, j) => Number(i === j))));
    for (let sweep = 0; sweep < 60; sweep++) {
        let changed = false;
        for (let p = 0; p < SIZE - 1; p++) {
            for (let q = p + 1; q < SIZE; q++) {
                const a = dot(work[p], work[p]);
                const b = dot(work[q], work[q]);
                const cross = dot(work[p], work[q]);
                if (Math.abs(cross) <= 1e-13 * Math.sqrt(a * b)) continue;
                const tau = (b - a) / (2 * cross);
                const tangent = (tau < 0 ? -1 : 1) / (Math.abs(tau) + Math.hypot(1, tau));
                const cosine = 1 / Math.hypot(1, tangent);
                const sine = tangent * cosine;
                for (const set of [work, rotation]) {
                    for (let i = 0; i < set[p].length; i++) {
                        const old = set[p][i];
                        set[p][i] = cosine * old - sine * set[q][i];
                        set[q][i] = sine * old + cosine * set[q][i];
                    }
                }
                changed = true;
            }
        }
        if (!changed) break;
    }
    const norms = work.map(col => Math.sqrt(dot(col, col)));
    const largest = Math.max(...norms);
    return {
        work, rotation, norms,
        rank: norms.filter(norm => norm > largest * 1e-8).length,
        condition: largest / Math.min(...norms),
    };
}

function normalize(matrix) {
    const scales = columns(matrix).map(col => Math.sqrt(dot(col, col) / matrix.length) || 1);
    return { scales, matrix: matrix.map(row => row.map((value, i) => value / scales[i])) };
}

export function applyCalibration(counts, tare, matrix) {
    const delta = counts.map((value, i) => value - tare[i]);
    return matrix.map(row => dot(row, delta));
}

function errors(trials, zero, matrix) {
    if (trials.length === 0) return null;
    const residuals = trials.map(trial =>
        applyCalibration(trial.capture.mean, zero, matrix).map((value, i) => value - trial.wrench[i]),
    );
    return columns(residuals).map(col => Math.sqrt(dot(col, col) / col.length));
}

export function fitCalibration(calibration) {
    const { zero, trials } = calibration;
    const training = trials.filter(trial => trial.role === "fit");
    const validation = trials.filter(trial => trial.role === "check");
    if (!zero) throw new Error("Capture an unloaded calibration zero first.");
    if (training.length < SIZE) throw new Error("Capture at least six independent fit loads.");

    const applied = training.map(trial => trial.wrench);
    const loadRank = jacobi(normalize(applied).matrix).rank;
    if (loadRank < SIZE) throw new Error(`Applied loads span ${loadRank} of 6 axes. Add independent loads.`);

    const delta = training.map(trial => trial.capture.mean.map((value, i) => value - zero.mean[i]));
    const { scales, matrix: normalized } = normalize(delta);
    const { work, rotation, norms, rank, condition } = jacobi(normalized);
    if (rank < SIZE) throw new Error(`Bridge readings span ${rank} of 6 directions. Check the wiring and load cases.`);

    // Fit each wrench component in SI units and convert columns back to counts.
    const matrix = columns(applied).map(target => {
        const projections = work.map((col, i) => dot(col, target) / (norms[i] ** 2));
        return scales.map((scale, j) => projections.reduce((sum, p, i) => sum + rotation[i][j] * p, 0) / scale);
    });
    if (!matrix.every(isVector)) throw new Error("The calibration exceeds numerical range. Check the load values.");
    return { matrix, condition, training: training.length, validation: validation.length,
        fitRms: errors(training, zero.mean, matrix), checkRms: errors(validation, zero.mean, matrix) };
}
