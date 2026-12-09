import { RAW_HEADER } from "./acquisition.mjs";
import { AXES } from "./calibration.mjs";
import { mostCommonLCDIssue } from "./sf50.mjs";

const CARDINALS = [["pX", "+X"], ["pY", "+Y"], ["mX", "−X"], ["mY", "−Y"]];
const rotate = ([x, y, z], turns) => [[x, y, z], [-y, x, z], [-x, -y, z], [y, -x, z]][turns];
const down = [0, 0, -1];
const up = [0, 0, 1];
const point = (id, number, name, instruction, position, direction, role = "fit") => ({
    id, name: `${number} · ${name}`, instruction, position, direction, role,
});
const cardinalPoints = (makePoint) => CARDINALS.map(([id, axis], i) => makePoint(id, axis, i));
const diagonalPoints = (makePoint) => [45, 135, 225, 315].map((degrees, i) => makePoint(degrees, i));

// Stations from the calibration kit CSVs. Positions are in mm from the flange datum.
export const SPIDER_POINTS = {
    string: [
        point("C0_up", 0, "Center +Z up",
            "Thread braided cord from underneath through center bore 0 (stopper knot or M3 washer below). Pull straight UP (+Z) over 2–3 s until the trigger snaps.",
            [0, 0, 12], up),
        ...cardinalPoints((id, axis, i) => point(`Z_${id}_up`, i + 1, `${axis} top +Z up`,
            `Thread cord from underneath through the top bore on arm ${i + 1} (${axis}) with a knot/washer below. Pull straight UP (+Z) over 2–3 s until snap.`,
            rotate([80, 0, 12], i), up)),
        ...cardinalPoints((id, axis, i) => point(`R_${id}_out`, i + 1, `${axis} radial out`,
            `Thread cord outward through the radial tip bore on arm ${i + 1} (${axis}) (knot/washer inside ring; or wrap arm tip on regular Dimple Spider). Sight 250 mm cord straight along ${axis} and pull over 2–3 s until snap.`,
            rotate([88, 0, 6], i), rotate([1, 0, 0], i))),
        ...cardinalPoints((id, axis, i) => ["ccw", "cw"].map((sense, j) => {
            const exitSide = CARDINALS[(i + (j ? 3 : 1)) % 4][1];
            const backSide = CARDINALS[(i + (j ? 1 : 3)) % 4][1];
            const sign = j ? -1 : 1;
            return point(`T_${id}_${sense}`, i + 1, `${axis} pull toward ${exitSide} (${sense.toUpperCase()})`,
                `Thread cord across the side-to-side bore on arm ${i + 1} (${axis}) from the ${backSide} face out the ${exitSide} face (knot/washer on ${backSide} face). Sight 250 mm cord toward ${exitSide} and pull over 2–3 s until snap.`,
                rotate([80, 10 * sign, 6], i), rotate([0, sign, 0], i));
        })).flat(),
        ...diagonalPoints((degrees, i) => point(`V_Q${i + 1}_up`, i + 5, `${degrees}° ring +Z up`,
            `Thread cord from underneath through diagonal bore ${i + 5} (${degrees}°, knot/washer below). Pull straight UP (+Z) over 2–3 s until snap.`,
            rotate([47.376, 47.376, 12], i), up, "check")),
        ...diagonalPoints((degrees, i) => point(`V_Q${i + 1}_out`, i + 5, `${degrees}° ring radial out`,
            `Thread cord outward through diagonal radial bore ${i + 5} (${degrees}°, knot/washer inside ring). Sight 250 mm cord straight outward at ${degrees}° and pull over 2–3 s until snap.`,
            rotate([62.225, 62.225, 6], i), rotate([1 / Math.sqrt(2), 1 / Math.sqrt(2), 0], i), "check")),
    ],
    dimple: [
        point("C0_dn", 0, "Center top", "Fit the center guide. Seat the probe in the center top dimple and push straight down.", [0, 0, 12], down),
        ...cardinalPoints((id, axis, i) => point(`Z_${id}_dn`, i + 1, `${axis} top`,
            `Fit the top guide on the ${axis} arm. Seat the probe in the top dimple and push straight down.`, rotate([80, 0, 12], i), down)),
        ...cardinalPoints((id, axis, i) => point(`R_${id}_in`, i + 1, `${axis} radial`,
            `Fit the radial guide on the ${axis} arm end. Push the end-face dimple straight toward the hub.`, rotate([88, 0, 6], i), rotate([-1, 0, 0], i))),
        ...cardinalPoints((id, axis, i) => ["ccw", "cw"].map((sense, j) => {
            const side = CARDINALS[(i + (j ? 1 : 3)) % 4][1];
            const sign = j ? -1 : 1;
            return point(`T_${id}_${sense}`, i + 1, `${axis} side facing ${side}`,
                `Fit the tangential guide on the ${side} face of the ${axis} arm. Push straight into the side dimple.`,
                rotate([80, -10 * sign, 6], i), rotate([0, sign, 0], i));
        })).flat(),
        ...diagonalPoints((degrees, i) => point(`V_Q${i + 1}_dn`, i + 5, `${degrees}° ring top`,
            "Seat the probe in the diagonal ring's top dimple and push straight down.", rotate([47.376, 47.376, 12], i), down, "check")),
        ...diagonalPoints((degrees, i) => point(`V_Q${i + 1}_in`, i + 5, `${degrees}° ring radial`,
            "Seat the probe in the diagonal ring's outer dimple and push straight toward the hub.",
            rotate([62.225, 62.225, 6], i), rotate([-1 / Math.sqrt(2), -1 / Math.sqrt(2), 0], i), "check")),
    ],
    twist: [
        point("P01_C0_Z", 1, "Center top", "Thread the gauge into port 1 and push down along the shaft.", [0, 0, 14], down),
        ...cardinalPoints((id, axis, i) => point(`P0${i + 2}_Z${id}`, i + 2, `${axis} top`,
            `Thread the gauge into port ${i + 2} and push down along the shaft.`, rotate([72, 0, 32], i), down)),
        ...diagonalPoints((degrees, i) => point(`P0${i + 6}_R${degrees}`, i + 6, `${degrees}° radial`,
            `Thread the gauge into port ${i + 6} and push along the shaft toward the hub.`,
            rotate([52.326, 52.326, 23.8], i), rotate([-1 / Math.sqrt(2), -1 / Math.sqrt(2), 0], i))),
        ...cardinalPoints((id, axis, i) => point(`P${i + 10}_T${id}`, i + 10, `${axis} tangential`,
            `Thread the gauge into port ${i + 10} and push along the shaft. Keep the handle square to the port.`,
            rotate([101, 12, 23.8], i), rotate([0, -1, 0], i))),
    ],
};

export function spiderWrench({ position: [x, y, z], direction }, force) {
    const [fx, fy, fz] = direction.map(component => component * force);
    return [(y * fz - z * fy) / 1000, (z * fx - x * fz) / 1000, (x * fy - y * fx) / 1000, fx, fy, fz];
}

export function spiderLoadPoint(point, mode, kit = "dimple") {
    if (kit === "string") return point; // String-Pull stations are already defined in pull direction!
    if (mode !== "pull" && mode !== "trigger") return point;
    return {
        ...point,
        direction: point.direction.map(component => component === 0 ? 0 : -component),
        instruction: mode === "trigger"
            ? "Attach the braided cord on this station’s load line and pull smoothly along the arrow over 2–3 s until the trigger snaps."
            : "Apply tension along the indicated direction on this station’s load line.",
    };
}

export const SPIDER_DRAIN_MS = 300;
export function recordSpiderCapture(readings, frames, start, end, zero) {
    const duringHold = ({ timeMs }) => timeMs >= start && timeMs < end;
    const optical = readings.filter(duringHold).sort((a, b) => a.timeMs - b.timeMs);
    const camera = optical.filter(reading => reading.force !== null);
    const skippedCamera = optical.filter(reading => reading.force === null);
    const received = frames.filter(({ receivedMs }) => receivedMs >= start - 1000 && receivedMs <= end + SPIDER_DRAIN_MS);
    // Keep sample spacing through USB batches. Use the least delayed receipt
    // near the recording to put the ESP32 times on the browser clock.
    const offsetMs = received.reduce((earliest, frame) => Math.min(earliest, frame.receivedMs - frame.timeUs / 1000), Infinity);
    const bridge = received.map(frame => ({ frame, timeMs: frame.timeUs / 1000 + offsetMs })).filter(duringHold);
    const diagnose = {
        lcdFrames: optical.length, decodedFrames: camera.length, bridgeFrames: bridge.length,
        bridgeReceipts: received.filter(frame => duringHold({ timeMs: frame.receivedMs })).length,
        lcdIssue: mostCommonLCDIssue(optical) || null,
        confirmedPushes: camera.filter(reading => reading.direction === "push").length,
        confirmedPulls: camera.filter(reading => reading.direction === "pull" && reading.force > 0).length,
        unclearUnderLoad: camera.filter(reading => reading.direction === "unclear" && reading.force > 0).length,
        bridgeGaps: bridge.slice(1).filter(({ frame }) => frame.breakBefore).length,
    };
    return { start, camera, skippedCamera, bridge, diagnose, zero, points: [], reference: null };
}

export function spiderCaptureCSV({ kit, point, start, camera, skippedCamera = [], bridge, reference, zero, mode = "push", diagnose }) {
    const axes = AXES.map(axis => `${axis.name}_${axis.unit === "N" ? "N" : "Nm"}`);
    const header = ["stream", "spider", "station", "sample_ms_from_hold_start", "camera_clock",
        "reference_N", "reference_min_N", "reference_max_N", "usb_received_ms_from_hold_start", ...RAW_HEADER, ...axes,
        "estimated_reference_N", "estimated_reference_min_N", "estimated_reference_max_N", "lcd_delay_estimate_ms",
        "camera_push_detected", "camera_direction", "camera_issue", "lcd_delay_min_ms", "lcd_delay_max_ms",
        "timing_force_error_N", "alignment_issue", "load_mode", "usb_at_start", "usb_at_end", "usb_received_frames"];
    const relativeMs = timeMs => (timeMs - start).toFixed(3);
    const blankUSB = RAW_HEADER.map(() => "");
    const blankWrench = axes.map(() => "");
    const delayMs = reference?.lcdDelayMs ?? "";
    const rows = [
        ...(zero ? [{
            timeMs: -Infinity,
            fields: ["calibration_zero", kit, point.id, "", "", "", "", "", "", "", "", "", ...zero,
                ...blankWrench, "", "", "", delayMs, "", "", ""],
        }] : []),
        ...camera.map(reading => ({
            timeMs: reading.timeMs,
            fields: ["camera", kit, point.id, relativeMs(reading.timeMs), reading.clock,
                reading.force, reading.minForce ?? reading.force, reading.maxForce ?? reading.force, "",
                ...blankUSB, ...spiderWrench(point, reading.force), "", "", "", delayMs,
                reading.pushing ? 1 : 0, reading.direction ?? "", ""],
        })),
        ...skippedCamera.map(reading => ({
            timeMs: reading.timeMs,
            fields: ["camera_rejected", kit, point.id, relativeMs(reading.timeMs), reading.clock,
                "", "", "", "", ...blankUSB, ...blankWrench, "", "", "", delayMs, "", "", reading.issue ?? ""],
        })),
        ...bridge.map(({ frame, timeMs, estimatedForce }) => ({
            timeMs,
            fields: ["bridge", kit, point.id, relativeMs(timeMs), "", "", "", "", relativeMs(frame.receivedMs),
                frame.seq, frame.timeUs, frame.readUs, ...frame.counts, ...blankWrench,
                ...(estimatedForce ?? ["", "", ""]), delayMs, "", "", ""],
        })),
    ];
    rows.sort((a, b) => a.timeMs - b.timeMs);
    const alignment = [reference?.minLcdDelayMs, reference?.maxLcdDelayMs,
        reference?.timingForceErrorN?.toFixed(3), reference?.alignmentIssue,
        mode, diagnose?.usbAtStart, diagnose?.usbAtEnd, diagnose?.bridgeReceipts];
    return [header.join(","), ...rows.map(row => [...row.fields, ...alignment].join(",")), ""].join("\n");
}
