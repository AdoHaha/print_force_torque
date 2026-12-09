import { saturated } from "./acquisition.mjs";
import { AXES, applyCalibration, summarizeCounts } from "./calibration.mjs";
import {
    ANGLE_TOLERANCE, HOLD_SECONDS, HOME, POSITION_TOLERANCE, STALE_MS, TARE_SECONDS, TARGETS,
    advancePose, decodeProfile, filterWrench, poseError, wrenchCommand,
} from "./docking-control.mjs";
import { DEFAULT_CAMERA, drawDockingScene } from "./docking-scene.mjs";

const KEYS = [
    ["KeyI", "KeyK"], ["KeyU", "KeyO"], ["KeyJ", "KeyL"],
    ["KeyA", "KeyD"], ["KeyS", "KeyW"], ["KeyQ", "KeyE"],
];
const CONTROL_KEYS = new Set(KEYS.flat());
const ZERO = Object.freeze(AXES.map(() => 0));
const maskText = mask => "0x" + mask.toString(16).padStart(2, "0").toUpperCase();
const CAMERA_DRAG_STEP = .009;
const CAMERA_KEY_STEP = Math.PI / 18;
const CAMERA_MAX_ELEVATION = 85 * Math.PI / 180;
const ORBIT_KEYS = new Map([
    ["ArrowLeft", [-1, 0]], ["ArrowRight", [1, 0]], ["ArrowDown", [0, -1]], ["ArrowUp", [0, 1]],
]);

export function setupDockingGame(root, readStream) {
    const field = name => root.querySelector(`#dock-${name}`);
    const canvas = field("canvas");
    const mode = field("mode");
    const tareButton = field("tare");
    const sensitivity = field("sensitivity");
    const deadband = field("deadband");
    const inputFile = field("file");
    const keys = new Set();
    let animation = null;
    let lastTime = null;
    let pose = HOME;
    let camera = DEFAULT_CAMERA;
    let cameraDrag = null;
    let level = 0;
    let dwell = 0;
    let playerSelectedMode = false;
    let bundled = null;
    let profile = null;
    let profileError = "";
    let profileRequest = 0;
    let requestedBundled = false;
    let streamFrames = null;
    let tare = null;
    let tareStarted = null;
    let tareError = "";
    let filtered = ZERO;

    const gauges = AXES.map(({ name, unit }) => {
        const row = document.createElement("div");
        row.className = "docking-axis";
        const label = document.createElement("span");
        label.textContent = name;
        const meter = document.createElement("div");
        meter.className = "docking-meter";
        meter.setAttribute("aria-hidden", "true");
        const fill = meter.appendChild(document.createElement("i"));
        row.append(label, meter, document.createElement("output"));
        field("axes").appendChild(row);
        const output = row.lastElementChild;
        output.setAttribute("aria-label", `${name} in ${unit}`);
        output.setAttribute("aria-live", "off");
        return { fill, output, unit };
    });

    function setText(element, text) {
        if (element.textContent !== text) element.textContent = text;
    }

    function clearTare() {
        tare = null;
        tareStarted = null;
        tareError = "";
        filtered = ZERO;
    }

    function setProfile(next) {
        profile = next;
        clearTare();
        setText(field("profile-name"), `${next.name} · ${maskText(next.mask)}`);
        field("use-default").hidden = !bundled || next === bundled;
    }

    async function loadBundled() {
        try {
            const response = await fetch(new URL("./docking-calibration.json", import.meta.url));
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            bundled = { ...decodeProfile(await response.json()), name: "3 Dec evening · pull-corrected" };
            if (!profile) setProfile(bundled);
            else field("use-default").hidden = false;
        } catch (error) {
            profileError = `Bundled calibration unavailable. ${error.message}`;
            if (!profile) {
                setText(field("profile-name"), "Choose a hardware calibration JSON.");
                setText(field("profile-status"), profileError);
            }
            field("use-default").hidden = true;
        }
    }

    field("use-geometry").onclick = () => {
        ++profileRequest;
        const stream = readStream();
        if (!stream.geometryProfile) {
            setText(field("profile-status"), "Set k from weight in Live view → Model forces first.");
            return;
        }
        setProfile(stream.geometryProfile);
        setText(field("profile-status"), "1-weight FEM model active. Click Tare sensor unloaded to zero.");
    };
    field("load-profile").onclick = () => inputFile.click();
    field("use-default").onclick = () => {
        ++profileRequest;
        if (bundled) setProfile(bundled);
        setText(field("profile-status"), "");
    };
    inputFile.onchange = async () => {
        const file = inputFile.files[0];
        inputFile.value = "";
        if (!file) return;
        const request = ++profileRequest;
        try {
            if (file.size > 2e6) throw new Error("The calibration file exceeds 2 MB.");
            const next = { ...decodeProfile(JSON.parse(await file.text())), name: file.name };
            if (request !== profileRequest) return;
            setProfile(next);
            setText(field("profile-status"), "Calibration loaded.");
        } catch (error) {
            if (request === profileRequest) setText(field("profile-status"), error.message);
        }
    };

    function syncStream() {
        const stream = readStream();
        if (stream.frames !== streamFrames) {
            streamFrames = stream.frames;
            clearTare();
        }
        if (!playerSelectedMode) mode.value = stream.connected ? "sensor" : "keyboard";
        return stream;
    }

    function sensorIssue(stream, now) {
        if (!stream.connected) return "Connect USB to use the sensor.";
        if (!stream.ready) return "Waiting for the USB stream.";
        if (!profile) return profileError || "Loading the hardware calibration.";
        if (profile.mask !== stream.mask) return `Calibration expects firmware mask ${maskText(profile.mask)}. USB reports ${maskText(stream.mask)}.`;
        const frame = stream.frames.at(-1);
        if (!frame || now - frame.receivedMs >= STALE_MS) return "USB samples stopped. Controls paused.";
        if (stream.faultAt >= frame.receivedMs) return "Sensor reported a fault. Waiting for the next sample.";
        if (frame.counts.some(saturated)) return "A bridge channel saturated. Release the sensor.";
        return "";
    }

    function collectTare(stream, now) {
        const samples = [];
        const frames = stream.frames;
        for (let i = frames.length - 1; i >= 0; i--) {
            const frame = frames[i];
            if (frame.receivedMs < tareStarted || frame.receivedMs <= stream.faultAt || frame.counts.some(saturated)) break;
            samples.push(frame);
            if (frame.breakBefore) break;
        }
        const span = (samples[0]?.timeUs - samples.at(-1)?.timeUs) / 1e6;
        if (samples.length >= 4 && span >= TARE_SECONDS) {
            tare = summarizeCounts(samples.map(frame => frame.counts)).mean;
            tareStarted = null;
            return "";
        }
        if (now - tareStarted > 1800) {
            tareStarted = null;
            tareError = "Tare interrupted. Release the sensor and try again.";
            return tareError;
        }
        return "Taring. Keep the sensor unloaded.";
    }

    tareButton.onclick = () => {
        const stream = syncStream();
        const now = performance.now();
        if (sensorIssue(stream, now)) return;
        tareError = "";
        filtered = ZERO;
        tareStarted = now;
    };
    mode.onchange = () => {
        playerSelectedMode = true;
        keys.clear();
        tareStarted = null;
        filtered = ZERO;
    };
    field("restart").onclick = () => {
        pose = HOME;
        level = 0;
        dwell = 0;
        keys.clear();
    };
    field("reset-camera").onclick = () => { camera = DEFAULT_CAMERA; };

    function orbit(dx, dy, step) {
        camera = {
            azimuth: (camera.azimuth - dx * step) % (2 * Math.PI),
            elevation: Math.max(0, Math.min(CAMERA_MAX_ELEVATION, camera.elevation + dy * step)),
        };
    }

    canvas.addEventListener("pointerdown", event => {
        if (event.button !== 0 || cameraDrag) return;
        canvas.setPointerCapture(event.pointerId);
        canvas.focus({ preventScroll: true });
        cameraDrag = { id: event.pointerId, x: event.clientX, y: event.clientY };
        canvas.dataset.dragging = "true";
    });
    canvas.addEventListener("pointermove", event => {
        if (cameraDrag?.id !== event.pointerId) return;
        orbit(event.clientX - cameraDrag.x, event.clientY - cameraDrag.y, CAMERA_DRAG_STEP);
        cameraDrag.x = event.clientX;
        cameraDrag.y = event.clientY;
    });
    function stopOrbit() {
        if (!cameraDrag) return;
        const { id } = cameraDrag;
        cameraDrag = null;
        delete canvas.dataset.dragging;
        if (canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id);
    }
    canvas.addEventListener("lostpointercapture", event => {
        if (cameraDrag?.id === event.pointerId) stopOrbit();
    });
    canvas.addEventListener("keydown", event => {
        const direction = ORBIT_KEYS.get(event.code);
        if (!direction || event.ctrlKey || event.metaKey || event.altKey) return;
        event.preventDefault();
        orbit(...direction, CAMERA_KEY_STEP);
    });

    function clearKeys() { keys.clear(); }
    window.addEventListener("blur", clearKeys);
    window.addEventListener("keydown", event => {
        if (root.hidden || mode.value !== "keyboard" || event.ctrlKey || event.metaKey || event.altKey ||
            event.target.matches("input, select, textarea, [contenteditable]") || !CONTROL_KEYS.has(event.code)) return;
        event.preventDefault();
        keys.add(event.code);
    });
    window.addEventListener("keyup", event => keys.delete(event.code));

    function readCommand(now, dt) {
        const stream = syncStream();
        const hardware = mode.value === "sensor";
        field("keys").hidden = hardware;
        field("sensor-controls").hidden = !hardware;
        if (!hardware) {
            setText(field("input-status"), "Keyboard ready.");
            const command = KEYS.map(([minus, plus]) => Number(keys.has(plus)) - Number(keys.has(minus)));
            return { command, wrench: null, active: true };
        }

        let status = sensorIssue(stream, now);
        tareButton.disabled = Boolean(status) || tareStarted !== null;
        if (status && tareStarted !== null) {
            tareStarted = null;
            tareError = "Tare interrupted. Release the sensor and try again.";
        } else if (tareStarted !== null) {
            status = collectTare(stream, now);
        }
        setText(field("input-status"), status || tareError ||
            (tare ? "Sensor ready · live tare." : "Sensor ready · saved zero."));
        if (status) {
            filtered = ZERO;
            return { command: ZERO, wrench: null, active: false };
        }

        const counts = stream.frames.at(-1).counts;
        const wrench = applyCalibration(counts, tare ?? profile.zero, profile.matrix);
        if (!wrench.every(Number.isFinite)) {
            filtered = ZERO;
            setText(field("input-status"), "Calibration produced a non-finite wrench. Load another fit.");
            return { command: ZERO, wrench: null, active: false };
        }
        filtered = filterWrench(filtered, wrench, dt);
        return { command: wrenchCommand(filtered, +sensitivity.value, +deadband.value), wrench: filtered, active: true };
    }

    function tick(now) {
        const dt = lastTime === null ? 0 : Math.min(.05, (now - lastTime) / 1000);
        lastTime = now;
        const { command, wrench, active } = readCommand(now, dt);
        gauges.forEach(({ fill, output, unit }, i) => {
            fill.style.left = `${50 + Math.min(command[i], 0) * 50}%`;
            fill.style.width = `${Math.abs(command[i]) * 50}%`;
            setText(output, wrench ? `${wrench[i].toFixed(i < 3 ? 2 : 1)} ${unit}` : "—");
        });
        setText(field("sensitivity-value"), `${(+sensitivity.value).toFixed(1)}×`);
        setText(field("deadband-value"), `${(+deadband.value).toFixed(1)}×`);

        let aligned = false;
        if (level < TARGETS.length) {
            pose = advancePose(pose, command, dt);
            const { distance, angle } = poseError(pose, TARGETS[level]);
            aligned = active && distance <= POSITION_TOLERANCE && angle <= ANGLE_TOLERANCE;
            dwell = aligned ? dwell + dt : 0;
            setText(field("distance"), distance.toFixed(2));
            setText(field("angle"), `${Math.round(angle * 180 / Math.PI)}°`);
            if (dwell >= HOLD_SECONDS) {
                level++;
                dwell = 0;
                aligned = false;
            }
        }
        const complete = level >= TARGETS.length;
        setText(field("score"), `${level} / ${TARGETS.length}`);
        field("objective").dataset.aligned = String(aligned || complete);
        setText(field("objective"), complete ? "Course complete." :
            aligned ? `Hold alignment · ${Math.min(99, Math.floor(100 * dwell / HOLD_SECONDS))}%` : "Line up the shuttle with the outline.");
        if (complete) {
            setText(field("distance"), "—");
            setText(field("angle"), "—");
        }
        drawDockingScene(canvas, pose, level, aligned, camera);
        animation = requestAnimationFrame(tick);
    }

    return {
        show() {
            if (!requestedBundled) {
                requestedBundled = true;
                void loadBundled();
            }
            if (animation !== null) return;
            animation = requestAnimationFrame(tick);
        },
        hide() {
            if (animation !== null) cancelAnimationFrame(animation);
            animation = lastTime = null;
            dwell = 0;
            tareStarted = null;
            filtered = ZERO;
            keys.clear();
            stopOrbit();
        },
    };
}
