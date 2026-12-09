import { DEFAULT_DIGIT_BOX, readSF50, validDigitBox } from "./sf50.mjs";

export function setupGaugeCamera(byId, { active, onReading, onStop, loadBox, saveBox, downloadFrame }) {
    const video = byId("gauge-video");
    const preview = byId("gauge-preview");
    const context = preview.getContext("2d", { willReadFrequently: true });
    const toggle = byId("gauge-toggle");
    const picker = byId("gauge-device");
    const overlay = byId("gauge-box");
    const status = byId("gauge-status");
    let stream = null;
    let opening = false;
    let deviceId = "";
    let box = DEFAULT_DIGIT_BOX;
    let drag = null;
    let callback;
    let lastProcessed = -Infinity;

    function setBox(rect) {
        const [left, top, right, bottom] = rect;
        overlay.style.left = `${100 * left}%`;
        overlay.style.top = `${100 * top}%`;
        overlay.style.width = `${100 * (right - left)}%`;
        overlay.style.height = `${100 * (bottom - top)}%`;
    }

    function render() {
        toggle.textContent = opening ? "Opening camera…" : stream ? "Stop camera" : "Start camera";
        toggle.disabled = opening;
        picker.disabled = opening;
        byId("gauge-viewfinder").hidden = !stream;
        byId("gauge-framing").hidden = !stream;
    }

    function stop(message = "Camera is off.") {
        if (callback !== undefined) video.cancelVideoFrameCallback(callback);
        callback = undefined;
        stream?.getTracks().forEach(track => track.stop());
        stream = null;
        video.srcObject = null;
        drag = null;
        lastProcessed = -Infinity;
        status.textContent = message;
        onStop();
        render();
    }

    function videoFrame(now, metadata) {
        if (!stream) return;
        callback = video.requestVideoFrameCallback(videoFrame);
        // Process a full 30 Hz webcam feed so skipping alternate frames
        // does not lock the reader to one phase of the gauge's LCD refresh.
        if (!active() || video.readyState < 2 || now - lastProcessed < 25) return;
        lastProcessed = now;
        const width = Math.min(video.videoWidth, 960);
        const height = Math.round(width * video.videoHeight / video.videoWidth);
        if (preview.width !== width || preview.height !== height) {
            preview.width = width;
            preview.height = height;
        }
        context.drawImage(video, 0, 0, width, height);
        const image = context.getImageData(0, 0, width, height);
        const timeMs = metadata.captureTime ?? metadata.presentationTime;
        const gauge = drag ? { force: null, pushing: false, direction: "unclear", issue: "framing" } : readSF50(image, box);
        onReading({ timeMs, clock: metadata.captureTime === undefined ? "presentation" : "capture",
            ...gauge });
    }

    async function start() {
        if (opening || stream) return;
        opening = true;
        render();
        try {
            if (!navigator.mediaDevices?.getUserMedia || !video.requestVideoFrameCallback) {
                throw new Error("Open the app on localhost in desktop Chrome or Edge for camera access.");
            }
            stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: {
                ...(picker.value ? { deviceId: { exact: picker.value } } : {}),
                width: { ideal: 1280 }, height: { ideal: 720 }, aspectRatio: { ideal: 16 / 9 },
            } });
            const track = stream.getVideoTracks()[0];
            track.addEventListener("ended", () => {
                if (stream?.getVideoTracks()[0] === track) stop("The camera disconnected. Start it again to resume.");
            });
            deviceId = track.getSettings().deviceId || "default";
            box = loadBox(deviceId);
            if (!validDigitBox(box)) box = DEFAULT_DIGIT_BOX;
            setBox(box);
            video.srcObject = stream;
            await video.play();
            if (!stream) return;
            callback = video.requestVideoFrameCallback(videoFrame);
            status.textContent = "Camera running. Check the decoded value against the display.";
            const devices = (await navigator.mediaDevices.enumerateDevices()).filter(device => device.kind === "videoinput");
            picker.replaceChildren(...devices.map((device, i) => new Option(device.label || `Camera ${i + 1}`, device.deviceId)));
            picker.value = deviceId;
            byId("gauge-device-label").hidden = devices.length < 2;
        } catch (error) {
            stop(`Camera unavailable. ${error.message}`);
        } finally {
            opening = false;
            render();
        }
    }

    function position(event) {
        const rect = preview.getBoundingClientRect();
        return [(event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height]
            .map(value => Math.min(1, Math.max(0, value)));
    }

    function dragBox(event) {
        const [x, y] = position(event);
        return [Math.min(drag.x, x), Math.min(drag.y, y), Math.max(drag.x, x), Math.max(drag.y, y)];
    }

    preview.onpointerdown = event => {
        if (event.button !== 0 || drag) return;
        const [x, y] = position(event);
        drag = { x, y, id: event.pointerId };
        preview.setPointerCapture(event.pointerId);
        onStop();
    };
    preview.onpointermove = event => { if (drag?.id === event.pointerId) setBox(dragBox(event)); };
    preview.onpointerup = event => {
        if (drag?.id !== event.pointerId) return;
        const selected = dragBox(event);
        drag = null;
        if (validDigitBox(selected)) {
            box = selected;
            saveBox(deviceId, box);
            status.textContent = "Digit box updated. Check that the unloaded display decodes as 0.00 N.";
        } else {
            status.textContent = "Box too small or too close to the left edge. Leave space for the tens digit.";
        }
        setBox(box);
    };
    preview.onlostpointercapture = () => { drag = null; setBox(box); };
    byId("gauge-reset-box").onclick = () => {
        box = DEFAULT_DIGIT_BOX;
        saveBox(deviceId, box);
        setBox(box);
        onStop();
        status.textContent = "Restored the framing for the webcam distancer.";
    };
    byId("gauge-export-frame").onclick = () => {
        if (stream) preview.toBlob(blob => { if (blob) downloadFrame(blob); }, "image/png");
    };
    picker.onchange = () => { stop(); void start(); };
    toggle.onclick = () => { if (stream) stop(); else void start(); };
    window.addEventListener("pagehide", () => stop());
}
