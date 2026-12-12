export const CHANNELS = [
    { name: "T1_1", gpio: 14, color: "#47d7bc" },
    { name: "T1_2", gpio: 27, color: "#6ca9ff" },
    { name: "T1_3", gpio: 26, color: "#ba9bff" },
    { name: "T2_1", gpio: 25, color: "#f6ba65" },
    { name: "T2_2", gpio: 32, color: "#f98a9f" },
    { name: "T2_3", gpio: 34, color: "#c5e486" },
];

export const RAW_HEADER = ["seq", "t_us", "read_us", ...CHANNELS.map(channel => channel.name)];
export const BAUD = 460800;

export function saturated(count) {
    return count === -8388608 || count === 8388607;
}

export function parseLine(line) {
    const text = line.trim();
    if (text === RAW_HEADER.join(",")) return { type: "header" };
    const polarity = text.match(/^# bridge_polarity=0x([0-3][0-9a-f])$/i);
    if (polarity) return { type: "polarity", mask: Number.parseInt(polarity[1], 16) };
    const fault = text.match(/^# t_us=([0-9]+),(ready_timeout|protocol_error),DOUT_(?:high|low)_gpio_mask=0x([0-9a-f]+)$/i);
    if (fault) {
        const timeUs = Number(fault[1]);
        if (!Number.isSafeInteger(timeUs)) return null;
        const mask = BigInt("0x" + fault[3]);
        const affected = CHANNELS.filter(channel => mask & (1n << BigInt(channel.gpio)));
        return { type: "fault", reason: fault[2], affected, mask: fault[3], timeUs };
    }

    const fields = text.split(",");
    if (fields.length !== RAW_HEADER.length || !fields.every(field => /^-?[0-9]+$/.test(field))) return null;
    const [seq, timeUs, readUs, ...counts] = fields.map(Number);
    if (seq < 0 || seq > 0xffffffff || timeUs < 0 || readUs < 0 ||
        !Number.isSafeInteger(timeUs) || !Number.isSafeInteger(readUs) ||
        !counts.every(value => value >= -8388608 && value <= 8388607)) return null;
    return { type: "frame", seq, timeUs, readUs, counts };
}

export async function requestUSB() {
    if (!navigator.serial) throw new Error("Open this local page in desktop Chrome or Edge to use Web Serial.");
    const port = await navigator.serial.requestPort({ filters: [{ usbVendorId: 0x10c4, usbProductId: 0xea60 }] });
    await port.open({ baudRate: BAUD, dataBits: 8, stopBits: 1, parity: "none", flowControl: "none" });
    return port;
}

export async function queryPolarity(port) {
    if (!port?.writable) return;
    const writer = port.writable.getWriter();
    try {
        await writer.write(new Uint8Array([0x3f])); // '?'
    } finally {
        writer.releaseLock();
    }
}

// The dashboard only consumes lines. A future Bluetooth transport can emit the same protocol.
export function readUSB(port, onLine, onEnd) {
    const reader = port.readable.getReader();
    const decoder = new TextDecoder();
    let closing = false;
    const finished = (async () => {
        let pending = "";
        let error = null;
        try {
            for (;;) {
                const { value, done } = await reader.read();
                if (done || closing) break;
                pending += decoder.decode(value, { stream: true });
                const lines = pending.split("\n");
                pending = lines.pop();
                for (const line of lines) onLine(line);
                if (pending.length > 1024) pending = "";
            }
        } catch (reason) {
            if (!closing) error = reason;
        } finally {
            reader.releaseLock();
            try { await port.close(); } catch { /* The adapter may already be unplugged. */ }
            onEnd(error, closing);
        }
    })();

    return {
        async close() {
            closing = true;
            try { await reader.cancel(); } catch { /* The read may already have ended. */ }
            await finished;
        },
    };
}
