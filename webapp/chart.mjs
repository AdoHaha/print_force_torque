function stepSize(range) {
    const target = range / 4;
    const decade = 10 ** Math.floor(Math.log10(target));
    const rounded = [1, 2, 2.5, 5, 10].find(value => value >= target / decade) ?? 10;
    return rounded * decade;
}

function tickText(value, step) {
    if (Math.abs(value) < step / 1000) value = 0;
    if (Math.abs(value) >= 1e5 || step < .001) return value.toExponential(1);
    return value.toLocaleString("en", { maximumFractionDigits: Math.max(0, 1 - Math.floor(Math.log10(step))) });
}

export function drawChart(canvas, samples, traces, seconds, emptyMessage) {
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const scale = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.round(width * scale), h = Math.round(height * scale);
    if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const left = 68, top = 14, right = width - 18, bottom = height - 33;
    const plotWidth = right - left, plotHeight = bottom - top;
    ctx.fillStyle = "#101824";
    ctx.fillRect(left, top, plotWidth, plotHeight);

    let low = Infinity, high = -Infinity;
    for (const { values } of samples) {
        for (const trace of traces) {
            const value = values[trace.index];
            low = Math.min(low, value);
            high = Math.max(high, value);
        }
    }
    const hasData = Number.isFinite(low) && Number.isFinite(high) && Number.isFinite(high - low);
    if (!hasData) [low, high] = [-1, 1];
    if (low === high) {
        const margin = Math.max(.001, Math.abs(low) * .02);
        low -= margin;
        high += margin;
    }
    const step = stepSize((high - low) * 1.1);
    low = Math.floor(low / step) * step;
    high = Math.ceil(high / step) * step;

    const yAt = value => bottom - (value - low) / (high - low) * plotHeight;
    ctx.font = "12px Consolas, monospace";
    ctx.lineWidth = 1;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 8 && low + step * i <= high + step * .01; i++) {
        const value = low + step * i, y = yAt(value);
        ctx.strokeStyle = Math.abs(value) < step / 1000 ? "#3a4d64" : "#26354a";
        ctx.beginPath();
        ctx.moveTo(left, y);
        ctx.lineTo(right, y);
        ctx.stroke();
        if (hasData) {
            ctx.fillStyle = "#a3b3c9";
            ctx.fillText(tickText(value, step), left - 9, y);
        }
    }
    const divisions = Math.min(seconds, width < 470 ? 4 : 5);
    ctx.textAlign = "center";
    for (let i = 0; i <= divisions; i++) {
        const x = left + i / divisions * plotWidth;
        ctx.strokeStyle = "#26354a";
        ctx.beginPath();
        ctx.moveTo(x, top);
        ctx.lineTo(x, bottom);
        ctx.stroke();
        ctx.fillStyle = "#a3b3c9";
        const ago = seconds * (1 - i / divisions);
        ctx.fillText(ago === 0 ? "0 s" : `−${Number(ago.toFixed(1))} s`, x, bottom + 17);
    }
    if (!hasData || samples.length < 2) {
        ctx.fillStyle = "#b0bfd0";
        ctx.font = "14px system-ui, sans-serif";
        ctx.fillText(emptyMessage, left + plotWidth / 2, top + plotHeight / 2, plotWidth - 12);
        return;
    }
    const end = samples.at(-1).timeUs;
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, plotWidth, plotHeight);
    ctx.clip();
    ctx.lineWidth = 1.45;
    ctx.lineJoin = "round";
    for (const trace of traces) {
        ctx.beginPath();
        ctx.strokeStyle = trace.color;
        for (const [i, sample] of samples.entries()) {
            const x = right + (sample.timeUs - end) / (seconds * 1e6) * plotWidth;
            const y = yAt(sample.values[trace.index]);
            if (i === 0 || sample.breakBefore) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        }
        ctx.stroke();
    }
    ctx.restore();
}
