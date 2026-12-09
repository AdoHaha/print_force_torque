import { rotate, TARGETS, TRAVEL } from "./docking-control.mjs";

// A low-poly shuttle with a +X nose, swept wings, and a raised dorsal fin.
const VERTICES = [
    [1, 0, -.07], [.18, -.23, -.15], [-.72, -.24, -.15], [-.72, .24, -.15], [.18, .23, -.15],
    [.23, 0, .28], [-.66, 0, .25], [-.39, -.78, -.13], [-.68, -.76, -.13],
    [-.39, .78, -.13], [-.68, .76, -.13], [-.58, 0, .56], [-.72, 0, .46],
];
const FACES = [
    [[0, 1, 2, 3, 4], "#285366"], [[0, 5, 6, 2, 1], "#4d91a5"],
    [[0, 4, 3, 6, 5], "#a3dde4"], [[2, 6, 3], "#37758b"],
    [[1, 7, 8, 2], "#66a8b7"], [[4, 3, 10, 9], "#77b8c5"],
    [[5, 6, 12, 11], "#e1a468"], [[0, 5, 4], "#eeb779"],
];
const EDGES = [...new Set(FACES.flatMap(([indices]) => indices.map((a, i) => {
    const b = indices[(i + 1) % indices.length];
    return [Math.min(a, b), Math.max(a, b)].join(",");
})))].map(pair => pair.split(",").map(Number));
const FLOOR = -TRAVEL[2];
export const DEFAULT_CAMERA = Object.freeze({ azimuth: Math.PI / 5, elevation: Math.PI / 6 });

export function drawDockingScene(canvas, pose, level, aligned, camera = DEFAULT_CAMERA) {
    const { width, height } = canvas.getBoundingClientRect();
    if (width === 0 || height === 0) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const pixelWidth = Math.round(width * dpr), pixelHeight = Math.round(height * dpr);
    if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
    if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const c = Math.cos(camera.azimuth), s = Math.sin(camera.azimuth);
    const ce = Math.cos(camera.elevation), se = Math.sin(camera.elevation);
    const [maxX, maxY, maxZ] = TRAVEL;
    const projectedHalfHeight = (Math.abs(s) * maxX + Math.abs(c) * maxY) * se + maxZ * ce;
    const scale = Math.min(width / 12.5, height / 9.75, height * .46 / projectedHalfHeight);
    function scenePoint([x, y, z]) {
        const depth = -s * x + c * y;
        return [c * x + s * y, -se * depth - ce * z, ce * depth - se * z];
    }
    function project(point) {
        const [x, y, z] = scenePoint(point);
        return [width / 2 + x * scale, height * .48 + y * scale, z];
    }
    function line(a, b, color, weight = 1) {
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.strokeStyle = color;
        ctx.lineWidth = weight;
        ctx.stroke();
    }
    function mesh(model) {
        return VERTICES.map(vertex => project(rotate(model.orientation, vertex).map((value, i) => value + model.position[i])));
    }
    function footprint(model, color) {
        const [x, y] = model.position;
        const center = project([x, y, FLOOR]);
        ctx.setLineDash([3, 5]);
        line(project(model.position), center, color);
        ctx.setLineDash([]);
        const radius = .24;
        line(project([x - radius, y, FLOOR]), project([x + radius, y, FLOOR]), color);
        line(project([x, y - radius, FLOOR]), project([x, y + radius, FLOOR]), color);
    }
    function ship(model) {
        const points = mesh(model);
        const faces = FACES.map(([indices, color]) => {
            const vertices = indices.map(i => points[i]);
            return { vertices, color, depth: vertices.reduce((sum, p) => sum + p[2], 0) / vertices.length };
        });
        faces.sort((a, b) => b.depth - a.depth);
        for (const { vertices, color } of faces) {
            ctx.beginPath();
            vertices.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
            ctx.closePath();
            ctx.fillStyle = color;
            ctx.fill();
            ctx.strokeStyle = "#132b37";
            ctx.lineWidth = 1;
            ctx.stroke();
        }
    }

    for (let i = -3; i <= 3; i++) {
        const color = i === 0 ? "#314b60" : "#1d3142";
        line(project([i, -maxY, FLOOR]), project([i, maxY, FLOOR]), color);
        line(project([-maxX, i, FLOOR]), project([maxX, i, FLOOR]), color);
    }
    const corners = [[-maxX, -maxY], [maxX, -maxY], [maxX, maxY], [-maxX, maxY]];
    corners.forEach((corner, i) =>
        line(project([...corner, FLOOR]), project([...corners[(i + 1) % 4], FLOOR]), "#3d576a"));

    const target = TARGETS[level];
    footprint(pose, "#69a3af99");
    if (target) footprint(target, "#dcb18199");
    ship(pose);
    if (target) {
        const points = mesh(target);
        const color = aligned ? "#82f6c3" : "#ffbc73";
        for (const [a, b] of EDGES) line(points[a], points[b], color, 1.65);
        const [x, y] = points[0];
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x, y, 3, 0, 2 * Math.PI);
        ctx.fill();
    }

    const origin = [width - 51, height - 33];
    const colors = ["#ffa09b", "#9ae4b7", "#96bdff"];
    ["X", "Y", "Z"].forEach((label, i) => {
        const [x, y] = scenePoint(colors.map((_, j) => i === j ? 25 : 0));
        line(origin, [origin[0] + x, origin[1] + y], colors[i], 1.5);
        ctx.fillStyle = colors[i];
        ctx.font = "11px monospace";
        ctx.textAlign = "center";
        ctx.fillText(label, origin[0] + 1.42 * x, origin[1] + 1.38 * y + 3);
    });
}
