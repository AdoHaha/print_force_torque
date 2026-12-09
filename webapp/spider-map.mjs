import { SPIDER_POINTS } from "./spider.mjs";

const SVG = "http://www.w3.org/2000/svg";

function shape(type, attributes, text) {
    const child = document.createElementNS(SVG, type);
    for (const [name, value] of Object.entries(attributes)) child.setAttribute(name, value);
    if (text) child.textContent = text;
    return child;
}

export function renderSpiderMap(container, kit, selected, mode = "push", capturedIds = null) {
    const svg = shape("svg", { viewBox: "-136 -136 272 272", role: "img",
        "aria-label": `Spider top view. ${selected ? selected.name + ". " + selected.instruction : "Unloaded."}` });
    const arm = (angle, length) => shape("rect", {
        x: 0, y: -10, width: length, height: 20, rx: 4, transform: `rotate(${angle})`, class: "spider-arm",
    });
    for (const angle of [0, 90, 180, 270]) svg.append(arm(angle, kit === "twist" ? 102 : 88));
    if (kit === "twist") {
        for (const angle of [45, 135, 225, 315]) svg.append(arm(angle, 74));
    } else {
        svg.append(shape("circle", { r: 67, class: "spider-ring" }));
    }
    svg.append(shape("circle", { r: 14, class: "spider-arm" }));

    const labelled = new Set();
    for (const point of SPIDER_POINTS[kit]) {
        const [x, y] = point.position;
        const done = capturedIds?.has(point.id);
        svg.append(shape("circle", { cx: x, cy: -y, r: done ? 3.2 : 2.4, class: done ? "spider-station done" : "spider-station" }));
        const number = point.name.split(" · ")[0];
        if (labelled.has(number)) continue;
        labelled.add(number);
        const length = Math.hypot(x, y);
        const offset = length ? (kit !== "twist" && x && y ? 30 : 19) / length : 0;
        const tangent = length ? 10 / length : 0;
        svg.append(shape("text", { x: x * (1 + offset) + y * tangent,
            y: -y * (1 + offset) + x * tangent + (length ? 0 : 17),
            class: "spider-label" }, number));
    }

    svg.append(
        shape("path", { d: "M 90 -87 H 112 M 108 -91 L 112 -87 108 -83 M 90 -87 V -109 M 86 -105 L 90 -109 94 -105",
            class: "spider-compass" }),
        shape("text", { x: 110, y: -77, class: "spider-axis" }, "+X"),
        shape("text", { x: 90, y: -118, class: "spider-axis" }, "+Y"),
    );
    if (selected) {
        const [x, y] = selected.position;
        const [ux, uy, uz] = selected.direction;
        const isPull = mode === "pull" || mode === "trigger" || kit === "string";
        svg.append(shape("circle", { cx: x, cy: -y, r: 9, class: "spider-halo" }),
            shape("circle", { cx: x, cy: -y, r: 4, class: "spider-active" }));
        if (ux || uy) {
            const arrow = shape("path", {
                d: isPull ? "M 8 0 H 29 M 23 -5 L 29 0 23 5" : "M -27 0 H -8 M -14 -5 L -8 0 -14 5",
                class: "spider-arrow",
                transform: `translate(${x} ${-y}) rotate(${Math.atan2(-uy, ux) * 180 / Math.PI})` });
            svg.append(arrow);
        } else {
            svg.append(shape("circle", { cx: x, cy: -y, r: 12, class: "spider-target" }));
            if (uz > 0) {
                svg.append(shape("text", { x: x + 19, y: -y - 10, class: "spider-axis" }, "↑ +Z"));
            } else if (uz < 0) {
                svg.append(shape("text", { x: x + 19, y: -y - 10, class: "spider-axis" }, "↓ −Z"));
            }
        }
    }
    container.replaceChildren(svg);
}
