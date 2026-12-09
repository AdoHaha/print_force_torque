// Normalized to the tight box around 0.00 on the SF-50 LCD. The tens digit
// occupies the slot immediately to the left of the box.
export const DEFAULT_DIGIT_BOX = [430 / 1280, 296 / 720, 1052 / 1280, 1];

const DIGITS = ["abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg"];
const GLYPHS = [...DIGITS.map((pattern, digit) => ({ pattern, digit })), { pattern: "abcf", digit: 7 }];
const SEGMENT_NAMES = "abcdefg";
const SEGMENTS = [
    // Segment center and an unlit reference inside the same digit.
    [.52, .048, .50, .17], // a
    [.74, .255, .46, .255], // b
    [.65, .71, .39, .71], // c
    [.36, .945, .38, .82], // d
    [.14, .71, .39, .71], // e
    [.22, .255, .46, .255], // f
    [.43, .49, .43, .36], // g
];
const DOT_X = .868;
const DOT_Y = .947;

function matchingDigits(states, allowBlank = false) {
    const digits = GLYPHS.filter(({ pattern }) => states.every((on, i) =>
        on === null || Boolean(on) === pattern.includes(SEGMENT_NAMES[i]))).map(({ digit }) => digit);
    if (allowBlank && !states.includes(1)) digits.push(0);
    return [...new Set(digits)];
}

export function validDigitBox(box) {
    return Array.isArray(box) && box.length === 4 && box.every(x => Number.isFinite(x) && x >= 0 && x <= 1) &&
        box[2] - box[0] >= .08 && box[3] - box[1] >= .08 && box[0] >= (box[2] - box[0]) / 2.87;
}

export function readSF50(image, box = DEFAULT_DIGIT_BOX) {
    const unreadable = issue => ({ force: null, pushing: false, direction: "unclear", issue });
    if (!validDigitBox(box)) return unreadable("framing");
    const [left, top, right, bottom] = box;
    const pitch = (right - left) * image.width / 2.87;
    const height = (bottom - top) * image.height;
    if (pitch < 14 || height < 25) return unreadable("framing");
    const halfWidth = Math.max(1, Math.floor(pitch * .04));
    const halfHeight = Math.max(1, Math.floor(height * .016));

    function greenMean(x, y) {
        const cx = Math.round(left * image.width + x * pitch);
        const cy = Math.round(top * image.height + y * height);
        if (cx - halfWidth < 0 || cx + halfWidth >= image.width ||
            cy - halfHeight < 0 || cy + halfHeight >= image.height) return NaN;
        let sum = 0;
        let count = 0;
        for (let row = cy - halfHeight; row <= cy + halfHeight; row++) {
            for (let col = cx - halfWidth; col <= cx + halfWidth; col++) {
                sum += image.data[4 * (row * image.width + col) + 1];
                count++;
            }
        }
        return sum / count;
    }

    // The decimal dot is a fixed landmark. Try the normal framing first and
    // search a wider neighborhood if the gauge shifted when it was moved.
    function findDot(reachX, minY, maxY) {
        const candidates = [];
        for (let dy = minY; dy <= maxY; dy += .008) {
            for (let ix = -reachX; ix <= reachX; ix++) {
                const dx = ix * .04;
                const x = DOT_X + dx;
                const y = DOT_Y + dy;
                const background = Math.min(greenMean(x - .13, y), greenMean(x + .13, y), greenMean(x, y - .12));
                const signal = background - greenMean(x, y);
                if (signal > 16) candidates.push({ dx, dy, signal });
            }
        }
        const peak = Math.max(...candidates.map(candidate => candidate.signal));
        if (peak < 24) return null;
        const core = candidates.filter(candidate => candidate.signal > .85 * peak);
        const dx = core.reduce((sum, candidate) => sum + candidate.dx, 0) / core.length;
        const dy = core.reduce((sum, candidate) => sum + candidate.dy, 0) / core.length;
        return { dx, dy, peak };
    }

    function decode(dot) {
        if (!dot) return unreadable("decimal");
        const { dx, dy, peak } = dot;
        const contrast = (slot, [x, y, refX, refY]) =>
            greenMean(slot + refX + dx, refY + dy) - greenMean(slot + x + dx, y + dy);
        const slots = [-1, 0, 1, 2].map(slot => SEGMENTS.map(segment => contrast(slot, segment)));
        // An SF-50 reading lights at least six segments across the three rightmost digits.
        const strongest = slots.slice(1).flat().sort((a, b) => b - a);
        const litContrast = strongest[4];
        if (!(litContrast >= 24)) return unreadable("contrast");
        const state = signal => signal <= .27 * litContrast && signal >= -.45 * litContrast ? 0 :
            signal >= .46 * litContrast ? 1 : null;
        if (state(peak) !== 1) return unreadable("decimal");
        const segmentStates = slots.map(slot => slot.map(state));
        const prefix = segmentStates.slice(0, 3).map((states, i) => matchingDigits(states, i === 0));
        if (prefix.some(digits => !digits.length)) return unreadable("prefix-pattern");
        if (prefix.some(digits => digits.length !== 1)) return unreadable("prefix");
        // At hundredths only, the known prefix bounds a partially read digit.
        const hundredthStates = segmentStates[3];
        let last = matchingDigits(hundredthStates);
        if (!last.length) {
            if (hundredthStates.filter(on => on === 1).length < 2) return unreadable("last-pattern");
            last = [0, 9];
        }
        const scaledPrefix = 1000 * prefix[0][0] + 100 * prefix[1][0] + 10 * prefix[2][0];
        const minForce = (scaledPrefix + Math.min(...last)) / 100;
        const maxForce = (scaledPrefix + Math.max(...last)) / 100;
        if (maxForce > 50) return unreadable("range");
        const up = contrast(-1, [-.23, .24, -.01, .24]);
        const down = contrast(-1, [-.23, .68, -.01, .68]);
        const arrowThreshold = .35 * litContrast;
        const margin = .12 * litContrast;
        const direction = down > arrowThreshold && down > up + margin ? "push" :
            up > arrowThreshold && up > down + margin ? "pull" : "unclear";
        const reading = { force: (minForce + maxForce) / 2, pushing: direction === "push", direction };
        return minForce === maxForce ? reading : { ...reading, minForce, maxForce };
    }

    const initial = decode(findDot(1, -.112, .05));
    if (initial.force !== null) return initial;
    const recovered = decode(findDot(5, -.18, .10));
    return recovered.force !== null ? recovered : initial;
}

const ISSUES = {
    framing: "misframed digits",
    decimal: "unclear decimal point",
    contrast: "low contrast",
    prefix: "ambiguous digits before hundredths",
    "prefix-pattern": "invalid digit pattern before hundredths",
    "last-pattern": "invalid hundredths pattern",
    range: "readings above 50 N",
};

export function mostCommonLCDIssue(readings) {
    const counts = new Map();
    for (const { issue } of readings) {
        if (issue) counts.set(issue, (counts.get(issue) ?? 0) + 1);
    }
    const frequent = [...counts].sort((a, b) => b[1] - a[1])[0];
    return ISSUES[frequent?.[0]] ?? "";
}
