// Dynamic SVG bench illustrations for the Unified Guided Bench & Calibration App.
// Color-coding matches the MuJoCo CAD verification renders:
//   - Spider: gold (#eab308)
//   - center_v2: cyan (#22d3ee)
//   - top_z_v2: green (#34d399)
//   - radial_v2: red (#f87171)
//   - tangential_v2: purple (#c084fc)
//   - beam_cal_stand: blue (#38bdf8), beam_cal_pan / dw_cradles: orange (#fb923c)

const FIXTURE_COLORS = {
    collimator_center_v2: "#22d3ee",
    collimator_top_z_v2: "#34d399",
    collimator_radial_v2: "#f87171",
    collimator_tangential_v2: "#c084fc",
    center_dw_cradle: "#fb923c",
    arm_dw_cradle: "#fb923c",
    bare_spider: "#94a3b8",
    beam_cal_jig: "#38bdf8",
};

function renderBeamCalSvg(step) {
    const nW = step.targetMassG <= 0 ? 0 : (step.targetMassG < 700 ? 1 : 2);
    const chColor = ["#47d7bc", "#6ca9ff", "#ba9bff", "#f6ba65", "#f98a9f", "#c5e486"][step.channelIndex ?? 0];
    const isZero = step.kind === "zero_pre" || step.kind === "zero_post";

    const weightsSvg = nW >= 1 ? `
      <rect x="84" y="64" width="62" height="36" rx="3" fill="#cbd5e1" stroke="#475569" stroke-width="1.5"/>
      <text x="115" y="86" text-anchor="middle" fill="#0f172a" font-size="11" font-weight="700">1w (${(step.targetMassG / nW).toFixed(0)}g)</text>
      ${nW >= 2 ? `
        <rect x="84" y="26" width="62" height="36" rx="3" fill="#e2e8f0" stroke="#475569" stroke-width="1.5"/>
        <text x="115" y="48" text-anchor="middle" fill="#0f172a" font-size="11" font-weight="700">2w</text>
      ` : ""}
      <line x1="115" y1="${nW === 2 ? 8 : 42}" x2="115" y2="${nW === 2 ? 22 : 60}" stroke="#f43f5e" stroke-width="3" marker-end="url(#arrowRed)"/>
    ` : `
      <text x="115" y="68" text-anchor="middle" fill="#94a3b8" font-size="12" font-weight="600">EMPTY PAN (ZERO)</text>
      <text x="115" y="84" text-anchor="middle" fill="#64748b" font-size="10">No weights / hands off</text>
    `;

    return `
    <svg viewBox="0 0 460 250" class="guide-svg" role="img" aria-label="Single-beam pre-calibration setup">
      <defs>
        <marker id="arrowRed" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#f43f5e"/>
        </marker>
      </defs>
      <rect x="0" y="0" width="460" height="250" rx="10" fill="#0f172a"/>
      <!-- Bench top -->
      <rect x="20" y="210" width="420" height="14" rx="2" fill="#334155"/>
      <text x="34" y="238" fill="#64748b" font-size="10">Bench surface (C-clamp flange or bench vise on M5 fixed end)</text>

      <!-- Blue beam_cal_stand -->
      <path d="M 220 210 L 220 176 L 236 164 L 308 164 L 308 188 L 395 188 L 395 210 Z"
            fill="#0284c7" stroke="#38bdf8" stroke-width="1.5"/>
      <rect x="252" y="182" width="40" height="28" rx="3" fill="#0f172a"/>
      <text x="352" y="203" text-anchor="middle" fill="#e0f2fe" font-size="9.5" font-weight="700">C-CLAMP</text>
      <text x="272" y="176" text-anchor="middle" fill="#e0f2fe" font-size="8.5">2×M5</text>

      <!-- TAL220 Aluminum Beam -->
      <rect x="86" y="138" width="218" height="26" rx="2" fill="#94a3b8" stroke="#e2e8f0" stroke-width="1.4"/>
      <!-- Binocular cutout & white potting -->
      <circle cx="184" cy="151" r="7.5" fill="#0f172a"/>
      <circle cx="198" cy="151" r="7.5" fill="#0f172a"/>
      <rect x="172" y="134" width="54" height="5" rx="2" fill="#fef08a" opacity="0.85"/>
      <!-- Cable exiting +X -->
      <path d="M 304 151 Q 345 151 372 132" fill="none" stroke="#ef4444" stroke-width="2"/>
      <path d="M 304 154 Q 348 156 376 140" fill="none" stroke="#22c55e" stroke-width="2"/>
      <text x="332" y="126" fill="#94a3b8" font-size="9.5">Wires (+X clear)</text>
      <!-- Arrow DOWN on live end -->
      <line x1="100" y1="143" x2="100" y2="159" stroke="#dc2626" stroke-width="2.5" marker-end="url(#arrowRed)"/>
      <text x="132" y="154" fill="#0f172a" font-size="9" font-weight="700">ARROW ↓</text>

      <!-- Orange beam_cal_pan on M4 live end -->
      <path d="M 92 138 L 92 118 L 76 104 L 76 96 L 154 96 L 154 104 L 138 118 L 138 138 Z"
            fill="#ea580c" stroke="#fdba74" stroke-width="1.5"/>
      <text x="115" y="116" text-anchor="middle" fill="#fff7ed" font-size="8.5" font-weight="700">beam_cal_pan</text>

      ${weightsSvg}

      <!-- Active Channel Badge -->
      <rect x="308" y="16" width="136" height="68" rx="8" fill="#1e293b" stroke="${chColor}" stroke-width="2"/>
      <text x="376" y="38" text-anchor="middle" fill="${chColor}" font-size="16" font-weight="800">${step.channelName}</text>
      <text x="376" y="55" text-anchor="middle" fill="#cbd5e1" font-size="11">ESP32 DT = GPIO ${step.channelGpio}</text>
      <text x="376" y="72" text-anchor="middle" fill="${isZero ? "#94a3b8" : "#fbbf24"}" font-size="10.5" font-weight="700">
        ${isZero ? "CAPTURE ZERO" : `LOAD: ${step.targetForceN.toFixed(3)} N`}
      </text>
    </svg>`;
}

function renderSpiderStepSvg(step) {
    const fixture = step.fixture ?? "bare_spider";
    const col = FIXTURE_COLORS[fixture] ?? "#94a3b8";
    const isZero = step.kind === "zero_pre" || step.kind === "zero_post" || step.kind === "zero_mid" || step.kind === "noise_floor";
    const pt = step.spiderPoint;
    const pos = step.posMm ?? pt?.position ?? [0, 0, 12];
    const dir = pt?.direction ?? [0, 0, -1];

    // Map Spider mm [-110..110] -> SVG left panel center (130, 125), scale = 0.92 px/mm (+X right, +Y up -> SVG -y)
    const cx = 130, cy = 125, sc = 0.92;
    const sx = (xMm) => cx + xMm * sc;
    const sy = (yMm) => cy - yMm * sc;

    // Spider 4 cardinal arms & 4 diagonal pads
    const armsSvg = [0, 90, 180, 270].map((deg, idx) => {
        const rad = deg * Math.PI / 180;
        const lx = sx(77 * Math.cos(rad + 0.34));
        const ly = sy(77 * Math.sin(rad + 0.34));
        return `
          <g transform="rotate(${-deg} ${cx} ${cy})">
            <rect x="${cx + 40 * sc}" y="${cy - 10 * sc}" width="${48 * sc}" height="${20 * sc}" rx="2" fill="#854d0e" stroke="#eab308" stroke-width="1"/>
            <circle cx="${cx + 80 * sc}" cy="${cy}" r="3.2" fill="#0f172a" stroke="#fde047" stroke-width="0.8"/>
          </g>
          <text x="${lx}" y="${ly}" text-anchor="middle" dominant-baseline="central" fill="#fde047" font-size="10" font-weight="700">${idx + 1}</text>
        `;
    }).join("");

    const diagSvg = [45, 135, 225, 315].map((deg, idx) => {
        const rad = deg * Math.PI / 180;
        const px = sx(67 * Math.cos(rad));
        const py = sy(67 * Math.sin(rad));
        return `
          <g transform="rotate(${-deg} ${cx} ${cy})">
            <rect x="${cx + 62 * sc}" y="${cy - 7 * sc}" width="${26 * sc}" height="${14 * sc}" rx="1.5" fill="#713f12" stroke="#ca8a04" stroke-width="0.9"/>
          </g>
          <circle cx="${px}" cy="${py}" r="2.8" fill="#0f172a" stroke="#facc15" stroke-width="0.8"/>
          <text x="${sx(54 * Math.cos(rad))}" y="${sy(54 * Math.sin(rad))}" text-anchor="middle" dominant-baseline="central" fill="#ca8a04" font-size="9">${idx + 5}</text>
        `;
    }).join("");

    // Active station highlight + clip silhouette + force arrow on top-down map
    const ax = sx(pos[0]), ay = sy(pos[1]);
    let activeOverlay = "";
    if (fixture === "center_dw_cradle" || fixture === "arm_dw_cradle") {
        const rDraw = 22 * sc;
        activeOverlay = `
          <circle cx="${ax}" cy="${ay}" r="${rDraw}" fill="${col}" fill-opacity="0.32" stroke="${col}" stroke-width="2.2"/>
          <circle cx="${ax}" cy="${ay}" r="4.5" fill="${isZero ? "#0f172a" : "#f43f5e"}" stroke="#fff" stroke-width="1.2"/>
          ${!isZero ? `<text x="${ax}" y="${ay + rDraw + 13}" text-anchor="middle" fill="#fdba74" font-size="10.5" font-weight="800">${step.nWeights}w ↓ (${step.targetForceN.toFixed(1)} N)</text>` : ""}
        `;
    } else if (fixture !== "bare_spider" || step.kind === "sf50_push") {
        // Horizontal push arrow if dir has XY component, else vertical bullseye (⊗ into page)
        const dxy = Math.hypot(dir[0], dir[1]);
        if (dxy > 0.2) {
            const ux = dir[0] / dxy, uy = dir[1] / dxy;
            // Arrow pushes INTO active dimple along (ux, uy): tail is outside at (pos - 36*u), head is at dimple!
            const tx = sx(pos[0] - 34 * ux), ty = sy(pos[1] - 34 * uy);
            const hx = sx(pos[0] - 5 * ux), hy = sy(pos[1] - 5 * uy);
            const clipX = sx(pos[0] - 18 * ux), clipY = sy(pos[1] - 18 * uy);
            activeOverlay = `
              ${fixture !== "bare_spider" ? `<circle cx="${clipX}" cy="${clipY}" r="9.5" fill="${col}" fill-opacity="0.35" stroke="${col}" stroke-width="2"/>` : ""}
              <circle cx="${ax}" cy="${ay}" r="5.5" fill="${col}" stroke="#fff" stroke-width="1.3"/>
              ${!isZero ? `<line x1="${tx}" y1="${ty}" x2="${hx}" y2="${hy}" stroke="#f43f5e" stroke-width="3.5" marker-end="url(#arrowRedSp)"/>` : ""}
            `;
        } else {
            activeOverlay = `
              <circle cx="${ax}" cy="${ay}" r="12" fill="${col}" fill-opacity="0.30" stroke="${col}" stroke-width="2.2"/>
              <circle cx="${ax}" cy="${ay}" r="5" fill="${isZero ? "#0f172a" : "#f43f5e"}" stroke="#fff" stroke-width="1.3"/>
              ${!isZero ? `<line x1="${ax - 3.5}" y1="${ay - 3.5}" x2="${ax + 3.5}" y2="${ay + 3.5}" stroke="#fff" stroke-width="1.6"/>
                           <line x1="${ax + 3.5}" y1="${ay - 3.5}" x2="${ax - 3.5}" y2="${ay + 3.5}" stroke="#fff" stroke-width="1.6"/>` : ""}
            `;
        }
    }

    // Right panel: Side-view instruction & clip/cradle callout card
    const isVert = (step.orientation === "vertical") || (Math.abs(dir[2]) > 0.5) || (step.phase === 1);
    const sideDiagram = (() => {
        if (step.kind === "noise_floor") {
            return `
              <text x="355" y="102" text-anchor="middle" fill="#38bdf8" font-size="13" font-weight="800">HANDS OFF · BARE SPIDER</text>
              <text x="355" y="124" text-anchor="middle" fill="#cbd5e1" font-size="11">Base clamped firmly ONCE</text>
              <text x="355" y="142" text-anchor="middle" fill="#94a3b8" font-size="10.5">10 s unloaded noise audit</text>
            `;
        }
        if (step.phase === 1) {
            const nW = step.nWeights ?? 0;
            return `
              <rect x="296" y="168" width="118" height="16" rx="2" fill="#854d0e" stroke="#eab308" stroke-width="1.2"/>
              <text x="355" y="180" text-anchor="middle" fill="#fef08a" font-size="9.5" font-weight="700">Spider ${step.armLabel ?? "C0"}</text>
              <path d="M 316 168 L 316 148 L 394 148 L 394 168 Z" fill="#ea580c" stroke="#fdba74" stroke-width="1.3"/>
              <text x="355" y="162" text-anchor="middle" fill="#fff7ed" font-size="9" font-weight="700">${fixture}</text>
              ${nW >= 1 ? `<rect x="326" y="114" width="58" height="32" rx="2" fill="#cbd5e1" stroke="#475569" stroke-width="1.3"/>
                           <text x="355" y="134" text-anchor="middle" fill="#0f172a" font-size="10.5" font-weight="700">1w</text>` : ""}
              ${nW >= 2 ? `<rect x="326" y="80" width="58" height="32" rx="2" fill="#e2e8f0" stroke="#475569" stroke-width="1.3"/>
                           <text x="355" y="100" text-anchor="middle" fill="#0f172a" font-size="10.5" font-weight="700">2w</text>` : ""}
              ${nW === 0 ? `<text x="355" y="128" text-anchor="middle" fill="#94a3b8" font-size="11" font-weight="700">EMPTY CRADLE (ZERO)</text>` : ""}
            `;
        }
        // Phase 2 SF-50 side diagram
        if (isVert) {
            return `
              <rect x="296" y="172" width="118" height="16" rx="2" fill="#854d0e" stroke="#eab308" stroke-width="1.2"/>
              ${fixture !== "bare_spider" ? `<rect x="322" y="120" width="66" height="52" rx="3" fill="none" stroke="${col}" stroke-width="2.5"/>` : ""}
              ${!isZero ? `
                <rect x="348" y="66" width="14" height="102" rx="3" fill="#e2e8f0" stroke="#64748b" stroke-width="1.2"/>
                <line x1="355" y1="38" x2="355" y2="62" stroke="#f43f5e" stroke-width="3.5" marker-end="url(#arrowRedSp)"/>
                <text x="355" y="106" text-anchor="middle" fill="#0f172a" font-size="8.5" font-weight="800">Ø8</text>
              ` : `<text x="355" y="96" text-anchor="middle" fill="#94a3b8" font-size="11" font-weight="700">PROBE WITHDRAWN</text>`}
              <text x="355" y="206" text-anchor="middle" fill="#cbd5e1" font-size="10">SF-50 VERTICAL · TRACK (N)</text>
            `;
        }
        return `
          <rect x="366" y="126" width="46" height="24" rx="2" fill="#854d0e" stroke="#eab308" stroke-width="1.2"/>
          ${fixture !== "bare_spider" ? `<rect x="316" y="114" width="66" height="48" rx="3" fill="none" stroke="${col}" stroke-width="2.5"/>` : ""}
          ${!isZero ? `
            <rect x="278" y="132" width="86" height="12" rx="3" fill="#e2e8f0" stroke="#64748b" stroke-width="1.2"/>
            <line x1="254" y1="138" x2="274" y2="138" stroke="#f43f5e" stroke-width="3.5" marker-end="url(#arrowRedSp)"/>
          ` : `<text x="330" y="96" text-anchor="middle" fill="#94a3b8" font-size="11" font-weight="700">PROBE WITHDRAWN</text>`}
          <text x="355" y="206" text-anchor="middle" fill="#cbd5e1" font-size="10">SF-50 HORIZONTAL · TRACK (N)</text>
        `;
    })();

    const badgeText = isZero
        ? "UNLOADED ZERO (CLIP/CRADLE ON)"
        : (step.band ? `${step.band.label.toUpperCase()} (${step.band.minN}–${step.band.maxN} N)` : `DEADWEIGHT ${step.targetForceN?.toFixed(2) ?? ""} N`);

    const spacerMm = Number(step.spiderSpacerMm ?? 0);
    const isFlush = step.stage === "p1_flush" || spacerMm === 0;
    const spacerColor = isFlush ? "#fbbf24" : "#34d399";
    const spacerText = isFlush ? "SPIDER FLUSH (0 mm · NO SPACER)" : `HUB SPACER INSTALLED (+${spacerMm.toFixed(2)} mm)`;

    return `
    <svg viewBox="0 0 460 250" class="guide-svg" role="img" aria-label="Spider calibration step diagram">
      <defs>
        <marker id="arrowRedSp" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#f43f5e"/>
        </marker>
      </defs>
      <rect x="0" y="0" width="460" height="250" rx="10" fill="#0f172a"/>
      <!-- Divider -->
      <line x1="254" y1="14" x2="254" y2="236" stroke="#1e293b" stroke-width="1.5"/>

      <!-- Left: Top-Down Spider -->
      <text x="14" y="20" fill="#94a3b8" font-size="10" font-weight="700">TOP VIEW (SPIDER)</text>
      <!-- Axes -->
      <text x="234" y="128" fill="#64748b" font-size="10" font-weight="700">+X</text>
      <text x="130" y="24" text-anchor="middle" fill="#64748b" font-size="10" font-weight="700">+Y</text>
      <text x="22" y="128" fill="#64748b" font-size="10" font-weight="700">−X</text>
      <text x="130" y="240" text-anchor="middle" fill="#64748b" font-size="10" font-weight="700">−Y</text>

      <!-- Stiffening ring & Hub -->
      <circle cx="${cx}" cy="${cy}" r="${67 * sc}" fill="none" stroke="#854d0e" stroke-width="${10 * sc}"/>
      <circle cx="${cx}" cy="${cy}" r="${72 * sc}" fill="none" stroke="#eab308" stroke-width="1"/>
      <circle cx="${cx}" cy="${cy}" r="${62 * sc}" fill="none" stroke="#eab308" stroke-width="0.9"/>
      <circle cx="${cx}" cy="${cy}" r="${47 * sc}" fill="#78350f" stroke="#eab308" stroke-width="1.2"/>
      ${diagSvg}
      ${armsSvg}
      <!-- Center dimple 0 -->
      <circle cx="${cx}" cy="${cy}" r="3.4" fill="#0f172a" stroke="#fde047" stroke-width="0.9"/>
      <text x="${cx}" y="${cy - 13}" text-anchor="middle" fill="#fde047" font-size="10" font-weight="700">0</text>
      ${activeOverlay}

      <!-- Right: Fixture & Side Schematic -->
      <rect x="268" y="14" width="176" height="44" rx="7" fill="#1e293b" stroke="${col}" stroke-width="1.8"/>
      <text x="356" y="33" text-anchor="middle" fill="${col}" font-size="11.5" font-weight="800">${fixture}</text>
      <text x="356" y="49" text-anchor="middle" fill="${isZero ? "#94a3b8" : "#fbbf24"}" font-size="9.8" font-weight="700">${badgeText}</text>
      ${sideDiagram}
      <rect x="268" y="218" width="176" height="20" rx="5" fill="#1e293b" stroke="${spacerColor}" stroke-width="1.2"/>
      <text x="356" y="231.5" text-anchor="middle" fill="${spacerColor}" font-size="8.6" font-weight="800">${spacerText}</text>
    </svg>`;
}

export function renderStepIllustration(step) {
    if (!step) return "";
    if (step.phase === 0) return renderBeamCalSvg(step);
    return renderSpiderStepSvg(step);
}
