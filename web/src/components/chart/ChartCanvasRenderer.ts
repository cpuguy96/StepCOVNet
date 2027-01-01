/**
 * 60 FPS HTML5 Canvas renderer for the 4-panel StepCOVNet studio.
 * Supports both Watch (auto-preview) and Play (interactive rhythm game) modes.
 */
import {
  JUDGMENT_META,
  computeAccuracyPct,
  type GameState,
  type NotePlayEntry,
} from "./GameEngine";
import type { ParsedNote, Quantization } from "./SmParser";

export type ScrollDirection = "up" | "down";

export const QUANT_COLORS: Record<Quantization, string> = {
  4: "#FF3B5C",
  8: "#3B82F6",
  12: "#A855F7",
  16: "#F59E0B",
  24: "#A855F7",
  32: "#F59E0B",
  48: "#10B981",
};

const ARROW_ANGLES = [Math.PI, Math.PI / 2, -Math.PI / 2, 0] as const;

interface UnitArrowPaths {
  outer: Path2D;
  innerEdge: Path2D;
  innerChevron: Path2D;
}

let unitArrowPaths: UnitArrowPaths | null | undefined;

function buildArrowPath2D(scale: number): Path2D {
  const path = new Path2D();
  path.moveTo(scale * 0.52, 0);
  path.lineTo(0, -scale * 0.48);
  path.lineTo(-scale * 0.14, -scale * 0.34);
  path.lineTo(scale * 0.1, -scale * 0.14);
  path.lineTo(-scale * 0.48, -scale * 0.14);
  path.lineTo(-scale * 0.48, scale * 0.14);
  path.lineTo(scale * 0.1, scale * 0.14);
  path.lineTo(-scale * 0.14, scale * 0.34);
  path.lineTo(0, scale * 0.48);
  path.closePath();
  return path;
}

function getUnitArrowPaths(): UnitArrowPaths | null {
  if (unitArrowPaths !== undefined) return unitArrowPaths;
  if (typeof Path2D === "undefined") {
    unitArrowPaths = null;
    return null;
  }
  unitArrowPaths = {
    outer: buildArrowPath2D(1),
    innerEdge: buildArrowPath2D(0.86),
    innerChevron: buildArrowPath2D(0.54),
  };
  return unitArrowPaths;
}

function drawArrowVector(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  size: number,
  col: 0 | 1 | 2 | 3,
  fill: string | null,
  stroke: string | null,
  alpha = 1,
): void {
  const isSolidNote = fill !== null && !fill.startsWith("rgba");
  const paths =
    Number.isFinite(size) && size > 0 ? getUnitArrowPaths() : null;
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(ARROW_ANGLES[col]);
  ctx.globalAlpha = alpha;
  ctx.lineJoin = "round";

  if (paths) {
    // Pure vector Path2D rendering avoids detached offscreen <canvas> GPU backing-store
    // eviction (which turns cached arrow sprites blank after long sessions or tab sleep).
    ctx.scale(size, size);
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill(paths.outer);
    }
    if (isSolidNote) {
      ctx.strokeStyle = stroke ?? "#06080C";
      ctx.lineWidth = Math.max(2.2 / size, 0.048);
      ctx.stroke(paths.outer);

      ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
      ctx.lineWidth = Math.max(1.1 / size, 0.022);
      ctx.stroke(paths.innerEdge);

      ctx.fillStyle = "rgba(255, 255, 255, 0.36)";
      ctx.fill(paths.innerChevron);
    } else if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = Math.max(2 / size, 0.04);
      ctx.stroke(paths.outer);
    }
    ctx.restore();
    return;
  }

  traceArrowPath(ctx, size);
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (isSolidNote) {
    // Crisp dark arcade outline scaled proportionally to arrow size
    ctx.strokeStyle = stroke ?? "#06080C";
    ctx.lineWidth = Math.max(2.2, size * 0.048);
    ctx.stroke();

    // Subtle bright inner edge highlight for fast-stream legibility
    traceArrowPath(ctx, size * 0.86);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
    ctx.lineWidth = Math.max(1.1, size * 0.022);
    ctx.stroke();

    // Luminous inner chevron (0.54x scale)
    traceArrowPath(ctx, size * 0.54);
    ctx.fillStyle = "rgba(255, 255, 255, 0.36)";
    ctx.fill();
  } else if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = Math.max(2, size * 0.04);
    ctx.stroke();
  }
  ctx.restore();
}

function traceArrowPath(ctx: CanvasRenderingContext2D, size: number): void {
  ctx.beginPath();
  ctx.moveTo(size * 0.52, 0);
  ctx.lineTo(0, -size * 0.48);
  ctx.lineTo(-size * 0.14, -size * 0.34);
  ctx.lineTo(size * 0.1, -size * 0.14);
  ctx.lineTo(-size * 0.48, -size * 0.14);
  ctx.lineTo(-size * 0.48, size * 0.14);
  ctx.lineTo(size * 0.1, size * 0.14);
  ctx.lineTo(-size * 0.14, size * 0.34);
  ctx.lineTo(0, size * 0.48);
  ctx.closePath();
}

export function drawArrow(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  size: number,
  col: 0 | 1 | 2 | 3,
  fill: string | null,
  stroke: string | null,
  alpha = 1,
  _dpr = 2,
): void {
  drawArrowVector(ctx, x, y, size, col, fill, stroke, alpha);
}

function drawMine(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  size: number,
  nowMs: number,
  alpha = 1,
): void {
  const outerR = size * 0.38;
  const pulse = 0.55 + 0.45 * Math.sin(nowMs * 0.008);
  ctx.save();
  ctx.translate(x, y);
  ctx.globalAlpha = alpha;

  // Dark metallic octagon hull
  ctx.beginPath();
  for (let i = 0; i < 8; i++) {
    const a = (i * Math.PI) / 4 + Math.PI / 8;
    const vx = Math.cos(a) * outerR;
    const vy = Math.sin(a) * outerR;
    if (i === 0) ctx.moveTo(vx, vy);
    else ctx.lineTo(vx, vy);
  }
  ctx.closePath();
  ctx.fillStyle = "#141B29";
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#64748B";
  ctx.stroke();

  // Subtle dark crimson outer core halo
  ctx.beginPath();
  ctx.arc(0, 0, outerR * (0.5 + 0.08 * pulse), 0, Math.PI * 2);
  ctx.fillStyle = "rgba(255, 59, 92, 0.28)";
  ctx.fill();

  // Pulsing #FF3B5C core
  ctx.beginPath();
  ctx.arc(0, 0, outerR * (0.3 + 0.08 * pulse), 0, Math.PI * 2);
  ctx.fillStyle = "#FF3B5C";
  ctx.globalAlpha = alpha * (0.65 + 0.35 * pulse);
  ctx.fill();

  // Bright center pinpoint
  ctx.beginPath();
  ctx.arc(0, 0, outerR * 0.13, 0, Math.PI * 2);
  ctx.fillStyle = "#FFE4E6";
  ctx.fill();

  ctx.restore();
}

function traceHoldBodyPath(
  ctx: CanvasRenderingContext2D,
  left: number,
  top: number,
  width: number,
  height: number,
  capR: number,
  capAtTop = false,
): void {
  const right = left + width;
  const bottom = top + height;
  const r = Math.min(capR, width / 2, height);
  ctx.beginPath();
  if (capAtTop) {
    ctx.moveTo(left, bottom);
    ctx.lineTo(left, top + r);
    ctx.arcTo(left, top, left + r, top, r);
    ctx.lineTo(right - r, top);
    ctx.arcTo(right, top, right, top + r, r);
    ctx.lineTo(right, bottom);
  } else {
    ctx.moveTo(left, top);
    ctx.lineTo(right, top);
    ctx.lineTo(right, bottom - r);
    ctx.arcTo(right, bottom, right - r, bottom, r);
    ctx.lineTo(left + r, bottom);
    ctx.arcTo(left, bottom, left, bottom - r, r);
  }
  ctx.closePath();
}

export const CHART_LANE_BEAM_DECAY_MS = 140;
export const CHART_LANE_MIN_FLASH_MS = 110;

export function computeChartLanePressGlow(
  pressed: boolean,
  pressMs: number,
  releaseMs: number,
  nowMs: number,
): number {
  if (pressed) return 1;
  const pressAge = pressMs > 0 ? nowMs - pressMs : Infinity;
  const releaseAge = releaseMs > 0 ? nowMs - releaseMs : Infinity;
  let glow = 0;
  if (releaseAge >= 0 && releaseAge < CHART_LANE_BEAM_DECAY_MS) {
    const t = 1 - releaseAge / CHART_LANE_BEAM_DECAY_MS;
    glow = Math.max(glow, Math.pow(t, 1.5));
  }
  if (pressAge >= 0 && pressAge < CHART_LANE_MIN_FLASH_MS) {
    const t = 1 - pressAge / CHART_LANE_MIN_FLASH_MS;
    glow = Math.max(glow, Math.pow(t, 1.4));
  }
  return glow;
}

/**
 * Resolve visual lane beam intensity. When the playfield rAF loop is stopped
 * (`!isPlaying`), post-release decay animations cannot advance, so suppress
 * decaying release tails and only reflect currently held lanes.
 */
export function resolveChartLaneGlow(
  mode: "watch" | "play",
  isPlaying: boolean,
  laneLit: boolean,
  pressMs: number,
  releaseMs: number,
  nowMs: number,
): number {
  if (mode === "play" && isPlaying) {
    return computeChartLanePressGlow(laneLit, pressMs, releaseMs, nowMs);
  }
  return laneLit ? 1 : 0;
}

function drawHoldOrRollBody(
  ctx: CanvasRenderingContext2D,
  cx: number,
  topY: number,
  y2: number,
  laneW: number,
  isRoll: boolean,
  active: boolean,
  dropped: boolean,
  scrollDirection: ScrollDirection = "up",
): void {
  const bodyH = y2 - topY;
  if (bodyH <= 0.5) return;

  const isDown = scrollDirection === "down";
  const halfW = laneW * 0.21;
  const bodyW = halfW * 2;
  const left = cx - halfW;
  const capR = Math.min(halfW, bodyH);

  ctx.save();
  traceHoldBodyPath(ctx, left, topY, bodyW, bodyH, capR, isDown);

  ctx.fillStyle = dropped
    ? "rgba(100, 116, 139, 0.2)"
    : active
      ? isRoll
        ? "rgba(245, 158, 11, 0.54)"
        : "rgba(16, 185, 129, 0.52)"
      : isRoll
        ? "rgba(245, 158, 11, 0.32)"
        : "rgba(16, 185, 129, 0.32)";
  ctx.fill();

  // Clip interior for center energy rail and roll chevron stripes
  ctx.save();
  ctx.clip();

  // Bright translucent center energy rail
  const railW = Math.max(2, laneW * 0.1);
  const railH = Math.max(0, bodyH - capR * 0.3);
  if (railH > 0) {
    ctx.fillStyle = dropped
      ? "rgba(148, 163, 184, 0.14)"
      : active
        ? "rgba(255, 255, 255, 0.38)"
        : "rgba(255, 255, 255, 0.2)";
    ctx.fillRect(
      cx - railW / 2,
      isDown ? topY + capR * 0.3 : topY,
      railW,
      railH,
    );
  }

  // Crisp diagonal stripe chevrons on rolls (#F59E0B), pointing toward the receptor
  if (isRoll) {
    const step = 12;
    const chevDepth = halfW * 0.65;
    const firstStripe = Math.floor(topY / step) * step;
    ctx.strokeStyle = dropped
      ? "rgba(148, 163, 184, 0.22)"
      : active
        ? "rgba(254, 243, 199, 0.48)"
        : "rgba(254, 243, 199, 0.28)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let sy = firstStripe - step; sy <= y2 + step; sy += step) {
      if (isDown) {
        ctx.moveTo(left - 2, sy);
        ctx.lineTo(cx, sy + chevDepth);
        ctx.lineTo(left + bodyW + 2, sy);
      } else {
        ctx.moveTo(left - 2, sy + chevDepth);
        ctx.lineTo(cx, sy);
        ctx.lineTo(left + bodyW + 2, sy + chevDepth);
      }
    }
    ctx.stroke();
  }

  const tailR = Math.min(capR * 0.44, halfW * 0.54);
  if (!dropped && bodyH > 6 && tailR >= 2.5) {
    const tailInset = Math.max(tailR + 1, capR * 0.62);
    const tailY = isDown ? topY + tailInset : y2 - tailInset;
    ctx.beginPath();
    ctx.arc(cx, tailY, tailR, 0, Math.PI * 2);
    ctx.fillStyle = active
      ? isRoll
        ? "rgba(254, 243, 199, 0.85)"
        : "rgba(167, 243, 208, 0.85)"
      : isRoll
        ? "rgba(253, 230, 138, 0.5)"
        : "rgba(110, 231, 183, 0.5)";
    ctx.fill();
  }

  ctx.restore();

  // Outer hold/roll rim
  traceHoldBodyPath(ctx, left, topY, bodyW, bodyH, capR, isDown);
  ctx.strokeStyle = dropped
    ? "rgba(148, 163, 184, 0.35)"
    : isRoll
      ? "#F59E0B"
      : "#10B981";
  ctx.lineWidth = active ? 2.6 : 1.8;
  ctx.stroke();
  ctx.restore();
}

export interface RenderChartParams {
  ctx: CanvasRenderingContext2D;
  width: number;
  height: number;
  timeSec: number;
  beatPos: number;
  bpm?: number;
  speed: number;
  notes: readonly ParsedNote[];
  mode: "watch" | "play";
  gameState: GameState | null;
  nowMs: number;
  isDesktopViewport?: boolean;
  isPlaying?: boolean;
  fullStage?: boolean;
  dpr?: number;
  scrollDirection?: ScrollDirection;
}

interface WatchAutoAnim {
  pressed: [boolean, boolean, boolean, boolean];
  activeHoldKind: [
    "hold" | "roll" | null,
    "hold" | "roll" | null,
    "hold" | "roll" | null,
    "hold" | "roll" | null,
  ];
  burstAgeSec: [number, number, number, number];
  burstColor: [string, string, string, string];
  holdOkAgeSec: [number, number, number, number];
  combo: number;
  lastHitAgeSec: number;
}

function computeWatchAutoAnim(
  notes: readonly ParsedNote[],
  timeSec: number,
): WatchAutoAnim {
  const pressed: [boolean, boolean, boolean, boolean] = [
    false,
    false,
    false,
    false,
  ];
  const activeHoldKind: [
    "hold" | "roll" | null,
    "hold" | "roll" | null,
    "hold" | "roll" | null,
    "hold" | "roll" | null,
  ] = [null, null, null, null];
  const burstAgeSec: [number, number, number, number] = [
    Infinity,
    Infinity,
    Infinity,
    Infinity,
  ];
  const burstColor: [string, string, string, string] = [
    "#38BDF8",
    "#38BDF8",
    "#38BDF8",
    "#38BDF8",
  ];
  const holdOkAgeSec: [number, number, number, number] = [
    Infinity,
    Infinity,
    Infinity,
    Infinity,
  ];
  let combo = 0;
  let lastHitTime = -Infinity;

  // Only trigger live hit animations once playback has moved past 0.00s
  if (timeSec <= 0.01) {
    return {
      pressed,
      activeHoldKind,
      burstAgeSec,
      burstColor,
      holdOkAgeSec,
      combo: 0,
      lastHitAgeSec: Infinity,
    };
  }

  for (const n of notes) {
    if (n.kind === "mine" || n.timeSec < 0) continue;
    const col = n.col;
    const age = timeSec - n.timeSec;

    if (age >= 0) {
      combo += 1;
      if (n.timeSec > lastHitTime) {
        lastHitTime = n.timeSec;
      }
      if (age <= 0.19 && age < burstAgeSec[col]) {
        burstAgeSec[col] = age;
        burstColor[col] = "#38BDF8";
      }
    }

    // Receptor press bounce around tap hit or throughout an active hold/roll
    if (age >= -0.015 && age <= 0.095) {
      pressed[col] = true;
    }

    if ((n.kind === "hold" || n.kind === "roll") && n.endTimeSec !== undefined) {
      if (timeSec >= n.timeSec && timeSec <= n.endTimeSec) {
        pressed[col] = true;
        activeHoldKind[col] = n.kind;
      }
      const tailAge = timeSec - n.endTimeSec;
      if (tailAge >= 0 && tailAge <= 0.48 && tailAge < holdOkAgeSec[col]) {
        holdOkAgeSec[col] = tailAge;
      }
      if (tailAge >= 0 && tailAge <= 0.19 && tailAge < burstAgeSec[col]) {
        burstAgeSec[col] = tailAge;
        burstColor[col] = n.kind === "roll" ? "#F59E0B" : "#10B981";
      }
    }
  }

  return {
    pressed,
    activeHoldKind,
    burstAgeSec,
    burstColor,
    holdOkAgeSec,
    combo,
    lastHitAgeSec: lastHitTime > -Infinity ? timeSec - lastHitTime : Infinity,
  };
}

function drawActiveHoldSparks(
  ctx: CanvasRenderingContext2D,
  cx: number,
  receptorY: number,
  arrowSize: number,
  col: number,
  kind: "hold" | "roll",
  nowMs: number,
  edgeClearance: number,
  scrollDirection: ScrollDirection = "up",
): void {
  const isRoll = kind === "roll";
  const glowR = Math.max(8, Math.min(Math.max(12, edgeClearance) - 4, arrowSize * 0.82));
  const pulse = 0.85 + 0.15 * Math.sin(nowMs * 0.018 + col);
  const driftSign = scrollDirection === "down" ? -1 : 1;

  ctx.save();
  // Soft radial receptor glow
  const grad = ctx.createRadialGradient(cx, receptorY, 2, cx, receptorY, glowR);
  if (isRoll) {
    grad.addColorStop(0, `rgba(251, 191, 36, ${0.42 * pulse})`);
    grad.addColorStop(0.55, `rgba(245, 158, 11, ${0.18 * pulse})`);
    grad.addColorStop(1, "rgba(245, 158, 11, 0)");
  } else {
    grad.addColorStop(0, `rgba(52, 211, 153, ${0.42 * pulse})`);
    grad.addColorStop(0.55, `rgba(16, 185, 129, ${0.18 * pulse})`);
    grad.addColorStop(1, "rgba(16, 185, 129, 0)");
  }
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(cx, receptorY, glowR, 0, Math.PI * 2);
  ctx.fill();

  // 6 deterministic zero-allocation particle sparks computed strictly from nowMs
  const sparkColor = isRoll ? "#FDE68A" : "#6EE7B7";
  ctx.fillStyle = sparkColor;
  for (let i = 0; i < 6; i++) {
    const phase = (nowMs * 0.0024 + i / 6 + col * 0.17) % 1;
    const angle = i * 1.0471975 + Math.sin(nowMs * 0.004 + i + col) * 0.35;
    const dist = arrowSize * (0.2 + phase * 0.62);
    const sx = cx + Math.cos(angle) * dist;
    const sy = receptorY + Math.sin(angle) * dist * 0.72 + phase * 7 * driftSign;
    const radius = (1 - phase) * Math.max(2.2, arrowSize * 0.042) + 0.6;
    ctx.globalAlpha = (1 - phase) * 0.92;
    ctx.beginPath();
    ctx.arc(sx, sy, radius, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

export function computeLaneGeometry(
  width: number,
  isDesktop: boolean,
  fullStage = false,
  height = 370,
): { laneW: number; startX: number; arrowSize: number } {
  const safeH = Number.isFinite(height) && height > 0 ? height : 370;
  if (!isDesktop && fullStage) {
    // Keep 1:1 column alignment with the 6px-padded max-w-[444px] bottom touch pads
    const laneW = Math.max(16, Math.min(108, (width - 12) / 4));
    const startX = (width - laneW * 4) / 2;
    const arrowSize = Math.min(laneW * 0.72, Math.max(42, safeH * 0.11));
    return { laneW, startX, arrowSize };
  }
  if (!isDesktop) {
    const laneW = Math.max(16, Math.min(76, (width - 36) / 4));
    const startX = (width - laneW * 4) / 2;
    const arrowSize = Math.min(laneW * 0.72, 54);
    return { laneW, startX, arrowSize };
  }
  // Desktop: follow canonical StepMania/ITG proportions (~12.2% of viewport height per lane
  // in full screen, ~14.5% inline capped cleanly) so full-screen arrows scale up boldly.
  const targetLaneW = fullStage
    ? Math.min(144, Math.max(82, safeH * 0.122))
    : Math.min(82, Math.max(66, safeH * 0.145));
  const laneW = Math.max(16, Math.min(targetLaneW, (width - 64) / 4));
  const startX = (width - laneW * 4) / 2;
  const arrowSize = laneW * 0.74;
  return { laneW, startX, arrowSize };
}

export function computeNoteY(
  noteBeat: number,
  beatPos: number,
  receptorY: number,
  pxPerBeat: number,
  scrollDirection: ScrollDirection = "up",
): number {
  const delta = (noteBeat - beatPos) * pxPerBeat;
  return scrollDirection === "down" ? receptorY - delta : receptorY + delta;
}

export function computeReceptorY(
  height: number,
  arrowSize: number,
  isDesktop: boolean,
  fullStage = false,
  scrollDirection: ScrollDirection = "up",
  mode: "watch" | "play" = "play",
): number {
  if (!isDesktop && fullStage) {
    // Mobile direct-tap playfield ergonomics (no separate pad bar):
    // Downscroll: Hoober thumb zone ~79-80% (bottom clearance 76..144px, clear of 34px gesture guard)
    // Upscroll: mirrored ~19% upper sightline cleanly below the Zen Play HUD
    if (scrollDirection === "down") {
      if (height < 240) return Math.round(height * 0.78);
      const bottomPad = Math.max(76, Math.min(144, Math.round(height * 0.19)));
      return Math.max(
        Math.round(height * 0.55),
        Math.min(Math.round(height - arrowSize * 0.78 - 18), height - bottomPad),
      );
    }
    if (height < 240) return Math.max(44, Math.round(height * 0.22));
    return Math.round(
      Math.max(Math.round(arrowSize * 0.78 + 18), Math.min(168, height * 0.19)),
    );
  }

  const upY =
    height < 240
      ? Math.max(44, Math.round(height * 0.25))
      : Math.max(
          Math.round(arrowSize * 0.78 + (isDesktop || fullStage ? 18 : 44)),
          isDesktop ? Math.round(height * (fullStage ? 0.135 : 0.115)) : 90,
        );
  if (scrollDirection !== "down") {
    return upY;
  }
  const safeBottomPad =
    !fullStage && mode === "watch"
      ? Math.round(arrowSize * 0.58 + (isDesktop ? 58 : 64))
      : Math.round(arrowSize * 0.78 + (isDesktop || fullStage ? 18 : 22));
  const maxDownY = Math.max(0, Math.round(height - safeBottomPad));
  const minDownY = Math.round(height * 0.55);
  const mirrored = Math.round(height - upY);
  return Math.max(minDownY, Math.min(maxDownY, mirrored));
}

export function computePxPerBeat(
  speed: number,
  height: number,
  receptorY: number,
  fullStage = false,
  bpm = 150,
  scrollDirection: ScrollDirection = "up",
): number {
  const rawRunway = scrollDirection === "down" ? receptorY : height - receptorY;
  const runway = Math.max(120, rawRunway);
  const safeBpm = Number.isFinite(bpm) && bpm > 0 ? Math.min(300, Math.max(60, bpm)) : 150;
  const safeSpeed = Number.isFinite(speed) && speed > 0 ? speed : 1.0;
  // C-mod constant-time reading window (matching DDR/ITG/StepMania C450–C500 feel):
  // at default 1.0x speed, full-screen shows 0.85s of incoming notes (~3–5 arrows)
  // and inline shows 1.00s, independent of song BPM (100 vs 216 BPM) or monitor height.
  const baseWindowSec = fullStage ? 0.85 : 1.0;
  const windowSec = baseWindowSec / safeSpeed;
  const pxPerSec = runway / windowSec;
  return pxPerSec * (60 / safeBpm);
}

interface CachedHorizonGradients {
  H: number;
  receptorY: number;
  scrollDirection: ScrollDirection;
  topFadeH: number;
  topFade: CanvasGradient;
  bottomFadeH: number;
  bottomFade: CanvasGradient;
  laneBeam: CanvasGradient;
  hitGlow: CanvasGradient;
  holdBeam: CanvasGradient;
  rollBeam: CanvasGradient;
  okFlash: CanvasGradient;
  ngFlash: CanvasGradient;
  padCyan: CanvasGradient;
  padHold: CanvasGradient;
  padRoll: CanvasGradient;
}

const horizonGradientCache = new WeakMap<
  CanvasRenderingContext2D,
  CachedHorizonGradients
>();

export function clearCanvasRendererCaches(
  ctx: CanvasRenderingContext2D | null,
): void {
  if (ctx) {
    horizonGradientCache.delete(ctx);
  }
}

function getHorizonGradients(
  ctx: CanvasRenderingContext2D,
  H: number,
  receptorY: number,
  scrollDirection: ScrollDirection = "up",
): CachedHorizonGradients {
  const existing = horizonGradientCache.get(ctx);
  if (
    existing &&
    existing.H === H &&
    existing.receptorY === receptorY &&
    existing.scrollDirection === scrollDirection
  ) {
    return existing;
  }
  const isDown = scrollDirection === "down";
  const exitClear = isDown ? Math.max(24, H - receptorY) : receptorY;

  const topFadeH = isDown
    ? Math.min(54, Math.max(20, Math.round(H * 0.06)))
    : Math.max(22, Math.min(44, Math.round(exitClear * 0.4)));
  const topFade = ctx.createLinearGradient(0, 0, 0, topFadeH);
  topFade.addColorStop(0, isDown ? "rgba(7, 10, 16, 0.88)" : "rgba(7, 10, 16, 0.96)");
  topFade.addColorStop(1, "rgba(7, 10, 16, 0)");

  const bottomFadeH = isDown
    ? Math.max(22, Math.min(44, Math.round(exitClear * 0.4)))
    : Math.min(54, Math.max(20, Math.round(H * 0.06)));
  const bottomFade = ctx.createLinearGradient(0, H - bottomFadeH, 0, H);
  bottomFade.addColorStop(0, "rgba(7, 10, 16, 0)");
  bottomFade.addColorStop(1, isDown ? "rgba(7, 10, 16, 0.96)" : "rgba(7, 10, 16, 0.88)");

  const beamEnd = isDown ? 0 : H;
  const buildBeam = (rgb: string, a0: number, a1: number, a2: number) => {
    const g = ctx.createLinearGradient(0, receptorY, 0, beamEnd);
    g.addColorStop(0, `rgba(${rgb}, ${a0})`);
    g.addColorStop(0.38, `rgba(${rgb}, ${a1})`);
    g.addColorStop(0.78, `rgba(${rgb}, ${a2})`);
    g.addColorStop(1, `rgba(${rgb}, 0)`);
    return g;
  };
  const laneBeam = isDown
    ? ctx.createLinearGradient(0, Math.min(H, receptorY + 24), 0, 0)
    : ctx.createLinearGradient(0, receptorY - 24, 0, H);
  laneBeam.addColorStop(0, "rgba(56, 189, 248, 0.36)");
  laneBeam.addColorStop(0.42, "rgba(56, 189, 248, 0.16)");
  laneBeam.addColorStop(0.8, "rgba(59, 130, 246, 0.05)");
  laneBeam.addColorStop(1, "rgba(59, 130, 246, 0)");

  const hitGlow = ctx.createLinearGradient(0, receptorY - 10, 0, receptorY + 10);
  hitGlow.addColorStop(0, "rgba(56, 189, 248, 0)");
  hitGlow.addColorStop(0.5, "rgba(56, 189, 248, 0.16)");
  hitGlow.addColorStop(1, "rgba(56, 189, 248, 0)");

  const holdBeam = buildBeam("16, 185, 129", 0.42, 0.2, 0.05);
  const rollBeam = buildBeam("245, 158, 11", 0.42, 0.2, 0.05);
  const okFlash = buildBeam("16, 185, 129", 0.36, 0.14, 0.04);
  const ngFlash = buildBeam("255, 59, 92", 0.36, 0.14, 0.04);

  const buildPad = (rgb: string) => {
    const g = ctx.createLinearGradient(0, receptorY, 0, H);
    g.addColorStop(0, `rgba(${rgb}, 0.24)`);
    g.addColorStop(1, `rgba(${rgb}, 0.08)`);
    return g;
  };
  const padCyan = buildPad("56, 189, 248");
  const padHold = buildPad("16, 185, 129");
  const padRoll = buildPad("245, 158, 11");

  const next: CachedHorizonGradients = {
    H,
    receptorY,
    scrollDirection,
    topFadeH,
    topFade,
    bottomFadeH,
    bottomFade,
    laneBeam,
    hitGlow,
    holdBeam,
    rollBeam,
    okFlash,
    ngFlash,
    padCyan,
    padHold,
    padRoll,
  };
  horizonGradientCache.set(ctx, next);
  return next;
}

function drawTopHorizonFade(
  ctx: CanvasRenderingContext2D,
  startX: number,
  laneW: number,
  grads: CachedHorizonGradients,
): void {
  ctx.fillStyle = grads.topFade;
  ctx.fillRect(startX, 0, laneW * 4, grads.topFadeH);
}

function drawBottomHorizonFade(
  ctx: CanvasRenderingContext2D,
  startX: number,
  laneW: number,
  H: number,
  grads: CachedHorizonGradients,
): void {
  ctx.fillStyle = grads.bottomFade;
  ctx.fillRect(startX, H - grads.bottomFadeH, laneW * 4, grads.bottomFadeH);
}

export function drawChartCanvas({
  ctx,
  width: W,
  height: H,
  timeSec,
  beatPos,
  bpm = 150,
  speed,
  notes,
  mode,
  gameState,
  nowMs,
  isDesktopViewport,
  isPlaying = false,
  fullStage = false,
  dpr = 2,
  scrollDirection = "up",
}: RenderChartParams): void {
  const isDesktop = isDesktopViewport ?? W >= 420;
  const isDown = scrollDirection === "down";
  ctx.globalAlpha = 1;
  ctx.fillStyle = "#070A10";
  ctx.fillRect(0, 0, W, H);

  const { laneW, startX, arrowSize } = computeLaneGeometry(
    W,
    isDesktop,
    fullStage,
    H,
  );
  const holdLaneW = arrowSize / 0.74;
  const uiScale = Math.max(1, Math.min(1.5, arrowSize / 54));
  const receptorY = computeReceptorY(
    H,
    arrowSize,
    isDesktop,
    fullStage,
    scrollDirection,
    mode,
  );
  const edgeClearance = Math.max(12, isDown ? H - receptorY : receptorY);
  const pxPerBeat = computePxPerBeat(
    speed,
    H,
    receptorY,
    fullStage,
    bpm,
    scrollDirection,
  );
  const grads = getHorizonGradients(ctx, H, receptorY, scrollDirection);
  const watchAnim =
    mode === "watch" ? computeWatchAutoAnim(notes, timeSec) : null;

  // Lane rails & smooth decaying press beams, active hold conduits, and completion flashes
  const laneGlows: [number, number, number, number] = [0, 0, 0, 0];
  for (let c = 0; c < 4; c++) {
    const lx = startX + c * laneW;
    ctx.fillStyle =
      c % 2 === 0 ? "rgba(17,22,34,0.68)" : "rgba(12,16,26,0.68)";
    ctx.fillRect(lx, 0, laneW, H);

    const laneLit =
      mode === "play"
        ? Boolean(gameState?.pressedLanes[c])
        : Boolean(watchAnim?.pressed[c]);
    const glow = resolveChartLaneGlow(
      mode,
      isPlaying,
      laneLit,
      gameState?.lanePressMs[c] ?? 0,
      gameState?.laneReleaseMs[c] ?? 0,
      nowMs,
    );
    laneGlows[c] = glow;

    let laneHoldKind: "hold" | "roll" | null = null;
    if (mode === "play") {
      const holdEntry = gameState?.activeHolds[c];
      if (holdEntry && holdEntry.holdStatus === "active") {
        laneHoldKind = holdEntry.note.kind === "roll" ? "roll" : "hold";
      }
    } else if (watchAnim) {
      laneHoldKind = watchAnim.activeHoldKind[c];
    }

    if (glow > 0.01) {
      const beamRgb =
        laneHoldKind === "roll"
          ? "245, 158, 11"
          : laneHoldKind === "hold"
            ? "16, 185, 129"
            : "56, 189, 248";
      const beamGrad =
        laneHoldKind === "roll"
          ? grads.rollBeam
          : laneHoldKind === "hold"
            ? grads.holdBeam
            : grads.laneBeam;
      const padGrad =
        laneHoldKind === "roll"
          ? grads.padRoll
          : laneHoldKind === "hold"
            ? grads.padHold
            : grads.padCyan;

      ctx.save();
      ctx.globalAlpha = glow;
      ctx.fillStyle = beamGrad;
      if (isDown) {
        ctx.fillRect(lx + 1, 0, laneW - 2, receptorY);
        ctx.fillStyle = padGrad;
        ctx.fillRect(lx + 1, receptorY, laneW - 2, Math.max(0, H - receptorY));
      } else {
        ctx.fillRect(lx + 1, receptorY, laneW - 2, Math.max(0, H - receptorY));
        ctx.fillStyle = `rgba(${beamRgb}, 0.16)`;
        ctx.fillRect(lx + 1, 0, laneW - 2, receptorY);
      }

      if (!isDesktop || laneHoldKind !== null || glow < 0.99) {
        ctx.strokeStyle = `rgba(${beamRgb}, 0.5)`;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(lx + 1, receptorY);
        ctx.lineTo(
          lx + 1,
          isDown
            ? Math.max(0, receptorY * 0.16)
            : Math.min(H, receptorY + (H - receptorY) * 0.84),
        );
        ctx.moveTo(lx + laneW - 1, receptorY);
        ctx.lineTo(
          lx + laneW - 1,
          isDown
            ? Math.max(0, receptorY * 0.16)
            : Math.min(H, receptorY + (H - receptorY) * 0.84),
        );
        ctx.stroke();
      }
      ctx.restore();
    }

    if (mode === "play" && gameState) {
      const fb = gameState.holdFeedback[c];
      const fbAge = fb ? nowMs - fb.atMs : Infinity;
      if (fb && fbAge >= 0 && fbAge < 260) {
        const fbFade = Math.pow(1 - fbAge / 260, 1.4);
        ctx.save();
        ctx.globalAlpha = fbFade;
        ctx.fillStyle = fb.result === "ok" ? grads.okFlash : grads.ngFlash;
        ctx.fillRect(lx + 1, 0, laneW - 2, H);
        ctx.restore();
      }
    }

    ctx.strokeStyle = "rgba(31,41,59,0.55)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(lx, 0);
    ctx.lineTo(lx, H);
    ctx.stroke();
  }
  ctx.strokeStyle = "rgba(31,41,59,0.55)";
  ctx.beginPath();
  ctx.moveTo(startX + laneW * 4, 0);
  ctx.lineTo(startX + laneW * 4, H);
  ctx.stroke();

  // Beat & measure grid (advancing toward receptors in active scroll direction)
  const minBeat = isDown
    ? Math.max(0, Math.floor(beatPos - Math.max(0, H - receptorY) / pxPerBeat - 1))
    : Math.max(0, Math.floor(beatPos - 1));
  const maxBeat = isDown
    ? Math.ceil(beatPos + receptorY / pxPerBeat + 1)
    : Math.ceil(beatPos + (H - receptorY) / pxPerBeat + 1);
  const measureFontPx = Math.round(10 * uiScale);
  const measureOffsetPx = Math.round(28 * uiScale);
  ctx.font = `600 ${measureFontPx}px monospace`;
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  for (let b = minBeat; b <= maxBeat; b++) {
    const y = computeNoteY(b, beatPos, receptorY, pxPerBeat, scrollDirection);
    if (y < 0 || y > H) continue;
    const isMeasure = b % 4 === 0;
    ctx.strokeStyle = isMeasure
      ? "rgba(148,163,184,0.28)"
      : "rgba(51,65,85,0.22)";
    ctx.lineWidth = isMeasure ? 1.5 : 1;
    ctx.beginPath();
    ctx.moveTo(startX, y);
    ctx.lineTo(startX + laneW * 4, y);
    ctx.stroke();
    if (isMeasure && startX > measureOffsetPx + 4) {
      const hudClearY = !isDesktop && startX < 84 ? 50 : startX < 148 ? 34 : 0;
      if (y > hudClearY) {
        ctx.fillStyle = "rgba(148,163,184,0.55)";
        ctx.fillText(
          String(b / 4 + 1).padStart(3, "0"),
          startX - measureOffsetPx,
          y + Math.round(3 * uiScale),
        );
      }
    }
  }

  // Subtle glowing hit-line bar anchoring the receptor row in Play Along (silent direct-tap signifier)
  if (mode === "play") {
    ctx.save();
    ctx.fillStyle = grads.hitGlow;
    ctx.fillRect(startX, receptorY - 10, laneW * 4, 20);
    ctx.strokeStyle = "rgba(125, 211, 252, 0.24)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(startX, receptorY);
    ctx.lineTo(startX + laneW * 4, receptorY);
    ctx.stroke();
    ctx.restore();
  }

  // Steady receptor arrows with tactile press bounce, smoothly decaying hit rings, and active hold sparks
  for (let c = 0; c < 4; c++) {
    const cx = startX + (c + 0.5) * laneW;
    const pressed =
      mode === "play"
        ? Boolean(gameState?.pressedLanes[c])
        : Boolean(watchAnim?.pressed[c]);

    let activeHoldKind: "hold" | "roll" | null = null;
    if (mode === "play") {
      const holdEntry = gameState?.activeHolds[c];
      if (holdEntry && holdEntry.holdStatus === "active") {
        activeHoldKind = holdEntry.note.kind === "roll" ? "roll" : "hold";
      }
    } else if (watchAnim) {
      activeHoldKind = watchAnim.activeHoldKind[c];
    }

    let burstColor: string | null = null;
    let burstProgress = -1;
    if (mode === "play") {
      const burst = gameState?.laneBursts[c];
      const burstAge = burst ? nowMs - burst.atMs : Infinity;
      if (burst && burstAge >= 0 && burstAge < 190) {
        burstColor = burst.color;
        burstProgress = burstAge / 190;
      }
    } else if (watchAnim) {
      const ageSec = watchAnim.burstAgeSec[c];
      if (ageSec >= 0 && ageSec < 0.19) {
        burstColor = watchAnim.burstColor[c];
        burstProgress = ageSec / 0.19;
      }
    }

    if (activeHoldKind) {
      const sparkY = !isDesktop
        ? isDown
          ? receptorY - arrowSize * 0.34
          : receptorY + arrowSize * 0.34
        : receptorY;
      drawActiveHoldSparks(
        ctx,
        cx,
        sparkY,
        arrowSize,
        c,
        activeHoldKind,
        nowMs,
        edgeClearance,
        scrollDirection,
      );
    }

    const glow = laneGlows[c];
    if (mode === "play" && glow > 0.01) {
      const lx = startX + c * laneW;
      const barColor =
        activeHoldKind === "roll"
          ? "#F59E0B"
          : activeHoldKind === "hold"
            ? "#10B981"
            : burstColor && burstProgress >= 0 && burstProgress < 0.65
              ? burstColor
              : "#38BDF8";
      ctx.save();
      ctx.globalAlpha = Math.min(1, 0.85 * glow);
      ctx.fillStyle = barColor;
      ctx.fillRect(lx + 2, receptorY - 2, laneW - 4, 4);
      ctx.restore();
    }

    if (burstColor && burstProgress >= 0) {
      const easeOut = 1 - (1 - burstProgress) * (1 - burstProgress);
      const fade = (1 - burstProgress) * (1 - burstProgress);

      // Soft radial receptor impact bloom bounded inside receptor edge clearance
      ctx.save();
      const bloomR = Math.min(edgeClearance - 4, arrowSize * (0.68 + 0.3 * easeOut));
      const bloom = ctx.createRadialGradient(
        cx,
        receptorY,
        2,
        cx,
        receptorY,
        bloomR,
      );
      bloom.addColorStop(0, burstColor);
      bloom.addColorStop(1, "rgba(7, 10, 16, 0)");
      ctx.globalAlpha = fade * 0.34;
      ctx.fillStyle = bloom;
      ctx.beginPath();
      ctx.arc(cx, receptorY, bloomR, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      // Expanding StepMania-style arrow silhouette flash so hit arrows dissolve cleanly instead of popping out
      drawArrow(
        ctx,
        cx,
        receptorY,
        arrowSize * (1 + 0.32 * easeOut),
        c as 0 | 1 | 2 | 3,
        null,
        burstColor,
        fade * 0.82,
      );

      // Delicate outer shockwave ring
      ctx.save();
      ctx.strokeStyle = burstColor;
      ctx.globalAlpha = fade * 0.52;
      ctx.lineWidth = Math.max(2.2, arrowSize * 0.042) * (1 - burstProgress * 0.5);
      ctx.beginPath();
      ctx.arc(
        cx,
        receptorY,
        Math.min(edgeClearance - 6, arrowSize * (0.4 + 0.38 * easeOut)),
        0,
        Math.PI * 2,
      );
      ctx.stroke();
      ctx.restore();
    }

    const scale = isDesktop && pressed ? 0.94 : 1.0;
    const receptorSize = arrowSize * 1.03 * scale;
    const holdStroke =
      activeHoldKind === "roll"
        ? "#F59E0B"
        : activeHoldKind === "hold"
          ? "#10B981"
          : null;
    const holdFill =
      activeHoldKind === "roll"
        ? "rgba(245, 158, 11, 0.38)"
        : activeHoldKind === "hold"
          ? "rgba(16, 185, 129, 0.38)"
          : null;

    if (mode === "play" && glow > 0.05) {
      drawArrow(
        ctx,
        cx,
        receptorY,
        arrowSize * (1.1 + 0.08 * glow),
        c as 0 | 1 | 2 | 3,
        null,
        holdStroke ?? "#7DD3FC",
        0.48 * glow,
      );
    }

    const fillStyle =
      holdFill ??
      (glow > 0.05
        ? `rgba(56, 189, 248, ${(0.1 + 0.32 * glow).toFixed(3)})`
        : mode === "play"
          ? "rgba(148, 163, 184, 0.1)"
          : "rgba(148, 163, 184, 0.06)");
    const strokeStyle = holdStroke ?? (glow > 0.05 ? "#38BDF8" : "#64748B");

    drawArrow(
      ctx,
      cx,
      receptorY,
      receptorSize,
      c as 0 | 1 | 2 | 3,
      fillStyle,
      strokeStyle,
      0.95,
    );

    // Smooth quadratic hit-glow fade (no abrupt white outline snap or beat strobing)
    if (!pressed && !activeHoldKind && burstColor && burstProgress >= 0) {
      const fade = (1 - burstProgress) * (1 - burstProgress);
      drawArrow(
        ctx,
        cx,
        receptorY,
        receptorSize,
        c as 0 | 1 | 2 | 3,
        null,
        burstColor,
        fade * 0.65,
      );
    }
  }

  // Draw holds, arrows, mines, and live hit HUD
  if (mode === "play" && gameState) {
    drawPlayModeNotes(
      ctx,
      gameState.entries,
      notes,
      beatPos,
      pxPerBeat,
      startX,
      laneW,
      holdLaneW,
      arrowSize,
      receptorY,
      H,
      nowMs,
      dpr,
      grads,
      scrollDirection,
    );
    drawPlayHud(
      ctx,
      gameState,
      W,
      H,
      startX,
      laneW,
      arrowSize,
      receptorY,
      nowMs,
      isDesktop,
      fullStage,
      uiScale,
      scrollDirection,
    );

    // Crisp lane keycaps on desktop Play Along (bottom for upscroll, top for downscroll)
    if (isDesktop) {
      const showPairedKeys = laneW >= 54;
      const capW = showPairedKeys
        ? Math.min(laneW - 14, Math.max(50, Math.round(laneW * 0.62)))
        : 24;
      const capH = Math.max(22, Math.min(32, Math.round(laneW * 0.28)));
      const capFont = Math.max(11, Math.min(14, Math.round(laneW * 0.125)));
      const cy = isDown
        ? Math.round(capH / 2) + 10
        : H - Math.round(capH / 2) - 10;
      const pairedLabels = ["← D", "↓ F", "↑ J", "→ K"] as const;
      const shortLabels = ["D", "F", "J", "K"] as const;
      for (let c = 0; c < 4; c++) {
        const cx = startX + (c + 0.5) * laneW;
        const pressed = Boolean(gameState.pressedLanes[c]);
        const keyLabel = showPairedKeys ? pairedLabels[c] : shortLabels[c];
        ctx.save();
        ctx.globalAlpha = pressed ? 1 : isPlaying ? 0.62 : 0.96;
        ctx.fillStyle = pressed
          ? "rgba(56, 189, 248, 0.24)"
          : "rgba(11, 15, 24, 0.92)";
        ctx.strokeStyle = pressed ? "#38BDF8" : "rgba(148, 163, 184, 0.42)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        if (typeof ctx.roundRect === "function") {
          ctx.roundRect(cx - capW / 2, cy - capH / 2, capW, capH, 6);
        } else {
          ctx.rect(cx - capW / 2, cy - capH / 2, capW, capH);
        }
        ctx.fill();
        ctx.stroke();

        ctx.font = `700 ${capFont}px ui-monospace, SFMono-Regular, Menlo, monospace`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = pressed ? "#F8FAFC" : "#E2E8F0";
        ctx.fillText(keyLabel, cx, cy + 0.5);
        ctx.restore();
      }
    } else if (fullStage && !isDown) {
      // Mobile Full-Stage Upscroll: faint directional thumb guide chevrons anchored at ~80%
      // thumb arc (clear of 34px bottom gesture guard — never H - 56)
      const thumbPad = Math.max(76, Math.min(144, Math.round(H * 0.19)));
      const guideY = Math.max(receptorY + 48, H - thumbPad);
      if (guideY > receptorY + 32 && guideY < H - 40) {
        for (let c = 0; c < 4; c++) {
          const cx = startX + (c + 0.5) * laneW;
          const lit = Boolean(gameState.pressedLanes[c]);
          drawArrow(
            ctx,
            cx,
            guideY,
            Math.min(34, arrowSize * 0.46),
            c as 0 | 1 | 2 | 3,
            lit ? "rgba(56, 189, 248, 0.28)" : null,
            lit ? "rgba(125, 211, 252, 0.65)" : "rgba(148, 163, 184, 0.24)",
            lit ? 0.95 : 0.72,
            dpr,
          );
        }
      }
    }
  } else {
    drawWatchModeNotes(
      ctx,
      notes,
      timeSec,
      beatPos,
      pxPerBeat,
      startX,
      laneW,
      holdLaneW,
      arrowSize,
      receptorY,
      H,
      nowMs,
      dpr,
      grads,
      scrollDirection,
    );
    if (watchAnim) {
      drawWatchAutoHud(
        ctx,
        watchAnim,
        W,
        H,
        startX,
        laneW,
        arrowSize,
        receptorY,
        uiScale,
        scrollDirection,
      );
    }
  }
}

export function computeNoteCullMargin(arrowSize: number): number {
  const safeSize = Number.isFinite(arrowSize) && arrowSize > 0 ? arrowSize : 36;
  return Math.max(28, Math.ceil(safeSize * 0.62 + 8));
}

function computeNotePassAlpha(
  y: number,
  receptorY: number,
  H: number,
  scrollDirection: ScrollDirection,
  fadeFrac: number,
  exponent: number,
): number {
  const isDown = scrollDirection === "down";
  const passed = isDown ? y > receptorY : y < receptorY;
  if (!passed) return 1;
  const dist = isDown ? y - receptorY : receptorY - y;
  const span = Math.max(24, (isDown ? H - receptorY : receptorY) * fadeFrac);
  const passFrac = Math.min(1, dist / span);
  return Math.pow(1 - passFrac, exponent);
}

function drawWatchModeNotes(
  ctx: CanvasRenderingContext2D,
  notes: readonly ParsedNote[],
  timeSec: number,
  beatPos: number,
  pxPerBeat: number,
  startX: number,
  laneW: number,
  holdLaneW: number,
  arrowSize: number,
  receptorY: number,
  H: number,
  nowMs: number,
  dpr: number,
  grads: CachedHorizonGradients,
  scrollDirection: ScrollDirection = "up",
): void {
  const isDown = scrollDirection === "down";
  const cullMargin = computeNoteCullMargin(arrowSize);

  for (const n of notes) {
    if ((n.kind === "hold" || n.kind === "roll") && n.endBeat !== undefined) {
      const y1 = computeNoteY(n.beat, beatPos, receptorY, pxPerBeat, scrollDirection);
      if (isDown ? y1 < -cullMargin : y1 > H + cullMargin) break;
      if (n.endTimeSec !== undefined && timeSec > n.endTimeSec && timeSec > 0.01) {
        continue;
      }
      const y2 = computeNoteY(n.endBeat, beatPos, receptorY, pxPerBeat, scrollDirection);
      const visible = isDown ? y2 <= receptorY : y2 >= receptorY;
      if (visible) {
        const cx = startX + (n.col + 0.5) * laneW;
        const active = timeSec > 0.01 && timeSec >= n.timeSec;
        if (isDown) {
          const headY = active ? Math.min(receptorY, y1) : Math.min(H, y1);
          drawHoldOrRollBody(
            ctx,
            cx,
            y2,
            headY,
            holdLaneW,
            n.kind === "roll",
            active,
            false,
            scrollDirection,
          );
        } else {
          const topY = active ? Math.max(receptorY, y1) : Math.max(0, y1);
          drawHoldOrRollBody(
            ctx,
            cx,
            topY,
            y2,
            holdLaneW,
            n.kind === "roll",
            active,
            false,
            scrollDirection,
          );
        }
      }
    }
  }

  for (const n of notes) {
    const y = computeNoteY(n.beat, beatPos, receptorY, pxPerBeat, scrollDirection);
    if (isDown) {
      if (y < -cullMargin) break;
      if (y > H + cullMargin) continue;
    } else {
      if (y > H + cullMargin) break;
      if (y < -cullMargin) continue;
    }
    if (n.kind === "mine") {
      const cx = startX + (n.col + 0.5) * laneW;
      const alpha = computeNotePassAlpha(y, receptorY, H, scrollDirection, 0.88, 1.5);
      if (alpha <= 0.02) continue;
      drawMine(ctx, cx, y, arrowSize, nowMs, alpha);
      continue;
    }
    // Once hit at the receptor during playback, arrow dissolves cleanly into the expanding arrow flash
    if (timeSec > 0.01 && timeSec >= n.timeSec) continue;
    const cx = startX + (n.col + 0.5) * laneW;
    const alpha = computeNotePassAlpha(y, receptorY, H, scrollDirection, 0.88, 1.5);
    if (alpha <= 0.02) continue;
    drawArrow(
      ctx,
      cx,
      y,
      arrowSize,
      n.col,
      QUANT_COLORS[n.quant] ?? "#FF3B5C",
      "#06080C",
      alpha,
      dpr,
    );
  }

  drawTopHorizonFade(ctx, startX, laneW, grads);
  drawBottomHorizonFade(ctx, startX, laneW, H, grads);
}

function computeJudgeY(
  H: number,
  receptorY: number,
  arrowSize: number,
  uiScale: number,
  scrollDirection: ScrollDirection,
  preferredFrac: number,
  preferredOffsetPx: number,
): number {
  if (scrollDirection === "down") {
    const maxJudgeY = receptorY - Math.round(arrowSize * 0.8 + 64 * uiScale);
    const minJudgeY = Math.min(maxJudgeY, Math.round(58 * uiScale));
    return Math.max(
      minJudgeY,
      Math.min(
        maxJudgeY,
        Math.max(H * (1 - preferredFrac), receptorY - Math.round(preferredOffsetPx * uiScale)),
      ),
    );
  }
  const minJudgeY = receptorY + Math.round(arrowSize * 0.8 + 26);
  const maxJudgeY = Math.max(minJudgeY, H - Math.round(52 * uiScale));
  return Math.min(
    maxJudgeY,
    Math.max(
      minJudgeY,
      Math.min(H * preferredFrac, receptorY + Math.round(preferredOffsetPx * uiScale)),
    ),
  );
}

function drawWatchAutoHud(
  ctx: CanvasRenderingContext2D,
  anim: WatchAutoAnim,
  W: number,
  H: number,
  startX: number,
  laneW: number,
  arrowSize: number,
  receptorY: number,
  uiScale: number,
  scrollDirection: ScrollDirection = "up",
): void {
  const isDown = scrollDirection === "down";
  const badgeOffset = Math.round(arrowSize * 0.62 + 12);
  // Hold OK lane badges
  for (let c = 0; c < 4; c++) {
    const age = anim.holdOkAgeSec[c];
    if (age < 0 || age > 0.48) continue;
    const cx = startX + (c + 0.5) * laneW;
    ctx.save();
    ctx.globalAlpha = age > 0.32 ? Math.max(0, 1 - (age - 0.32) / 0.16) : 1;
    ctx.font = `800 ${Math.round(11 * uiScale)}px monospace`;
    ctx.textAlign = "center";
    ctx.fillStyle = "#10B981";
    ctx.fillText("OK", cx, isDown ? receptorY - badgeOffset : receptorY + badgeOffset);
    ctx.restore();
  }

  // Center MARVELOUS + live COMBO pop during Watch autoplay
  if (anim.combo >= 1 && anim.lastHitAgeSec >= 0 && anim.lastHitAgeSec < 0.68) {
    const ageMs = anim.lastHitAgeSec * 1000;
    const alpha = ageMs > 480 ? Math.max(0, 1 - (ageMs - 480) / 200) : 1;
    const popScale = ageMs < 85 ? 1.16 - (ageMs / 85) * 0.16 : 1.0;

    ctx.save();
    const watchJudgeY = computeJudgeY(
      H,
      receptorY,
      arrowSize,
      uiScale,
      scrollDirection,
      0.46,
      170,
    );
    ctx.translate(W / 2, watchJudgeY);
    ctx.scale(popScale, popScale);
    ctx.globalAlpha = alpha;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    ctx.font = `900 ${Math.round(18 * uiScale)}px system-ui, -apple-system, sans-serif`;
    ctx.lineWidth = Math.round(4 * uiScale);
    ctx.strokeStyle = "rgba(7, 10, 16, 0.85)";
    ctx.strokeText("MARVELOUS", 0, 0);
    ctx.fillStyle = "#38BDF8";
    ctx.fillText("MARVELOUS", 0, 0);

    const comboY = Math.round(26 * uiScale);
    ctx.font = `800 ${Math.round(22 * uiScale)}px monospace`;
    ctx.strokeText(String(anim.combo), 0, comboY);
    ctx.fillStyle = "#F8FAFC";
    ctx.fillText(String(anim.combo), 0, comboY);

    const labelY = Math.round(41 * uiScale);
    if (watchJudgeY + labelY + 6 <= H) {
      ctx.font = `700 ${Math.round(9 * uiScale)}px monospace`;
      ctx.fillStyle = "#94A3B8";
      ctx.fillText("COMBO", 0, labelY);
    }
    ctx.restore();
  }
}

function drawPlayModeNotes(
  ctx: CanvasRenderingContext2D,
  entries: readonly NotePlayEntry[],
  notes: readonly ParsedNote[],
  beatPos: number,
  pxPerBeat: number,
  startX: number,
  laneW: number,
  holdLaneW: number,
  arrowSize: number,
  receptorY: number,
  H: number,
  nowMs: number,
  dpr: number,
  grads: CachedHorizonGradients,
  scrollDirection: ScrollDirection = "up",
): void {
  const isDown = scrollDirection === "down";
  const cullMargin = computeNoteCullMargin(arrowSize);

  // Hold / roll bodies first
  for (const entry of entries) {
    const n = entry.note;
    if ((n.kind === "hold" || n.kind === "roll") && n.endBeat !== undefined) {
      const y1 = computeNoteY(n.beat, beatPos, receptorY, pxPerBeat, scrollDirection);
      if (isDown ? y1 < -cullMargin : y1 > H + cullMargin) break;
      if (entry.status === "skipped" || entry.holdStatus === "ok") continue;
      const y2 = computeNoteY(n.endBeat, beatPos, receptorY, pxPerBeat, scrollDirection);
      if (isDown ? y2 > H + cullMargin : y2 < -cullMargin) continue;

      const cx = startX + (n.col + 0.5) * laneW;
      const isRoll = n.kind === "roll";
      const dropped = entry.holdStatus === "ng" || entry.status === "missed";
      const active = entry.holdStatus === "active";

      if (isDown) {
        const headY = active ? Math.min(receptorY, y1) : Math.min(H, y1);
        drawHoldOrRollBody(
          ctx,
          cx,
          y2,
          headY,
          holdLaneW,
          isRoll,
          active,
          dropped,
          scrollDirection,
        );
      } else {
        const topY = active ? Math.max(receptorY, y1) : Math.max(0, y1);
        drawHoldOrRollBody(
          ctx,
          cx,
          topY,
          y2,
          holdLaneW,
          isRoll,
          active,
          dropped,
          scrollDirection,
        );
      }
    }
  }

  // Mines (not in playable entries, drawn from raw chart notes)
  for (const n of notes) {
    if (n.kind !== "mine") continue;
    const y = computeNoteY(n.beat, beatPos, receptorY, pxPerBeat, scrollDirection);
    if (isDown) {
      if (y < -cullMargin) break;
      if (y > H + cullMargin) continue;
    } else {
      if (y > H + cullMargin) break;
      if (y < -cullMargin) continue;
    }
    const cx = startX + (n.col + 0.5) * laneW;
    const alpha = computeNotePassAlpha(y, receptorY, H, scrollDirection, 0.88, 1.5);
    if (alpha <= 0.02) continue;
    drawMine(ctx, cx, y, arrowSize, nowMs, alpha);
  }

  // Note arrows: missed arrows glide past the receptors and melt smoothly into the exit horizon
  for (const entry of entries) {
    const n = entry.note;
    const y = computeNoteY(n.beat, beatPos, receptorY, pxPerBeat, scrollDirection);
    if (isDown) {
      if (y < -cullMargin) break;
      if (entry.status === "hit" || entry.status === "skipped") continue;
      if (y > H + cullMargin) continue;
    } else {
      if (y > H + cullMargin) break;
      if (entry.status === "hit" || entry.status === "skipped") continue;
      if (y < -cullMargin) continue;
    }

    const cx = startX + (n.col + 0.5) * laneW;
    const alpha = computeNotePassAlpha(y, receptorY, H, scrollDirection, 0.92, 1.45);
    if (alpha <= 0.02) continue;

    drawArrow(
      ctx,
      cx,
      y,
      arrowSize,
      n.col,
      QUANT_COLORS[n.quant] ?? "#FF3B5C",
      "#06080C",
      alpha,
      dpr,
    );
  }

  // Soft top/bottom horizon vignettes over the 4 lanes so arrows enter and exit cleanly
  drawTopHorizonFade(ctx, startX, laneW, grads);
  drawBottomHorizonFade(ctx, startX, laneW, H, grads);
}

function drawPlayHud(
  ctx: CanvasRenderingContext2D,
  gameState: GameState,
  W: number,
  H: number,
  startX: number,
  laneW: number,
  arrowSize: number,
  receptorY: number,
  nowMs: number,
  isDesktop: boolean,
  fullStage: boolean,
  uiScale: number,
  scrollDirection: ScrollDirection = "up",
): void {
  const isDown = scrollDirection === "down";
  const badgeOffset = !isDesktop
    ? Math.round(arrowSize * 1.12)
    : Math.round(arrowSize * 0.62 + 12);
  // Hold OK / NG micro-badges per lane (lifted well above thumb on mobile)
  for (let c = 0; c < 4; c++) {
    const fb = gameState.holdFeedback[c];
    if (!fb) continue;
    const age = nowMs - fb.atMs;
    if (age < 0 || age > 480) continue;
    const cx = startX + (c + 0.5) * laneW;
    ctx.save();
    ctx.globalAlpha = age > 320 ? Math.max(0, 1 - (age - 320) / 160) : 1;
    ctx.font = `800 ${Math.round((!isDesktop ? 14 : 11) * uiScale)}px monospace`;
    ctx.textAlign = "center";
    ctx.lineWidth = 4;
    ctx.strokeStyle = "rgba(7, 10, 16, 0.9)";
    const label = fb.result === "ok" ? "OK" : "NG";
    const by = isDown ? receptorY - badgeOffset : receptorY + badgeOffset;
    ctx.strokeText(label, cx, by);
    ctx.fillStyle = fb.result === "ok" ? "#34D399" : "#FF3B5C";
    ctx.fillText(label, cx, by);
    ctx.restore();
  }

  // Center Judgment + Combo pop (with cyan/gold flare on active FC / 25+ milestones)
  const last = gameState.lastJudgment;
  const milestone = gameState.milestoneCombo;
  const milestoneAge = milestone ? nowMs - milestone.atMs : Infinity;
  const milestoneActive = milestone !== null && milestoneAge >= 0 && milestoneAge < 650;

  if (last) {
    const age = nowMs - last.atMs;
    if (age >= 0 && age < 680) {
      const meta = JUDGMENT_META[last.judgment];
      const alpha = age > 480 ? Math.max(0, 1 - (age - 480) / 200) : 1;
      const popScale = age < 85 ? 1.18 - (age / 85) * 0.18 : 1.0;

      ctx.save();
      const mobileFullStage = !isDesktop && fullStage;
      const playJudgeY = mobileFullStage
        ? isDown
          ? Math.round(Math.min(receptorY - 96, Math.max(88, H * 0.36)))
          : Math.round(Math.min(H - 140, Math.max(receptorY + 96, H * 0.6)))
        : computeJudgeY(
            H,
            receptorY,
            arrowSize,
            uiScale,
            scrollDirection,
            0.44,
            168,
          );
      ctx.translate(W / 2, playJudgeY);
      ctx.scale(popScale, popScale);
      ctx.globalAlpha = alpha;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      // Subtle dark backing halo for contrast over dense streams
      ctx.font = `900 ${Math.round(18 * uiScale)}px system-ui, -apple-system, sans-serif`;
      ctx.lineWidth = Math.round(4 * uiScale);
      ctx.strokeStyle = "rgba(7, 10, 16, 0.85)";
      ctx.strokeText(meta.label, 0, 0);
      ctx.fillStyle = meta.color;
      ctx.fillText(meta.label, 0, 0);

      if (gameState.combo >= 1) {
        const activeFc =
          gameState.counts.miss === 0 &&
          gameState.ngCount === 0 &&
          gameState.combo >= 25;
        const flareScale = milestoneActive
          ? 1 + 0.14 * (1 - milestoneAge / 650)
          : 1;
        const comboColor = milestoneActive
          ? "#FBBF24"
          : activeFc
            ? gameState.counts.great === 0 && gameState.counts.good === 0
              ? "#7DD3FC"
              : "#34D399"
            : "#F8FAFC";

        ctx.save();
        ctx.translate(0, Math.round(26 * uiScale));
        ctx.scale(flareScale, flareScale);
        ctx.font = `800 ${Math.round(22 * uiScale)}px monospace`;
        ctx.strokeText(String(gameState.combo), 0, 0);
        ctx.fillStyle = comboColor;
        ctx.fillText(String(gameState.combo), 0, 0);
        ctx.restore();

        const labelY = Math.round(41 * uiScale);
        if (playJudgeY + labelY + 6 <= H) {
          ctx.font = `700 ${Math.round(9 * uiScale)}px monospace`;
          ctx.fillStyle = milestoneActive
            ? "#FBBF24"
            : activeFc
              ? "#7DD3FC"
              : "#94A3B8";
          ctx.fillText("COMBO", 0, labelY);
        }
      }
      ctx.restore();
    }
  }

  // Quiet borderless live accuracy readout on inline Play Along only
  // (Full-Stage Zen HUD owns Top-Left Accuracy % so it is never duplicated on canvas)
  if (!fullStage && gameState.judgedCount > 0) {
    const acc = `${computeAccuracyPct(gameState).toFixed(1)}%`;
    ctx.save();
    ctx.font = "600 12px monospace";
    ctx.fillStyle = "#CBD5E1";
    ctx.textBaseline = "top";
    if (isDesktop) {
      ctx.textAlign = "right";
      ctx.fillText(acc, W - 12, 11);
    } else {
      ctx.textAlign = "left";
      ctx.fillText(acc, 12, 28);
    }
    ctx.restore();
  }
}
