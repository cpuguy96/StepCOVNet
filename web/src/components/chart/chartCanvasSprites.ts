import type { ParsedNote } from "./SmParser";
import type { ScrollDirection } from "./chartCanvasGeometry";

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

export function drawMine(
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

export function drawHoldOrRollBody(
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

export interface WatchAutoAnim {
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

export function computeWatchAutoAnim(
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

export function drawActiveHoldSparks(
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

export interface CachedHorizonGradients {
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

export function getHorizonGradients(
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

export function drawTopHorizonFade(
  ctx: CanvasRenderingContext2D,
  startX: number,
  laneW: number,
  grads: CachedHorizonGradients,
): void {
  ctx.fillStyle = grads.topFade;
  ctx.fillRect(startX, 0, laneW * 4, grads.topFadeH);
}

export function drawBottomHorizonFade(
  ctx: CanvasRenderingContext2D,
  startX: number,
  laneW: number,
  H: number,
  grads: CachedHorizonGradients,
): void {
  ctx.fillStyle = grads.bottomFade;
  ctx.fillRect(startX, H - grads.bottomFadeH, laneW * 4, grads.bottomFadeH);
}
