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
): void {
  const isSolidNote = fill !== null && !fill.startsWith("rgba");
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(ARROW_ANGLES[col]);
  ctx.globalAlpha = alpha;
  ctx.lineJoin = "round";

  traceArrowPath(ctx, size);
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (isSolidNote) {
    // Crisp dark arcade outline
    ctx.strokeStyle = stroke ?? "#06080C";
    ctx.lineWidth = 2.4;
    ctx.stroke();

    // Subtle bright inner edge highlight for fast-stream legibility
    traceArrowPath(ctx, size * 0.86);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
    ctx.lineWidth = 1.1;
    ctx.stroke();

    // Luminous inner chevron (0.54x scale)
    traceArrowPath(ctx, size * 0.54);
    ctx.fillStyle = "rgba(255, 255, 255, 0.36)";
    ctx.fill();
  } else if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  ctx.restore();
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
): void {
  const right = left + width;
  const bottom = top + height;
  const r = Math.min(capR, width / 2, height);
  ctx.beginPath();
  ctx.moveTo(left, top);
  ctx.lineTo(right, top);
  ctx.lineTo(right, bottom - r);
  ctx.arcTo(right, bottom, right - r, bottom, r);
  ctx.lineTo(left + r, bottom);
  ctx.arcTo(left, bottom, left, bottom - r, r);
  ctx.closePath();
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
): void {
  const bodyH = y2 - topY;
  if (bodyH <= 0.5) return;

  const halfW = laneW * 0.21;
  const bodyW = halfW * 2;
  const left = cx - halfW;
  const capR = Math.min(halfW, bodyH);

  ctx.save();
  traceHoldBodyPath(ctx, left, topY, bodyW, bodyH, capR);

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
    ctx.fillRect(cx - railW / 2, topY, railW, railH);
  }

  // Crisp diagonal stripe chevrons on rolls (#F59E0B)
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
      ctx.moveTo(left - 2, sy + chevDepth);
      ctx.lineTo(cx, sy);
      ctx.lineTo(left + bodyW + 2, sy + chevDepth);
    }
    ctx.stroke();
  }

  ctx.restore();

  // Outer hold/roll rim
  traceHoldBodyPath(ctx, left, topY, bodyW, bodyH, capR);
  ctx.strokeStyle = dropped
    ? "rgba(148, 163, 184, 0.35)"
    : isRoll
      ? "#F59E0B"
      : "#10B981";
  ctx.lineWidth = active ? 2.4 : 1.8;
  ctx.stroke();
  ctx.restore();
}

export interface RenderChartParams {
  ctx: CanvasRenderingContext2D;
  width: number;
  height: number;
  timeSec: number;
  beatPos: number;
  speed: number;
  notes: readonly ParsedNote[];
  mode: "watch" | "play";
  gameState: GameState | null;
  nowMs: number;
  isDesktopViewport?: boolean;
  isPlaying?: boolean;
  fullStage?: boolean;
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
  laneW: number,
  col: number,
  kind: "hold" | "roll",
  nowMs: number,
): void {
  const isRoll = kind === "roll";
  const effW = Math.min(laneW, 76);
  const glowR = effW * 0.62;
  const pulse = 0.85 + 0.15 * Math.sin(nowMs * 0.018 + col);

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
    const dist = effW * (0.14 + phase * 0.44);
    const sx = cx + Math.cos(angle) * dist;
    const sy = receptorY + Math.sin(angle) * dist * 0.72 + phase * 7;
    const radius = (1 - phase) * 2.2 + 0.6;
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
): { laneW: number; startX: number; arrowSize: number } {
  const maxLaneW = isDesktop ? (fullStage ? 78 : 68) : fullStage ? 108 : 76;
  const sideMargin = isDesktop ? 64 : fullStage ? 12 : 36;
  const laneW = Math.max(16, Math.min(maxLaneW, (width - sideMargin) / 4));
  const startX = (width - laneW * 4) / 2;
  const arrowSize = Math.min(laneW * 0.62, 50);
  return { laneW, startX, arrowSize };
}

export function computePxPerBeat(
  speed: number,
  height: number,
  receptorY: number,
): number {
  const runway = Math.max(120, height - receptorY);
  // Normalize scroll distance proportionally to runway height so full-screen
  // playfields (1080p, 1440p, mobile stage) show the same clean ~3.7 beats at 1.5x
  // with wider arrow spacing instead of piling 15–30 notes onto tall monitors.
  const runwayScale = Math.max(1, runway / 300);
  return 54 * speed * runwayScale;
}

function drawTopHorizonFade(
  ctx: CanvasRenderingContext2D,
  startX: number,
  laneW: number,
): void {
  ctx.save();
  const topFade = ctx.createLinearGradient(0, 0, 0, 26);
  topFade.addColorStop(0, "rgba(7, 10, 16, 0.96)");
  topFade.addColorStop(1, "rgba(7, 10, 16, 0)");
  ctx.fillStyle = topFade;
  ctx.fillRect(startX, 0, laneW * 4, 26);
  ctx.restore();
}

function drawBottomHorizonFade(
  ctx: CanvasRenderingContext2D,
  startX: number,
  laneW: number,
  H: number,
): void {
  const fadeH = Math.min(34, Math.max(16, H * 0.08));
  ctx.save();
  const bottomFade = ctx.createLinearGradient(0, H - fadeH, 0, H);
  bottomFade.addColorStop(0, "rgba(7, 10, 16, 0)");
  bottomFade.addColorStop(1, "rgba(7, 10, 16, 0.88)");
  ctx.fillStyle = bottomFade;
  ctx.fillRect(startX, H - fadeH, laneW * 4, fadeH);
  ctx.restore();
}

export function drawChartCanvas({
  ctx,
  width: W,
  height: H,
  timeSec,
  beatPos,
  speed,
  notes,
  mode,
  gameState,
  nowMs,
  isDesktopViewport,
  isPlaying = false,
  fullStage = false,
}: RenderChartParams): void {
  const isDesktop = isDesktopViewport ?? W >= 420;
  ctx.fillStyle = "#070A10";
  ctx.fillRect(0, 0, W, H);

  const { laneW, startX, arrowSize } = computeLaneGeometry(
    W,
    isDesktop,
    fullStage,
  );
  const holdLaneW = Math.min(laneW, 76);
  const receptorY =
    H < 240 ? Math.max(44, Math.round(H * 0.25)) : isDesktop ? 62 : 72;
  const pxPerBeat = computePxPerBeat(speed, H, receptorY);
  const watchAnim =
    mode === "watch" ? computeWatchAutoAnim(notes, timeSec) : null;

  // Lane rails & active press beams (shown in both Play Along and Watch autoplay)
  for (let c = 0; c < 4; c++) {
    const lx = startX + c * laneW;
    ctx.fillStyle =
      c % 2 === 0 ? "rgba(17,22,34,0.68)" : "rgba(12,16,26,0.68)";
    ctx.fillRect(lx, 0, laneW, H);

    const laneLit =
      mode === "play"
        ? Boolean(gameState?.pressedLanes[c])
        : Boolean(watchAnim?.pressed[c]);
    if (laneLit) {
      const grad = ctx.createLinearGradient(0, receptorY - 24, 0, H);
      grad.addColorStop(0, "rgba(56, 189, 248, 0.22)");
      grad.addColorStop(0.55, "rgba(59, 130, 246, 0.08)");
      grad.addColorStop(1, "rgba(59, 130, 246, 0)");
      ctx.fillStyle = grad;
      ctx.fillRect(lx + 1, 0, laneW - 2, H);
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

  // Beat & measure grid (advancing downward for upscroll)
  const minBeat = Math.max(0, Math.floor(beatPos - 1));
  const maxBeat = Math.ceil(beatPos + (H - receptorY) / pxPerBeat + 1);
  ctx.font = "600 10px monospace";
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  for (let b = minBeat; b <= maxBeat; b++) {
    const y = receptorY + (b - beatPos) * pxPerBeat;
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
    if (isMeasure && startX > 30) {
      const hudClearY = !isDesktop && startX < 84 ? 50 : startX < 148 ? 34 : 0;
      if (y > hudClearY) {
        ctx.fillStyle = "rgba(148,163,184,0.55)";
        ctx.fillText(String(b / 4 + 1).padStart(3, "0"), startX - 28, y + 3);
      }
    }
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
      drawActiveHoldSparks(ctx, cx, receptorY, laneW, c, activeHoldKind, nowMs);
    }

    if (burstColor && burstProgress >= 0) {
      const easeOut = 1 - (1 - burstProgress) * (1 - burstProgress);
      const fade = (1 - burstProgress) * (1 - burstProgress);

      // Soft radial receptor impact bloom (capped to avoid top-edge clipping on wide mobile lanes)
      ctx.save();
      const bloomR = holdLaneW * (0.48 + 0.22 * easeOut);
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
      ctx.lineWidth = 2.2 * (1 - burstProgress * 0.5);
      ctx.beginPath();
      ctx.arc(
        cx,
        receptorY,
        Math.min(laneW, 78) * (0.28 + 0.28 * easeOut),
        0,
        Math.PI * 2,
      );
      ctx.stroke();
      ctx.restore();
    }

    const scale = pressed ? 0.92 : 1.0;
    const receptorSize = Math.min(laneW * 0.64, 52) * scale;
    const holdStroke =
      activeHoldKind === "roll"
        ? "#F59E0B"
        : activeHoldKind === "hold"
          ? "#10B981"
          : null;
    const holdFill =
      activeHoldKind === "roll"
        ? "rgba(245, 158, 11, 0.28)"
        : activeHoldKind === "hold"
          ? "rgba(16, 185, 129, 0.28)"
          : null;

    const fillStyle =
      holdFill ??
      (pressed
        ? "rgba(56, 189, 248, 0.28)"
        : mode === "play"
          ? "rgba(148, 163, 184, 0.1)"
          : "rgba(148, 163, 184, 0.06)");
    const strokeStyle = holdStroke ?? (pressed ? "#38BDF8" : "#64748B");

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
    );
    drawPlayHud(
      ctx,
      gameState,
      W,
      H,
      startX,
      laneW,
      receptorY,
      nowMs,
      isDesktop,
      fullStage,
    );

    // Crisp bottom-of-lane keycaps on desktop Play Along (paired arrow + letter under each lane; softens while playing, lights up on press)
    if (isDesktop) {
      const showPairedKeys = laneW >= 54;
      const capW = showPairedKeys ? Math.min(laneW - 12, 50) : 24;
      const capH = 22;
      const cy = H - 20;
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
          ctx.roundRect(cx - capW / 2, cy - capH / 2, capW, capH, 5);
        } else {
          ctx.rect(cx - capW / 2, cy - capH / 2, capW, capH);
        }
        ctx.fill();
        ctx.stroke();

        ctx.font = "700 11px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = pressed ? "#F8FAFC" : "#E2E8F0";
        ctx.fillText(keyLabel, cx, cy + 0.5);
        ctx.restore();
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
    );
    if (watchAnim) {
      drawWatchAutoHud(ctx, watchAnim, W, H, startX, laneW, receptorY);
    }
  }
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
): void {
  for (const n of notes) {
    if ((n.kind === "hold" || n.kind === "roll") && n.endBeat !== undefined) {
      if (n.endTimeSec !== undefined && timeSec > n.endTimeSec && timeSec > 0.01) {
        continue;
      }
      const y1 = receptorY + (n.beat - beatPos) * pxPerBeat;
      const y2 = receptorY + (n.endBeat - beatPos) * pxPerBeat;
      if (y2 >= receptorY && y1 <= H + 20) {
        const cx = startX + (n.col + 0.5) * laneW;
        const active = timeSec > 0.01 && timeSec >= n.timeSec;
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
        );
      }
    }
  }

  for (const n of notes) {
    const y = receptorY + (n.beat - beatPos) * pxPerBeat;
    if (n.kind === "mine") {
      if (y < -20 || y > H + 28) continue;
      const cx = startX + (n.col + 0.5) * laneW;
      const passFrac =
        y < receptorY ? Math.min(1, (receptorY - y) / (receptorY * 0.88)) : 0;
      const alpha = passFrac > 0 ? Math.pow(1 - passFrac, 1.5) : 1;
      if (alpha <= 0.02) continue;
      drawMine(ctx, cx, y, arrowSize, nowMs, alpha);
      continue;
    }
    // Once hit at the receptor during playback, arrow dissolves cleanly into the expanding arrow flash
    if (timeSec > 0.01 && timeSec >= n.timeSec) continue;
    if (y < -20 || y > H + 28) continue;
    const cx = startX + (n.col + 0.5) * laneW;
    const passFrac =
      y < receptorY ? Math.min(1, (receptorY - y) / (receptorY * 0.88)) : 0;
    const alpha = passFrac > 0 ? Math.pow(1 - passFrac, 1.5) : 1;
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
    );
  }

  drawTopHorizonFade(ctx, startX, laneW);
  drawBottomHorizonFade(ctx, startX, laneW, H);
}

function drawWatchAutoHud(
  ctx: CanvasRenderingContext2D,
  anim: WatchAutoAnim,
  W: number,
  H: number,
  startX: number,
  laneW: number,
  receptorY: number,
): void {
  // Hold OK lane badges
  for (let c = 0; c < 4; c++) {
    const age = anim.holdOkAgeSec[c];
    if (age < 0 || age > 0.48) continue;
    const cx = startX + (c + 0.5) * laneW;
    ctx.save();
    ctx.globalAlpha = age > 0.32 ? Math.max(0, 1 - (age - 0.32) / 0.16) : 1;
    ctx.font = "800 11px monospace";
    ctx.textAlign = "center";
    ctx.fillStyle = "#10B981";
    ctx.fillText("OK", cx, receptorY + 36);
    ctx.restore();
  }

  // Center MARVELOUS + live COMBO pop during Watch autoplay
  if (anim.combo >= 1 && anim.lastHitAgeSec >= 0 && anim.lastHitAgeSec < 0.68) {
    const ageMs = anim.lastHitAgeSec * 1000;
    const alpha = ageMs > 480 ? Math.max(0, 1 - (ageMs - 480) / 200) : 1;
    const popScale = ageMs < 85 ? 1.16 - (ageMs / 85) * 0.16 : 1.0;

    ctx.save();
    const minJudgeY = receptorY + 52;
    const maxJudgeY = Math.max(minJudgeY, H - 50);
    const watchJudgeY = Math.min(
      maxJudgeY,
      Math.max(minJudgeY, Math.min(H * 0.5, receptorY + 170)),
    );
    ctx.translate(W / 2, watchJudgeY);
    ctx.scale(popScale, popScale);
    ctx.globalAlpha = alpha;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    ctx.font = "900 18px system-ui, -apple-system, sans-serif";
    ctx.lineWidth = 4;
    ctx.strokeStyle = "rgba(7, 10, 16, 0.85)";
    ctx.strokeText("MARVELOUS", 0, 0);
    ctx.fillStyle = "#38BDF8";
    ctx.fillText("MARVELOUS", 0, 0);

    ctx.font = "800 22px monospace";
    ctx.strokeText(String(anim.combo), 0, 26);
    ctx.fillStyle = "#F8FAFC";
    ctx.fillText(String(anim.combo), 0, 26);

    if (watchJudgeY + 46 <= H) {
      ctx.font = "700 9px monospace";
      ctx.fillStyle = "#94A3B8";
      ctx.fillText("COMBO", 0, 41);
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
): void {
  // Hold / roll bodies first
  for (const entry of entries) {
    if (entry.status === "skipped") continue;
    const n = entry.note;
    if ((n.kind === "hold" || n.kind === "roll") && n.endBeat !== undefined) {
      if (entry.holdStatus === "ok") continue;
      const y1 = receptorY + (n.beat - beatPos) * pxPerBeat;
      const y2 = receptorY + (n.endBeat - beatPos) * pxPerBeat;
      if (y2 < -16 || y1 > H + 20) continue;

      const cx = startX + (n.col + 0.5) * laneW;
      const topY = entry.holdStatus === "active" ? Math.max(receptorY, y1) : Math.max(0, y1);
      const isRoll = n.kind === "roll";
      const dropped = entry.holdStatus === "ng" || entry.status === "missed";
      const active = entry.holdStatus === "active";

      drawHoldOrRollBody(ctx, cx, topY, y2, holdLaneW, isRoll, active, dropped);
    }
  }

  // Mines (not in playable entries, drawn from raw chart notes)
  for (const n of notes) {
    if (n.kind !== "mine") continue;
    const y = receptorY + (n.beat - beatPos) * pxPerBeat;
    if (y < -20 || y > H + 28) continue;
    const cx = startX + (n.col + 0.5) * laneW;
    const passFrac =
      y < receptorY ? Math.min(1, (receptorY - y) / (receptorY * 0.88)) : 0;
    const alpha = passFrac > 0 ? Math.pow(1 - passFrac, 1.5) : 1;
    if (alpha <= 0.02) continue;
    drawMine(ctx, cx, y, arrowSize, nowMs, alpha);
  }

  // Note arrows: missed arrows glide past the receptors and melt smoothly into the top horizon
  for (const entry of entries) {
    if (entry.status === "hit" || entry.status === "skipped") continue;
    const n = entry.note;
    const y = receptorY + (n.beat - beatPos) * pxPerBeat;
    if (y < -20 || y > H + 28) continue;

    const cx = startX + (n.col + 0.5) * laneW;
    const passFrac =
      y < receptorY ? Math.min(1, (receptorY - y) / (receptorY * 0.92)) : 0;
    const alpha = passFrac > 0 ? Math.pow(1 - passFrac, 1.45) : 1;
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
    );
  }

  // Soft top/bottom horizon vignettes over the 4 lanes so arrows enter and exit cleanly
  drawTopHorizonFade(ctx, startX, laneW);
  drawBottomHorizonFade(ctx, startX, laneW, H);
}

function drawPlayHud(
  ctx: CanvasRenderingContext2D,
  gameState: GameState,
  W: number,
  H: number,
  startX: number,
  laneW: number,
  receptorY: number,
  nowMs: number,
  isDesktop: boolean,
  fullStage: boolean,
): void {
  // Hold OK / NG micro-badges per lane
  for (let c = 0; c < 4; c++) {
    const fb = gameState.holdFeedback[c];
    if (!fb) continue;
    const age = nowMs - fb.atMs;
    if (age < 0 || age > 480) continue;
    const cx = startX + (c + 0.5) * laneW;
    ctx.save();
    ctx.globalAlpha = age > 320 ? Math.max(0, 1 - (age - 320) / 160) : 1;
    ctx.font = "800 11px monospace";
    ctx.textAlign = "center";
    ctx.fillStyle = fb.result === "ok" ? "#10B981" : "#FF3B5C";
    ctx.fillText(fb.result === "ok" ? "OK" : "NG", cx, receptorY + 36);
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
      const minJudgeY = receptorY + 52;
      const maxJudgeY = Math.max(minJudgeY, H - 50);
      const playJudgeY = Math.min(
        maxJudgeY,
        Math.max(minJudgeY, Math.min(H * 0.46, receptorY + 168)),
      );
      ctx.translate(W / 2, playJudgeY);
      ctx.scale(popScale, popScale);
      ctx.globalAlpha = alpha;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      // Subtle dark backing halo for contrast over dense streams
      ctx.font = "900 18px system-ui, -apple-system, sans-serif";
      ctx.lineWidth = 4;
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
          ? "#FACC15"
          : activeFc
            ? gameState.counts.great === 0 && gameState.counts.good === 0
              ? "#FDE047"
              : "#7DD3FC"
            : "#F8FAFC";

        ctx.save();
        ctx.translate(0, 26);
        ctx.scale(flareScale, flareScale);
        ctx.font = "800 22px monospace";
        ctx.strokeText(String(gameState.combo), 0, 0);
        ctx.fillStyle = comboColor;
        ctx.fillText(String(gameState.combo), 0, 0);
        ctx.restore();

        if (playJudgeY + 46 <= H) {
          ctx.font = "700 9px monospace";
          ctx.fillStyle = milestoneActive
            ? "#FDE047"
            : activeFc
              ? "#7DD3FC"
              : "#94A3B8";
          ctx.fillText("COMBO", 0, 41);
        }
      }
      ctx.restore();
    }
  }

  // Quiet borderless live accuracy readout (top-right on desktop or full stage where no canvas speed pill exists; under top-left BPM/Lv on mobile inline)
  if (gameState.judgedCount > 0) {
    const acc = `${computeAccuracyPct(gameState).toFixed(1)}%`;
    ctx.save();
    ctx.font = "600 11px monospace";
    ctx.fillStyle = "#CBD5E1";
    ctx.textBaseline = "top";
    if (isDesktop || fullStage) {
      ctx.textAlign = "right";
      ctx.fillText(acc, W - 12, 11);
    } else {
      ctx.textAlign = "left";
      ctx.fillText(acc, 12, 28);
    }
    ctx.restore();
  }
}
