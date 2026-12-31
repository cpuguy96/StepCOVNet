/**
 * Purpose-built high-DPI Canvas2D rhythm-game renderer for StepCOVNet Mobile.
 * Supports both Downscroll (arrows fall into bottom thumb receptors) and
 * Upscroll (arrows rise into top receptors), gapless full-column neon press beams,
 * hold/roll body clamping on both scroll directions, subtle thumb guide chevrons,
 * and center-stage upper-middle Judgment/Combo feedback.
 */
import { drawArrow } from "@chart/ChartCanvasRenderer";
import {
  JUDGMENT_META,
  type GameState,
  type LaneIndex,
  type NotePlayEntry,
} from "@chart/GameEngine";
import type { ParsedNote, Quantization } from "@chart/SmParser";
import type { ScrollDirection } from "../types/song";

/**
 * DDR/ITG-inspired quantization palette tuned for high contrast on dark obsidian.
 * 4th: red, 8th: blue, 12th: purple, 16th: yellow, 24th+: teal.
 */
export const MOBILE_QUANT_COLORS: Record<Quantization, string> = {
  4: "#FF3B5C",
  8: "#3B82F6",
  12: "#A855F7",
  16: "#FACC15",
  24: "#14B8A6",
  32: "#14B8A6",
  48: "#14B8A6",
};

const MIN_RECEPTOR_HEIGHT = 240;

/**
 * Compute the vertical receptor hit-line coordinate for the active scroll direction.
 * - Downscroll: Hoober thumb sweet-spot (~79-80% of playfield height, bottom clearance
 *   clamped to 76..144px so receptors sit strictly clear of the 34px gesture guard).
 * - Upscroll: mirrored upper sightline (~19% of playfield height) cleanly below Zen HUD.
 */
export function computeMobileReceptorY(
  height: number,
  scrollDirection: ScrollDirection,
): number {
  const safeH = Number.isFinite(height) && height > 0 ? height : 640;
  if (scrollDirection === "down") {
    if (safeH < MIN_RECEPTOR_HEIGHT) {
      return Math.round(safeH * 0.78);
    }
    const bottomClearance = Math.max(76, Math.min(144, Math.round(safeH * 0.19)));
    return Math.round(Math.max(120, safeH - bottomClearance));
  }
  if (safeH < MIN_RECEPTOR_HEIGHT) {
    return Math.round(safeH * 0.22);
  }
  return Math.round(Math.max(72, Math.min(168, safeH * 0.19)));
}

/**
 * Compute the bottom thumb-guide chevron Y coordinate for Upscroll (~80% height),
 * strictly clear of the 34px Android/iOS home gesture guard.
 */
export function computeUpscrollThumbGuideY(
  height: number,
  receptorY: number,
): number {
  const safeH = Number.isFinite(height) && height > 0 ? height : 640;
  const bottomClearance = Math.max(76, Math.min(144, Math.round(safeH * 0.19)));
  return Math.round(Math.max(receptorY + 48, safeH - bottomClearance));
}

/**
 * Map a musical beat position to vertical canvas Y coordinate.
 * - Downscroll: upcoming notes (noteBeat > currentBeat) enter from top (y < receptorY)
 *   and travel DOWN into receptorY.
 * - Upscroll: upcoming notes (noteBeat > currentBeat) enter from bottom (y > receptorY)
 *   and travel UP into receptorY.
 */
export function noteBeatToY(
  noteBeat: number,
  currentBeat: number,
  receptorY: number,
  pxPerBeat: number,
  scrollDirection: ScrollDirection,
): number {
  const deltaPx = (noteBeat - currentBeat) * pxPerBeat;
  return scrollDirection === "down" ? receptorY - deltaPx : receptorY + deltaPx;
}

/**
 * Resolve a horizontal touch/pointer coordinate to one of the 4 gapless lanes (0..3).
 */
export function resolveTouchCol(
  clientX: number,
  rectLeft: number,
  rectWidth: number,
): LaneIndex {
  if (
    !Number.isFinite(clientX) ||
    !Number.isFinite(rectLeft) ||
    !Number.isFinite(rectWidth) ||
    rectWidth <= 0
  ) {
    return 0;
  }
  const frac = (clientX - rectLeft) / rectWidth;
  const col = Math.floor(frac * 4);
  if (col <= 0) return 0;
  if (col >= 3) return 3;
  return col as LaneIndex;
}

/**
 * Compute C-mod style pixels-per-beat so reading time stays consistent across BPMs
 * and screen heights (~0.85s visible runway at 1.0x speed).
 */
export function computeMobilePxPerBeat(
  speed: number,
  height: number,
  receptorY: number,
  scrollDirection: ScrollDirection,
  bpm = 150,
): number {
  const safeH = Number.isFinite(height) && height > 0 ? height : 640;
  const safeBpm =
    Number.isFinite(bpm) && bpm > 0 ? Math.min(320, Math.max(60, bpm)) : 150;
  const safeSpeed = Number.isFinite(speed) && speed > 0 ? speed : 1.0;
  const runway =
    scrollDirection === "down"
      ? Math.max(160, receptorY)
      : Math.max(160, safeH - receptorY);
  const baseWindowSec = 0.85;
  const pxPerSec = runway / (baseWindowSec / safeSpeed);
  return pxPerSec * (60 / safeBpm);
}

/**
 * Sightline placement for Judgment & Combo so thumbs never obscure feedback:
 * - Downscroll: upper-middle Eye-Line (~36%).
 * - Upscroll: mirrored lower-middle Eye-Line (~60%), cleanly between receptors & thumb zone.
 */
export function computeJudgmentY(
  height: number,
  scrollDirection: ScrollDirection,
  receptorY: number,
): number {
  const safeH = Number.isFinite(height) && height > 0 ? height : 640;
  if (scrollDirection === "down") {
    return Math.round(Math.min(receptorY - 110, Math.max(96, safeH * 0.36)));
  }
  return Math.round(
    Math.min(safeH - 150, Math.max(receptorY + 96, safeH * 0.6)),
  );
}

export const LANE_BEAM_DECAY_MS = 140;
export const LANE_MIN_FLASH_MS = 110;

/**
 * Smoothly decaying press intensity in [0, 1] so quick taps always produce a crisp,
 * unmistakable key-beam afterglow above the player's thumbs even on fast 1-frame touches.
 */
export function computeLanePressGlow(
  pressed: boolean,
  pressMs: number,
  releaseMs: number,
  nowMs: number,
): number {
  if (pressed) return 1;
  const pressAge = pressMs > 0 ? nowMs - pressMs : Infinity;
  const releaseAge = releaseMs > 0 ? nowMs - releaseMs : Infinity;
  let glow = 0;
  if (releaseAge >= 0 && releaseAge < LANE_BEAM_DECAY_MS) {
    const t = 1 - releaseAge / LANE_BEAM_DECAY_MS;
    glow = Math.max(glow, Math.pow(t, 1.5));
  }
  if (pressAge >= 0 && pressAge < LANE_MIN_FLASH_MS) {
    const t = 1 - pressAge / LANE_MIN_FLASH_MS;
    glow = Math.max(glow, Math.pow(t, 1.4));
  }
  return glow;
}

interface CachedMobileGradients {
  H: number;
  receptorY: number;
  scrollDirection: ScrollDirection;
  vignette: CanvasGradient;
  laneBeam: CanvasGradient;
  holdBeam: CanvasGradient;
  rollBeam: CanvasGradient;
  okFlash: CanvasGradient;
  ngFlash: CanvasGradient;
  padCyan: CanvasGradient;
  padHold: CanvasGradient;
  padRoll: CanvasGradient;
  horizonFade: CanvasGradient;
}

const mobileGradientCache = new WeakMap<
  CanvasRenderingContext2D,
  CachedMobileGradients
>();

function buildMobileVerticalBeam(
  ctx: CanvasRenderingContext2D,
  y0: number,
  y1: number,
  rgb: string,
  a0: number,
  a1: number,
  a2: number,
): CanvasGradient {
  const g = ctx.createLinearGradient(0, y0, 0, y1);
  g.addColorStop(0, `rgba(${rgb}, ${a0})`);
  g.addColorStop(0.38, `rgba(${rgb}, ${a1})`);
  g.addColorStop(0.78, `rgba(${rgb}, ${a2})`);
  g.addColorStop(1, `rgba(${rgb}, 0)`);
  return g;
}

function getMobileGradients(
  ctx: CanvasRenderingContext2D,
  H: number,
  receptorY: number,
  scrollDirection: ScrollDirection,
): CachedMobileGradients {
  const existing = mobileGradientCache.get(ctx);
  if (
    existing &&
    existing.H === H &&
    existing.receptorY === receptorY &&
    existing.scrollDirection === scrollDirection
  ) {
    return existing;
  }
  const isDown = scrollDirection === "down";
  const beamEnd = isDown ? 0 : H;

  const vignette = ctx.createLinearGradient(0, 0, 0, H);
  vignette.addColorStop(0, "rgba(6, 8, 12, 0.88)");
  vignette.addColorStop(0.28, "rgba(6, 8, 12, 0.68)");
  vignette.addColorStop(0.75, "rgba(6, 8, 12, 0.72)");
  vignette.addColorStop(1, "rgba(6, 8, 12, 0.92)");

  const laneBeam = buildMobileVerticalBeam(ctx, receptorY, beamEnd, "56, 189, 248", 0.44, 0.22, 0.06);
  const holdBeam = buildMobileVerticalBeam(ctx, receptorY, beamEnd, "16, 185, 129", 0.44, 0.22, 0.06);
  const rollBeam = buildMobileVerticalBeam(ctx, receptorY, beamEnd, "245, 158, 11", 0.44, 0.22, 0.06);
  const okFlash = buildMobileVerticalBeam(ctx, receptorY, beamEnd, "16, 185, 129", 0.38, 0.14, 0.04);
  const ngFlash = buildMobileVerticalBeam(ctx, receptorY, beamEnd, "255, 59, 92", 0.38, 0.14, 0.04);

  const buildPad = (rgb: string) => {
    const g = ctx.createLinearGradient(0, receptorY, 0, H);
    g.addColorStop(0, `rgba(${rgb}, 0.26)`);
    g.addColorStop(1, `rgba(${rgb}, 0.08)`);
    return g;
  };
  const padCyan = buildPad("56, 189, 248");
  const padHold = buildPad("16, 185, 129");
  const padRoll = buildPad("245, 158, 11");

  const horizonFade = isDown
    ? ctx.createLinearGradient(0, 0, 0, 56)
    : ctx.createLinearGradient(0, H - 64, 0, H);
  if (isDown) {
    horizonFade.addColorStop(0, "rgba(6, 8, 12, 0.92)");
    horizonFade.addColorStop(1, "rgba(6, 8, 12, 0)");
  } else {
    horizonFade.addColorStop(0, "rgba(6, 8, 12, 0)");
    horizonFade.addColorStop(1, "rgba(6, 8, 12, 0.92)");
  }

  const next: CachedMobileGradients = {
    H,
    receptorY,
    scrollDirection,
    vignette,
    laneBeam,
    holdBeam,
    rollBeam,
    okFlash,
    ngFlash,
    padCyan,
    padHold,
    padRoll,
    horizonFade,
  };
  mobileGradientCache.set(ctx, next);
  return next;
}

export interface MobileRenderParams {
  ctx: CanvasRenderingContext2D;
  width: number;
  height: number;
  timeSec: number;
  beatPos: number;
  bpm: number;
  speed: number;
  scrollDirection: ScrollDirection;
  notes: readonly ParsedNote[];
  gameState: GameState | null;
  autoplay: boolean;
  /** Live pressed lane states (always merged for tactile feedback in autoplay or pause). */
  pressedLanes?: readonly boolean[];
  /** Optional timestamps (ms) of latest lane presses/releases for smooth beam afterglow. */
  pressedPressMs?: readonly number[];
  pressedReleaseMs?: readonly number[];
  nowMs: number;
  dpr?: number;
  /** Optional preloaded song artwork image drawn dimmed behind lanes. */
  bgImage?: HTMLImageElement | null;
}

interface AutoAnimState {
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

function computeAutoAnim(
  notes: readonly ParsedNote[],
  timeSec: number,
): AutoAnimState {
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
      if (n.timeSec > lastHitTime) lastHitTime = n.timeSec;
      if (age <= 0.2 && age < burstAgeSec[col]) {
        burstAgeSec[col] = age;
        burstColor[col] = "#38BDF8";
      }
    }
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
      if (tailAge >= 0 && tailAge <= 0.2 && tailAge < burstAgeSec[col]) {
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

function drawCoverImage(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  W: number,
  H: number,
): void {
  const imgW = img.naturalWidth || img.width;
  const imgH = img.naturalHeight || img.height;
  if (!imgW || !imgH) return;
  const scale = Math.max(W / imgW, H / imgH);
  const drawW = imgW * scale;
  const drawH = imgH * scale;
  const dx = (W - drawW) / 2;
  const dy = (H - drawH) / 2;
  ctx.save();
  ctx.globalAlpha = 0.14;
  ctx.drawImage(img, dx, dy, drawW, drawH);
  ctx.restore();
}

function drawMine(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  size: number,
  nowMs: number,
  alpha: number,
): void {
  const outerR = size * 0.36;
  const pulse = 0.55 + 0.45 * Math.sin(nowMs * 0.008);
  ctx.save();
  ctx.translate(x, y);
  ctx.globalAlpha = alpha;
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

  ctx.beginPath();
  ctx.arc(0, 0, outerR * (0.48 + 0.08 * pulse), 0, Math.PI * 2);
  ctx.fillStyle = "rgba(255, 59, 92, 0.3)";
  ctx.fill();

  ctx.beginPath();
  ctx.arc(0, 0, outerR * (0.28 + 0.08 * pulse), 0, Math.PI * 2);
  ctx.fillStyle = "#FF3B5C";
  ctx.globalAlpha = alpha * (0.68 + 0.32 * pulse);
  ctx.fill();

  ctx.beginPath();
  ctx.arc(0, 0, outerR * 0.12, 0, Math.PI * 2);
  ctx.fillStyle = "#FFE4E6";
  ctx.fill();
  ctx.restore();
}

function drawHoldBody(
  ctx: CanvasRenderingContext2D,
  cx: number,
  topY: number,
  bottomY: number,
  laneW: number,
  isRoll: boolean,
  active: boolean,
  dropped: boolean,
  tailAtTop: boolean,
): void {
  const bodyH = bottomY - topY;
  if (bodyH <= 1) return;
  const halfW = laneW * 0.21;
  const bodyW = halfW * 2;
  const left = cx - halfW;
  const capR = Math.min(halfW, bodyH);

  ctx.save();
  ctx.beginPath();
  if (tailAtTop) {
    // Rounded tail cap at top (downscroll), flat cut at head/receptor bottom
    ctx.moveTo(left + capR, topY);
    ctx.lineTo(left + bodyW - capR, topY);
    ctx.arcTo(left + bodyW, topY, left + bodyW, topY + capR, capR);
    ctx.lineTo(left + bodyW, bottomY);
    ctx.lineTo(left, bottomY);
    ctx.lineTo(left, topY + capR);
    ctx.arcTo(left, topY, left + capR, topY, capR);
  } else {
    // Flat cut at head/receptor top, rounded tail cap at bottom (upscroll)
    ctx.moveTo(left, topY);
    ctx.lineTo(left + bodyW, topY);
    ctx.lineTo(left + bodyW, bottomY - capR);
    ctx.arcTo(left + bodyW, bottomY, left + bodyW - capR, bottomY, capR);
    ctx.lineTo(left + capR, bottomY);
    ctx.arcTo(left, bottomY, left, bottomY - capR, capR);
  }
  ctx.closePath();

  ctx.fillStyle = dropped
    ? "rgba(100, 116, 139, 0.2)"
    : active
      ? isRoll
        ? "rgba(245, 158, 11, 0.56)"
        : "rgba(16, 185, 129, 0.56)"
      : isRoll
        ? "rgba(245, 158, 11, 0.36)"
        : "rgba(16, 185, 129, 0.34)";
  ctx.fill();

  ctx.save();
  ctx.clip();
  const railW = Math.max(2, laneW * 0.1);
  ctx.fillStyle = dropped
    ? "rgba(148, 163, 184, 0.14)"
    : active
      ? "rgba(255, 255, 255, 0.42)"
      : "rgba(255, 255, 255, 0.22)";
  ctx.fillRect(cx - railW / 2, topY, railW, bodyH);

  if (isRoll) {
    const step = 13;
    const chevDepth = halfW * 0.65;
    const firstStripe = Math.floor(topY / step) * step;
    ctx.strokeStyle = dropped
      ? "rgba(148, 163, 184, 0.22)"
      : active
        ? "rgba(254, 243, 199, 0.54)"
        : "rgba(254, 243, 199, 0.32)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let sy = firstStripe - step; sy <= bottomY + step; sy += step) {
      if (tailAtTop) {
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
  // Crisp glowing tail-end target marker clipped strictly inside the hold body cap
  const tailR = Math.min(capR * 0.44, halfW * 0.54);
  if (!dropped && bodyH > 6 && tailR >= 2.5) {
    const tailInset = Math.max(tailR + 1, capR * 0.62);
    const tailY = tailAtTop ? topY + tailInset : bottomY - tailInset;
    ctx.beginPath();
    ctx.arc(cx, tailY, tailR, 0, Math.PI * 2);
    ctx.fillStyle = active
      ? isRoll
        ? "rgba(254, 243, 199, 0.85)"
        : "rgba(167, 243, 208, 0.85)"
      : isRoll
        ? "rgba(253, 230, 138, 0.55)"
        : "rgba(110, 231, 183, 0.55)";
    ctx.fill();
  }
  ctx.restore();

  ctx.strokeStyle = dropped
    ? "rgba(148, 163, 184, 0.38)"
    : isRoll
      ? "#F59E0B"
      : "#10B981";
  ctx.lineWidth = active ? 2.8 : 1.9;
  ctx.stroke();
  ctx.restore();
}

function drawHoldSparks(
  ctx: CanvasRenderingContext2D,
  cx: number,
  receptorY: number,
  arrowSize: number,
  col: number,
  kind: "hold" | "roll",
  nowMs: number,
  isDown: boolean,
): void {
  const isRoll = kind === "roll";
  const sparkCenterY = isDown
    ? receptorY - arrowSize * 0.34
    : receptorY + arrowSize * 0.34;
  const glowR = Math.max(14, arrowSize * 0.94);
  const pulse = 0.85 + 0.15 * Math.sin(nowMs * 0.018 + col);

  ctx.save();
  const grad = ctx.createRadialGradient(
    cx,
    sparkCenterY,
    2,
    cx,
    sparkCenterY,
    glowR,
  );
  if (isRoll) {
    grad.addColorStop(0, `rgba(251, 191, 36, ${0.52 * pulse})`);
    grad.addColorStop(0.55, `rgba(245, 158, 11, ${0.22 * pulse})`);
    grad.addColorStop(1, "rgba(245, 158, 11, 0)");
  } else {
    grad.addColorStop(0, `rgba(52, 211, 153, ${0.52 * pulse})`);
    grad.addColorStop(0.55, `rgba(16, 185, 129, ${0.22 * pulse})`);
    grad.addColorStop(1, "rgba(16, 185, 129, 0)");
  }
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(cx, sparkCenterY, glowR, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = isRoll ? "#FDE68A" : "#6EE7B7";
  for (let i = 0; i < 6; i++) {
    const phase = (nowMs * 0.0026 + i / 6 + col * 0.17) % 1;
    const angle = i * 1.0471975 + Math.sin(nowMs * 0.004 + i + col) * 0.35;
    const dist = arrowSize * (0.24 + phase * 0.72);
    const sx = cx + Math.cos(angle) * dist;
    const sy = sparkCenterY + Math.sin(angle) * dist * 0.72;
    const radius = (1 - phase) * Math.max(2.4, arrowSize * 0.048) + 0.7;
    ctx.globalAlpha = (1 - phase) * 0.94;
    ctx.beginPath();
    ctx.arc(sx, sy, radius, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function drawJudgmentText(
  ctx: CanvasRenderingContext2D,
  centerX: number,
  judgeY: number,
  label: string,
  color: string,
  combo: number,
  subLabel: string | null,
  subColor: string,
  alpha: number,
  popScale: number,
  comboColor: string,
  comboScale = 1,
): void {
  ctx.save();
  ctx.translate(centerX, judgeY);
  ctx.scale(popScale, popScale);
  ctx.globalAlpha = alpha;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  ctx.font = "900 28px system-ui, -apple-system, sans-serif";
  ctx.lineWidth = 6;
  ctx.lineJoin = "round";
  ctx.strokeStyle = "rgba(6, 8, 12, 0.88)";
  ctx.strokeText(label, 0, 0);
  ctx.fillStyle = color;
  ctx.fillText(label, 0, 0);

  let nextY = 24;
  if (subLabel) {
    ctx.font = "800 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.lineWidth = 3;
    ctx.strokeText(subLabel, 0, nextY);
    ctx.fillStyle = subColor;
    ctx.fillText(subLabel, 0, nextY);
    nextY += 28;
  } else {
    nextY += 14;
  }

  if (combo >= 1) {
    ctx.save();
    ctx.translate(0, nextY);
    ctx.scale(comboScale, comboScale);
    ctx.font = "900 42px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.lineWidth = 6;
    ctx.strokeText(String(combo), 0, 0);
    ctx.fillStyle = comboColor;
    ctx.fillText(String(combo), 0, 0);
    ctx.restore();

    ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "#94A3B8";
    ctx.fillText("COMBO", 0, nextY + 26);
  }

  ctx.restore();
}

export function drawMobilePlayCanvas({
  ctx,
  width: W,
  height: H,
  timeSec,
  beatPos,
  bpm,
  speed,
  scrollDirection,
  notes,
  gameState,
  autoplay,
  pressedLanes,
  pressedPressMs,
  pressedReleaseMs,
  nowMs,
  dpr = 2,
  bgImage,
}: MobileRenderParams): void {
  if (W <= 0 || H <= 0) return;

  const isDown = scrollDirection === "down";
  const laneW = W / 4;
  const arrowSize = Math.min(laneW * 0.78, Math.max(54, Math.min(82, H * 0.105)));
  const receptorY = computeMobileReceptorY(H, scrollDirection);
  const pxPerBeat = computeMobilePxPerBeat(speed, H, receptorY, scrollDirection, bpm);
  const judgeY = computeJudgmentY(H, scrollDirection, receptorY);
  const autoAnim = autoplay ? computeAutoAnim(notes, timeSec) : null;

  // Base obsidian canvas fill
  ctx.globalAlpha = 1;
  ctx.fillStyle = "#06080C";
  ctx.fillRect(0, 0, W, H);

  // Subtle dimmed song artwork backdrop
  if (bgImage && bgImage.complete && (bgImage.naturalWidth || bgImage.width) > 0) {
    drawCoverImage(ctx, bgImage, W, H);
  }

  const grads = getMobileGradients(ctx, H, receptorY, scrollDirection);

  // Obsidian gradient vignette keeping arrows Razor-sharp
  ctx.fillStyle = grads.vignette;
  ctx.fillRect(0, 0, W, H);

  // 4 gapless vertical lanes + smooth decaying press beams, active hold conduits,
  // hold-completion flashes, and tactile lower touch cushions (all visible above/around thumbs)
  const laneGlows: [number, number, number, number] = [0, 0, 0, 0];
  for (let c = 0; c < 4; c++) {
    const lx = c * laneW;
    ctx.fillStyle =
      c % 2 === 0 ? "rgba(15, 23, 42, 0.32)" : "rgba(10, 14, 24, 0.38)";
    ctx.fillRect(lx, 0, laneW, H);

    const isPressed = autoplay
      ? Boolean(autoAnim?.pressed[c] || pressedLanes?.[c])
      : Boolean(gameState?.pressedLanes[c] || pressedLanes?.[c]);

    const pressMs = Math.max(
      gameState?.lanePressMs[c] ?? 0,
      pressedPressMs?.[c] ?? 0,
    );
    const releaseMs = Math.max(
      gameState?.laneReleaseMs[c] ?? 0,
      pressedReleaseMs?.[c] ?? 0,
    );
    const glow = computeLanePressGlow(isPressed, pressMs, releaseMs, nowMs);
    laneGlows[c] = glow;

    let laneHoldKind: "hold" | "roll" | null = null;
    if (autoplay && autoAnim) {
      laneHoldKind = autoAnim.activeHoldKind[c];
    } else if (gameState) {
      const holdEntry = gameState.activeHolds[c];
      if (holdEntry && holdEntry.holdStatus === "active") {
        laneHoldKind = holdEntry.note.kind === "roll" ? "roll" : "hold";
      }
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
        ctx.fillRect(lx, 0, laneW, receptorY);
        ctx.fillStyle = padGrad;
        ctx.fillRect(lx + 1, receptorY, laneW - 2, Math.max(0, H - receptorY));
      } else {
        ctx.fillRect(lx, receptorY, laneW, Math.max(0, H - receptorY));
        ctx.fillStyle = `rgba(${beamRgb}, 0.18)`;
        ctx.fillRect(lx + 1, 0, laneW - 2, receptorY);
      }

      // Luminous inner lane rail borders shooting up/down above the thumb
      ctx.strokeStyle = `rgba(${beamRgb}, 0.55)`;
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
      ctx.restore();
    }

    // Hold-completion (OK / NG) full-lane pulse clearly visible above the thumb
    if (!autoplay && gameState) {
      const fb = gameState.holdFeedback[c];
      const fbAge = fb ? nowMs - fb.atMs : Infinity;
      if (fb && fbAge >= 0 && fbAge < 260) {
        const fbFade = Math.pow(1 - fbAge / 260, 1.4);
        ctx.save();
        ctx.globalAlpha = fbFade;
        ctx.fillStyle = fb.result === "ok" ? grads.okFlash : grads.ngFlash;
        ctx.fillRect(lx, 0, laneW, H);
        ctx.restore();
      }
    }

    if (c > 0) {
      ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(lx, 0);
      ctx.lineTo(lx, H);
      ctx.stroke();
    }
  }

  // Beat & measure grid lines moving in scrollDirection
  const minBeat = Math.max(0, Math.floor(beatPos - 2));
  const beatsVisible = (isDown ? receptorY : H - receptorY) / Math.max(1, pxPerBeat);
  const maxBeat = Math.ceil(beatPos + beatsVisible + 2);
  for (let b = minBeat; b <= maxBeat; b++) {
    const y = noteBeatToY(b, beatPos, receptorY, pxPerBeat, scrollDirection);
    if (y < -4 || y > H + 4) continue;
    const isMeasure = b % 4 === 0;
    ctx.strokeStyle = isMeasure
      ? "rgba(148, 163, 184, 0.28)"
      : "rgba(71, 85, 105, 0.18)";
    ctx.lineWidth = isMeasure ? 1.5 : 1;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(W, y);
    ctx.stroke();
  }

  // Crisp glowing hit-line bar anchoring the receptor row
  ctx.save();
  const hitGlow = ctx.createLinearGradient(0, receptorY - 12, 0, receptorY + 12);
  hitGlow.addColorStop(0, "rgba(56, 189, 248, 0)");
  hitGlow.addColorStop(0.5, "rgba(56, 189, 248, 0.18)");
  hitGlow.addColorStop(1, "rgba(56, 189, 248, 0)");
  ctx.fillStyle = hitGlow;
  ctx.fillRect(0, receptorY - 12, W, 24);
  ctx.strokeStyle = "rgba(125, 211, 252, 0.28)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, receptorY);
  ctx.lineTo(W, receptorY);
  ctx.stroke();
  ctx.restore();

  // Receptors, expanding hit rings, and hold/roll sparks
  for (let c = 0; c < 4; c++) {
    const cx = (c + 0.5) * laneW;
    const pressed = autoplay
      ? Boolean(autoAnim?.pressed[c] || pressedLanes?.[c])
      : Boolean(gameState?.pressedLanes[c] || pressedLanes?.[c]);

    let activeHoldKind: "hold" | "roll" | null = null;
    if (autoplay && autoAnim) {
      activeHoldKind = autoAnim.activeHoldKind[c];
    } else if (gameState) {
      const holdEntry = gameState.activeHolds[c];
      if (holdEntry && holdEntry.holdStatus === "active") {
        activeHoldKind = holdEntry.note.kind === "roll" ? "roll" : "hold";
      }
    }

    let burstColor: string | null = null;
    let burstProgress = -1;
    if (autoplay && autoAnim) {
      const age = autoAnim.burstAgeSec[c];
      if (age >= 0 && age < 0.2) {
        burstColor = autoAnim.burstColor[c];
        burstProgress = age / 0.2;
      }
    } else if (gameState) {
      const burst = gameState.laneBursts[c];
      const age = burst ? nowMs - burst.atMs : Infinity;
      if (burst && age >= 0 && age < 200) {
        burstColor = burst.color;
        burstProgress = age / 200;
      }
    }

    if (activeHoldKind) {
      drawHoldSparks(ctx, cx, receptorY, arrowSize, c, activeHoldKind, nowMs, isDown);
    }

    // Crisp luminous hit-line segment flash extending full lane width on both sides of the thumb
    const glow = laneGlows[c];
    if (glow > 0.01) {
      const lx = c * laneW;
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

      ctx.save();
      const bloomR = arrowSize * (0.72 + 0.36 * easeOut);
      const bloom = ctx.createRadialGradient(
        cx,
        receptorY,
        2,
        cx,
        receptorY,
        bloomR,
      );
      bloom.addColorStop(0, burstColor);
      bloom.addColorStop(1, "rgba(6, 8, 12, 0)");
      ctx.globalAlpha = fade * 0.42;
      ctx.fillStyle = bloom;
      ctx.beginPath();
      ctx.arc(cx, receptorY, bloomR, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      drawArrow(
        ctx,
        cx,
        receptorY,
        arrowSize * (1 + 0.34 * easeOut),
        c as LaneIndex,
        null,
        burstColor,
        fade * 0.85,
        dpr,
      );

      ctx.save();
      ctx.strokeStyle = burstColor;
      ctx.globalAlpha = fade * 0.6;
      ctx.lineWidth = Math.max(2.2, arrowSize * 0.045) * (1 - burstProgress * 0.45);
      ctx.beginPath();
      ctx.arc(cx, receptorY, arrowSize * (0.42 + 0.44 * easeOut), 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    const holdStroke =
      activeHoldKind === "roll"
        ? "#F59E0B"
        : activeHoldKind === "hold"
          ? "#10B981"
          : null;
    const holdFill =
      activeHoldKind === "roll"
        ? "rgba(245, 158, 11, 0.42)"
        : activeHoldKind === "hold"
          ? "rgba(16, 185, 129, 0.42)"
          : null;

    // Outer luminous halo peeking past the thumb pad when pressed (never shrinks out of sight)
    if (glow > 0.05) {
      drawArrow(
        ctx,
        cx,
        receptorY,
        arrowSize * (1.1 + 0.08 * glow),
        c as LaneIndex,
        null,
        holdStroke ?? "#7DD3FC",
        0.52 * glow,
        dpr,
      );
    }

    drawArrow(
      ctx,
      cx,
      receptorY,
      arrowSize * 1.02,
      c as LaneIndex,
      holdFill ?? (glow > 0.05 ? `rgba(56, 189, 248, ${(0.12 + 0.34 * glow).toFixed(3)})` : "rgba(148, 163, 184, 0.12)"),
      holdStroke ?? (glow > 0.05 ? "#38BDF8" : "#64748B"),
      0.98,
      dpr,
    );
  }

  // Subtle translucent directional thumb guides at ~80% height (Upscroll only,
  // strictly clear of the 34px bottom gesture guard; in Downscroll the full-size
  // receptors already anchor the ~79-80% thumb zone).
  if (!isDown) {
    const guideY = computeUpscrollThumbGuideY(H, receptorY);
    if (guideY > receptorY + 24 && guideY < H - 48) {
      for (let c = 0; c < 4; c++) {
        const cx = (c + 0.5) * laneW;
        const lit = autoplay
          ? Boolean(autoAnim?.pressed[c] || pressedLanes?.[c])
          : Boolean(gameState?.pressedLanes[c] || pressedLanes?.[c]);
        drawArrow(
          ctx,
          cx,
          guideY,
          Math.min(34, arrowSize * 0.46),
          c as LaneIndex,
          lit ? "rgba(56, 189, 248, 0.28)" : null,
          lit ? "rgba(125, 211, 252, 0.65)" : "rgba(148, 163, 184, 0.22)",
          lit ? 0.95 : 0.7,
          dpr,
        );
      }
    }
  }

  const cullMargin = Math.ceil(arrowSize * 0.75 + 16);

  // Hold & roll bodies + notes
  if (!autoplay && gameState) {
    drawPlayNotes(
      ctx,
      gameState.entries,
      notes,
      beatPos,
      pxPerBeat,
      laneW,
      arrowSize,
      receptorY,
      H,
      scrollDirection,
      nowMs,
      dpr,
      cullMargin,
    );
  } else {
    drawAutoNotes(
      ctx,
      notes,
      timeSec,
      beatPos,
      pxPerBeat,
      laneW,
      arrowSize,
      receptorY,
      H,
      scrollDirection,
      nowMs,
      dpr,
      cullMargin,
    );
  }

  // Soft edge horizon fade where incoming notes enter
  ctx.fillStyle = grads.horizonFade;
  if (isDown) {
    ctx.fillRect(0, 0, W, 56);
  } else {
    ctx.fillRect(0, H - 64, W, 64);
  }

  // Hold OK / NG lane badges lifted well above the thumb so completion is unmistakable
  for (let c = 0; c < 4; c++) {
    const cx = (c + 0.5) * laneW;
    const badgeY = isDown
      ? receptorY - arrowSize * 1.12
      : receptorY + arrowSize * 1.12;
    if (autoplay && autoAnim) {
      const age = autoAnim.holdOkAgeSec[c];
      if (age >= 0 && age <= 0.48) {
        ctx.save();
        ctx.globalAlpha = age > 0.3 ? Math.max(0, 1 - (age - 0.3) / 0.18) : 1;
        ctx.font = "800 15px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.textAlign = "center";
        ctx.lineWidth = 4;
        ctx.strokeStyle = "rgba(6, 8, 12, 0.9)";
        ctx.strokeText("OK", cx, badgeY);
        ctx.fillStyle = "#34D399";
        ctx.fillText("OK", cx, badgeY);
        ctx.restore();
      }
    } else if (gameState) {
      const fb = gameState.holdFeedback[c];
      if (!fb) continue;
      const age = nowMs - fb.atMs;
      if (age >= 0 && age <= 480) {
        ctx.save();
        ctx.globalAlpha = age > 300 ? Math.max(0, 1 - (age - 300) / 180) : 1;
        ctx.font = "800 15px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.textAlign = "center";
        ctx.lineWidth = 4;
        ctx.strokeStyle = "rgba(6, 8, 12, 0.9)";
        const label = fb.result === "ok" ? "OK" : "NG";
        ctx.strokeText(label, cx, badgeY);
        ctx.fillStyle = fb.result === "ok" ? "#34D399" : "#FF3B5C";
        ctx.fillText(label, cx, badgeY);
        ctx.restore();
      }
    }
  }

  // Center-stage Judgment + Combo (in Autoplay, render a calm AUTOPLAY label without fake player MARVELOUS/COMBO scoring)
  if (autoplay) {
    ctx.save();
    ctx.translate(W / 2, judgeY);
    ctx.globalAlpha = 0.45;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "800 13px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.lineWidth = 4;
    ctx.strokeStyle = "rgba(6, 8, 12, 0.85)";
    ctx.strokeText("AUTOPLAY", 0, 0);
    ctx.fillStyle = "#7DD3FC";
    ctx.fillText("AUTOPLAY", 0, 0);
    ctx.restore();
  } else if (gameState?.lastJudgment) {
    const last = gameState.lastJudgment;
    const age = nowMs - last.atMs;
    if (age >= 0 && age < 720) {
      const meta = JUDGMENT_META[last.judgment];
      const alpha = age > 480 ? Math.max(0, 1 - (age - 480) / 240) : 1;
      const popScale = age < 85 ? 1.18 - (age / 85) * 0.18 : 1.0;
      const subLabel =
        last.timing === "early"
          ? "EARLY"
          : last.timing === "late"
            ? "LATE"
            : null;
      const subColor = last.timing === "early" ? "#38BDF8" : "#FB923C";

      const milestone = gameState.milestoneCombo;
      const milestoneAge = milestone ? nowMs - milestone.atMs : Infinity;
      const milestoneActive =
        milestone !== null && milestoneAge >= 0 && milestoneAge < 650;
      const activeFc =
        gameState.counts.miss === 0 &&
        gameState.ngCount === 0 &&
        gameState.combo >= 25;
      const comboColor = milestoneActive
        ? "#FBBF24"
        : activeFc
          ? gameState.counts.great === 0 && gameState.counts.good === 0
            ? "#7DD3FC"
            : "#34D399"
          : "#F8FAFC";
      const comboScale = milestoneActive
        ? 1 + 0.14 * (1 - milestoneAge / 650)
        : 1;

      drawJudgmentText(
        ctx,
        W / 2,
        judgeY,
        meta.label,
        meta.color,
        gameState.combo,
        subLabel,
        subColor,
        alpha,
        popScale,
        comboColor,
        comboScale,
      );
    }
  }
}

function computePassAlpha(
  y: number,
  receptorY: number,
  H: number,
  isDown: boolean,
): number {
  if (isDown) {
    if (y <= receptorY) return 1;
    const dist = Math.max(1, H - receptorY);
    const frac = Math.min(1, (y - receptorY) / dist);
    return Math.pow(1 - frac, 1.4);
  }
  if (y >= receptorY) return 1;
  const dist = Math.max(1, receptorY);
  const frac = Math.min(1, (receptorY - y) / dist);
  return Math.pow(1 - frac, 1.4);
}

function drawPlayNotes(
  ctx: CanvasRenderingContext2D,
  entries: readonly NotePlayEntry[],
  notes: readonly ParsedNote[],
  beatPos: number,
  pxPerBeat: number,
  laneW: number,
  arrowSize: number,
  receptorY: number,
  H: number,
  scrollDirection: ScrollDirection,
  nowMs: number,
  dpr: number,
  cullMargin: number,
): void {
  const isDown = scrollDirection === "down";
  const holdLaneW = arrowSize / 0.76;

  // Hold / roll bodies first
  for (const entry of entries) {
    const n = entry.note;
    if ((n.kind === "hold" || n.kind === "roll") && n.endBeat !== undefined) {
      if (entry.status === "skipped" || entry.holdStatus === "ok") continue;
      const y1 = noteBeatToY(n.beat, beatPos, receptorY, pxPerBeat, scrollDirection);
      const y2 = noteBeatToY(n.endBeat, beatPos, receptorY, pxPerBeat, scrollDirection);
      if (isDown) {
        if (y1 < -cullMargin && y2 < -cullMargin) break;
        if (y2 > H + cullMargin) continue;
        const active = entry.holdStatus === "active";
        const headY = active ? Math.min(receptorY, y1) : y1;
        const topY = Math.max(-cullMargin, Math.min(headY, y2));
        const bottomY = Math.min(H + cullMargin, Math.max(headY, y2));
        drawHoldBody(
          ctx,
          (n.col + 0.5) * laneW,
          topY,
          bottomY,
          holdLaneW,
          n.kind === "roll",
          active,
          entry.holdStatus === "ng" || entry.status === "missed",
          true,
        );
      } else {
        if (y1 > H + cullMargin && y2 > H + cullMargin) break;
        if (y2 < -cullMargin) continue;
        const active = entry.holdStatus === "active";
        const headY = active ? Math.max(receptorY, y1) : y1;
        const topY = Math.max(-cullMargin, Math.min(headY, y2));
        const bottomY = Math.min(H + cullMargin, Math.max(headY, y2));
        drawHoldBody(
          ctx,
          (n.col + 0.5) * laneW,
          topY,
          bottomY,
          holdLaneW,
          n.kind === "roll",
          active,
          entry.holdStatus === "ng" || entry.status === "missed",
          false,
        );
      }
    }
  }

  // Mines
  for (const n of notes) {
    if (n.kind !== "mine") continue;
    const y = noteBeatToY(n.beat, beatPos, receptorY, pxPerBeat, scrollDirection);
    if (isDown && y < -cullMargin) break;
    if (!isDown && y > H + cullMargin) break;
    if (y < -cullMargin || y > H + cullMargin) continue;
    const alpha = computePassAlpha(y, receptorY, H, isDown);
    if (alpha <= 0.02) continue;
    drawMine(ctx, (n.col + 0.5) * laneW, y, arrowSize, nowMs, alpha);
  }

  // Tap & hold-head arrows
  for (const entry of entries) {
    const n = entry.note;
    const y = noteBeatToY(n.beat, beatPos, receptorY, pxPerBeat, scrollDirection);
    if (isDown && y < -cullMargin) break;
    if (!isDown && y > H + cullMargin) break;
    if (entry.status === "hit" || entry.status === "skipped") continue;
    if (y < -cullMargin || y > H + cullMargin) continue;
    const alpha = computePassAlpha(y, receptorY, H, isDown);
    if (alpha <= 0.02) continue;
    drawArrow(
      ctx,
      (n.col + 0.5) * laneW,
      y,
      arrowSize,
      n.col,
      MOBILE_QUANT_COLORS[n.quant] ?? "#FF3B5C",
      "#06080C",
      alpha,
      dpr,
    );
  }
}

function drawAutoNotes(
  ctx: CanvasRenderingContext2D,
  notes: readonly ParsedNote[],
  timeSec: number,
  beatPos: number,
  pxPerBeat: number,
  laneW: number,
  arrowSize: number,
  receptorY: number,
  H: number,
  scrollDirection: ScrollDirection,
  nowMs: number,
  dpr: number,
  cullMargin: number,
): void {
  const isDown = scrollDirection === "down";
  const holdLaneW = arrowSize / 0.76;

  for (const n of notes) {
    if ((n.kind === "hold" || n.kind === "roll") && n.endBeat !== undefined) {
      const y1 = noteBeatToY(n.beat, beatPos, receptorY, pxPerBeat, scrollDirection);
      const y2 = noteBeatToY(n.endBeat, beatPos, receptorY, pxPerBeat, scrollDirection);
      if (isDown && y1 < -cullMargin && y2 < -cullMargin) break;
      if (!isDown && y1 > H + cullMargin && y2 > H + cullMargin) break;
      if (n.endTimeSec !== undefined && timeSec > n.endTimeSec && timeSec > 0.01) {
        continue;
      }
      const active = timeSec > 0.01 && timeSec >= n.timeSec;
      if (isDown) {
        if (y2 >= receptorY && active) continue;
        const headY = active ? Math.min(receptorY, y1) : y1;
        const topY = Math.max(-cullMargin, Math.min(headY, y2));
        const bottomY = Math.min(H + cullMargin, Math.max(headY, y2));
        drawHoldBody(
          ctx,
          (n.col + 0.5) * laneW,
          topY,
          bottomY,
          holdLaneW,
          n.kind === "roll",
          active,
          false,
          true,
        );
      } else {
        if (y2 <= receptorY && active) continue;
        const headY = active ? Math.max(receptorY, y1) : y1;
        const topY = Math.max(-cullMargin, Math.min(headY, y2));
        const bottomY = Math.min(H + cullMargin, Math.max(headY, y2));
        drawHoldBody(
          ctx,
          (n.col + 0.5) * laneW,
          topY,
          bottomY,
          holdLaneW,
          n.kind === "roll",
          active,
          false,
          false,
        );
      }
    }
  }

  for (const n of notes) {
    const y = noteBeatToY(n.beat, beatPos, receptorY, pxPerBeat, scrollDirection);
    if (isDown && y < -cullMargin) break;
    if (!isDown && y > H + cullMargin) break;
    if (y < -cullMargin || y > H + cullMargin) continue;
    if (n.kind === "mine") {
      const alpha = computePassAlpha(y, receptorY, H, isDown);
      if (alpha > 0.02) {
        drawMine(ctx, (n.col + 0.5) * laneW, y, arrowSize, nowMs, alpha);
      }
      continue;
    }
    if (timeSec > 0.01 && timeSec >= n.timeSec) continue;
    drawArrow(
      ctx,
      (n.col + 0.5) * laneW,
      y,
      arrowSize,
      n.col,
      MOBILE_QUANT_COLORS[n.quant] ?? "#FF3B5C",
      "#06080C",
      1,
      dpr,
    );
  }
}
