import type { ParsedNote } from "@chart/SmParser";
import type { ScrollDirection } from "../types/song";

export interface CachedMobileGradients {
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

export function getMobileGradients(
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

export interface AutoAnimState {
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

export function computeAutoAnim(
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

export function drawCoverImage(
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

export function drawMine(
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

export function drawHoldBody(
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

export function drawHoldSparks(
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

export function drawJudgmentText(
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
