import type { ScrollDirection } from "./chartCanvasGeometry";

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
  topFade.addColorStop(
    0,
    isDown ? "rgba(7, 10, 16, 0.88)" : "rgba(7, 10, 16, 0.96)",
  );
  topFade.addColorStop(1, "rgba(7, 10, 16, 0)");

  const bottomFadeH = isDown
    ? Math.max(22, Math.min(44, Math.round(exitClear * 0.4)))
    : Math.min(54, Math.max(20, Math.round(H * 0.06)));
  const bottomFade = ctx.createLinearGradient(0, H - bottomFadeH, 0, H);
  bottomFade.addColorStop(0, "rgba(7, 10, 16, 0)");
  bottomFade.addColorStop(
    1,
    isDown ? "rgba(7, 10, 16, 0.96)" : "rgba(7, 10, 16, 0.88)",
  );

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
