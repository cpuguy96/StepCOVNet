import type { Quantization } from "./SmParser";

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

export function computeNoteCullMargin(arrowSize: number): number {
  const safeSize = Number.isFinite(arrowSize) && arrowSize > 0 ? arrowSize : 36;
  return Math.max(28, Math.ceil(safeSize * 0.62 + 8));
}

export function computeNotePassAlpha(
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

export function computeJudgeY(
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
