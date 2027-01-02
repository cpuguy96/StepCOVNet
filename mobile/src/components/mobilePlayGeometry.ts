import type { LaneIndex } from "@chart/GameEngine";
import type { Quantization } from "@chart/SmParser";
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

export function computePassAlpha(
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
