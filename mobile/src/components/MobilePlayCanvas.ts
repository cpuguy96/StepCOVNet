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
} from "@chart/GameEngine";
import type { ParsedNote } from "@chart/SmParser";
import type { ScrollDirection } from "../types/song";
import {
  LANE_BEAM_DECAY_MS,
  LANE_MIN_FLASH_MS,
  MOBILE_QUANT_COLORS,
  computeJudgmentY,
  computeLanePressGlow,
  computeMobilePxPerBeat,
  computeMobileReceptorY,
  computeUpscrollThumbGuideY,
  noteBeatToY,
  resolveTouchCol,
} from "./mobilePlayGeometry";
import { drawAutoNotes, drawPlayNotes } from "./mobilePlayNotes";
import {
  computeAutoAnim,
  drawCoverImage,
  drawHoldSparks,
  drawJudgmentText,
  getMobileGradients,
} from "./mobilePlaySprites";

export {
  LANE_BEAM_DECAY_MS,
  LANE_MIN_FLASH_MS,
  MOBILE_QUANT_COLORS,
  computeJudgmentY,
  computeLanePressGlow,
  computeMobilePxPerBeat,
  computeMobileReceptorY,
  computeUpscrollThumbGuideY,
  noteBeatToY,
  resolveTouchCol,
};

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
