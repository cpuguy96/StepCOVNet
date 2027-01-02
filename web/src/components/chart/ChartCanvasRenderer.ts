/**
 * 60 FPS HTML5 Canvas renderer for the 4-panel StepCOVNet studio.
 * Supports both Watch (auto-preview) and Play (interactive rhythm game) modes.
 */
import type { GameState } from "./GameEngine";
import type { ParsedNote } from "./SmParser";
import {
  CHART_LANE_BEAM_DECAY_MS,
  CHART_LANE_MIN_FLASH_MS,
  QUANT_COLORS,
  computeChartLanePressGlow,
  computeLaneGeometry,
  computeNoteCullMargin,
  computeNoteY,
  computePxPerBeat,
  computeReceptorY,
  resolveChartLaneGlow,
  type ScrollDirection,
} from "./chartCanvasGeometry";
import {
  drawPlayHud,
  drawPlayModeNotes,
  drawWatchAutoHud,
  drawWatchModeNotes,
} from "./chartCanvasPasses";
import {
  clearCanvasRendererCaches,
  computeWatchAutoAnim,
  drawActiveHoldSparks,
  drawArrow,
  getHorizonGradients,
} from "./chartCanvasSprites";

export {
  CHART_LANE_BEAM_DECAY_MS,
  CHART_LANE_MIN_FLASH_MS,
  QUANT_COLORS,
  clearCanvasRendererCaches,
  computeChartLanePressGlow,
  computeLaneGeometry,
  computeNoteCullMargin,
  computeNoteY,
  computePxPerBeat,
  computeReceptorY,
  drawArrow,
  resolveChartLaneGlow,
  type ScrollDirection,
};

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
