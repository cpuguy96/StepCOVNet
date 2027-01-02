import {
  JUDGMENT_META,
  computeAccuracyPct,
  type GameState,
  type NotePlayEntry,
} from "./GameEngine";
import type { ParsedNote } from "./SmParser";
import {
  QUANT_COLORS,
  computeJudgeY,
  computeNoteCullMargin,
  computeNotePassAlpha,
  computeNoteY,
  type ScrollDirection,
} from "./chartCanvasGeometry";
import {
  drawArrow,
  drawBottomHorizonFade,
  drawHoldOrRollBody,
  drawMine,
  drawTopHorizonFade,
  type CachedHorizonGradients,
  type WatchAutoAnim,
} from "./chartCanvasSprites";

export function drawWatchModeNotes(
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

export function drawWatchAutoHud(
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

export function drawPlayModeNotes(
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

export function drawPlayHud(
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
    ctx.textAlign = isDesktop ? "right" : "left";
    ctx.textBaseline = "top";
    ctx.fillText(acc, isDesktop ? W - 12 : 12, isDesktop ? 11 : 28);
    ctx.restore();
  }
}

export function drawDesktopLaneKeycaps(
  ctx: CanvasRenderingContext2D,
  pressedLanes: readonly boolean[],
  startX: number,
  laneW: number,
  H: number,
  isPlaying: boolean,
  isDown: boolean,
): void {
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
    const pressed = Boolean(pressedLanes[c]);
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
}

export function drawMobileThumbGuides(
  ctx: CanvasRenderingContext2D,
  pressedLanes: readonly boolean[],
  startX: number,
  laneW: number,
  arrowSize: number,
  receptorY: number,
  H: number,
  dpr: number,
): void {
  // Mobile Full-Stage Upscroll: faint directional thumb guide chevrons anchored at ~80%
  // thumb arc (clear of 34px bottom gesture guard — never H - 56)
  const thumbPad = Math.max(76, Math.min(144, Math.round(H * 0.19)));
  const guideY = Math.max(receptorY + 48, H - thumbPad);
  if (guideY <= receptorY + 32 || guideY >= H - 40) return;
  for (let c = 0; c < 4; c++) {
    const cx = startX + (c + 0.5) * laneW;
    const lit = Boolean(pressedLanes[c]);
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
