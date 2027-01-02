import { drawArrow } from "@chart/ChartCanvasRenderer";
import type { NotePlayEntry } from "@chart/GameEngine";
import type { ParsedNote } from "@chart/SmParser";
import type { ScrollDirection } from "../types/song";
import {
  MOBILE_QUANT_COLORS,
  computePassAlpha,
  noteBeatToY,
} from "./mobilePlayGeometry";
import { drawHoldBody, drawMine } from "./mobilePlaySprites";

export function drawPlayNotes(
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

export function drawAutoNotes(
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
