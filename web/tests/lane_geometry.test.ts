import { describe, expect, it, vi } from "vitest";
import {
  computeLaneGeometry,
  computeNoteCullMargin,
  computePxPerBeat,
  computeReceptorY,
  drawArrow,
} from "../src/components/chart/ChartCanvasRenderer";
import { DEFAULT_SPEED } from "../src/components/chart/chartConstants";

describe("computePxPerBeat", () => {
  it("starts at 1.0x and maintains a C-mod constant reading window (0.85s full-screen, 1.00s inline) across all BPMs and heights", () => {
    expect(DEFAULT_SPEED).toBe(1.0);

    const visibleSec = (
      speed: number,
      h: number,
      ry: number,
      full: boolean,
      bpm: number,
    ) => {
      const pxPerBeat = computePxPerBeat(speed, h, ry, full, bpm);
      const beatsVisible = (h - ry) / pxPerBeat;
      return beatsVisible * (60 / bpm);
    };

    // Inline (Watch 340px, Play Along 520px): always 1.00s at 1.0x across 100 / 155 / 216 BPM
    for (const h of [340, 520]) {
      for (const bpm of [100, 155, 216]) {
        expect(visibleSec(DEFAULT_SPEED, h, 62, false, bpm)).toBeCloseTo(1.0, 5);
      }
    }

    // Full screen (mobile 617px, laptop 718px, 1080p 998px, 1440p 1300px): always 0.85s at 1.0x
    for (const h of [617, 718, 998, 1300]) {
      for (const bpm of [100, 155, 216]) {
        expect(visibleSec(DEFAULT_SPEED, h, 115, true, bpm)).toBeCloseTo(0.85, 5);
      }
    }

    // Speed scales reading window inversely (2.0x -> 0.425s full screen, 0.5x -> 1.70s full screen)
    expect(visibleSec(2.0, 998, 115, true, 155)).toBeCloseTo(0.425, 5);
    expect(visibleSec(0.5, 998, 115, true, 155)).toBeCloseTo(1.7, 5);
  });
});

describe("computeNoteCullMargin", () => {
  it("exceeds arrow half-height plus stroke padding at all sizes so large arrows enter smoothly from off-screen", () => {
    for (const arrowSize of [24, 48, 68, 91, 107, 128]) {
      const margin = computeNoteCullMargin(arrowSize);
      expect(margin).toBeGreaterThanOrEqual(28);
      expect(margin).toBeGreaterThan(arrowSize * 0.55 + 6);
    }
    expect(computeNoteCullMargin(Number.NaN)).toBeGreaterThanOrEqual(28);
  });
});

describe("computeLaneGeometry", () => {
  it("aligns mobile full-stage lanes 1:1 with the 6px-padded bottom touch pads and scales arrows cleanly", () => {
    const se = computeLaneGeometry(320, false, true, 400);
    expect(se.startX).toBeCloseTo(6, 5);
    expect(se.laneW).toBeCloseTo(77, 5);
    expect(se.startX * 2 + se.laneW * 4).toBeCloseTo(320, 5);
    expect(se.arrowSize).toBeCloseTo(44, 1);

    const seInline = computeLaneGeometry(320, false, false, 340);
    expect(seInline.laneW).toBeCloseTo(71, 5);
    expect(seInline.startX).toBeCloseTo(18, 5);

    const phone = computeLaneGeometry(390, false, true, 617);
    expect(phone.startX).toBeCloseTo(6, 5);
    expect(phone.laneW).toBeCloseTo(94.5, 5);
    expect(phone.startX * 2 + phone.laneW * 4).toBeCloseTo(390, 5);
    expect(phone.arrowSize).toBeGreaterThan(64);
    expect(phone.arrowSize).toBeLessThanOrEqual(phone.laneW * 0.72 + 1e-6);

    const boundary444 = computeLaneGeometry(444, false, true, 650);
    expect(boundary444.startX).toBeCloseTo(6, 5);
    expect(boundary444.laneW).toBe(108);

    const wideMobile = computeLaneGeometry(600, false, true, 650);
    expect(wideMobile.laneW).toBe(108);
    expect(wideMobile.laneW * 4).toBe(432);

    const landscapePhone = computeLaneGeometry(844, false, true, 210);
    expect(landscapePhone.laneW).toBe(108);
    expect(landscapePhone.startX).toBe(206);
    expect(landscapePhone.arrowSize).toBe(42);

    const inlineCap = computeLaneGeometry(500, false, false, 340);
    expect(inlineCap.laneW).toBe(76);

    const tiny = computeLaneGeometry(80, false, false, 340);
    expect(tiny.laneW).toBe(16);
  });

  it("scales desktop lane width and arrow size proportionally with height (StepMania arcade proportions)", () => {
    const watch = computeLaneGeometry(590, true, false, 340);
    expect(watch.laneW).toBeCloseTo(66, 1);
    expect(watch.arrowSize).toBeCloseTo(66 * 0.74, 1);

    const inlinePlay = computeLaneGeometry(590, true, false, 520);
    expect(inlinePlay.laneW).toBeCloseTo(75.4, 1);
    expect(inlinePlay.arrowSize).toBeGreaterThan(55);

    const laptopFull = computeLaneGeometry(1280, true, true, 718);
    expect(laptopFull.laneW).toBeCloseTo(718 * 0.122, 1);
    expect(laptopFull.arrowSize).toBeGreaterThan(64);

    const full1080p = computeLaneGeometry(1920, true, true, 998);
    expect(full1080p.laneW).toBeCloseTo(998 * 0.122, 1);
    expect(full1080p.arrowSize).toBeGreaterThan(88);
    expect(computeReceptorY(998, full1080p.arrowSize, true, true)).toBeGreaterThan(100);

    const full1440p = computeLaneGeometry(2560, true, true, 1340);
    expect(full1440p.laneW).toBe(144);
    expect(full1440p.arrowSize).toBeCloseTo(144 * 0.74, 1);
  });
});

describe("drawArrow vector rendering", () => {
  it("renders solid note arrows directly via vector paths without detached offscreen canvas blits", () => {
    const drawImage = vi.fn();
    const fill = vi.fn();
    const stroke = vi.fn();
    const ctx = {
      save: vi.fn(),
      restore: vi.fn(),
      translate: vi.fn(),
      rotate: vi.fn(),
      scale: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      closePath: vi.fn(),
      fill,
      stroke,
      drawImage,
      globalAlpha: 1,
      lineJoin: "miter",
      fillStyle: "",
      strokeStyle: "",
      lineWidth: 1,
    } as unknown as CanvasRenderingContext2D;

    drawArrow(ctx, 100, 200, 64, 0, "#FF3B5C", "#06080C", 1, 2);

    // Must never depend on detached offscreen <canvas> sprites (which can evict to blank after long runs)
    expect(drawImage).not.toHaveBeenCalled();
    expect(fill).toHaveBeenCalledTimes(2);
    expect(stroke).toHaveBeenCalledTimes(2);
  });
});
