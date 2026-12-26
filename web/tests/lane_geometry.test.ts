import { describe, expect, it } from "vitest";
import {
  computeLaneGeometry,
  computePxPerBeat,
} from "../src/components/chart/ChartCanvasRenderer";

describe("computePxPerBeat", () => {
  it("keeps visible beat count constant (~3.7 beats at 1.5x) across inline, mobile, 1080p, and 1440p full-screen heights", () => {
    // Inline Watch (340px, receptorY=62 -> runway=278 < 300 -> 1.0x)
    expect(computePxPerBeat(1.5, 340, 62)).toBeCloseTo(81, 5);
    // Inline desktop Play Along (410px, receptorY=62 -> runway=348 -> ~3.70 beats visible)
    const inlinePlay = computePxPerBeat(1.5, 410, 62);
    expect((410 - 62) / inlinePlay).toBeCloseTo(300 / 81, 4);
    // Tall mobile/desktop/1080p/1440p full-screen heights all show the exact same ~3.70 beats
    for (const h of [617, 718, 960, 1300]) {
      const px = computePxPerBeat(1.5, h, 62);
      expect((h - 62) / px).toBeCloseTo(300 / 81, 4);
    }
  });
});

describe("computeLaneGeometry", () => {
  it("aligns mobile full-stage lanes 1:1 with the 6px-padded bottom touch pads", () => {
    const se = computeLaneGeometry(320, false, true);
    expect(se.startX).toBeCloseTo(6, 5);
    expect(se.laneW).toBeCloseTo(77, 5);
    expect(se.startX * 2 + se.laneW * 4).toBeCloseTo(320, 5);
    expect(se.arrowSize).toBeLessThanOrEqual(50);

    const seInline = computeLaneGeometry(320, false, false);
    expect(seInline.laneW).toBeCloseTo(71, 5);
    expect(seInline.startX).toBeCloseTo(18, 5);

    const phone = computeLaneGeometry(390, false, true);
    expect(phone.startX).toBeCloseTo(6, 5);
    expect(phone.laneW).toBeCloseTo(94.5, 5);
    expect(phone.startX * 2 + phone.laneW * 4).toBeCloseTo(390, 5);
    expect(phone.arrowSize).toBeLessThanOrEqual(50);

    const boundary444 = computeLaneGeometry(444, false, true);
    expect(boundary444.startX).toBeCloseTo(6, 5);
    expect(boundary444.laneW).toBe(108);

    const wideMobile = computeLaneGeometry(600, false, true);
    expect(wideMobile.laneW).toBe(108);
    expect(wideMobile.laneW * 4).toBe(432);
    expect(wideMobile.arrowSize).toBeLessThanOrEqual(50);

    const landscapePhone = computeLaneGeometry(844, false, true);
    expect(landscapePhone.laneW).toBe(108);
    expect(landscapePhone.startX).toBe(206);

    const inlineCap = computeLaneGeometry(500, false, false);
    expect(inlineCap.laneW).toBe(76);

    const tiny = computeLaneGeometry(80, false, false);
    expect(tiny.laneW).toBe(16);
  });

  it("uses comfortable desktop lane widths inline and wider arcade lanes in full height", () => {
    const inline = computeLaneGeometry(590, true, false);
    expect(inline.laneW).toBe(68);
    expect(inline.arrowSize).toBeLessThanOrEqual(50);

    const full = computeLaneGeometry(1280, true, true);
    expect(full.laneW).toBe(78);
    expect(full.arrowSize).toBeLessThanOrEqual(50);
  });
});
