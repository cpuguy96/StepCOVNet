import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import {
  clearCanvasRendererCaches,
  computeLaneGeometry,
  computeNoteCullMargin,
  computeNoteY,
  computePxPerBeat,
  computeReceptorY,
  drawArrow,
  drawChartCanvas,
} from "../src/components/chart/ChartCanvasRenderer";
import { ChartControlsBar } from "../src/components/chart/ChartControlsBar";
import ChartPreviewer from "../src/components/chart/ChartPreviewer";
import { MobilePlayTopBar } from "../src/components/chart/MobilePlayTopBar";
import {
  DEFAULT_SPEED,
  readStoredScrollDirection,
  SCROLL_DIRECTION_STORAGE_KEY,
  writeStoredScrollDirection,
} from "../src/components/chart/chartConstants";
import { createGameState } from "../src/components/chart/GameEngine";
import type { ParsedChart, ParsedNote } from "../src/components/chart/SmParser";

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

function createMockCanvasCtx() {
  const linearGradients: Array<[number, number, number, number]> = [];
  const fillTexts: Array<{ text: string; x: number; y: number }> = [];
  const strokes: Array<unknown> = [];
  const ctx = {
    save: vi.fn(),
    restore: vi.fn(),
    translate: vi.fn(),
    rotate: vi.fn(),
    scale: vi.fn(),
    beginPath: vi.fn(),
    moveTo: vi.fn(),
    lineTo: vi.fn(),
    arc: vi.fn(),
    arcTo: vi.fn(),
    rect: vi.fn(),
    roundRect: vi.fn(),
    closePath: vi.fn(),
    clip: vi.fn(),
    fill: vi.fn(),
    fillRect: vi.fn(),
    stroke: vi.fn((arg?: unknown) => {
      strokes.push(arg);
    }),
    strokeText: vi.fn(),
    fillText: vi.fn((text: string, x: number, y: number) => {
      fillTexts.push({ text, x, y });
    }),
    createLinearGradient: vi.fn((x0: number, y0: number, x1: number, y1: number) => {
      linearGradients.push([x0, y0, x1, y1]);
      return { addColorStop: vi.fn() };
    }),
    createRadialGradient: vi.fn(() => ({ addColorStop: vi.fn() })),
    globalAlpha: 1,
    lineJoin: "miter",
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    font: "",
    textAlign: "left",
    textBaseline: "alphabetic",
  } as unknown as CanvasRenderingContext2D;
  return { ctx, linearGradients, fillTexts, strokes };
}

describe("Downscroll geometry & rendering", () => {
  it("mirrors computeReceptorY near the bottom with safe clearance while keeping upscroll identical", () => {
    const cases: Array<[number, number, boolean, boolean]> = [
      [340, 48.8, true, false],
      [520, 55.8, true, false],
      [718, 64.8, true, true],
      [998, 90.1, true, true],
      [617, 67.8, false, true],
      [340, 51, false, false],
      [200, 42, false, true],
    ];

    for (const [h, arrowSize, isDesktop, fullStage] of cases) {
      const upDefault = computeReceptorY(h, arrowSize, isDesktop, fullStage);
      const upExplicit = computeReceptorY(h, arrowSize, isDesktop, fullStage, "up");
      const down = computeReceptorY(h, arrowSize, isDesktop, fullStage, "down");

      expect(upExplicit).toBe(upDefault);
      expect(down).toBeGreaterThan(h * 0.5);
      // Safe bottom padding preserves arrow half-size clearance
      expect(h - down).toBeGreaterThanOrEqual(arrowSize * 0.5);
      // Normal heights mirror symmetrically within safe clamp
      if (h >= 340) {
        expect(down).toBeLessThanOrEqual(h - Math.round(arrowSize * 0.78 + 18));
        expect(down).toBeGreaterThanOrEqual(h - upDefault - 8);
      }
    }
  });

  it("places upcoming notes below receptorY in upscroll and above receptorY in downscroll", () => {
    const receptorUp = 80;
    const receptorDown = 540;
    const pxPerBeat = 120;

    // Default matches explicit "up"
    expect(computeNoteY(5, 4, receptorUp, pxPerBeat)).toBe(200);
    expect(computeNoteY(5, 4, receptorUp, pxPerBeat, "up")).toBe(200);
    expect(computeNoteY(4, 4, receptorUp, pxPerBeat, "up")).toBe(receptorUp);
    expect(computeNoteY(3, 4, receptorUp, pxPerBeat, "up")).toBe(-40);

    // Downscroll: upcoming notes enter from top (smaller Y) and fall down into bottom receptors
    expect(computeNoteY(5, 4, receptorDown, pxPerBeat, "down")).toBe(420);
    expect(computeNoteY(4, 4, receptorDown, pxPerBeat, "down")).toBe(receptorDown);
    expect(computeNoteY(3, 4, receptorDown, pxPerBeat, "down")).toBe(660);
    // Upcoming note strictly above receptorY in downscroll, strictly below in upscroll
    expect(computeNoteY(4.5, 4, receptorDown, pxPerBeat, "down")).toBeLessThan(receptorDown);
    expect(computeNoteY(4.5, 4, receptorUp, pxPerBeat, "up")).toBeGreaterThan(receptorUp);
  });

  it("preserves C-mod reading window using receptorY runway in downscroll", () => {
    const h = 998;
    const receptorDown = 883;
    const pxPerBeat = computePxPerBeat(1.0, h, receptorDown, true, 150, "down");
    const visibleBeats = receptorDown / pxPerBeat;
    const visibleSec = visibleBeats * (60 / 150);
    expect(visibleSec).toBeCloseTo(0.85, 5);
  });

  it("rebuilds horizon gradients when toggling scrollDirection and keeps HUD clear of bottom receptors", () => {
    const { ctx, linearGradients, fillTexts } = createMockCanvasCtx();
    const notes: ParsedNote[] = [
      { beat: 1, timeSec: 0.4, col: 0, kind: "tap", quant: 4 },
      { beat: 2, timeSec: 0.8, col: 1, kind: "hold", endBeat: 4, endTimeSec: 1.6, quant: 4 },
      { beat: 3, timeSec: 1.2, col: 2, kind: "roll", endBeat: 5, endTimeSec: 2.0, quant: 8 },
      { beat: 3.5, timeSec: 1.4, col: 3, kind: "mine", quant: 8 },
    ];
    const gs = createGameState(notes);
    gs.pressedLanes = [true, false, false, false];
    gs.entries[1].holdStatus = "active";
    gs.activeHolds[1] = gs.entries[1];
    gs.combo = 12;
    gs.judgedCount = 12;
    gs.counts.marvelous = 12;
    gs.lastJudgment = { judgment: "marvelous", timing: null, deltaSec: 0, atMs: 1000 };
    gs.holdFeedback[1] = { result: "ok", atMs: 1000 };

    clearCanvasRendererCaches(ctx);
    drawChartCanvas({
      ctx,
      width: 640,
      height: 520,
      timeSec: 1.0,
      beatPos: 2.5,
      bpm: 150,
      speed: 1.0,
      notes,
      mode: "play",
      gameState: gs,
      nowMs: 1050,
      isDesktopViewport: true,
      fullStage: false,
      scrollDirection: "up",
    });
    // 11 cached gradients created initially (topFade, bottomFade, laneBeam, hitGlow,
    // holdBeam, rollBeam, okFlash, ngFlash, padCyan, padHold, padRoll) — 0 per-frame allocations!
    expect(linearGradients.length).toBe(11);
    const upLaneBeam = linearGradients[2];
    expect(upLaneBeam[3]).toBe(520); // radiates downward to bottom

    // Drawing a second frame with identical dimensions reuses cached gradients (0 allocations)
    drawChartCanvas({
      ctx,
      width: 640,
      height: 520,
      timeSec: 1.016,
      beatPos: 2.54,
      bpm: 150,
      speed: 1.0,
      notes,
      mode: "play",
      gameState: gs,
      nowMs: 1066,
      isDesktopViewport: true,
      fullStage: false,
      scrollDirection: "up",
    });
    expect(linearGradients.length).toBe(11);

    // Switching to downscroll must invalidate the cache and flip the lane beam upward
    fillTexts.length = 0;
    drawChartCanvas({
      ctx,
      width: 640,
      height: 520,
      timeSec: 1.0,
      beatPos: 2.5,
      bpm: 150,
      speed: 1.0,
      notes,
      mode: "play",
      gameState: gs,
      nowMs: 1050,
      isDesktopViewport: true,
      fullStage: false,
      scrollDirection: "down",
    });
    expect(linearGradients.length).toBe(22);
    const downLaneBeam = linearGradients[13];
    expect(downLaneBeam[3]).toBe(0); // radiates upward from bottom receptors

    const { arrowSize } = computeLaneGeometry(640, true, false, 520);
    const receptorDown = computeReceptorY(520, arrowSize, true, false, "down");

    const okBadge = fillTexts.find((entry) => entry.text === "OK");
    expect(okBadge).toBeDefined();
    expect(okBadge!.y).toBeLessThan(receptorDown);

    const keycap = fillTexts.find((entry) => entry.text === "← D");
    expect(keycap).toBeDefined();
    expect(keycap!.y).toBeLessThan(80); // clear of bottom receptors

    // Watch mode smoke check in downscroll
    fillTexts.length = 0;
    drawChartCanvas({
      ctx,
      width: 390,
      height: 617,
      timeSec: 1.0,
      beatPos: 2.5,
      bpm: 150,
      speed: 1.0,
      notes,
      mode: "watch",
      gameState: null,
      nowMs: 1050,
      isDesktopViewport: false,
      fullStage: true,
      scrollDirection: "down",
    });
    const mobileReceptorDown = computeReceptorY(
      617,
      computeLaneGeometry(390, false, true, 617).arrowSize,
      false,
      true,
      "down",
    );
    const comboLabel = fillTexts.find((entry) => entry.text === "COMBO");
    expect(comboLabel).toBeDefined();
    expect(comboLabel!.y).toBeLessThan(mobileReceptorDown);
  });

  it("reads and writes scroll direction safely when localStorage is unavailable or throwing", () => {
    expect(readStoredScrollDirection("down")).toBe("down");
    expect(() => writeStoredScrollDirection("down")).not.toThrow();

    const originalWindow = globalThis.window;
    const store = new Map<string, string>();
    Object.defineProperty(globalThis, "window", {
      value: {
        localStorage: {
          getItem: (k: string) => store.get(k) ?? null,
          setItem: (k: string, v: string) => {
            store.set(k, v);
          },
        },
      },
      configurable: true,
    });
    try {
      expect(readStoredScrollDirection("up")).toBe("up");
      writeStoredScrollDirection("down");
      expect(store.get(SCROLL_DIRECTION_STORAGE_KEY)).toBe("down");
      expect(readStoredScrollDirection("up")).toBe("down");
      store.set(SCROLL_DIRECTION_STORAGE_KEY, "invalid");
      expect(readStoredScrollDirection("up")).toBe("up");
    } finally {
      Object.defineProperty(globalThis, "window", {
        value: originalWindow,
        configurable: true,
      });
    }
  });
});

describe("Scroll direction toggle SSR rendering", () => {
  const sampleCharts: ParsedChart[] = [
    {
      stepType: "dance-single",
      difficulty: "Hard",
      meter: 7,
      description: "",
      notes: [],
      stepRows: 10,
      durationSec: 60,
    },
  ];

  const minimalSm = `#TITLE:Scroll Test;
#ARTIST:Test;
#OFFSET:0.000;
#BPMS:0.000=120.000;
#NOTES:
     dance-single:
     :
     Hard:
     5:
     0,0,0,0,0:
1000
0100
0010
0001
;`;

  it("renders accessible toggle buttons with uniform 32px desktop and >=44px mobile hit targets", () => {
    const controlsUp = renderToStaticMarkup(
      createElement(ChartControlsBar, {
        charts: sampleCharts,
        activeDifficulty: "Hard",
        speed: 1,
        scrollDirection: "up",
        mode: "watch",
        isPlaying: false,
        currentTime: 0,
        onSelectDifficulty: () => {},
        onStepSpeed: () => {},
        onToggleScrollDirection: () => {},
        onSelectWatchMode: () => {},
        onSelectPlayMode: () => {},
        onRestart: () => {},
      }),
    );
    expect(controlsUp).toContain('aria-pressed="false"');
    expect(controlsUp).toContain("Scroll direction: Upscroll. Switch to Downscroll");
    expect(controlsUp).toContain("min-h-[44px]");
    expect(controlsUp).toContain("sm:min-h-[32px]");
    expect(controlsUp).toContain("w-[74px] sm:w-[64px]");

    const controlsDown = renderToStaticMarkup(
      createElement(ChartControlsBar, {
        charts: sampleCharts,
        activeDifficulty: "Hard",
        speed: 1,
        scrollDirection: "down",
        mode: "play",
        isPlaying: true,
        currentTime: 4,
        onSelectDifficulty: () => {},
        onStepSpeed: () => {},
        onToggleScrollDirection: () => {},
        onSelectWatchMode: () => {},
        onSelectPlayMode: () => {},
        onRestart: () => {},
      }),
    );
    expect(controlsDown).toContain('aria-pressed="true"');
    expect(controlsDown).toContain("Scroll direction: Downscroll. Switch to Upscroll");
    expect(controlsDown).toContain("Down");
    expect(controlsDown).toContain("sm:w-[64px]");

    // Zen 1-Row Play HUD (Mobile & Desktop Full-Screen): Accuracy % Top-Left, Title + separated
    // Difficulty / Lv N Center, Pause Top-Right (44x44px mobile, h-8 + Esc desktop)
    const zenMobile = renderToStaticMarkup(
      createElement(MobilePlayTopBar, {
        title: "Scroll Test",
        activeDifficulty: "Hard",
        meter: 7,
        accuracyPct: 94.2,
        currentTime: 12,
        totalSec: 60,
        isDesktop: false,
        onPause: () => {},
      }),
    );
    expect(zenMobile).toContain('<span class="sr-only">Accuracy 94.2%</span><span aria-hidden="true">94.2%</span>');
    expect(zenMobile).toContain('aria-valuetext="0:12 of 1:00"');
    expect(zenMobile).toContain("Scroll Test");
    expect(zenMobile).toContain(">Hard<");
    expect(zenMobile).toContain("Lv 7");
    expect(zenMobile).toContain("w-11 h-11");
    expect(zenMobile).toContain('aria-label="Pause"');
    expect(zenMobile.indexOf("94.2%")).toBeLessThan(zenMobile.indexOf('aria-label="Pause"'));

    const zenDesktop = renderToStaticMarkup(
      createElement(MobilePlayTopBar, {
        title: "Scroll Test",
        activeDifficulty: "Hard",
        meter: 7,
        accuracyPct: null,
        currentTime: 0,
        totalSec: 60,
        isDesktop: true,
        onPause: () => {},
      }),
    );
    expect(zenDesktop).toContain('<span class="sr-only">Accuracy pending</span><span aria-hidden="true">--.-%</span>');
    expect(zenDesktop).toContain('aria-valuetext="0:00 of 1:00"');
    expect(zenDesktop).toContain(">Esc<");
    expect(zenDesktop).toContain("h-8");

    const zenNonFinite = renderToStaticMarkup(
      createElement(MobilePlayTopBar, {
        title: "Edge Song",
        activeDifficulty: "Hard",
        meter: 7,
        accuracyPct: Number.NaN,
        currentTime: Number.POSITIVE_INFINITY,
        totalSec: Number.NaN,
        isDesktop: false,
        onPause: () => {},
      }),
    );
    expect(zenNonFinite).not.toContain("NaN");
    expect(zenNonFinite).not.toContain("Infinity");
    expect(zenNonFinite).toContain('<span class="sr-only">Accuracy pending</span><span aria-hidden="true">--.-%</span>');
    expect(zenNonFinite).toContain('text-sm sm:text-base font-bold leading-none text-[#94A3B8]');
    expect(zenNonFinite).toContain('aria-valuemin="0"');
    expect(zenNonFinite).toContain('aria-valuemax="1"');
    expect(zenNonFinite).toContain('aria-valuenow="0"');
    expect(zenNonFinite).toContain('aria-valuetext="0:00 of 0:00"');

    const zenNegInfAndPosInfTotal = renderToStaticMarkup(
      createElement(MobilePlayTopBar, {
        title: "Edge Song",
        activeDifficulty: "Hard",
        meter: 7,
        accuracyPct: Number.NEGATIVE_INFINITY,
        currentTime: Number.NEGATIVE_INFINITY,
        totalSec: Number.POSITIVE_INFINITY,
        isDesktop: false,
        onPause: () => {},
      }),
    );
    expect(zenNegInfAndPosInfTotal).not.toContain("NaN");
    expect(zenNegInfAndPosInfTotal).not.toContain("Infinity");
    expect(zenNegInfAndPosInfTotal).toContain('<span class="sr-only">Accuracy pending</span><span aria-hidden="true">--.-%</span>');
    expect(zenNegInfAndPosInfTotal).toContain('text-sm sm:text-base font-bold leading-none text-[#94A3B8]');
    expect(zenNegInfAndPosInfTotal).toContain('aria-valuemin="0"');
    expect(zenNegInfAndPosInfTotal).toContain('aria-valuemax="1"');
    expect(zenNegInfAndPosInfTotal).toContain('aria-valuenow="0"');
    expect(zenNegInfAndPosInfTotal).toContain('aria-valuetext="0:00 of 0:00"');

    const zenNegativeFinite = renderToStaticMarkup(
      createElement(MobilePlayTopBar, {
        title: "Edge Song",
        activeDifficulty: "Hard",
        meter: 7,
        accuracyPct: -5,
        currentTime: -10,
        totalSec: -30,
        isDesktop: false,
        onPause: () => {},
      }),
    );
    expect(zenNegativeFinite).toContain('<span class="sr-only">Accuracy 0.0%</span><span aria-hidden="true">0.0%</span>');
    expect(zenNegativeFinite).toContain('text-sm sm:text-base font-bold leading-none text-[#F8FAFC]');
    expect(zenNegativeFinite).toContain('aria-valuemin="0"');
    expect(zenNegativeFinite).toContain('aria-valuemax="1"');
    expect(zenNegativeFinite).toContain('aria-valuenow="0"');
    expect(zenNegativeFinite).toContain('aria-valuetext="0:00 of 0:00"');

    const zenOverRange = renderToStaticMarkup(
      createElement(MobilePlayTopBar, {
        title: "Edge Song",
        activeDifficulty: "Hard",
        meter: 7,
        accuracyPct: 120,
        currentTime: 999,
        totalSec: 60,
        isDesktop: false,
        onPause: () => {},
      }),
    );
    expect(zenOverRange).not.toContain("NaN");
    expect(zenOverRange).not.toContain("Infinity");
    expect(zenOverRange).toContain('<span class="sr-only">Accuracy 100.0%</span><span aria-hidden="true">100.0%</span>');
    expect(zenOverRange).toContain('text-sm sm:text-base font-bold leading-none text-[#F8FAFC]');
    expect(zenOverRange).toContain('aria-valuemin="0"');
    expect(zenOverRange).toContain('aria-valuemax="60"');
    expect(zenOverRange).toContain('aria-valuenow="60"');
    expect(zenOverRange).toContain('aria-valuetext="1:00 of 1:00"');

    const zenFractional = renderToStaticMarkup(
      createElement(MobilePlayTopBar, {
        title: "Edge Song",
        activeDifficulty: "Hard",
        meter: 7,
        accuracyPct: Number.POSITIVE_INFINITY,
        currentTime: 59.6,
        totalSec: 60,
        isDesktop: false,
        onPause: () => {},
      }),
    );
    expect(zenFractional).toContain('<span class="sr-only">Accuracy pending</span><span aria-hidden="true">--.-%</span>');
    expect(zenFractional).toContain('text-sm sm:text-base font-bold leading-none text-[#94A3B8]');
    expect(zenFractional).toContain('aria-valuenow="59"');
    expect(zenFractional).toContain('aria-valuetext="0:59 of 1:00"');

    const previewerDown = renderToStaticMarkup(
      createElement(ChartPreviewer, {
        title: "Scroll Test",
        smText: minimalSm,
        audioUrl: "https://example.com/audio.mp3",
        audioFilename: "audio.mp3",
        defaultScrollDirection: "down",
      }),
    );
    expect(previewerDown).toContain("Scroll direction: Downscroll. Switch to Upscroll");
  });

  it("clears mobile h-[38px] speed pill in inline Upscroll and bottom Watch CTA bar in inline Downscroll", () => {
    // Mobile 390px inline Watch Upscroll: top-2 (8px) + h-[38px] pill ends at y=46px
    const mobileGeo = computeLaneGeometry(390, false, false, 340);
    const mobileUpY = computeReceptorY(340, mobileGeo.arrowSize, false, false, "up", "watch");
    expect(mobileUpY - mobileGeo.arrowSize / 2).toBeGreaterThanOrEqual(60);

    // Mobile 390px inline Watch Downscroll: bottom-2.5 (10px) + min-h-[40px] CTA starts at y=290px
    const mobileWatchDownY = computeReceptorY(
      340,
      mobileGeo.arrowSize,
      false,
      false,
      "down",
      "watch",
    );
    expect(mobileWatchDownY + mobileGeo.arrowSize / 2).toBeLessThanOrEqual(276);

    // Desktop 590px inline Watch Downscroll: bottom-3 (12px) + ~36px CTA starts at y=292px
    const desktopGeo = computeLaneGeometry(590, true, false, 340);
    const desktopWatchDownY = computeReceptorY(
      340,
      desktopGeo.arrowSize,
      true,
      false,
      "down",
      "watch",
    );
    expect(desktopWatchDownY + desktopGeo.arrowSize / 2).toBeLessThanOrEqual(280);

    // Full-stage Play Along Downscroll places receptors in the ~79-80% Hoober thumb zone
    // (bottom clearance clamped to 76..144px, strictly clear of the 34px bottom gesture guard)
    const fullPlayGeo = computeLaneGeometry(390, false, true, 617);
    const fullPlayDownY = computeReceptorY(
      617,
      fullPlayGeo.arrowSize,
      false,
      true,
      "down",
      "play",
    );
    expect(fullPlayDownY).toBe(617 - Math.round(617 * 0.19));
    expect(fullPlayDownY).toBeGreaterThanOrEqual(500);
    expect(617 - fullPlayDownY).toBeGreaterThanOrEqual(76);
  });
});
