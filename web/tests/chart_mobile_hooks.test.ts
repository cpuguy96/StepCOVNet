import fs from "node:fs";
import path from "node:path";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import {
  applyAudioOffsetSec,
  clampAudioOffsetMs,
  computeSuggestedAudioOffsetMs,
  computeTimingBreakdown,
  createFinishResultReporter,
  formatMissDetail,
  formatPlainTimingSummary,
  isExportCancelledError,
  isTouchFirstDevice,
  MAX_AUDIO_OFFSET_MS,
  MIN_AUDIO_OFFSET_MS,
  pickSuggestedDifficulty,
  resolveDefaultScrollDirection,
  runCustomExportZip,
  SUGGESTED_OFFSET_THRESHOLD_MS,
  triggerHoldCompleteHaptic,
  triggerTapHaptic,
} from "../src/components/chart/chartConstants";
import {
  CHART_LANE_BEAM_DECAY_MS,
  computeChartLanePressGlow,
  resolveChartLaneGlow,
} from "../src/components/chart/ChartCanvasRenderer";
import ChartPreviewer, {
  WEB_PLAY_COUNTDOWN_SEC,
  canAcceptPlayLaneInput,
  computeCountdownStep,
  computeSuggestedAudioOffsetMs as reexportedSuggestedOffset,
  computeWebPlayLeadInSec,
  computeWebPlayPrepSec,
  resolveExitFullStageFocusTarget,
  resolveWebPreRollFrame,
  shouldIgnoreAudioPauseEvent,
  type ChartPreviewerProps,
  type FinishResultMeta,
  type GameResultsSummary,
} from "../src/components/chart/ChartPreviewer";
import { ChartControlsBar } from "../src/components/chart/ChartControlsBar";
import { ChartTransportRail } from "../src/components/chart/ChartTransportRail";
import { DifficultyStepper } from "../src/components/chart/DifficultyStepper";
import { MobilePreviewOptionsPopover } from "../src/components/chart/MobilePreviewOptionsPopover";
import { ControlsHelpButton } from "../src/components/chart/ControlsHelpButton";
import { DifficultySwitcherMenu } from "../src/components/chart/DifficultySwitcherMenu";
import { TrackSwitcherMenu } from "../src/components/chart/TrackSwitcherMenu";
import StudioWidget from "../src/components/StudioWidget";
import {
  DesktopFullPauseOverlay,
  DesktopInlinePauseCard,
  MobileBeforeOverlay,
  MobilePauseOptionsOverlay,
  resolveDesktopFullPauseEscapeAction,
} from "../src/components/chart/ChartPauseOverlay";
import { ChartResultsOverlay } from "../src/components/chart/ChartResultsOverlay";
import {
  createGameState,
  pressLane,
  releaseLane,
  summarizeGame,
} from "../src/components/chart/GameEngine";
import type { ParsedNote } from "../src/components/chart/SmParser";

const MINIMAL_SM = `#TITLE:Offset Test;
#ARTIST:Test;
#OFFSET:0.000;
#BPMS:0.000=120.000;
#NOTES:
     dance-single:
     :
     Hard:
     5:
     0,0,0,0,0:
0000
0000
0000
0000
,
1000
0100
0010
0001
;`;

function makeSummary(
  overrides: Partial<GameResultsSummary> = {},
): GameResultsSummary {
  return {
    counts: { marvelous: 10, perfect: 2, great: 0, good: 0, miss: 0 },
    okCount: 0,
    ngCount: 0,
    holdOkCount: 0,
    holdNgCount: 0,
    earlyCount: 0,
    lateCount: 2,
    meanOffsetMs: 45,
    fullCombo: true,
    combo: 12,
    maxCombo: 12,
    judgedCount: 12,
    totalNotes: 12,
    accuracyPct: 99.1,
    grade: "S",
    ...overrides,
  };
}

function makeTap(timeSec: number, col: 0 | 1 | 2 | 3): ParsedNote {
  return { beat: timeSec * 2, timeSec, col, kind: "tap", quant: 4 };
}

describe("audioOffsetMs clamping and sign convention", () => {
  it("clamps offsets to [-250, 250] and sanitizes non-finite or -0 values", () => {
    expect(MIN_AUDIO_OFFSET_MS).toBe(-250);
    expect(MAX_AUDIO_OFFSET_MS).toBe(250);
    expect(clampAudioOffsetMs(0)).toBe(0);
    expect(Object.is(clampAudioOffsetMs(-0), 0)).toBe(true);
    expect(clampAudioOffsetMs(125)).toBe(125);
    expect(clampAudioOffsetMs(-125)).toBe(-125);
    expect(clampAudioOffsetMs(400)).toBe(250);
    expect(clampAudioOffsetMs(-400)).toBe(-250);
    expect(clampAudioOffsetMs(Number.NaN)).toBe(0);
    expect(clampAudioOffsetMs(Number.POSITIVE_INFINITY)).toBe(0);
    expect(clampAudioOffsetMs(Number.NEGATIVE_INFINITY)).toBe(0);
  });

  it("shifts effective chart time backward for positive offsets (late Bluetooth audio)", () => {
    expect(applyAudioOffsetSec(1.15, 150)).toBeCloseTo(1.0, 6);
    expect(applyAudioOffsetSec(0.92, -80)).toBeCloseTo(1.0, 6);
    expect(applyAudioOffsetSec(1.0, 0)).toBeCloseTo(1.0, 6);
    // Out-of-range offsets are clamped before applying
    expect(applyAudioOffsetSec(1.0, 500)).toBeCloseTo(0.75, 6);
    expect(applyAudioOffsetSec(1.0, -500)).toBeCloseTo(1.25, 6);
    // Start of track smoothly goes negative without snapping to 0
    expect(applyAudioOffsetSec(0, 150)).toBeCloseTo(-0.15, 6);
    expect(applyAudioOffsetSec(Number.NaN, 150)).toBeCloseTo(-0.15, 6);
  });

  it("turns late Bluetooth taps into marvelous hits once calibrated with positive audioOffsetMs", () => {
    const notes = [makeTap(1.0, 0), makeTap(2.0, 1), makeTap(3.0, 2)];
    const rawTapTimesSec = [1.15, 2.15, 3.15]; // user hears audio +150ms late

    // Uncalibrated run (0 ms): raw taps register +150ms late -> outside marvelous
    const uncalibrated = createGameState(notes);
    for (let i = 0; i < notes.length; i++) {
      const effectiveT = applyAudioOffsetSec(rawTapTimesSec[i], 0);
      pressLane(uncalibrated, notes[i].col, effectiveT, rawTapTimesSec[i] * 1000);
    }
    const uncalSummary = summarizeGame(uncalibrated);
    expect(uncalSummary.counts.marvelous).toBe(0);

    // Calibrated run with +150 ms audioOffsetMs: exact same raw taps hit dead-on
    const calibrated = createGameState(notes);
    for (let i = 0; i < notes.length; i++) {
      const effectiveT = applyAudioOffsetSec(rawTapTimesSec[i], 150);
      expect(
        pressLane(calibrated, notes[i].col, effectiveT, rawTapTimesSec[i] * 1000),
      ).toBe("marvelous");
    }
    const calSummary = summarizeGame(calibrated);
    expect(calSummary.counts.marvelous).toBe(3);
    expect(calSummary.meanOffsetMs).toBe(0);
    expect(computeSuggestedAudioOffsetMs(150, calSummary.meanOffsetMs)).toBeNull();
  });

  it("round-trips a +60ms late run through computeSuggestedAudioOffsetMs to 0ms mean error", () => {
    const notes = [makeTap(1.0, 0), makeTap(2.0, 1), makeTap(3.0, 2), makeTap(4.0, 3)];
    const rawTapTimesSec = notes.map((n) => n.timeSec + 0.06);

    const run1 = createGameState(notes);
    for (let i = 0; i < notes.length; i++) {
      const effectiveT = applyAudioOffsetSec(rawTapTimesSec[i], 0);
      pressLane(run1, notes[i].col, effectiveT, rawTapTimesSec[i] * 1000);
    }
    const summary1 = summarizeGame(run1);
    expect(summary1.meanOffsetMs).toBeCloseTo(60, 1);

    const suggested = computeSuggestedAudioOffsetMs(0, summary1.meanOffsetMs);
    expect(suggested).toBe(60);

    const run2 = createGameState(notes);
    for (let i = 0; i < notes.length; i++) {
      const effectiveT = applyAudioOffsetSec(rawTapTimesSec[i], suggested!);
      expect(
        pressLane(run2, notes[i].col, effectiveT, rawTapTimesSec[i] * 1000),
      ).toBe("marvelous");
    }
    const summary2 = summarizeGame(run2);
    expect(summary2.meanOffsetMs).toBe(0);
    expect(computeSuggestedAudioOffsetMs(suggested!, summary2.meanOffsetMs)).toBeNull();
  });
});

describe("computeSuggestedAudioOffsetMs", () => {
  it("is re-exported identically from ChartPreviewer", () => {
    expect(reexportedSuggestedOffset).toBe(computeSuggestedAudioOffsetMs);
  });

  it("returns null for null, non-finite, or sub-threshold (< 15 ms) mean offsets", () => {
    expect(SUGGESTED_OFFSET_THRESHOLD_MS).toBe(15);
    expect(computeSuggestedAudioOffsetMs(0, null)).toBeNull();
    expect(computeSuggestedAudioOffsetMs(40, Number.NaN)).toBeNull();
    expect(computeSuggestedAudioOffsetMs(0, 0)).toBeNull();
    expect(computeSuggestedAudioOffsetMs(0, 14.9)).toBeNull();
    expect(computeSuggestedAudioOffsetMs(0, -14.9)).toBeNull();
  });

  it("computes rounded sum at and above threshold and clamps to [-250, 250]", () => {
    expect(computeSuggestedAudioOffsetMs(0, 15)).toBe(15);
    expect(computeSuggestedAudioOffsetMs(0, -15)).toBe(-15);
    expect(computeSuggestedAudioOffsetMs(10, 45.4)).toBe(55);
    expect(computeSuggestedAudioOffsetMs(10, 45.6)).toBe(56);
    expect(computeSuggestedAudioOffsetMs(20, -55.4)).toBe(-35);
    expect(computeSuggestedAudioOffsetMs(220, 60)).toBe(250);
    expect(computeSuggestedAudioOffsetMs(-220, -60)).toBe(-250);
    expect(Object.is(computeSuggestedAudioOffsetMs(20, -20), 0)).toBe(true);
  });
});

describe("triggerTapHaptic", () => {
  it("calls custom onTapHaptic override instead of navigator.vibrate", () => {
    const vibrateSpy = vi.fn();
    const originalVibrate = navigator.vibrate;
    Object.defineProperty(navigator, "vibrate", {
      value: vibrateSpy,
      configurable: true,
    });
    try {
      const hapticSpy = vi.fn();
      triggerTapHaptic(hapticSpy);
      expect(hapticSpy).toHaveBeenCalledTimes(1);
      expect(vibrateSpy).not.toHaveBeenCalled();

      // Swallows exceptions from custom bridge cleanly
      expect(() =>
        triggerTapHaptic(() => {
          throw new Error("haptics unavailable");
        }),
      ).not.toThrow();
      expect(vibrateSpy).not.toHaveBeenCalled();
    } finally {
      Object.defineProperty(navigator, "vibrate", {
        value: originalVibrate,
        configurable: true,
      });
    }
  });

  it("falls back to navigator.vibrate(6) when onTapHaptic is omitted", () => {
    const vibrateSpy = vi.fn();
    const originalVibrate = navigator.vibrate;
    Object.defineProperty(navigator, "vibrate", {
      value: vibrateSpy,
      configurable: true,
    });
    try {
      triggerTapHaptic(undefined);
      expect(vibrateSpy).toHaveBeenCalledTimes(1);
      expect(vibrateSpy).toHaveBeenCalledWith(6);

      // Swallows errors if vibrate throws
      Object.defineProperty(navigator, "vibrate", {
        value: () => {
          throw new Error("blocked");
        },
        configurable: true,
      });
      expect(() => triggerTapHaptic()).not.toThrow();
    } finally {
      Object.defineProperty(navigator, "vibrate", {
        value: originalVibrate,
        configurable: true,
      });
    }
  });
});

describe("createFinishResultReporter", () => {
  it("fires once per completed play-along run and resets cleanly for the next run", () => {
    const reporter = createFinishResultReporter();
    const cb = vi.fn<(s: GameResultsSummary, m: FinishResultMeta) => void>();

    // Zero judged notes must never report completion
    const empty = makeSummary({ judgedCount: 0 });
    expect(reporter.emit(empty, { difficulty: "Hard", speed: 1 }, cb)).toBe(false);
    expect(cb).not.toHaveBeenCalled();

    // First valid completion emits once; duplicate calls in same run are ignored
    const run1 = makeSummary({ accuracyPct: 98.5, grade: "S" });
    expect(reporter.emit(run1, { difficulty: "Hard", speed: 1.25 }, cb)).toBe(true);
    expect(reporter.emit(run1, { difficulty: "Hard", speed: 1.25 }, cb)).toBe(false);
    expect(cb).toHaveBeenCalledTimes(1);
    expect(cb).toHaveBeenCalledWith(run1, { difficulty: "Hard", speed: 1.25 });

    // Resetting for a new run allows the next run to report exactly once
    reporter.reset();
    const run2 = makeSummary({ accuracyPct: 99.4, grade: "S" });
    expect(reporter.emit(run2, { difficulty: "Challenge", speed: 1.5 }, cb)).toBe(true);
    expect(reporter.emit(run2, { difficulty: "Challenge", speed: 1.5 }, cb)).toBe(false);
    expect(cb).toHaveBeenCalledTimes(2);
    expect(cb).toHaveBeenLastCalledWith(run2, {
      difficulty: "Challenge",
      speed: 1.5,
    });
  });
});

describe("ChartResultsOverlay, pause overlays, and ChartPreviewer rendering", () => {
  it("formats average timing in plain English and keeps ChartResultsOverlay strictly read-only", () => {
    expect(formatPlainTimingSummary(null).label).toBe("--");
    expect(formatPlainTimingSummary(0)).toMatchObject({ label: "On beat", tone: "emerald" });
    expect(formatPlainTimingSummary(4)).toMatchObject({ label: "On beat", tone: "emerald" });
    expect(formatPlainTimingSummary(-15)).toMatchObject({ label: "15 ms early", tone: "cyan" });
    expect(formatPlainTimingSummary(45)).toMatchObject({ label: "45 ms late", tone: "amber" });

    const baseProps = {
      title: "Offset Test",
      difficulty: "Hard" as const,
      meter: 5,
      resultsSummary: makeSummary({ meanOffsetMs: 45 }),
      downloading: false,
      onPlayAgain: () => {},
      onDownloadZip: () => {},
    };

    const positiveHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, baseProps),
    );
    expect(positiveHtml).toContain("Timing details");
    expect(positiveHtml).toContain("45 ms late");
    expect(positiveHtml).not.toContain("+45 ms");
    expect(positiveHtml).not.toMatch(/calibrat|apply/i);
    expect(positiveHtml).not.toMatch(/\b\d+(?:\.\d+)?x\b/);

    const negativeHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        ...baseProps,
        resultsSummary: makeSummary({ meanOffsetMs: -55 }),
      }),
    );
    expect(negativeHtml).toContain("55 ms early");
    expect(negativeHtml).not.toContain("-55 ms");
    expect(negativeHtml).not.toMatch(/calibrat|apply/i);
  });

  it("renders silent DifficultyStrip/DifficultyStepper on ChartResultsOverlay with monotonic ramp and spatial continuity", () => {
    const charts = [
      { difficulty: "Beginner" as const, meter: 1 },
      { difficulty: "Easy" as const, meter: 3 },
      { difficulty: "Medium" as const, meter: 6 },
      { difficulty: "Hard" as const, meter: 8 },
      { difficulty: "Challenge" as const, meter: 10 },
    ];

    expect(pickSuggestedDifficulty(charts, "Hard", 49.0)).toEqual({
      difficulty: "Medium",
      meter: 6,
    });
    expect(pickSuggestedDifficulty(charts, "Hard", 70.0)).toEqual({
      difficulty: "Challenge",
      meter: 10,
    });
    expect(pickSuggestedDifficulty(charts, "Beginner", 45.0)).toBeNull();
    expect(pickSuggestedDifficulty([charts[3]], "Hard", 90)).toBeNull();

    // Desktop Inline (compactInline) inside StudioWidget: frameless header, omits duplicate Export when hideExport=true
    const compactHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Fight for Better Future",
        difficulty: "Hard",
        meter: 8,
        resultsSummary: makeSummary({ accuracyPct: 49.0, grade: "D" }),
        downloading: false,
        compactInline: true,
        hideExport: true,
        availableDifficulties: charts,
        onExit: () => {},
        onEnterFullScreen: () => {},
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
      }),
    );
    expect(compactHtml).toContain("Play again");
    expect(compactHtml).toContain("Beg");
    expect(compactHtml).toContain("Chal");
    expect(compactHtml).toContain("Lv 8");
    expect(compactHtml).toContain("bg-[#06080C] flex flex-col");
    expect(compactHtml).toContain("Full screen results");
    expect(compactHtml).not.toContain(">Export<");
    // Monotonic ramp & neutral counts (no rainbow numbers, no Try a new difficulty / Suggested / Song Clear)
    expect(compactHtml).toContain("#38BDF8");
    expect(compactHtml).toContain("#10B981");
    expect(compactHtml).toContain("#F59E0B");
    expect(compactHtml).toContain("#64748B");
    expect(compactHtml).toContain("#FF3B5C");
    expect(compactHtml).not.toContain("Try a new difficulty");
    expect(compactHtml).not.toContain("Suggested:");
    expect(compactHtml).not.toContain("Timing Balance");
    expect(compactHtml).not.toContain("Song Clear");

    // Full-stage desktop 2-col results render Back, Export, Next song, Space hint,
    // consistent Notes Hit denominator (totalNotes even with ghost-tap misses), and 3-part Early / On beat / Late timing
    const ghostTapSummary = makeSummary({
      counts: { marvelous: 165, perfect: 85, great: 38, good: 5, miss: 7 },
      holdOkCount: 0,
      holdNgCount: 0,
      earlyCount: 15,
      lateCount: 113,
      meanOffsetMs: 20,
      maxCombo: 135,
      totalNotes: 297,
      judgedCount: 300,
      accuracyPct: 90.6,
      grade: "A",
    });
    const tb = computeTimingBreakdown(ghostTapSummary);
    expect(tb.hitsTotal).toBe(293);
    expect(tb.totalNotes).toBe(297);
    expect(tb.missedNotes).toBe(4);
    expect(tb.extraTaps).toBe(3);
    expect(tb.earlyCount + tb.onBeatCount + tb.lateCount).toBe(293);
    expect(tb.onBeatCount).toBe(165);
    expect(tb.earlyPct + tb.onBeatPct + tb.latePct).toBeCloseTo(100, 6);

    // All-Marvelous run keeps 100% On beat bar (early=0, late=0)
    const am = computeTimingBreakdown(
      makeSummary({
        counts: { marvelous: 297, perfect: 0, great: 0, good: 0, miss: 0 },
        earlyCount: 0,
        lateCount: 0,
        totalNotes: 297,
      }),
    );
    expect(am.onBeatCount).toBe(297);
    expect(am.onBeatPct).toBe(100);
    expect(am.extraTaps).toBe(0);

    // Zero-hit run produces 0% widths with no NaN
    const zeroHits = computeTimingBreakdown(
      makeSummary({
        counts: { marvelous: 0, perfect: 0, great: 0, good: 0, miss: 50 },
        earlyCount: 0,
        lateCount: 0,
        totalNotes: 50,
      }),
    );
    expect(zeroHits.timingTotal).toBe(0);
    expect(zeroHits.earlyPct).toBe(0);
    expect(zeroHits.onBeatPct).toBe(0);
    expect(zeroHits.latePct).toBe(0);

    // Edge cases: all-zero, synthetic totalNotes=0 fallback, hits > totalNotes clamp,
    // early+late > hits conservation, and NaN/Infinity/negative field sanitization
    const allZero = computeTimingBreakdown(
      makeSummary({
        counts: { marvelous: 0, perfect: 0, great: 0, good: 0, miss: 0 },
        earlyCount: 0,
        lateCount: 0,
        totalNotes: 0,
      }),
    );
    expect(allZero.totalNotes).toBe(0);
    expect(allZero.notesHit).toBe(0);
    expect(allZero.timingTotal).toBe(0);

    const syntheticZeroTotal = computeTimingBreakdown(
      makeSummary({
        counts: { marvelous: 6, perfect: 3, great: 1, good: 0, miss: 2 },
        earlyCount: 2,
        lateCount: 2,
        totalNotes: 0,
      }),
    );
    expect(syntheticZeroTotal.totalNotes).toBe(12);
    expect(syntheticZeroTotal.notesHit).toBe(10);
    expect(syntheticZeroTotal.onBeatCount).toBe(6);

    const clampedHits = computeTimingBreakdown(
      makeSummary({
        counts: { marvelous: 20, perfect: 10, great: 0, good: 0, miss: 0 },
        earlyCount: 5,
        lateCount: 5,
        totalNotes: 25,
      }),
    );
    expect(clampedHits.notesHit).toBe(25);
    expect(clampedHits.missedNotes).toBe(0);

    const malformed = computeTimingBreakdown(
      makeSummary({
        counts: {
          marvelous: Number.NaN,
          perfect: 10,
          great: -5,
          good: 0,
          miss: Number.POSITIVE_INFINITY,
        },
        earlyCount: 8,
        lateCount: 9,
        totalNotes: Number.POSITIVE_INFINITY,
      }),
    );
    expect(malformed.hitsTotal).toBe(10);
    expect(malformed.judgedTotal).toBe(10);
    expect(malformed.notesHit).toBe(10);
    expect(malformed.totalNotes).toBe(10);
    expect(malformed.missedNotes).toBe(0);
    expect(malformed.extraTaps).toBe(0);
    expect(malformed.earlyCount).toBe(8);
    expect(malformed.lateCount).toBe(2);
    expect(malformed.onBeatCount).toBe(0);
    expect(malformed.timingTotal).toBe(10);
    expect(malformed.earlyPct + malformed.onBeatPct + malformed.latePct).toBeCloseTo(100, 6);

    // formatMissDetail handles 0/malformed extra taps, singular/plural, and 0 missed notes cleanly
    expect(formatMissDetail(4, 0)).toBeUndefined();
    expect(formatMissDetail(4, Number.NaN)).toBeUndefined();
    expect(formatMissDetail(Number.NaN, 2)).toBe("2 extra taps");
    expect(formatMissDetail(1, 1)).toBe("1 missed note · 1 extra tap");
    expect(formatMissDetail(4, 3)).toBe("4 missed notes · 3 extra taps");
    expect(formatMissDetail(0, 3)).toBe("3 extra taps");
    expect(formatMissDetail(0, 1)).toBe("1 extra tap");

    const fullDesktopHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Cyberpunk Moonlight",
        difficulty: "Challenge",
        meter: 10,
        resultsSummary: ghostTapSummary,
        downloading: false,
        fullStage: true,
        isMobile: false,
        exitLabel: "Back",
        availableDifficulties: charts,
        nextTrackTitle: "Fight for Better Future",
        onExit: () => {},
        onExitFullHeight: () => {},
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
        onSelectNextTrack: () => {},
      }),
    );
    expect(fullDesktopHtml).toContain('role="dialog"');
    expect(fullDesktopHtml).toContain('aria-modal="true"');
    expect(fullDesktopHtml).toContain(">Back<");
    expect(fullDesktopHtml).toContain(">Export<");
    expect(fullDesktopHtml).toContain("Next song");
    expect(fullDesktopHtml).toContain(">Space<");
    expect(fullDesktopHtml).not.toContain("Export Chart");
    expect(fullDesktopHtml).not.toMatch(/text-\[(?:10|11)px\]/);
    // Notes Hit shares totalNotes (297) with Max Combo, never inflated to 300 by extra taps
    expect(fullDesktopHtml).toMatch(/293<span[^>]*>\s*\/ 297<\/span>/);
    expect(fullDesktopHtml).not.toContain("/300");
    expect(fullDesktopHtml).not.toContain("/ 300");
    expect(fullDesktopHtml).toContain('title="4 missed notes · 3 extra taps"');
    expect(fullDesktopHtml).toContain('<span class="sr-only"> (4 missed notes · 3 extra taps)</span>');
    expect(fullDesktopHtml).not.toMatch(/<div[^>]*aria-label="Miss:/);
    // 3-part timing breakdown sums to 100% of hits (15 + 165 + 113 = 293)
    expect(fullDesktopHtml).toContain("Early 15");
    expect(fullDesktopHtml).toContain("On beat 165");
    expect(fullDesktopHtml).toContain("Late 113");
    expect(fullDesktopHtml).toContain("bg-[#38BDF8]");
    expect(fullDesktopHtml).toContain("bg-[#10B981]");
    expect(fullDesktopHtml).toContain("bg-[#F59E0B]");
    expect(fullDesktopHtml).not.toContain("Early hits:");
    expect(fullDesktopHtml).not.toContain("Late hits:");

    // All-Marvelous desktop render keeps 100% emerald On beat bar; zero-hit hides timing bar
    const allMarvelousHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Cyberpunk Moonlight",
        difficulty: "Challenge",
        meter: 10,
        resultsSummary: makeSummary({
          counts: { marvelous: 297, perfect: 0, great: 0, good: 0, miss: 0 },
          holdOkCount: 0,
          holdNgCount: 0,
          earlyCount: 0,
          lateCount: 0,
          meanOffsetMs: 0,
          fullCombo: true,
          maxCombo: 297,
          totalNotes: 297,
          accuracyPct: 100,
          grade: "S",
        }),
        downloading: false,
        fullStage: true,
        isMobile: false,
        onPlayAgain: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(allMarvelousHtml).toContain("On beat 297");
    expect(allMarvelousHtml).toContain('bg-[#10B981]" style="width:100%"');

    const zeroHitHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Cyberpunk Moonlight",
        difficulty: "Challenge",
        meter: 10,
        resultsSummary: makeSummary({
          counts: { marvelous: 0, perfect: 0, great: 0, good: 0, miss: 50 },
          holdOkCount: 0,
          holdNgCount: 0,
          earlyCount: 0,
          lateCount: 0,
          meanOffsetMs: null,
          maxCombo: 0,
          totalNotes: 50,
          accuracyPct: 0,
          grade: "D",
        }),
        downloading: false,
        fullStage: true,
        isMobile: false,
        onPlayAgain: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(zeroHitHtml).not.toContain("Early 0");
    expect(zeroHitHtml).not.toContain("On beat 0");

    // Malformed summary never leaks Infinity/NaN or negative CSS bar widths
    const malformedHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Cyberpunk Moonlight",
        difficulty: "Challenge",
        meter: 10,
        resultsSummary: makeSummary({
          counts: {
            marvelous: Number.NaN,
            perfect: 10,
            great: -5,
            good: 0,
            miss: Number.POSITIVE_INFINITY,
          },
          holdOkCount: 0,
          holdNgCount: 0,
          earlyCount: Number.NaN,
          lateCount: Number.POSITIVE_INFINITY,
          meanOffsetMs: null,
          maxCombo: 4,
          totalNotes: Number.POSITIVE_INFINITY,
          accuracyPct: Number.NaN,
          grade: "D",
        }),
        downloading: false,
        fullStage: true,
        isMobile: false,
        onPlayAgain: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(malformedHtml).not.toContain("Infinity");
    expect(malformedHtml).not.toContain("NaN");
    expect(malformedHtml).not.toMatch(/width:-/);

    // Desktop Inline (compactInline) also shows 3-part Early / On beat / Late summing to hitsTotal
    const inlineGhostHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Cyberpunk Moonlight",
        difficulty: "Challenge",
        meter: 10,
        resultsSummary: ghostTapSummary,
        downloading: false,
        compactInline: true,
        hideExport: true,
        availableDifficulties: charts,
        onExit: () => {},
        onEnterFullScreen: () => {},
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
      }),
    );
    expect(inlineGhostHtml).toContain("Early 15");
    expect(inlineGhostHtml).toContain("On beat 165");
    expect(inlineGhostHtml).toContain("Late 113");
    expect(inlineGhostHtml).toMatch(/293<span[^>]*>\s*\/ 297<\/span>/);
    expect(inlineGhostHtml).not.toContain("/300");

    // Mobile Web expanded Timing details render 3-part Early / On beat / Late + 3-segment bar
    const mobileExpandedHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Cyberpunk Moonlight",
        difficulty: "Challenge",
        meter: 10,
        resultsSummary: ghostTapSummary,
        downloading: false,
        fullStage: true,
        isMobile: true,
        initialTimingOpen: true,
        availableDifficulties: charts,
        onExit: () => {},
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
      }),
    );
    expect(mobileExpandedHtml).toMatch(/293<span[^>]*>\s*\/ 297<\/span>/);
    expect(mobileExpandedHtml).toContain("4 missed notes · 3 extra taps");
    expect(mobileExpandedHtml).toContain("Early 15");
    expect(mobileExpandedHtml).toContain("On beat 165");
    expect(mobileExpandedHtml).toContain("Late 113");
    expect(mobileExpandedHtml).toContain("bg-[#38BDF8]");
    expect(mobileExpandedHtml).toContain("bg-[#10B981]");
    expect(mobileExpandedHtml).toContain("bg-[#F59E0B]");

    // Full-stage mobile frameless results use silent DifficultyStepper + safe areas
    const fullMobileHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Fight for Better Future",
        difficulty: "Challenge",
        meter: 9,
        resultsSummary: makeSummary({ accuracyPct: 73.1, grade: "C" }),
        downloading: true,
        fullStage: true,
        isMobile: true,
        availableDifficulties: charts,
        onExit: () => {},
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
      }),
    );
    expect(fullMobileHtml).toContain("Easier difficulty");
    expect(fullMobileHtml).toContain("Harder difficulty");
    expect(fullMobileHtml).toContain("Exporting…");
    expect(fullMobileHtml).toContain("safe-area-inset-top");
    expect(fullMobileHtml).toContain("safe-area-inset-bottom");
    // Mobile results Back & Export controls use tactile bordered obsidian surfaces
    expect(fullMobileHtml).toContain(
      "min-w-[44px] h-11 px-3 rounded-xl border border-white/[0.1] bg-[#0B0F17]/80",
    );

    // Single-chart song hides difficulty selector cleanly
    const singleChartHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Solo Chart",
        difficulty: "Hard",
        meter: 8,
        resultsSummary: makeSummary({ accuracyPct: 90.0, grade: "A" }),
        downloading: false,
        isMobile: true,
        availableDifficulties: [{ difficulty: "Hard", meter: 8 }],
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
      }),
    );
    expect(singleChartHtml).not.toContain("Easier difficulty");
  });

  it("renders Desktop Inline Pause, Full-Screen 2-Col Pause, and Mobile Before/Pause Options overlays", () => {
    const charts = [
      { difficulty: "Easy" as const, meter: 3 },
      { difficulty: "Hard" as const, meter: 8 },
      { difficulty: "Challenge" as const, meter: 10 },
    ];

    // Desktop Inline Pause: compact canvas-scoped card with centered Resume [Space], clean Restart (tooltip hotkey only), Full screen
    const inlinePauseHtml = renderToStaticMarkup(
      createElement(DesktopInlinePauseCard, {
        currentTime: 42,
        totalSec: 120,
        onResume: () => {},
        onRestart: () => {},
        onEnterFullScreen: () => {},
      }),
    );
    expect(inlinePauseHtml).toContain("Paused");
    expect(inlinePauseHtml).toContain("0:42 / 2:00");
    expect(inlinePauseHtml).toContain("Resume");
    expect(inlinePauseHtml).toContain(">Space<");
    expect(inlinePauseHtml).not.toContain(">Esc<");
    expect(inlinePauseHtml).toContain("Restart");
    expect(inlinePauseHtml).not.toContain(">Shift+R<");
    expect(inlinePauseHtml).toContain('title="Restart song (Shift+R)"');
    expect(inlinePauseHtml).toContain('aria-keyshortcuts="Shift+R"');
    const inlineRegion = inlinePauseHtml.match(/<div\b[^>]*role="region"[^>]*>/)?.[0] ?? "";
    const inlineTitleId = inlineRegion.match(/aria-labelledby="([^"]+)"/)?.[1];
    expect(inlineTitleId, "DesktopInlinePauseCard missing aria-labelledby").toBeTruthy();
    expect(inlinePauseHtml).toContain(`<h2 id="${inlineTitleId}"`);
    const badTimeInlineHtml = renderToStaticMarkup(
      createElement(DesktopInlinePauseCard, {
        currentTime: Number.NaN,
        totalSec: -10,
        onResume: () => {},
        onRestart: () => {},
        onEnterFullScreen: () => {},
      }),
    );
    expect(badTimeInlineHtml).toContain("0:00 / 0:00");
    expect(inlinePauseHtml).not.toContain("justify-between");
    expect(inlinePauseHtml).toContain("Full screen");
    expect(inlinePauseHtml).not.toContain("Scroll Speed");

    // Desktop Full-Screen 2-Col Pause: centered action stack + custom obsidian listbox Song picker (zero native <select>)
    const fullPauseHtml = renderToStaticMarkup(
      createElement(DesktopFullPauseOverlay, {
        title: "Fight for Better Future",
        charts,
        activeDifficulty: "Hard",
        meter: 8,
        tracks: [
          { id: "t1", title: "Fight for Better Future", bpm: 155 },
          { id: "t2", title: "Cyberpunk Moonlight", bpm: 216 },
        ],
        activeTrackId: "t1",
        speed: 1.0,
        scrollDirection: "down",
        isMuted: false,
        volume: 0.85,
        volumeAdjustable: true,
        onResume: () => {},
        onRestart: () => {},
        onExitFullHeight: () => {},
        onStepSpeed: () => {},
        onSetDirection: () => {},
        onToggleMute: () => {},
        onVolumeChange: () => {},
        onApplyRestart: () => {},
      }),
    );
    expect(fullPauseHtml).toContain("Exit full height");
    const desktopPauseDialog = fullPauseHtml.match(/<div\b[^>]*role="dialog"[^>]*>/)?.[0] ?? "";
    const desktopTitleId = desktopPauseDialog.match(/aria-labelledby="([^"]+)"/)?.[1];
    expect(desktopTitleId, "DesktopFullPauseOverlay missing aria-labelledby").toBeTruthy();
    expect(fullPauseHtml).toContain(`<h2 id="${desktopTitleId}"`);
    expect(fullPauseHtml).toContain('role="group" aria-label="Scroll speed"');
    expect(fullPauseHtml).toContain('role="group" aria-label="Direction"');
    expect(fullPauseHtml).toContain('aria-pressed="false" aria-label="Mute audio" aria-keyshortcuts="Shift+M"');
    expect(fullPauseHtml).toContain('aria-label="Audio volume" aria-valuetext="85%"');
    // DifficultyStrip keeps visible text as accessible name (WCAG 2.5.3 Label-in-Name)
    // and exposes full difficulty name via title when abbreviated (e.g. Chal -> Challenge).
    expect(fullPauseHtml).toContain('title="Challenge (Lv 10)"');
    expect(fullPauseHtml).not.toContain('aria-label="Challenge, Lv 10"');
    const mutedPauseHtml = renderToStaticMarkup(
      createElement(DesktopFullPauseOverlay, {
        title: "Fight for Better Future",
        charts,
        activeDifficulty: "Hard",
        meter: 8,
        speed: 1.0,
        scrollDirection: "down",
        isMuted: true,
        volume: 0.85,
        volumeAdjustable: true,
        onResume: () => {},
        onRestart: () => {},
        onExitFullHeight: () => {},
        onStepSpeed: () => {},
        onSetDirection: () => {},
        onToggleMute: () => {},
        onVolumeChange: () => {},
        onApplyRestart: () => {},
      }),
    );
    expect(mutedPauseHtml).toContain('aria-pressed="true" aria-label="Mute audio" aria-keyshortcuts="Shift+M"');
    expect(mutedPauseHtml).toContain('aria-label="Audio volume" aria-valuetext="0%"');
    expect(fullPauseHtml).toContain('role="status" aria-live="polite" aria-atomic="true">Switching difficulty or song starts over</span>');
    expect(fullPauseHtml).toContain(">Esc<");
    expect(fullPauseHtml).toContain('title="Exit full height (Esc)"');
    expect(fullPauseHtml).toContain('aria-keyshortcuts="Escape"');
    expect(fullPauseHtml).toContain("Scroll Speed");
    expect(fullPauseHtml).toContain("Volume");
    expect(fullPauseHtml).toContain(">Space<");
    expect(fullPauseHtml).not.toContain(">Shift+R<");
    expect(fullPauseHtml).toContain('title="Restart song (Shift+R)"');
    expect(fullPauseHtml).toContain('aria-keyshortcuts="Shift+R"');
    expect(fullPauseHtml).not.toContain("<select");
    expect(fullPauseHtml).toContain('aria-haspopup="listbox"');
    expect(fullPauseHtml).toContain("155 BPM");
    expect(fullPauseHtml).toContain("Switching difficulty or song starts over");
    expect(fullPauseHtml).not.toContain("Changes here restart from 0:00");
    expect(fullPauseHtml).not.toContain(">Playback<");

    // Two-step Escape unwinding in Full-Screen Desktop Pause:
    // close Song listbox -> revert dirty staged edits -> exit full height (Space resumes).
    expect(
      resolveDesktopFullPauseEscapeAction({
        songMenuOpen: true,
        willRestart: true,
      }),
    ).toBe("close-song-menu");
    expect(
      resolveDesktopFullPauseEscapeAction({
        songMenuOpen: true,
        willRestart: false,
      }),
    ).toBe("close-song-menu");
    expect(
      resolveDesktopFullPauseEscapeAction({
        songMenuOpen: false,
        willRestart: true,
      }),
    ).toBe("revert-staged");
    expect(
      resolveDesktopFullPauseEscapeAction({
        songMenuOpen: false,
        willRestart: false,
      }),
    ).toBe("exit-full-height");

    // Exiting full-screen Play mode focuses the non-button stage container (`tabIndex={-1}`)
    // instead of the `Full screen` button so immediate `Space` resumes rather than re-expanding.
    expect(resolveExitFullStageFocusTarget("play")).toBe("stage-root");
    expect(resolveExitFullStageFocusTarget("watch")).toBe("play-mode-btn");

    // TrackSwitcherMenu hugs its song title inside a subtle bordered pill with grouped prev/next arrows
    const trackMenuHtml = renderToStaticMarkup(
      createElement(TrackSwitcherMenu, {
        tracks: [
          { id: "t1", title: "Fight for Better Future", bpm: 155 },
          { id: "t2", title: "Cyberpunk Moonlight", bpm: 216 },
        ],
        activeTrackId: "t1",
        isPlaying: false,
        midRun: true,
        onSelectTrack: () => {},
      }),
    );
    expect(trackMenuHtml).toContain("Fight for Better Future");
    expect(trackMenuHtml).toContain('aria-label="Switch song: Fight for Better Future"');
    expect(trackMenuHtml).not.toContain("aria-controls=");
    expect(trackMenuHtml).toContain("border-white/[0.12]");
    expect(trackMenuHtml).not.toContain("justify-between");

    const diffMenuHtml = renderToStaticMarkup(
      createElement(DifficultySwitcherMenu, {
        charts: charts.map((c) => ({
          stepType: "dance-single",
          description: "",
          difficulty: c.difficulty,
          meter: c.meter,
          notes: [],
          stepRows: 0,
          durationSec: 112,
        })),
        activeDifficulty: "Hard",
        isPlaying: false,
        onSelectDifficulty: () => {},
      }),
    );
    expect(diffMenuHtml).toContain('aria-label="Change difficulty: Hard level 8"');
    expect(diffMenuHtml).not.toContain("aria-controls=");

    const helpBtnHtml = renderToStaticMarkup(
      createElement(ControlsHelpButton, { isPlaying: false }),
    );
    expect(helpBtnHtml).toContain('aria-label="Keyboard controls"');
    expect(helpBtnHtml).not.toContain("aria-controls=");

    // Mobile Before Ready Card + Before -> Options (omits Difficulty) + Pause -> Options (Common Region)
    const mobileBeforeHtml = renderToStaticMarkup(
      createElement(MobileBeforeOverlay, {
        title: "Fight for Better Future",
        bpm: 155,
        totalSec: 112,
        charts,
        activeDifficulty: "Hard",
        speed: 1.0,
        scrollDirection: "down",
        isMuted: false,
        onBack: () => {},
        onSelectDifficulty: () => {},
        onPlay: () => {},
        onOpenOptions: () => {},
      }),
    );
    expect(mobileBeforeHtml).toContain('role="dialog"');
    expect(mobileBeforeHtml).toContain('aria-modal="true"');
    const mobileBeforeDialog = mobileBeforeHtml.match(/<div\b[^>]*role="dialog"[^>]*>/)?.[0] ?? "";
    const mobileBeforeTitleId = mobileBeforeDialog.match(/aria-labelledby="([^"]+)"/)?.[1];
    expect(mobileBeforeTitleId, "MobileBeforeOverlay missing aria-labelledby").toBeTruthy();
    expect(mobileBeforeHtml).toContain(`<h2 id="${mobileBeforeTitleId}"`);
    expect(mobileBeforeHtml).toContain("Back");
    expect(mobileBeforeHtml).toContain(
      "border border-white/[0.1] bg-[#0B0F17]/80",
    );
    expect(mobileBeforeHtml).toContain(">Play<");
    expect(mobileBeforeHtml).toContain("Options");
    expect(mobileBeforeHtml).toContain("Easier difficulty");

    const beforeOptsHtml = renderToStaticMarkup(
      createElement(MobilePauseOptionsOverlay, {
        mode: "options",
        source: "before",
        title: "Fight for Better Future",
        charts,
        activeDifficulty: "Hard",
        meter: 8,
        speed: 1.0,
        scrollDirection: "down",
        isMuted: false,
        onResume: () => {},
        onRestart: () => {},
        onBackToSongs: () => {},
        onOpenOptions: () => {},
        onCloseOptions: () => {},
        onStepSpeed: () => {},
        onSetDirection: () => {},
        onSetMuted: () => {},
        onCommitChanges: () => {},
      }),
    );
    expect(beforeOptsHtml).toContain("Done");
    expect(beforeOptsHtml).not.toContain("Easier difficulty");
    expect(beforeOptsHtml).not.toContain(">Playback<");

    const pauseOptsHtml = renderToStaticMarkup(
      createElement(MobilePauseOptionsOverlay, {
        mode: "options",
        source: "pause",
        title: "Fight for Better Future",
        charts,
        activeDifficulty: "Hard",
        meter: 8,
        tracks: [
          { id: "t1", title: "Fight for Better Future", bpm: 155 },
          { id: "t2", title: "Cyberpunk Moonlight", bpm: 216 },
        ],
        activeTrackId: "t1",
        speed: 1.0,
        scrollDirection: "down",
        isMuted: false,
        onResume: () => {},
        onRestart: () => {},
        onBackToSongs: () => {},
        onOpenOptions: () => {},
        onCloseOptions: () => {},
        onStepSpeed: () => {},
        onSetDirection: () => {},
        onSetMuted: () => {},
        onCommitChanges: () => {},
      }),
    );
    expect(pauseOptsHtml).toContain("Switching difficulty or song starts over");
    expect(pauseOptsHtml).toContain('role="status" aria-live="polite" aria-atomic="true">Switching difficulty or song starts over</span>');
    const optsDialog = pauseOptsHtml.match(/<div\b[^>]*role="dialog"[^>]*>/)?.[0] ?? "";
    const optsTitleId = optsDialog.match(/aria-labelledby="([^"]+)"/)?.[1];
    expect(optsTitleId, "MobilePauseOptionsOverlay options mode missing aria-labelledby").toBeTruthy();
    expect(pauseOptsHtml).toContain(`<h2 id="${optsTitleId}"`);
    expect(pauseOptsHtml).toContain('role="group" aria-label="Direction"');
    expect(pauseOptsHtml).toContain('role="group" aria-label="Sound"');
    expect(pauseOptsHtml).not.toContain("Changes here restart from 0:00");
    expect(pauseOptsHtml).toContain("Easier difficulty");
    expect(pauseOptsHtml).toContain("Resume");

    // Mobile Pause root renders tactile bordered Back to songs button with leading left chevron
    const pauseRootHtml = renderToStaticMarkup(
      createElement(MobilePauseOptionsOverlay, {
        mode: "pause",
        source: "pause",
        title: "Fight for Better Future",
        charts,
        activeDifficulty: "Hard",
        meter: 8,
        speed: 1.0,
        scrollDirection: "down",
        isMuted: false,
        onResume: () => {},
        onRestart: () => {},
        onBackToSongs: () => {},
        onOpenOptions: () => {},
        onCloseOptions: () => {},
        onStepSpeed: () => {},
        onSetDirection: () => {},
        onSetMuted: () => {},
        onCommitChanges: () => {},
      }),
    );
    expect(pauseRootHtml).toContain("Back to songs");
    const pauseRootDialog = pauseRootHtml.match(/<div\b[^>]*role="dialog"[^>]*>/)?.[0] ?? "";
    const pauseRootTitleId = pauseRootDialog.match(/aria-labelledby="([^"]+)"/)?.[1];
    expect(pauseRootTitleId, "MobilePauseOptionsOverlay pause mode missing aria-labelledby").toBeTruthy();
    expect(pauseRootHtml).toContain(`<h2 id="${pauseRootTitleId}"`);
    expect(pauseRootHtml).toContain("polyline points=\"15 18 9 12 15 6\"");
    expect(pauseRootHtml).toContain(
      "bg-[#0B0F18] border border-white/[0.1]",
    );
  });

  it("renders ChartControlsBar with accessible difficulty picker and ChartPreviewer inline Watch/Play modes", () => {
    const controlsHtml = renderToStaticMarkup(
      createElement(ChartControlsBar, {
        mode: "play",
        isPlaying: false,
        midRun: true,
        currentTime: 0,
        charts: [
          {
            stepType: "dance-single",
            difficulty: "Hard",
            meter: 8,
            notes: [],
            description: "",
            stepRows: 0,
            durationSec: 60,
          },
          {
            stepType: "dance-single",
            difficulty: "Challenge",
            meter: 10,
            notes: [],
            description: "",
            stepRows: 0,
            durationSec: 60,
          },
        ],
        activeDifficulty: "Hard",
        speed: 1.0,
        scrollDirection: "down",
        onSelectWatchMode: () => {},
        onSelectPlayMode: () => {},
        onSelectDifficulty: () => {},
        onStepSpeed: () => {},
        onToggleScrollDirection: () => {},
        onRestart: () => {},
        onEnterFullStage: () => {},
      }),
    );
    expect(controlsHtml).toContain("Change difficulty: Hard level 8");
    expect(controlsHtml).toContain("Full screen");
    expect(controlsHtml).toContain('role="group" aria-label="Playback mode"');
    expect(controlsHtml).toContain('role="status" aria-live="polite" aria-atomic="true"');
    const dirBtnTag = controlsHtml.match(/<button\b[^>]*Scroll direction:[^>]*>/)?.[0] ?? "";
    expect(dirBtnTag).toContain("Scroll direction: Downscroll. Switch to Upscroll");
    expect(dirBtnTag).not.toContain("aria-pressed=");
    // <640px 2-row zero-orphan invariants: >=44px mobile touch height on every button & trigger,
    // fixed-width direction button directly adjacent to flex-1 Difficulty wrapper,
    // zero redundant "Difficulty" prefix span, and right slot collapses via hidden sm:flex when direction toggle is omitted
    expect(controlsHtml).toContain("min-h-[44px]");
    expect(controlsHtml).toContain("h-11 sm:h-8");
    expect(controlsHtml).toContain("flex-1 min-w-0 sm:flex-none sm:w-[156px]");
    expect(controlsHtml).toContain("w-[74px] sm:w-[64px]");
    expect(controlsHtml).not.toContain(">Difficulty<");
    expect(controlsHtml).not.toContain("hidden sm:flex items-center gap-1 shrink-0 sm:ml-auto");

    const controlsNoDirHtml = renderToStaticMarkup(
      createElement(ChartControlsBar, {
        mode: "watch",
        isPlaying: false,
        currentTime: 0,
        charts: [
          {
            stepType: "dance-single",
            difficulty: "Hard",
            meter: 8,
            notes: [],
            description: "",
            stepRows: 0,
            durationSec: 60,
          },
        ],
        activeDifficulty: "Hard",
        speed: 1.0,
        scrollDirection: "up",
        onSelectWatchMode: () => {},
        onSelectPlayMode: () => {},
        onSelectDifficulty: () => {},
        onStepSpeed: () => {},
        onRestart: () => {},
        onEnterFullStage: () => {},
      }),
    );
    expect(controlsNoDirHtml).toContain("hidden sm:flex items-center gap-1 shrink-0 sm:ml-auto");
    expect(controlsNoDirHtml).not.toContain("Scroll direction:");

    const baseProps: ChartPreviewerProps = {
      title: "Offset Test",
      smText: MINIMAL_SM,
      audioUrl: "https://example.com/audio.mp3",
      audioFilename: "audio.mp3",
    };

    const watchHtml = renderToStaticMarkup(
      createElement(ChartPreviewer, baseProps),
    );
    expect(watchHtml).toContain("Watch");
    expect(watchHtml).toContain("Play along");
    expect(watchHtml).not.toContain(">D F J K<");
    expect(watchHtml).toContain("Full screen");
    // Strictly ONE #2563EB (btn-accent) primary CTA in standalone parked Watch mode (no dual-blue competition)
    expect((watchHtml.match(/\bbtn-accent\b/g) ?? []).length).toBe(1);
    const studioWatchHtml = renderToStaticMarkup(
      createElement(ChartPreviewer, { ...baseProps, inlineLayout: "studio" }),
    );
    expect((studioWatchHtml.match(/\bbtn-accent\b/g) ?? []).length).toBe(1);

    // Dirty DifficultyStepper strips conflicting difficulty border color so amber dirty border never loses CSS cascade on Hard
    const dirtyHardStepperHtml = renderToStaticMarkup(
      createElement(DifficultyStepper, {
        compact: true,
        dirty: true,
        charts: [
          { difficulty: "Easy", meter: 3 },
          { difficulty: "Hard", meter: 8 },
        ],
        selected: "Hard",
        onSelect: () => {},
      }),
    );
    expect(dirtyHardStepperHtml).toContain("border-[#F59E0B]/60");
    expect(dirtyHardStepperHtml).not.toContain("border-[#FF3B5C]/50");

    const playHtml = renderToStaticMarkup(
      createElement(ChartPreviewer, {
        ...baseProps,
        initialPlayMode: "play",
        onExitPlayAlong: () => {},
        audioOffsetMs: 45,
        onTapHaptic: () => {},
        onFinishResult: () => {},
        onExportZip: () => {},
      }),
    );
    expect(playHtml).toContain(">Play<");
    expect(playHtml).toContain(">Space<");
    expect(playHtml).not.toContain("4-panel dance pads");
  });
});

describe("onExportZip custom export routing", () => {
  it("detects share/export cancellation errors cleanly", () => {
    const abortErr = new Error("User aborted");
    abortErr.name = "AbortError";
    expect(isExportCancelledError(abortErr)).toBe(true);
    expect(isExportCancelledError(new Error("Share canceled"))).toBe(true);
    expect(isExportCancelledError(new Error("Export cancelled by user"))).toBe(
      true,
    );
    expect(isExportCancelledError({ code: "ERR_CANCELED" })).toBe(true);
    expect(isExportCancelledError("Share canceled")).toBe(true);
    expect(isExportCancelledError(new Error("Disk full"))).toBe(false);
    expect(isExportCancelledError(null)).toBe(false);
  });

  it("toggles busy state, guards re-entrancy, suppresses cancellation, and toasts real errors", async () => {
    let busy = false;
    const busyTransitions: boolean[] = [];
    const toasts: string[] = [];
    const exportSpy = vi.fn(async () => {});

    const ok = await runCustomExportZip(exportSpy, {
      isBusy: () => busy,
      setBusy: (next) => {
        busy = next;
        busyTransitions.push(next);
      },
      onErrorToast: (msg) => toasts.push(msg),
    });
    expect(ok).toBe(true);
    expect(exportSpy).toHaveBeenCalledTimes(1);
    expect(busyTransitions).toEqual([true, false]);
    expect(toasts).toEqual([]);

    // Re-entrant call while busy is ignored
    busy = true;
    const skipped = await runCustomExportZip(exportSpy, {
      isBusy: () => busy,
      setBusy: (next) => {
        busy = next;
      },
      onErrorToast: (msg) => toasts.push(msg),
    });
    expect(skipped).toBe(false);
    expect(exportSpy).toHaveBeenCalledTimes(1);
    busy = false;

    // Cancellation rejects silently without an error toast
    const cancelledOk = await runCustomExportZip(
      async () => {
        throw new Error("Share canceled");
      },
      {
        isBusy: () => busy,
        setBusy: (next) => {
          busy = next;
        },
        onErrorToast: (msg) => toasts.push(msg),
      },
    );
    expect(cancelledOk).toBe(false);
    expect(busy).toBe(false);
    expect(toasts).toEqual([]);

    // Real failure surfaces a toast and resets busy state
    const failedOk = await runCustomExportZip(
      async () => {
        throw new Error("Storage permission denied");
      },
      {
        isBusy: () => busy,
        setBusy: (next) => {
          busy = next;
        },
        onErrorToast: (msg) => toasts.push(msg),
      },
    );
    expect(failedOk).toBe(false);
    expect(busy).toBe(false);
    expect(toasts).toEqual(["Storage permission denied"]);

    // Non-Error rejection uses fallback message
    const unknownOk = await runCustomExportZip(
      async () => {
        throw 42;
      },
      {
        isBusy: () => busy,
        setBusy: (next) => {
          busy = next;
        },
        onErrorToast: (msg) => toasts.push(msg),
      },
    );
    expect(unknownOk).toBe(false);
    expect(busy).toBe(false);
    expect(toasts).toEqual([
      "Storage permission denied",
      "Could not export chart.",
    ]);
  });

  it("passes onExportZip prop through ChartPreviewer SSR cleanly", () => {
    const html = renderToStaticMarkup(
      createElement(ChartPreviewer, {
        title: "Export Test",
        smText: MINIMAL_SM,
        audioUrl: "https://example.com/audio.mp3",
        audioFilename: "audio.mp3",
        onExportZip: async () => {},
      }),
    );
    expect(html).toContain("Export Chart");
  });

  it("simplifies <640px mobile web StudioWidget to 1 header row + single options menu + calm canvas + sole 48px bottom Play CTA while preserving Desktop & Studio", () => {
    const sample = {
      id: "demo",
      title: "Cyberpunk Moonlight",
      genre: "Synthwave",
      bpm: 120,
      durationSec: 48,
      audioUrl: "/samples/demo.mp3",
      smUrl: "/samples/demo.sm",
      license: "CC0",
    };
    const webHtml = renderToStaticMarkup(
      createElement(StudioWidget, {
        samples: [sample],
        initialSmBySample: { demo: MINIMAL_SM },
      }),
    );
    // Single mobile header options+export button alongside Song + Upload
    expect(webHtml).toContain('aria-label="Chart options and export"');
    expect(webHtml).toContain("sm:hidden w-11 h-11 min-h-[44px]");
    // ChartControlsBar is hidden on <640px mobile web (zero stacked mobile Watch|Play or Difficulty+Up/Down rows)
    expect(webHtml).toContain('class="hidden sm:block"');
    // Floating mobile canvas speed stepper is absent on mobile web homepage
    expect(webHtml).not.toContain("h-[38px]");
    // Quiet canvas difficulty readout is visible on mobile without needing a toolbar row
    expect(webHtml).toContain("Hard");
    expect(webHtml).toContain("Lv 5");
    // Bottom Export Chart button is removed on StudioWidget and replaced by sole 48px Play CTA
    expect(webHtml).not.toContain("Export Chart");
    expect(webHtml).toContain("sm:hidden btn-accent w-full h-12");
    // Strictly ONE visible btn-accent CTA per breakpoint in the active studio panel
    // (excluding the hidden upload tab's Choose file button): desktop Watch (hidden sm:flex) + mobile Play (sm:hidden)
    const studioPanelHtml = webHtml.split('<div class="hidden">')[0];
    expect((studioPanelHtml.match(/\bbtn-accent\b/g) ?? []).length).toBe(2);
    expect(studioPanelHtml).toContain("hidden sm:flex items-center justify-center");
    expect((studioPanelHtml.match(/sm:hidden btn-accent\b/g) ?? []).length).toBe(1);

    // MobilePreviewOptionsPopover consolidates Difficulty, Speed, Direction, and Export (.zip)
    const closedHtml = renderToStaticMarkup(
      createElement(MobilePreviewOptionsPopover, {
        open: false,
        id: "opts-test",
        charts: [
          { difficulty: "Easy", meter: 3 },
          { difficulty: "Hard", meter: 5 },
        ],
        activeDifficulty: "Hard",
        speed: 1.0,
        scrollDirection: "up",
        downloading: false,
        onClose: () => {},
        onSelectDifficulty: () => {},
        onStepSpeed: () => {},
        onSetDirection: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(closedHtml).toBe("");

    const openHtml = renderToStaticMarkup(
      createElement(MobilePreviewOptionsPopover, {
        open: true,
        id: "opts-test",
        charts: [
          { difficulty: "Easy", meter: 3 },
          { difficulty: "Hard", meter: 5 },
        ],
        activeDifficulty: "Hard",
        speed: 1.25,
        scrollDirection: "down",
        downloading: false,
        onClose: () => {},
        onSelectDifficulty: () => {},
        onStepSpeed: () => {},
        onSetDirection: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(openHtml).toContain('id="opts-test"');
    expect(openHtml).toContain("Hard");
    expect(openHtml).toContain("Lv 5");
    expect(openHtml).toContain("Speed");
    expect(openHtml).toContain("1.25x");
    expect(openHtml).toContain("Direction");
    expect(openHtml).toContain("Up");
    expect(openHtml).toContain("Down");
    expect(openHtml).toContain("Export (.zip)");
    expect(openHtml).toContain("w-[180px]");
    expect(openHtml).toContain("min-h-[44px] h-11 rounded-md");
    expect(openHtml).toContain("top-[66px]");

    // ChartTransportRail keeps hideDesktopExport and hideMobileExport strictly orthogonal
    const transportDesktopOnlyExportHtml = renderToStaticMarkup(
      createElement(ChartTransportRail, {
        mode: "watch",
        isPlaying: false,
        isMuted: true,
        volume: 0.5,
        volumeAdjustable: true,
        currentTime: 0,
        totalSec: 48,
        downloading: false,
        hideDesktopExport: false,
        hideMobileExport: true,
        onTogglePlayback: () => {},
        onSeek: () => {},
        onToggleMute: () => {},
        onVolumeChange: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(transportDesktopOnlyExportHtml).toContain("hidden sm:inline-flex");
    expect(transportDesktopOnlyExportHtml).toContain("Export Chart");
    const seekTag = transportDesktopOnlyExportHtml.match(
      /<input\b[^>]*aria-label="Song playback position"[^>]*>/,
    )?.[0];
    expect(seekTag).toBeDefined();
    expect(seekTag).toContain('aria-valuetext="0:00 of 0:48"');
    const unmuteBtnTag = transportDesktopOnlyExportHtml.match(
      /<button\b[^>]*aria-label="Unmute audio"[^>]*>/,
    )?.[0];
    expect(unmuteBtnTag).toBeDefined();
    expect(unmuteBtnTag).not.toContain("aria-pressed");

    // ChartTransportRail guards NaN/+Infinity in Play mode and marks busy Export Chart cleanly
    const transportNanAndBusyHtml = renderToStaticMarkup(
      createElement(ChartTransportRail, {
        mode: "play",
        isPlaying: true,
        isMuted: false,
        volume: Number.NaN,
        volumeAdjustable: true,
        currentTime: Number.NaN,
        totalSec: Number.POSITIVE_INFINITY,
        downloading: true,
        hideDesktopExport: false,
        hideMobileExport: false,
        onTogglePlayback: () => {},
        onSeek: () => {},
        onToggleMute: () => {},
        onVolumeChange: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(transportNanAndBusyHtml).not.toContain("NaN");
    expect(transportNanAndBusyHtml).not.toContain("Infinity");
    const progressTag = transportNanAndBusyHtml.match(
      /<div\b[^>]*role="progressbar"[^>]*>/,
    )?.[0];
    expect(progressTag).toBeDefined();
    expect(progressTag).toContain('aria-valuemin="0"');
    expect(progressTag).toContain('aria-valuemax="1"');
    expect(progressTag).toContain('aria-valuenow="0"');
    expect(progressTag).toContain('aria-valuetext="0:00 of 0:00"');
    const muteBtnTag = transportNanAndBusyHtml.match(
      /<button\b[^>]*aria-label="Mute audio"[^>]*>/,
    )?.[0];
    expect(muteBtnTag).toBeDefined();
    expect(muteBtnTag).not.toContain("aria-pressed");
    const volNanTag = transportNanAndBusyHtml.match(
      /<input\b[^>]*aria-label="Audio volume"[^>]*>/,
    )?.[0];
    expect(volNanTag).toBeDefined();
    expect(volNanTag).toContain('aria-valuetext="100%"');
    const exportBusyMatch = transportNanAndBusyHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Exporting…(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(exportBusyMatch).not.toBeNull();
    expect(exportBusyMatch![0]).toContain('disabled=""');
    expect(exportBusyMatch![0]).toContain('aria-busy="true"');
    expect(exportBusyMatch![0]).toContain("disabled:cursor-not-allowed");

    // Watch mode clamps negative/-Infinity total & volume to 0 and caps currentTime <= totalSec
    const transportWatchNegInfHtml = renderToStaticMarkup(
      createElement(ChartTransportRail, {
        mode: "watch",
        isPlaying: false,
        isMuted: false,
        volume: Number.NEGATIVE_INFINITY,
        volumeAdjustable: true,
        currentTime: 5,
        totalSec: Number.NEGATIVE_INFINITY,
        downloading: false,
        hideDesktopExport: true,
        hideMobileExport: true,
        onTogglePlayback: () => {},
        onSeek: () => {},
        onToggleMute: () => {},
        onVolumeChange: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(transportWatchNegInfHtml).not.toContain("NaN");
    expect(transportWatchNegInfHtml).not.toContain("Infinity");
    const negSeekTag = transportWatchNegInfHtml.match(
      /<input\b[^>]*aria-label="Song playback position"[^>]*>/,
    )?.[0];
    expect(negSeekTag).toContain('max="1"');
    expect(negSeekTag).toContain('aria-valuetext="0:00 of 0:00"');
    const negVolTag = transportWatchNegInfHtml.match(
      /<input\b[^>]*aria-label="Audio volume"[^>]*>/,
    )?.[0];
    expect(negVolTag).toContain('aria-valuetext="0%"');

    const transportWatchOverHtml = renderToStaticMarkup(
      createElement(ChartTransportRail, {
        mode: "watch",
        isPlaying: false,
        isMuted: false,
        volume: 1.8,
        volumeAdjustable: true,
        currentTime: 50,
        totalSec: 48,
        downloading: false,
        hideDesktopExport: true,
        hideMobileExport: true,
        onTogglePlayback: () => {},
        onSeek: () => {},
        onToggleMute: () => {},
        onVolumeChange: () => {},
        onDownloadZip: () => {},
      }),
    );
    const overSeekTag = transportWatchOverHtml.match(
      /<input\b[^>]*aria-label="Song playback position"[^>]*>/,
    )?.[0];
    expect(overSeekTag).toContain('max="48"');
    expect(overSeekTag).toContain('aria-valuetext="0:48 of 0:48"');
    const overVolTag = transportWatchOverHtml.match(
      /<input\b[^>]*aria-label="Audio volume"[^>]*>/,
    )?.[0];
    expect(overVolTag).toContain('aria-valuetext="100%"');

    // ChartTransportRail supports sole 48px Play CTA with hideMobileExport while preserving standalone Export
    const transportWebHtml = renderToStaticMarkup(
      createElement(ChartTransportRail, {
        mode: "watch",
        isPlaying: false,
        isMuted: true,
        volume: 0.5,
        volumeAdjustable: true,
        currentTime: 0,
        totalSec: 48,
        downloading: false,
        hideDesktopExport: true,
        hideMobileExport: true,
        onMobilePlay: () => {},
        onTogglePlayback: () => {},
        onSeek: () => {},
        onToggleMute: () => {},
        onVolumeChange: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(transportWebHtml).toContain("sm:hidden btn-accent w-full h-12");
    expect(transportWebHtml).not.toContain("Export Chart");

    // Desktop Studio (inlineLayout="studio") preserves ChartControlsBar & floating narrow fallback unchanged
    const studioHtml = renderToStaticMarkup(
      createElement(ChartPreviewer, {
        title: "Studio Stage",
        smText: MINIMAL_SM,
        audioUrl: "https://example.com/audio.mp3",
        audioFilename: "audio.mp3",
        inlineLayout: "studio",
        hideDesktopExport: true,
      }),
    );
    expect(studioHtml).not.toContain('class="hidden sm:block"');
    expect(studioHtml).not.toContain("sm:hidden btn-accent w-full h-12");
  });
});

describe("web Play Along 3-2-1 prep countdown helpers", () => {
  it("separates prep countdown from natural chart runway in play mode and keeps watch mode instant", () => {
    expect(WEB_PLAY_COUNTDOWN_SEC).toBe(1.8);
    expect(computeWebPlayPrepSec("watch")).toBe(0);
    expect(computeWebPlayPrepSec("play")).toBe(1.8);
    expect(computeWebPlayLeadInSec("watch", 0)).toBe(0);
    expect(computeWebPlayLeadInSec("watch", 1.5)).toBe(0);
    expect(computeWebPlayLeadInSec("play", 0)).toBe(0);
    expect(computeWebPlayLeadInSec("play", 0.9)).toBe(0.9);
    expect(computeWebPlayLeadInSec("play", Number.NaN)).toBe(0);
    expect(computeWebPlayLeadInSec("play", -1)).toBe(0);
  });

  it("holds playfield calmly parked during 3-2-1 prep, then clears countdown and rolls through natural runway", () => {
    // During prep (0..1.8s), timeSec stays parked at -0.95 (arrows do not fly down at player)
    const start = resolveWebPreRollFrame(0.0, 1.8, 0.95);
    expect(start).toEqual({ done: false, timeSec: -0.95, countdownStep: 3 });

    const mid = resolveWebPreRollFrame(0.9, 1.8, 0.95);
    expect(mid).toEqual({ done: false, timeSec: -0.95, countdownStep: 2 });

    const latePrep = resolveWebPreRollFrame(1.6, 1.8, 0.95);
    expect(latePrep).toEqual({ done: false, timeSec: -0.95, countdownStep: 1 });

    // Once prep completes, countdown hides and arrows smoothly glide down natural runway
    const runwayMid = resolveWebPreRollFrame(2.2, 1.8, 0.95);
    expect(runwayMid.done).toBe(false);
    expect(runwayMid.countdownStep).toBeNull();
    expect(runwayMid.timeSec).toBeCloseTo(-0.55, 5);

    const done = resolveWebPreRollFrame(2.75, 1.8, 0.95);
    expect(done).toEqual({ done: true, timeSec: 0, countdownStep: null });

    // Song with 0s natural runway launches immediately once 3-2-1 prep ends
    const noRunwayDone = resolveWebPreRollFrame(1.8, 1.8, 0);
    expect(noRunwayDone).toEqual({ done: true, timeSec: 0, countdownStep: null });
  });

  it("holds mid-song resume frozen at exact paused timestamp during 3-2-1 countdown and never rewinds to 0", () => {
    const start = resolveWebPreRollFrame(0.0, 1.8, 0.95, 24.5);
    expect(start).toEqual({ done: false, timeSec: 24.5, countdownStep: 3 });

    const mid = resolveWebPreRollFrame(0.85, 1.8, 0.95, 24.5);
    expect(mid).toEqual({ done: false, timeSec: 24.5, countdownStep: 2 });

    const late = resolveWebPreRollFrame(1.65, 1.8, 0.95, 24.5);
    expect(late).toEqual({ done: false, timeSec: 24.5, countdownStep: 1 });

    const done = resolveWebPreRollFrame(1.8, 1.8, 0.95, 24.5);
    expect(done).toEqual({ done: true, timeSec: 24.5, countdownStep: null });
  });

  it("maps remaining countdown seconds cleanly to 3, 2, 1", () => {
    expect(computeCountdownStep(1.8, 1.8)).toBe(3);
    expect(computeCountdownStep(1.21, 1.8)).toBe(3);
    expect(computeCountdownStep(1.2, 1.8)).toBe(2);
    expect(computeCountdownStep(0.61, 1.8)).toBe(2);
    expect(computeCountdownStep(0.6, 1.8)).toBe(1);
    expect(computeCountdownStep(0.05, 1.8)).toBe(1);
    expect(computeCountdownStep(0, 1.8)).toBe(1);
    expect(computeCountdownStep(-0.2, 1.8)).toBe(1);
    expect(computeCountdownStep(5, 1.8)).toBe(3);
    expect(computeCountdownStep(Number.NaN, 1.8)).toBe(1);
  });
});

describe("true-mobile auto-Downscroll, beam decay, and hold haptics", () => {
  it("defaults to Downscroll strictly on coarse-pointer hover:none devices, never shrunk desktop", () => {
    const originalWindow = globalThis.window;
    try {
      // Touch-first phone: (pointer: coarse) and (hover: none) -> true -> "down"
      Object.defineProperty(globalThis, "window", {
        value: {
          matchMedia: (q: string) => ({
            matches: q === "(pointer: coarse) and (hover: none)",
          }),
        },
        configurable: true,
      });
      expect(isTouchFirstDevice()).toBe(true);
      expect(resolveDefaultScrollDirection()).toBe("down");
      expect(resolveDefaultScrollDirection("up")).toBe("up");

      // Desktop browser (even shrunk to 390px): mouse/trackpad fine pointer -> false -> "up"
      Object.defineProperty(globalThis, "window", {
        value: {
          matchMedia: () => ({ matches: false }),
        },
        configurable: true,
      });
      expect(isTouchFirstDevice()).toBe(false);
      expect(resolveDefaultScrollDirection()).toBe("up");
      expect(resolveDefaultScrollDirection("down")).toBe("down");
    } finally {
      Object.defineProperty(globalThis, "window", {
        value: originalWindow,
        configurable: true,
      });
    }
  });

  it("tracks laneReleaseMs in GameEngine and decays chart lane press beams smoothly", () => {
    const state = createGameState([makeTap(1.0, 0)]);
    pressLane(state, 0, 1.0, 1000);
    expect(state.pressedLanes[0]).toBe(true);
    expect(state.lanePressMs[0]).toBe(1000);
    releaseLane(state, 0, 1020);
    expect(state.pressedLanes[0]).toBe(false);
    expect(state.laneReleaseMs[0]).toBe(1020);

    expect(computeChartLanePressGlow(true, 1000, 0, 1050)).toBe(1);
    expect(computeChartLanePressGlow(false, 1000, 1020, 1050)).toBeGreaterThan(0.5);
    expect(
      computeChartLanePressGlow(
        false,
        1000,
        1020,
        1020 + CHART_LANE_BEAM_DECAY_MS + 10,
      ),
    ).toBe(0);

    // When rAF is stopped (!isPlaying — Before Play / Paused / Results), never freeze a post-release decay glow
    expect(resolveChartLaneGlow("play", true, false, 1000, 1020, 1020)).toBe(1);
    expect(resolveChartLaneGlow("play", false, false, 1000, 1020, 1020)).toBe(0);
    expect(resolveChartLaneGlow("play", false, true, 1000, 0, 1020)).toBe(1);
    expect(resolveChartLaneGlow("watch", false, false, 1000, 1020, 1020)).toBe(0);
  });

  it("ignores Before Play / Paused / Results lane presses across keyboard, touch, and pointer so arrows never stick", () => {
    expect(canAcceptPlayLaneInput("play", false)).toBe(false);
    expect(canAcceptPlayLaneInput("watch", false)).toBe(false);
    expect(canAcceptPlayLaneInput("watch", true)).toBe(false);
    expect(canAcceptPlayLaneInput("play", true)).toBe(true);

    const previewerPath = path.resolve(
      import.meta.dirname,
      "../src/components/chart/ChartPreviewer.tsx",
    );
    const cleaned = fs
      .readFileSync(previewerPath, "utf-8")
      .replace(/\{\/\*[\s\S]*?\*\/\}/g, "")
      .replace(/\/\*[\s\S]*?\*\//g, "")
      .replace(/^\s*\/\/.*$/gm, "");

    // Bounded ordering checks in every lane press entry point + audio .catch() + canvas cursor
    const sliceBounded = (startMarker: string, endMarker: string, from = 0): string => {
      const s = cleaned.indexOf(startMarker, from);
      const e = cleaned.indexOf(endMarker, s + startMarker.length);
      expect(s, `Missing start marker: ${startMarker}`).toBeGreaterThan(-1);
      expect(e, `Missing end marker: ${endMarker}`).toBeGreaterThan(s);
      return cleaned.slice(s, e);
    };

    const pressBody = sliceBounded(
      "const pressInput = useCallback(",
      "const releaseInput = useCallback(",
    );
    const pressGuardIdx = pressBody.indexOf(
      "if (!canAcceptPlayLaneInput(modeRef.current, isPlayingRef.current)) return;",
    );
    const sourcesAddIdx = pressBody.indexOf("sources.add(sourceId)");
    expect(pressGuardIdx).toBeGreaterThan(-1);
    expect(sourcesAddIdx).toBeGreaterThan(pressGuardIdx);

    const touchStartBody = sliceBounded(
      "const onTouchStart = (e: TouchEvent) =>",
      "const onTouchMove = (e: TouchEvent) =>",
    );
    expect(
      touchStartBody.indexOf(
        "if (!canAcceptPlayLaneInput(modeRef.current, isPlayingRef.current)) return;",
      ),
    ).toBeGreaterThan(-1);
    expect(touchStartBody.indexOf("e.preventDefault()")).toBeGreaterThan(
      touchStartBody.indexOf("canAcceptPlayLaneInput("),
    );
    const touchMoveBody = sliceBounded(
      "const onTouchMove = (e: TouchEvent) =>",
      "const onTouchEndOrCancel = (e: TouchEvent) =>",
    );
    expect(
      touchMoveBody.indexOf(
        "if (!canAcceptPlayLaneInput(modeRef.current, isPlayingRef.current)) return;",
      ),
    ).toBeGreaterThan(-1);
    expect(touchMoveBody.indexOf("e.preventDefault()")).toBeGreaterThan(
      touchMoveBody.indexOf("canAcceptPlayLaneInput("),
    );
    const touchEndBody = sliceBounded(
      "const onTouchEndOrCancel = (e: TouchEvent) =>",
      'canvas.addEventListener("touchstart"',
    );
    expect(touchEndBody.indexOf("canvasTouchesRef.current.size === 0")).toBeGreaterThan(-1);
    expect(touchEndBody.indexOf("e.preventDefault()")).toBeGreaterThan(
      touchEndBody.indexOf("canvasTouchesRef.current.size === 0"),
    );

    const pointerDownBody = sliceBounded(
      "onPointerDown={(e) => {",
      "onPointerUp={(e) => {",
    );
    const ptrGuardIdx = pointerDownBody.indexOf(
      "if (!canAcceptPlayLaneInput(modeRef.current, isPlayingRef.current))",
    );
    expect(ptrGuardIdx).toBeGreaterThan(-1);
    expect(pointerDownBody.indexOf("e.preventDefault()")).toBeGreaterThan(ptrGuardIdx);
    expect(pointerDownBody.indexOf("setPointerCapture")).toBeGreaterThan(ptrGuardIdx);

    const keyDownBody = sliceBounded(
      "const onKeyDown = (e: KeyboardEvent) =>",
      "const onKeyUp = (e: KeyboardEvent) =>",
    );
    const escIdx = keyDownBody.indexOf('if (e.code === "Escape")');
    const spaceIdx = keyDownBody.indexOf('if (e.code === "Space")');
    const keyGuardIdx = keyDownBody.indexOf(
      "if (!canAcceptPlayLaneInput(modeRef.current, isPlayingRef.current)) return;",
    );
    expect(escIdx).toBeGreaterThan(-1);
    expect(spaceIdx).toBeGreaterThan(-1);
    expect(keyGuardIdx).toBeGreaterThan(escIdx);
    expect(keyGuardIdx).toBeGreaterThan(spaceIdx);
    expect(keyDownBody.indexOf("keyToLane(e.code)")).toBeGreaterThan(keyGuardIdx);

    const releaseAllBody = sliceBounded(
      "const releaseAllInputs = useCallback(",
      "const primeAudioInGesture = useCallback(",
    );
    expect(releaseAllBody).toContain("clearVisualLaneGlow(gs)");

    // launchAudioAtZero & launchAudioAtTime .catch() must release inputs so countdown holds never stick on play() reject
    const launchZeroBody = sliceBounded(
      "const launchAudioAtZero = useCallback(",
      "const launchAudioAtTime = useCallback(",
    );
    const launchTimeBody = sliceBounded(
      "const launchAudioAtTime = useCallback(",
      "const beginPlaybackWithLeadIn = useCallback(",
    );
    const launchZeroCatchIdx = launchZeroBody.indexOf(".catch(() => {");
    const launchTimeCatchIdx = launchTimeBody.indexOf(".catch(() => {");
    expect(launchZeroCatchIdx).toBeGreaterThan(-1);
    expect(launchTimeCatchIdx).toBeGreaterThan(-1);
    expect(launchZeroBody.slice(launchZeroCatchIdx)).toContain("releaseAllInputs(true)");
    expect(launchTimeBody.slice(launchTimeCatchIdx)).toContain("releaseAllInputs(true)");

    // Canvas only displays cursor-pointer and suppresses contextmenu when lane input is actually active
    const canvasMatch = /<canvas\r?\n/.exec(cleaned);
    expect(canvasMatch).not.toBeNull();
    const canvasMarkup = sliceBounded(
      canvasMatch![0],
      'aria-label="4-panel scrolling dance chart studio"',
    );
    expect(canvasMarkup).toMatch(
      /canAcceptPlayLaneInput\(mode,\s*isPlaying\)\s*\?\s*"sc-touch-pad cursor-pointer"/,
    );
    expect(canvasMarkup).toContain("if (canAcceptPlayLaneInput(mode, isPlaying)) e.preventDefault();");
  });

  it("ignores HTMLMediaElement pause-before-ended so song finish never flashes the Before screen", () => {
    const base = {
      playPending: false,
      primingIntent: 0,
      preRollActive: false,
      silentClockActive: false,
      audioPaused: true,
      audioEnded: false,
    };
    expect(shouldIgnoreAudioPauseEvent(base)).toBe(false);
    expect(shouldIgnoreAudioPauseEvent({ ...base, audioEnded: true })).toBe(true);
    expect(shouldIgnoreAudioPauseEvent({ ...base, audioPaused: false })).toBe(true);
    expect(shouldIgnoreAudioPauseEvent({ ...base, playPending: true })).toBe(true);
    expect(shouldIgnoreAudioPauseEvent({ ...base, primingIntent: 2 })).toBe(true);
    expect(shouldIgnoreAudioPauseEvent({ ...base, preRollActive: true })).toBe(true);
    expect(shouldIgnoreAudioPauseEvent({ ...base, silentClockActive: true })).toBe(true);

    const previewerSrc = fs.readFileSync(
      path.resolve(
        import.meta.dirname,
        "..",
        "src",
        "components",
        "chart",
        "ChartPreviewer.tsx",
      ),
      "utf-8",
    );
    const onPauseStart = previewerSrc.indexOf("onPause={(e) => {");
    const onEndedStart = previewerSrc.indexOf("onEnded={() => {");
    expect(onPauseStart).toBeGreaterThan(-1);
    expect(onEndedStart).toBeGreaterThan(onPauseStart);

    const onPauseBody = previewerSrc.slice(onPauseStart, onEndedStart);
    expect(onPauseBody).toContain("shouldIgnoreAudioPauseEvent(");
    expect(onPauseBody).toContain("audioEnded: e.currentTarget.ended");
    const guardIdx = onPauseBody.indexOf("shouldIgnoreAudioPauseEvent(");
    const setPlayFalseIdx = onPauseBody.indexOf("setIsPlaying(false)");
    const releaseIdx = onPauseBody.indexOf("releaseAllInputs()");
    expect(guardIdx).toBeGreaterThan(-1);
    expect(guardIdx).toBeLessThan(setPlayFalseIdx);
    expect(setPlayFalseIdx).toBeLessThan(releaseIdx);
    expect(onPauseBody).toMatch(
      /const\s+wasActivePlay\s*=\s*isPlayingRef\.current\s*&&\s*modeRef\.current\s*===\s*"play";/,
    );
    expect(onPauseBody).toContain("if (wasActivePlay && !playPausedRef.current)");
    expect(onPauseBody).toContain("setPlayPaused(true)");

    // Shared handleAudioEndedRef handles both onEnded and rAF audio?.ended safety net idempotently
    const endedHandlerStart = previewerSrc.indexOf("handleAudioEndedRef.current = () => {");
    const endedHandlerEnd = previewerSrc.indexOf("if (!fullStageActive)", endedHandlerStart);
    expect(endedHandlerStart).toBeGreaterThan(-1);
    expect(endedHandlerEnd).toBeGreaterThan(endedHandlerStart);
    const endedHandlerBody = previewerSrc.slice(endedHandlerStart, endedHandlerEnd);
    expect(endedHandlerBody).toContain("if (resultsSummaryRef.current)");
    expect(endedHandlerBody).toContain("setPlayPaused(false)");
    expect(endedHandlerBody).toContain("resultsSummaryRef.current = summary;");
    expect(endedHandlerBody).toContain("setResultsSummary(summary)");
    expect(endedHandlerBody).toContain("exitResultsToStartRef.current(false)");
    const releaseTrueIdx = endedHandlerBody.indexOf("releaseAllInputs(true)");
    const endedPlayFalseIdx = endedHandlerBody.indexOf("isPlayingRef.current = false;");
    expect(releaseTrueIdx).toBeGreaterThan(-1);
    expect(releaseTrueIdx).toBeLessThan(endedPlayFalseIdx);
    expect(previewerSrc.slice(onEndedStart, previewerSrc.indexOf("/>", onEndedStart))).toContain(
      "handleAudioEndedRef.current()",
    );

    // rAF renderFrame must include the audio?.ended safety net invoking handleAudioEndedRef
    const renderFrameStart = previewerSrc.indexOf("const renderFrame = () => {");
    const renderFrameEnd = previewerSrc.indexOf("renderFrameRef.current = renderFrame;", renderFrameStart);
    expect(renderFrameStart).toBeGreaterThan(-1);
    expect(renderFrameEnd).toBeGreaterThan(renderFrameStart);
    const renderFrameBody = previewerSrc.slice(renderFrameStart, renderFrameEnd);
    expect(renderFrameBody).toContain("audio?.ended");
    expect(renderFrameBody).toContain("handleAudioEndedRef.current();");

    // attemptAutoplay guards playPendingRef in try/finally so Watch-mode Restart never flashes on queued pause
    const autoplayStart = previewerSrc.indexOf("const attemptAutoplay = useCallback(");
    const autoplayEnd = previewerSrc.indexOf("const launchAudioAtZero = useCallback(", autoplayStart);
    expect(autoplayStart).toBeGreaterThan(-1);
    expect(autoplayEnd).toBeGreaterThan(autoplayStart);
    const autoplayBody = previewerSrc.slice(autoplayStart, autoplayEnd);
    expect(autoplayBody).toContain("playPendingRef.current = true;");
    expect(autoplayBody).toMatch(
      /finally\s*\{\s*if\s*\(playIntentRef\.current\s*===\s*expectedIntent\)\s*\{\s*playPendingRef\.current\s*=\s*false;\s*\}\s*\}/,
    );

    // Preload all lazy overlay handles and never leave blank fallback={null} on pause/results overlays
    expect(previewerSrc).toContain("lazyChartResultsOverlay.load()");
    expect(previewerSrc).toContain("lazyDesktopInlinePauseCard.load()");
    expect(previewerSrc).toContain("lazyDesktopFullPauseOverlay.load()");
    expect(previewerSrc).toContain("lazyMobileBeforeOverlay.load()");
    expect(previewerSrc).toContain("lazyMobilePauseOptionsOverlay.load()");
    expect(previewerSrc).not.toContain("<Suspense fallback={null}>");
  });

  it("fires medium hold-completion haptic callback or navigator.vibrate(14)", () => {
    const vibrateSpy = vi.fn();
    const originalVibrate = navigator.vibrate;
    Object.defineProperty(navigator, "vibrate", {
      value: vibrateSpy,
      configurable: true,
    });
    try {
      const customSpy = vi.fn();
      triggerHoldCompleteHaptic(customSpy);
      expect(customSpy).toHaveBeenCalledTimes(1);
      expect(vibrateSpy).not.toHaveBeenCalled();

      triggerHoldCompleteHaptic();
      expect(vibrateSpy).toHaveBeenCalledWith(14);
    } finally {
      Object.defineProperty(navigator, "vibrate", {
        value: originalVibrate,
        configurable: true,
      });
    }
  });
});
