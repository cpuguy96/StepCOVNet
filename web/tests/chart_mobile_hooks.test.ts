import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import {
  applyAudioOffsetSec,
  clampAudioOffsetMs,
  computeSuggestedAudioOffsetMs,
  createFinishResultReporter,
  isExportCancelledError,
  MAX_AUDIO_OFFSET_MS,
  MIN_AUDIO_OFFSET_MS,
  pickSuggestedDifficulty,
  runCustomExportZip,
  SUGGESTED_OFFSET_THRESHOLD_MS,
  triggerTapHaptic,
} from "../src/components/chart/chartConstants";
import ChartPreviewer, {
  WEB_PLAY_COUNTDOWN_SEC,
  computeCountdownStep,
  computeSuggestedAudioOffsetMs as reexportedSuggestedOffset,
  computeWebPlayLeadInSec,
  computeWebPlayPrepSec,
  resolveWebPreRollFrame,
  type ChartPreviewerProps,
  type FinishResultMeta,
  type GameResultsSummary,
} from "../src/components/chart/ChartPreviewer";
import { ChartControlsBar } from "../src/components/chart/ChartControlsBar";
import { ChartResultsOverlay } from "../src/components/chart/ChartResultsOverlay";
import {
  createGameState,
  pressLane,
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

describe("ChartResultsOverlay and ChartPreviewer mobile hook rendering", () => {
  it("keeps ChartResultsOverlay timing strictly read-only with no global calibration-apply button and omits scroll speed", () => {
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
    expect(positiveHtml).toContain("+45 ms");
    expect(positiveHtml).not.toMatch(/calibrat|apply/i);
    expect(positiveHtml).not.toMatch(/\b\d+(?:\.\d+)?x\b/);

    const negativeHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        ...baseProps,
        resultsSummary: makeSummary({ meanOffsetMs: -55 }),
      }),
    );
    expect(negativeHtml).toContain("-55 ms");
    expect(negativeHtml).not.toMatch(/calibrat|apply/i);
  });

  it("renders Try a new difficulty selector on ChartResultsOverlay and recommends step-down when accuracy < 70%", () => {
    const charts = [
      { difficulty: "Beginner" as const, meter: 1 },
      { difficulty: "Easy" as const, meter: 3 },
      { difficulty: "Medium" as const, meter: 6 },
      { difficulty: "Hard" as const, meter: 8 },
      { difficulty: "Challenge" as const, meter: 10 },
    ];

    // Struggled on Hard -> recommends Medium (exact 69.9 vs 70.0 boundary)
    expect(pickSuggestedDifficulty(charts, "Hard", 49.0)).toEqual({
      difficulty: "Medium",
      meter: 6,
    });
    expect(pickSuggestedDifficulty(charts, "Hard", 69.9)).toEqual({
      difficulty: "Medium",
      meter: 6,
    });
    expect(pickSuggestedDifficulty(charts, "Hard", 70.0)).toEqual({
      difficulty: "Challenge",
      meter: 10,
    });
    // Cleared Hard cleanly -> recommends Challenge
    expect(pickSuggestedDifficulty(charts, "Hard", 92.5)).toEqual({
      difficulty: "Challenge",
      meter: 10,
    });
    // Already on top difficulty (Challenge) -> recommends Hard so a next option always exists
    expect(pickSuggestedDifficulty(charts, "Challenge", 96.0)).toEqual({
      difficulty: "Hard",
      meter: 8,
    });
    // Struggled on Beginner (lowest chart) -> never suggest stepping UP
    expect(pickSuggestedDifficulty(charts, "Beginner", 45.0)).toBeNull();
    // Non-finite accuracy falls back to step-up
    expect(pickSuggestedDifficulty(charts, "Hard", Number.NaN)).toEqual({
      difficulty: "Challenge",
      meter: 10,
    });
    // Empty / single-difficulty songs -> null
    expect(pickSuggestedDifficulty([], "Hard", 90)).toBeNull();
    expect(pickSuggestedDifficulty([charts[3]], "Hard", 90)).toBeNull();

    const html = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Fight for Better Future",
        difficulty: "Hard",
        meter: 8,
        resultsSummary: makeSummary({ accuracyPct: 49.0, grade: "D" }),
        downloading: false,
        availableDifficulties: charts,
        nextDifficulty: { difficulty: "Challenge", meter: 10 },
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
      }),
    );
    expect(html).toContain("Try a new difficulty");
    expect(html).toContain("Suggested: Medium");
    expect(html).toContain("Beginner");
    expect(html).toContain("Easy");
    expect(html).toContain("Medium");
    expect(html).toContain("Challenge");
    // Suppress redundant single-button "Try Challenge Lv 10" when full picker is shown
    expect(html).not.toContain("Try Challenge Lv 10");
    // Opaque backdrop completely hides canvas arrows
    expect(html).toContain("bg-[#06080C] flex flex-col");
    expect(html).not.toContain("bg-[#06080C]/96");
    // Decluttered results: no nested Timing Balance box or filler Song Clear eyebrow
    expect(html).not.toContain("Timing Balance");
    expect(html).not.toContain("Song Clear");

    // Full-stage results render a quiet Back + Export header (replacing 2-row live playback bar)
    const fullStageHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Fight for Better Future",
        difficulty: "Challenge",
        meter: 9,
        resultsSummary: makeSummary({ accuracyPct: 73.1, grade: "C" }),
        downloading: false,
        fullStage: true,
        exitLabel: "Exit Play Along",
        availableDifficulties: charts,
        nextTrackTitle: "Cyberpunk Moonlight",
        onExit: () => {},
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
        onSelectNextTrack: () => {},
      }),
    );
    expect(fullStageHtml).toContain("Exit Play Along");
    expect(fullStageHtml).toContain(">Back<");
    expect(fullStageHtml).toContain(">Export<");
    expect(fullStageHtml).not.toContain("Export Chart");
    expect(fullStageHtml).toContain("Next Song");
    expect(fullStageHtml).toContain("safe-area-inset-top");
    expect(fullStageHtml).toContain("safe-area-inset-bottom");
    // No sub-12px micro-labels inside ChartResultsOverlay
    expect(fullStageHtml).not.toMatch(/text-\[(?:10|11)px\]/);

    // Full-stage without onExit falls back to bottom Export Chart link and reflects downloading state
    const fallbackExportHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Fight for Better Future",
        difficulty: "Challenge",
        meter: 9,
        resultsSummary: makeSummary({ accuracyPct: 73.1, grade: "C" }),
        downloading: true,
        fullStage: true,
        availableDifficulties: charts,
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
      }),
    );
    expect(fallbackExportHtml).toContain("Exporting…");
    expect(fallbackExportHtml).not.toContain(">Back<");

    // Struggled on Beginner -> shows picker without a "Suggested:" nudge
    const beginnerStruggleHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Fight for Better Future",
        difficulty: "Beginner",
        meter: 1,
        resultsSummary: makeSummary({ accuracyPct: 55.0, grade: "D" }),
        downloading: false,
        availableDifficulties: charts,
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
      }),
    );
    expect(beginnerStruggleHtml).toContain("Try a new difficulty");
    expect(beginnerStruggleHtml).not.toContain("Suggested:");

    // Single-chart song hides "Try a new difficulty"
    const singleChartHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Solo Chart",
        difficulty: "Hard",
        meter: 8,
        resultsSummary: makeSummary({ accuracyPct: 90.0, grade: "A" }),
        downloading: false,
        availableDifficulties: [{ difficulty: "Hard", meter: 8 }],
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
      }),
    );
    expect(singleChartHtml).not.toContain("Try a new difficulty");
  });

  it("renders parked Select difficulty bar in multi-chart Play Along and labeled mobile Difficulty control in ChartControlsBar", () => {
    const multiChartSm = `${MINIMAL_SM}
#NOTES:
     dance-single:
     :
     Challenge:
     10:
     0,0,0,0,0:
1000
0000
0000
0000
;`;
    const playHtml = renderToStaticMarkup(
      createElement(ChartPreviewer, {
        title: "Multi Chart",
        smText: multiChartSm,
        audioUrl: "https://example.com/audio.mp3",
        audioFilename: "audio.mp3",
        initialPlayMode: "play",
      }),
    );
    expect(playHtml).toContain("Select difficulty");
    expect(playHtml).toContain("Challenge");

    const controlsHtml = renderToStaticMarkup(
      createElement(ChartControlsBar, {
        mode: "play",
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
    expect(controlsHtml).toContain(">Difficulty<");
    expect(controlsHtml).toContain("Change difficulty: Hard level 8");
  });

  it("renders ChartPreviewer with default watch mode and with initialPlayMode='play' + optional mobile hooks", () => {
    const baseProps: ChartPreviewerProps = {
      title: "Offset Test",
      smText: MINIMAL_SM,
      audioUrl: "https://example.com/audio.mp3",
      audioFilename: "audio.mp3",
    };

    const watchHtml = renderToStaticMarkup(
      createElement(ChartPreviewer, baseProps),
    );
    expect(watchHtml).toContain("Play Along");
    expect(watchHtml).toContain("Play This Song");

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
    expect(playHtml).toContain("Start Play Along");
    expect(playHtml).toContain("4-panel dance pads");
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
