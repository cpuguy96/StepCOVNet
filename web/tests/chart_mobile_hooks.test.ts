import fs from "node:fs";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import {
  applyAudioOffsetSec,
  clampAudioOffsetMs,
  computeSuggestedAudioOffsetMs,
  createFinishResultReporter,
  isTouchFirstDevice,
  MAX_AUDIO_OFFSET_MS,
  MIN_AUDIO_OFFSET_MS,
  resolveDefaultScrollDirection,
  SUGGESTED_OFFSET_THRESHOLD_MS,
  triggerHoldCompleteHaptic,
  triggerTapHaptic,
} from "../src/components/chart/chartConstants";
import {
  CHART_LANE_BEAM_DECAY_MS,
  computeChartLanePressGlow,
  resolveChartLaneGlow,
} from "../src/components/chart/ChartCanvasRenderer";
import {
  WEB_PLAY_COUNTDOWN_SEC,
  canAcceptPlayLaneInput,
  computeCountdownStep,
  computeSuggestedAudioOffsetMs as reexportedSuggestedOffset,
  computeWebPlayLeadInSec,
  computeWebPlayPrepSec,
  resolveWebPreRollFrame,
  shouldIgnoreAudioPauseEvent,
  type FinishResultMeta,
  type GameResultsSummary,
} from "../src/components/chart/ChartPreviewer";
import {
  createGameState,
  pressLane,
  releaseLane,
  summarizeGame,
} from "../src/components/chart/GameEngine";
import type { ParsedNote } from "../src/components/chart/SmParser";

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
