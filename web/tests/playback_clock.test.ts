import { describe, expect, it, vi } from "vitest";
import {
  applyAudioSeekIfReady,
  computeLeadInSec,
  configurePlaybackAudioSession,
  DEFAULT_VOLUME,
  isNotAllowedMediaError,
  needsAudioReload,
  primeAudioElementForGesture,
  resetAudioToStart,
  resolveResumePositionSec,
  resolveTransportShortcut,
  stepTrackIndex,
} from "../src/components/chart/chartConstants";
import {
  advanceSmoothAudioClock,
  clampAudioSeekSec,
  createSilentClock,
  createSmoothAudioClock,
  readSilentClockSec,
  resetSmoothAudioClock,
  resolveSilentFallbackStartSec,
  startSilentClock,
  stopSilentClock,
} from "../src/components/chart/PlaybackClock";
import type { ParsedChart } from "../src/components/chart/SmParser";

function chartWithFirstNoteAt(timeSec: number): ParsedChart {
  return {
    stepType: "dance-single",
    description: "",
    difficulty: "Challenge",
    meter: 10,
    stepRows: 1,
    durationSec: 48,
    notes: [{ beat: 0, timeSec, col: 0, kind: "tap", quant: 4 }],
  };
}

describe("computeLeadInSec", () => {
  it("defaults studio volume to 50%", () => {
    expect(DEFAULT_VOLUME).toBe(0.5);
  });

  it("adds visual runway only when first note starts before 1.0s and skips stutter on natural intros", () => {
    expect(computeLeadInSec(undefined)).toBe(0);
    expect(computeLeadInSec(chartWithFirstNoteAt(0.026))).toBeCloseTo(0.974, 3);
    expect(computeLeadInSec(chartWithFirstNoteAt(0.5))).toBeCloseTo(0.5, 3);
    // Natural >= 1.0s musical intro starts audio immediately with 0s artificial stutter
    expect(computeLeadInSec(chartWithFirstNoteAt(1.0))).toBe(0);
    expect(computeLeadInSec(chartWithFirstNoteAt(1.25))).toBe(0);
    expect(computeLeadInSec(chartWithFirstNoteAt(2.45))).toBe(0);
  });
});

describe("resolveTransportShortcut", () => {
  const key = (
    code: string,
    mods: Partial<{
      shiftKey: boolean;
      ctrlKey: boolean;
      metaKey: boolean;
      altKey: boolean;
    }> = {},
  ) => ({
    code,
    shiftKey: false,
    ctrlKey: false,
    metaKey: false,
    altKey: false,
    ...mods,
  });

  it("ignores bare R and M so slips near D/F and J/K never restart or mute", () => {
    expect(resolveTransportShortcut(key("KeyR"), "play")).toBeNull();
    expect(resolveTransportShortcut(key("KeyR"), "watch")).toBeNull();
    expect(resolveTransportShortcut(key("KeyM"), "play")).toBeNull();
    expect(resolveTransportShortcut(key("KeyM"), "watch")).toBeNull();
  });

  it("requires Shift for Restart (Play Along only) and Mute, and never hijacks Ctrl/Meta/Alt combos", () => {
    expect(
      resolveTransportShortcut(key("KeyR", { shiftKey: true }), "play"),
    ).toBe("restart");
    expect(
      resolveTransportShortcut(key("KeyR", { shiftKey: true }), "watch"),
    ).toBeNull();
    expect(
      resolveTransportShortcut(key("KeyM", { shiftKey: true }), "play"),
    ).toBe("mute");
    expect(
      resolveTransportShortcut(key("KeyM", { shiftKey: true }), "watch"),
    ).toBe("mute");
    expect(
      resolveTransportShortcut(
        key("KeyR", { shiftKey: true, ctrlKey: true }),
        "play",
      ),
    ).toBeNull();
    expect(
      resolveTransportShortcut(
        key("KeyM", { shiftKey: true, metaKey: true }),
        "play",
      ),
    ).toBeNull();
    expect(
      resolveTransportShortcut(
        key("KeyR", { shiftKey: true, altKey: true }),
        "play",
      ),
    ).toBeNull();
  });
});

describe("stepTrackIndex", () => {
  it("wraps cleanly forward and backward across track lists and guards edge cases", () => {
    expect(stepTrackIndex(0, 1, 3)).toBe(1);
    expect(stepTrackIndex(2, 1, 3)).toBe(0);
    expect(stepTrackIndex(0, -1, 3)).toBe(2);
    expect(stepTrackIndex(1, -1, 3)).toBe(0);
    expect(stepTrackIndex(0, 5, 3)).toBe(2);
    expect(stepTrackIndex(0, -5, 3)).toBe(1);
    expect(stepTrackIndex(0, 1, 1)).toBe(0);
    expect(stepTrackIndex(-1, 1, 3)).toBe(1);
    expect(stepTrackIndex(99, 1, 3)).toBe(1);
    expect(stepTrackIndex(Number.NaN, 1, 3)).toBe(1);
    expect(stepTrackIndex(0, 1, 0)).toBe(-1);
    expect(stepTrackIndex(0, 1, -2)).toBe(-1);
    expect(stepTrackIndex(0, 1, 2.5)).toBe(-1);
  });
});

describe("PlaybackClock silent Watch fallback", () => {
  it("advances linearly from anchor time and handles non-monotonic perf timestamps", () => {
    const clock = createSilentClock();
    expect(clock.active).toBe(false);
    expect(readSilentClockSec(clock, 1000, 48, true)).toBe(0);

    startSilentClock(clock, 1.25, 1000);
    expect(clock.active).toBe(true);
    expect(readSilentClockSec(clock, 1000, 48, true)).toBeCloseTo(1.25, 6);
    expect(readSilentClockSec(clock, 900, 48, true)).toBeCloseTo(1.25, 6);
    expect(readSilentClockSec(clock, 3500, 48, true)).toBeCloseTo(3.75, 6);
  });

  it("wraps cleanly at song duration when looping in Watch mode", () => {
    const clock = createSilentClock();
    startSilentClock(clock, 46.5, 10_000);

    // 2.0s elapsed -> 48.5s wrapped modulo 48.0s = 0.5s
    expect(readSilentClockSec(clock, 12_000, 48, true)).toBeCloseTo(0.5, 6);
    // Re-anchored at 12_000ms -> 1.25s later is 1.75s
    expect(readSilentClockSec(clock, 13_250, 48, true)).toBeCloseTo(1.75, 6);

    // Multi-loop jump (tab hidden for 100s) wraps cleanly into [0, duration)
    expect(readSilentClockSec(clock, 113_250, 48, true)).toBeCloseTo(5.75, 6);
  });

  it("clamps at duration when loop is false and resets cleanly on stop", () => {
    const clock = createSilentClock();
    startSilentClock(clock, 45, 1000);
    expect(readSilentClockSec(clock, 10_000, 48, false)).toBe(48);

    stopSilentClock(clock);
    expect(clock.active).toBe(false);
    expect(clock.anchorTimeSec).toBe(0);
    expect(readSilentClockSec(clock, 15_000, 48, true)).toBe(0);
  });

  it("sanitizes negative/NaN start times and clamps audio handoff seeks", () => {
    const clock = createSilentClock();
    startSilentClock(clock, Number.NaN, 500);
    expect(clock.anchorTimeSec).toBe(0);

    startSilentClock(clock, -3, 500);
    expect(clock.anchorTimeSec).toBe(0);

    expect(clampAudioSeekSec(-2, 48)).toBe(0);
    expect(clampAudioSeekSec(Number.NaN, 48)).toBe(0);
    expect(clampAudioSeekSec(12.3, 48)).toBe(12.3);
    expect(clampAudioSeekSec(48.5, 48)).toBeCloseTo(47.95, 6);
    expect(clampAudioSeekSec(12.3, Number.NaN)).toBe(12.3);
  });

  it("preserves explicit override and pre-metadata pending seek when engaging fallback", () => {
    expect(resolveSilentFallbackStartSec(14.5, 9.0, 0)).toBe(14.5);
    expect(resolveSilentFallbackStartSec(undefined, 15.0, 0)).toBe(15.0);
    expect(resolveSilentFallbackStartSec(undefined, null, 7.25)).toBe(7.25);
    expect(resolveSilentFallbackStartSec(undefined, null, Number.NaN)).toBe(0);
    expect(resolveSilentFallbackStartSec(undefined, -5, 3)).toBe(0);
  });
});

describe("SmoothAudioClock PLL (mobile 60/120Hz smoothness)", () => {
  it("stays silky smooth across 200ms mobile audio.currentTime bursts with jitter at 60Hz and 120Hz", () => {
    for (const frameMs of [1000 / 60, 1000 / 120]) {
      const clock = createSmoothAudioClock();
      let prev = advanceSmoothAudioClock(clock, 1.0, 1000, 1, false, true);
      let rawAudio = 1.0;
      let lastBurstMs = 1000;
      const deltas: number[] = [];

      // Simulate 1.2s of playback where mobile OS only updates audio.currentTime every ~200ms with ±18ms jitter
      for (let i = 1; i <= Math.round(1200 / frameMs); i++) {
        const nowMs = 1000 + i * frameMs;
        if (nowMs - lastBurstMs >= 200) {
          const jitter = i % 2 === 0 ? 0.018 : -0.016;
          rawAudio = 1.0 + (nowMs - 1000) / 1000 + jitter;
          lastBurstMs = nowMs;
        }
        const cur = advanceSmoothAudioClock(clock, rawAudio, nowMs, 1, false, true);
        deltas.push(cur - prev);
        expect(cur).toBeGreaterThanOrEqual(prev);
        prev = cur;
      }

      // Zero 50ms freeze frames (every frame advances smoothly) and zero teleport spikes
      const expectedStepSec = frameMs / 1000;
      const minDelta = Math.min(...deltas);
      const maxDelta = Math.max(...deltas);
      expect(minDelta).toBeGreaterThan(expectedStepSec * 0.8);
      expect(maxDelta).toBeLessThan(expectedStepSec * 1.2);
      // Stays tightly phase-locked to real audio time
      expect(Math.abs(prev - 2.2)).toBeLessThan(0.02);
    }
  });

  it("converges smoothly from a 60ms mobile OS audio startup offset without hitching", () => {
    const clock = createSmoothAudioClock();
    let prev = advanceSmoothAudioClock(clock, 0.0, 1000, 1, false, true);
    let rawAudio = 0.0;
    const frameMs = 1000 / 60;
    for (let i = 1; i <= 90; i++) {
      const nowMs = 1000 + i * frameMs;
      // Audio hardware started 60ms late and reports every ~150ms
      if (i % 9 === 0) {
        rawAudio = Math.max(0, (nowMs - 1000) / 1000 - 0.06);
      }
      const cur = advanceSmoothAudioClock(clock, rawAudio, nowMs, 1, false, true);
      expect(cur).toBeGreaterThan(prev);
      expect(cur - prev).toBeLessThan((frameMs / 1000) * 1.2);
      prev = cur;
    }
    expect(Math.abs(prev - (1.5 - 0.06))).toBeLessThan(0.015);
  });

  it("snaps immediately on seeks and Watch loop wraps, and pauses cleanly on genuine audio stalls (>450ms)", () => {
    const clock = createSmoothAudioClock();
    advanceSmoothAudioClock(clock, 47.8, 10_000, 1, false, true);

    // Watch loop wrap from 47.8s -> 0.05s snaps immediately
    const wrapped = advanceSmoothAudioClock(clock, 0.05, 10_016, 1, false, true);
    expect(wrapped).toBeCloseTo(0.05, 5);

    // Real seek forward snaps immediately
    const sought = advanceSmoothAudioClock(clock, 22.4, 10_032, 1, false, true);
    expect(sought).toBeCloseTo(22.4, 5);

    // Genuine network/decoder stall (>450ms unchanged audio.currentTime) halts runaway extrapolation
    let t = sought;
    for (let i = 1; i <= 40; i++) {
      t = advanceSmoothAudioClock(clock, 22.4, 10_032 + i * 20, 1, false, true);
    }
    expect(t).toBeLessThanOrEqual(22.9);

    // Pause holds smoothedTime steady without snapping back to lagging mobile audio.currentTime
    const clock2 = createSmoothAudioClock();
    advanceSmoothAudioClock(clock2, 5.0, 20_000, 1, false, true);
    advanceSmoothAudioClock(clock2, 5.0, 20_040, 1, false, true);
    advanceSmoothAudioClock(clock2, 5.0, 20_080, 1, false, true);
    const beforePause = advanceSmoothAudioClock(clock2, 5.0, 20_120, 1, false, true);
    expect(beforePause).toBeCloseTo(5.12, 3);
    const paused = advanceSmoothAudioClock(clock2, 4.9, 20_136, 1, true, true);
    expect(paused).toBeCloseTo(beforePause, 5);
    // Resuming starts from the frozen position with 0 jump and stays monotonic even if the
    // first post-resume mobile audio tick still lags by ~0.22s
    const resumed = advanceSmoothAudioClock(clock2, 4.9, 20_500, 1, false, true);
    expect(resumed).toBeCloseTo(beforePause, 5);
    const nextTick = advanceSmoothAudioClock(clock2, 4.92, 20_516, 1, false, true);
    expect(nextTick).toBeGreaterThanOrEqual(resumed);
    expect(nextTick - resumed).toBeLessThan(0.02);

    // Explicit reset snaps immediately
    resetSmoothAudioClock(clock, 5.0, 12_000, false);
    expect(advanceSmoothAudioClock(clock, 5.0, 12_050, 1, true, true)).toBe(5.0);
  });

  it("never poisons smooth or silent clocks with NaN/Infinity timestamps or streaming durations", () => {
    const smooth = createSmoothAudioClock();
    resetSmoothAudioClock(smooth, 2.5, Number.NaN, true);
    expect(Number.isFinite(smooth.lastPerfMs)).toBe(true);
    expect(Number.isFinite(smooth.lastAudioChangeMs)).toBe(true);

    // Non-finite nowMs while playing holds steady without producing NaN
    expect(advanceSmoothAudioClock(smooth, 2.5, 1000, 1, false, true)).toBeCloseTo(2.5, 5);
    const nanNow = advanceSmoothAudioClock(smooth, 2.5, Number.NaN, 1, false, true);
    expect(Number.isFinite(nanNow)).toBe(true);
    expect(nanNow).toBeCloseTo(2.5, 5);
    const infNow = advanceSmoothAudioClock(smooth, 2.55, Number.POSITIVE_INFINITY, 1, false, true);
    expect(Number.isFinite(infNow)).toBe(true);
    expect(advanceSmoothAudioClock(smooth, 2.6, 1050, 1, false, true)).toBeGreaterThanOrEqual(2.5);

    // Corrupted internal smooth state heals cleanly on next tick
    smooth.smoothedTime = Number.NaN;
    smooth.pendingDrift = Number.POSITIVE_INFINITY;
    expect(advanceSmoothAudioClock(smooth, 3.0, 1100, 1, false, true)).toBeCloseTo(3.0, 5);
    expect(Number.isFinite(smooth.pendingDrift)).toBe(true);

    // Corrupted lastAudioChangeMs self-heals and still halts after 450ms stall
    smooth.lastAudioChangeMs = Number.NaN;
    let stalled = advanceSmoothAudioClock(smooth, 3.0, 1150, 1, false, true);
    expect(smooth.lastAudioChangeMs).toBe(1150);
    for (let i = 1; i <= 30; i++) {
      stalled = advanceSmoothAudioClock(smooth, 3.0, 1150 + i * 25, 1, false, true);
    }
    expect(stalled).toBeLessThanOrEqual(3.55);

    // Silent clock handles non-finite nowMs, corrupted anchors, and streaming Infinity duration cleanly
    const silent = createSilentClock();
    startSilentClock(silent, 10, Number.NaN);
    expect(silent.anchorPerfMs).toBe(0);
    expect(readSilentClockSec(silent, Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY, true)).toBe(10);
    expect(readSilentClockSec(silent, Number.NaN, 48, true)).toBe(10);
    expect(readSilentClockSec(silent, 5000, Number.POSITIVE_INFINITY, true)).toBeCloseTo(15, 5);
    expect(readSilentClockSec(silent, 5000, Number.POSITIVE_INFINITY, false)).toBeCloseTo(15, 5);
    silent.anchorTimeSec = Number.NaN;
    silent.anchorPerfMs = Number.NaN;
    expect(readSilentClockSec(silent, 2000, 48, true)).toBeCloseTo(2, 5);
  });
});

function installMediaConstants(): void {
  if (typeof globalThis.HTMLMediaElement === "undefined") {
    Object.defineProperty(globalThis, "HTMLMediaElement", {
      value: {
        NETWORK_EMPTY: 0,
        NETWORK_IDLE: 1,
        NETWORK_LOADING: 2,
        NETWORK_NO_SOURCE: 3,
      },
      configurable: true,
    });
  }
}

function makeFakeAudio(overrides: Partial<{
  error: MediaError | null;
  readyState: number;
  networkState: number;
  duration: number;
  currentTime: number;
  paused: boolean;
  muted: boolean;
  volume: number;
  seekable: TimeRanges;
  rejectCurrentTimeSet: boolean;
  ignoreCurrentTimeSet: boolean;
  playImpl: () => Promise<void>;
}> = {}) {
  installMediaConstants();
  let curTime = overrides.currentTime ?? 0;
  let paused = overrides.paused ?? true;
  let muted = overrides.muted ?? false;
  let volume = overrides.volume ?? 1;
  const events: string[] = [];

  const audio = {
    error: overrides.error ?? null,
    readyState: overrides.readyState ?? 4,
    networkState: overrides.networkState ?? 1,
    duration: overrides.duration ?? 48,
    seekable:
      overrides.seekable ??
      ({
        length: 1,
        start: () => 0,
        end: () => overrides.duration ?? 48,
      } as unknown as TimeRanges),
    get currentTime() {
      return curTime;
    },
    set currentTime(val: number) {
      events.push(`seek:${val}`);
      if (overrides.rejectCurrentTimeSet) {
        const err = new Error("InvalidStateError");
        err.name = "InvalidStateError";
        throw err;
      }
      if (!overrides.ignoreCurrentTimeSet) {
        curTime = val;
      }
    },
    get paused() {
      return paused;
    },
    get muted() {
      return muted;
    },
    set muted(val: boolean) {
      muted = val;
      events.push(`muted:${val}`);
    },
    get volume() {
      return volume;
    },
    set volume(val: number) {
      volume = val;
      events.push(`volume:${val}`);
    },
    play: vi.fn(() => {
      events.push(`play(muted=${muted},vol=${volume})`);
      paused = false;
      if (overrides.playImpl) return overrides.playImpl();
      return Promise.resolve();
    }),
    pause: vi.fn(() => {
      events.push("pause");
      paused = true;
    }),
    load: vi.fn(() => {
      events.push("load");
    }),
  };

  return { audio: audio as unknown as HTMLAudioElement, events };
}

describe("iOS Safari / WKWebView audio lifecycle helpers", () => {
  it("needsAudioReload never triggers destructive reload on healthy iOS NETWORK_IDLE readyState===0", () => {
    installMediaConstants();
    const { audio: iosIdle } = makeFakeAudio({
      readyState: 0,
      networkState: HTMLMediaElement.NETWORK_IDLE,
      error: null,
    });
    expect(needsAudioReload(iosIdle)).toBe(false);

    const { audio: loading } = makeFakeAudio({
      readyState: 0,
      networkState: HTMLMediaElement.NETWORK_LOADING,
      error: null,
    });
    expect(needsAudioReload(loading)).toBe(false);

    const { audio: empty } = makeFakeAudio({
      readyState: 0,
      networkState: HTMLMediaElement.NETWORK_EMPTY,
      error: null,
    });
    expect(needsAudioReload(empty)).toBe(false);

    const { audio: noSource } = makeFakeAudio({
      readyState: 0,
      networkState: HTMLMediaElement.NETWORK_NO_SOURCE,
      error: null,
    });
    expect(needsAudioReload(noSource)).toBe(true);

    const { audio: errored } = makeFakeAudio({
      readyState: 2,
      networkState: HTMLMediaElement.NETWORK_IDLE,
      error: { code: 4 } as MediaError,
    });
    expect(needsAudioReload(errored)).toBe(true);
  });

  it("configurePlaybackAudioSession sets navigator.audioSession.type to playback when present", () => {
    const audioSession = { type: "auto" };
    const origNav = globalThis.navigator;
    Object.defineProperty(globalThis, "navigator", {
      value: { audioSession },
      configurable: true,
    });
    try {
      configurePlaybackAudioSession();
      expect(audioSession.type).toBe("playback");
    } finally {
      Object.defineProperty(globalThis, "navigator", {
        value: origNav,
        configurable: true,
      });
    }
  });

  it("resetAudioToStart avoids InvalidStateError at readyState===0 and skips redundant seeks", () => {
    const { audio: unloaded, events: unloadedEvents } = makeFakeAudio({
      readyState: 0,
      rejectCurrentTimeSet: true,
    });
    expect(() => resetAudioToStart(unloaded)).not.toThrow();
    expect(unloadedEvents).toEqual([]);

    const { audio: alreadyZero, events: zeroEvents } = makeFakeAudio({
      readyState: 4,
      currentTime: 0,
    });
    resetAudioToStart(alreadyZero);
    expect(zeroEvents).toEqual([]);

    const { audio: midSong } = makeFakeAudio({
      readyState: 4,
      currentTime: 12.5,
    });
    resetAudioToStart(midSong);
    expect(midSong.currentTime).toBe(0);

    const { audio: throwing } = makeFakeAudio({
      readyState: 1,
      currentTime: 5,
      rejectCurrentTimeSet: true,
    });
    expect(() => resetAudioToStart(throwing)).not.toThrow();
  });

  it("applyAudioSeekIfReady keeps pending seeks on iOS empty seekable or silent ignore until media can seek", () => {
    const emptySeekable = { length: 0, start: () => 0, end: () => 0 } as unknown as TimeRanges;

    // readyState === 0 -> keep pending
    const { audio: rs0 } = makeFakeAudio({ readyState: 0, seekable: emptySeekable });
    expect(applyAudioSeekIfReady(rs0, 8.4)).toBe(false);

    // iOS loadedmetadata with empty seekable -> keep pending
    const { audio: rs1Empty } = makeFakeAudio({ readyState: 1, seekable: emptySeekable });
    expect(applyAudioSeekIfReady(rs1Empty, 8.4)).toBe(false);

    // iOS silently drops seek at readyState 2 (currentTime stays 0) -> keep pending
    const { audio: rs2Ignored } = makeFakeAudio({
      readyState: 2,
      ignoreCurrentTimeSet: true,
    });
    expect(applyAudioSeekIfReady(rs2Ignored, 8.4)).toBe(false);

    // iOS progressive 206 stream at readyState===3 with partial seekable [0, 4] seeking to 18s -> keep pending (never clamp early)
    const partialSeekable = {
      length: 1,
      start: () => 0,
      end: () => 4,
    } as unknown as TimeRanges;
    const { audio: rs3Partial } = makeFakeAudio({
      readyState: 3,
      duration: 48,
      seekable: partialSeekable,
    });
    expect(applyAudioSeekIfReady(rs3Partial, 18)).toBe(false);
    expect(rs3Partial.currentTime).toBe(0);

    // At readyState===4 (HAVE_ENOUGH_DATA), partial seekable clamps to maxEnd and clears pending
    const { audio: rs4Partial } = makeFakeAudio({
      readyState: 4,
      duration: 48,
      seekable: partialSeekable,
    });
    expect(applyAudioSeekIfReady(rs4Partial, 18)).toBe(true);
    expect(rs4Partial.currentTime).toBe(4);

    // Backward seek (20s -> 0.3s) silently ignored by WebKit -> keep pending at readyState < 4
    const { audio: rs2BackIgnored } = makeFakeAudio({
      readyState: 2,
      currentTime: 20,
      ignoreCurrentTimeSet: true,
    });
    expect(applyAudioSeekIfReady(rs2BackIgnored, 0.3)).toBe(false);

    // Seek succeeds once buffered/seekable -> clears pending
    const { audio: rs3Ok } = makeFakeAudio({ readyState: 3, duration: 48 });
    expect(applyAudioSeekIfReady(rs3Ok, 8.4)).toBe(true);
    expect(rs3Ok.currentTime).toBeCloseTo(8.4, 5);

    // Never traps forever at HAVE_ENOUGH_DATA even if server disallows range seeking
    const { audio: rs4NoRange } = makeFakeAudio({
      readyState: 4,
      ignoreCurrentTimeSet: true,
    });
    expect(applyAudioSeekIfReady(rs4NoRange, 8.4)).toBe(true);
  });

  it("primeAudioElementForGesture unlocks unmuted at volume=0 on desktop and protects against late settle", async () => {
    let resolvePlay!: () => void;
    const { audio, events } = makeFakeAudio({
      readyState: 4,
      volume: 0.6,
      muted: true,
      playImpl: () =>
        new Promise<void>((resolve) => {
          resolvePlay = resolve;
        }),
    });
    const onSuppressPrimePause = vi.fn();
    const onUnlocked = vi.fn();
    const onSettled = vi.fn();

    const p = primeAudioElementForGesture(audio, {
      volumeAdjustable: true,
      shouldStayPaused: () => true,
      isIntentActive: () => true,
      restoreVolume: () => 0.6,
      restoreMuted: () => false,
      onSuppressPrimePause,
      onUnlocked,
      onSettled,
    });
    expect(events).toContain("play(muted=false,vol=0)");
    resolvePlay();
    await p;

    expect(onUnlocked).toHaveBeenCalledTimes(1);
    expect(onSuppressPrimePause).toHaveBeenCalledTimes(1);
    expect(onSettled).toHaveBeenCalledTimes(1);
    expect(audio.paused).toBe(true);
    expect(audio.volume).toBe(0.6);
    expect(audio.muted).toBe(false);

    // Slow network race: launchAudioAtZero already superseded priming before play() settled
    let resolveLate!: () => void;
    const { audio: lateAudio } = makeFakeAudio({
      readyState: 4,
      volume: 0.8,
      playImpl: () =>
        new Promise<void>((resolve) => {
          resolveLate = resolve;
        }),
    });
    const latePauseSuppress = vi.fn();
    const lateSettled = vi.fn();
    let intentActive = true;
    const latePromise = primeAudioElementForGesture(lateAudio, {
      volumeAdjustable: true,
      shouldStayPaused: () => intentActive,
      isIntentActive: () => intentActive,
      restoreVolume: () => 0.2,
      restoreMuted: () => true,
      onSuppressPrimePause: latePauseSuppress,
      onUnlocked: vi.fn(),
      onSettled: lateSettled,
    });
    // launchAudioAtZero takes over while prime is still resolving
    intentActive = false;
    lateAudio.volume = 0.8;
    lateAudio.muted = false;
    resolveLate();
    await latePromise;

    expect(lateAudio.paused).toBe(false);
    expect(lateAudio.volume).toBe(0.8);
    expect(lateAudio.muted).toBe(false);
    expect(latePauseSuppress).not.toHaveBeenCalled();
    expect(lateSettled).not.toHaveBeenCalled();
  });

  it("primeAudioElementForGesture unlocks unmuted synchronously on iOS read-only volume and handles AbortError vs NotAllowedError", async () => {
    const abortErr = new Error("Aborted by synchronous pause");
    abortErr.name = "AbortError";
    const { audio: iosAudio, events } = makeFakeAudio({
      readyState: 0,
      muted: true,
      volume: 1,
      playImpl: () => Promise.reject(abortErr),
    });
    const onSuppressPrimePause = vi.fn();
    const onUnlocked = vi.fn();
    const onSettled = vi.fn();

    await primeAudioElementForGesture(iosAudio, {
      volumeAdjustable: false,
      shouldStayPaused: () => true,
      isIntentActive: () => true,
      restoreVolume: () => 1,
      restoreMuted: () => false,
      onSuppressPrimePause,
      onUnlocked,
      onSettled,
    });

    // Must play UNMUTED and immediately pause synchronously without touching audio.load()
    expect(events[0]).toBe("muted:false");
    expect(events[1]).toBe("play(muted=false,vol=1)");
    expect(events[2]).toBe("pause");
    expect(iosAudio.load).not.toHaveBeenCalled();
    expect(onSuppressPrimePause).toHaveBeenCalledTimes(1);
    expect(onUnlocked).toHaveBeenCalledTimes(1);
    expect(onSettled).toHaveBeenCalledTimes(1);
    expect(isNotAllowedMediaError(abortErr)).toBe(false);

    // NotAllowedError must NOT mark audio unlocked and must clear prime-pause suppression
    const notAllowed = new Error("User gesture required");
    notAllowed.name = "NotAllowedError";
    const { audio: blockedAudio } = makeFakeAudio({
      readyState: 0,
      playImpl: () => Promise.reject(notAllowed),
    });
    const blockedUnlocked = vi.fn();
    const blockedClearPause = vi.fn();
    await primeAudioElementForGesture(blockedAudio, {
      volumeAdjustable: false,
      shouldStayPaused: () => true,
      isIntentActive: () => true,
      restoreVolume: () => 1,
      restoreMuted: () => false,
      onSuppressPrimePause: vi.fn(),
      onClearPrimePause: blockedClearPause,
      onUnlocked: blockedUnlocked,
      onSettled: vi.fn(),
    });
    expect(isNotAllowedMediaError(notAllowed)).toBe(true);
    expect(blockedUnlocked).not.toHaveBeenCalled();
    expect(blockedClearPause).toHaveBeenCalledTimes(1);
  });

  it("primeAudioElementForGesture preserves non-zero mid-song currentTime when preservePosition is true", async () => {
    for (const volumeAdjustable of [true, false]) {
      const { audio } = makeFakeAudio({
        readyState: 4,
        currentTime: 24.5,
        muted: false,
        volume: volumeAdjustable ? 0.5 : 1,
      });
      await primeAudioElementForGesture(audio, {
        volumeAdjustable,
        preservePosition: true,
        shouldStayPaused: () => true,
        isIntentActive: () => true,
        restoreVolume: () => (volumeAdjustable ? 0.5 : 1),
        restoreMuted: () => false,
        onSuppressPrimePause: vi.fn(),
        onUnlocked: vi.fn(),
        onSettled: vi.fn(),
      });
      expect(audio.currentTime).toBe(24.5);
    }
  });

  it("resolveResumePositionSec preserves mid-song timestamp across iOS buffer eviction and audio reloads", () => {
    // Healthy mid-song audio element uses live currentTime
    const healthy = {
      currentTime: 24.5,
      readyState: 4,
      networkState: 1,
      error: null,
    };
    expect(resolveResumePositionSec(healthy, null, 24.3)).toBe(24.5);

    // Pending seek takes precedence while metadata/seekable catches up
    expect(resolveResumePositionSec(healthy, 31.2, 24.3)).toBe(31.2);

    // Reloaded / evicted iOS audio (currentTime=0, readyState=0) falls back to lastUiTimeSec instead of rewinding to 0
    const evicted = {
      currentTime: 0,
      readyState: 0,
      networkState: 3,
      error: null,
    };
    expect(resolveResumePositionSec(evicted, null, 24.5)).toBe(24.5);

    // Audio reset to 0 after error while UI was mid-song falls back to lastUiTimeSec
    const errored = {
      currentTime: 0,
      readyState: 2,
      networkState: 1,
      error: {} as MediaError,
    };
    expect(resolveResumePositionSec(errored, null, 18.75)).toBe(18.75);

    // Genuine start-of-song pause (<= 0.1s) keeps 0
    const atStart = {
      currentTime: 0,
      readyState: 4,
      networkState: 1,
      error: null,
    };
    expect(resolveResumePositionSec(atStart, null, 0)).toBe(0);
  });
});
