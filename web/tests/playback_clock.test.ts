import { describe, expect, it } from "vitest";
import {
  computeLeadInSec,
  DEFAULT_VOLUME,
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
});
