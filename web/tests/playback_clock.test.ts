import { describe, expect, it } from "vitest";
import {
  computeLeadInSec,
  DEFAULT_VOLUME,
  resolveTransportShortcut,
  stepTrackIndex,
} from "../src/components/chart/chartConstants";
import {
  clampAudioSeekSec,
  createSilentClock,
  readSilentClockSec,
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
