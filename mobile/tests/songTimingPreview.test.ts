import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { SongTimingPanelView } from "../src/components/SongTimingPanel";
import {
  SONG_TIMING_PREVIEW_ERROR,
  computeSongBeatPulse,
  createSongTimingPreviewRunner,
  resolveBpmAtBeat,
  resolveLoopEndSec,
  type SongBeatPulse,
  type TimingAudioLike,
} from "../src/hooks/useSongTimingPreview";
import type { PreviewPlaybackState } from "../src/services/previewAudio";

interface FakeTimingAudio extends TimingAudioLike {
  emit(type: string): void;
  listenerCount(type: string): number;
  setRawCurrentTime(next: number): void;
  seekCalls: number[];
  playCalls: number;
  pauseCalls: number;
}

function makeFakeTimingAudio(opts?: {
  duration?: number;
  readyState?: number;
  playReject?: unknown;
  emitSyncErrorOnSrc?: boolean;
  emitSyncErrorOnSeek?: boolean;
  emitSyncErrorOnSeekAfter?: number;
  holdSeekingOnSeek?: boolean;
}): FakeTimingAudio {
  const listeners = new Map<string, Set<() => void>>();
  let srcVal = "";
  let currentTimeVal = 0;

  const audio: FakeTimingAudio = {
    get src() {
      return srcVal;
    },
    set src(next: string) {
      srcVal = next;
      if (opts?.emitSyncErrorOnSrc && next) {
        audio.emit("error");
      }
    },
    preload: "",
    paused: true,
    ended: false,
    seeking: false,
    loop: false,
    playbackRate: 1,
    readyState: opts?.readyState ?? 4,
    get currentTime() {
      return currentTimeVal;
    },
    set currentTime(next: number) {
      audio.seekCalls.push(next);
      if (
        opts?.emitSyncErrorOnSeek ||
        (opts?.emitSyncErrorOnSeekAfter !== undefined &&
          audio.seekCalls.length >= opts.emitSyncErrorOnSeekAfter)
      ) {
        audio.emit("error");
        return;
      }
      if (opts?.holdSeekingOnSeek) {
        audio.seeking = true;
        return;
      }
      currentTimeVal = next;
    },
    duration: opts?.duration ?? 48,
    seekCalls: [],
    playCalls: 0,
    pauseCalls: 0,
    setAttribute() {},
    removeAttribute(name: string) {
      if (name === "src") srcVal = "";
    },
    addEventListener(type: string, listener: () => void) {
      let set = listeners.get(type);
      if (!set) {
        set = new Set();
        listeners.set(type, set);
      }
      set.add(listener);
    },
    removeEventListener(type: string, listener: () => void) {
      listeners.get(type)?.delete(listener);
    },
    play() {
      audio.playCalls += 1;
      if (opts?.playReject !== undefined) {
        audio.paused = true;
        return Promise.reject(opts.playReject);
      }
      audio.paused = false;
      return Promise.resolve();
    },
    pause() {
      audio.pauseCalls += 1;
      const wasPlaying = !audio.paused;
      audio.paused = true;
      if (wasPlaying) {
        audio.emit("pause");
      }
    },
    load() {},
    emit(type: string) {
      for (const fn of [...(listeners.get(type) ?? [])]) {
        fn();
      }
    },
    listenerCount(type: string) {
      return listeners.get(type)?.size ?? 0;
    },
    setRawCurrentTime(next: number) {
      currentTimeVal = next;
    },
  };
  return audio;
}

describe("Song Timing live beat-pulse math & audition runner", () => {
  it("computes beat index & pulse aligned 1:1 with PlayAlongScreen including unsorted/invalid BPMs, negative beats & stops", () => {
    const bpms = [{ beat: 0, bpm: 120 }]; // 0.5s per beat

    const downbeat = computeSongBeatPulse(0, 0, 0, bpms, []);
    expect(downbeat.beatIndex).toBe(0);
    expect(downbeat.isDownbeat).toBe(true);
    expect(downbeat.pulse).toBeCloseTo(1, 5);

    const beat1Start = computeSongBeatPulse(0.5, 0, 0, bpms, []);
    expect(beat1Start.beatIndex).toBe(1);
    expect(beat1Start.isDownbeat).toBe(false);
    expect(beat1Start.pulse).toBeCloseTo(1, 5);

    const beat1Mid = computeSongBeatPulse(0.58, 0, 0, bpms, []);
    expect(beat1Mid.beatIndex).toBe(1);
    expect(beat1Mid.pulse).toBeCloseTo(0.25, 3);

    const beat1Decayed = computeSongBeatPulse(0.7, 0, 0, bpms, []);
    expect(beat1Decayed.beatIndex).toBe(1);
    expect(beat1Decayed.pulse).toBe(0);

    // Positive #OFFSET (+25 ms) shifts beats 25 ms earlier
    const offsetBeat1 = computeSongBeatPulse(0.475, 0.025, 0, bpms, []);
    expect(offsetBeat1.beatIndex).toBe(1);
    expect(offsetBeat1.pulse).toBeCloseTo(1, 5);

    // Global Bluetooth audioOffsetMs (+50 ms) delays beats 50 ms on audio clock
    const btBeat1 = computeSongBeatPulse(0.525, 0.025, 50, bpms, []);
    expect(btBeat1.beatIndex).toBe(1);
    expect(btBeat1.pulse).toBeCloseTo(1, 5);

    // Unsorted + invalid BPM segments match SmParser.normalizePositiveBpms
    const unsortedBpms = [
      { beat: 8, bpm: 240 },
      { beat: 4, bpm: -90 },
      { beat: Number.NaN, bpm: 180 },
      { beat: 0, bpm: 120 },
    ];
    expect(resolveBpmAtBeat(-1, unsortedBpms)).toBe(120);
    expect(resolveBpmAtBeat(2, unsortedBpms)).toBe(120);
    expect(resolveBpmAtBeat(10, unsortedBpms)).toBe(240);
    expect(resolveBpmAtBeat(5, [])).toBe(120);

    // Beat 8 at 120 BPM is t = 4.0s; beat 9 at 240 BPM is t = 4.25s
    const fastBeat9 = computeSongBeatPulse(4.25, 0, 0, unsortedBpms, []);
    expect(fastBeat9.beatIndex).toBe(1);
    expect(fastBeat9.pulse).toBeCloseTo(1, 5);

    // Negative beat (pre-beat-0 intro) wraps continuously
    const negBeat = computeSongBeatPulse(0, -0.5, 0, bpms, []); // beat = -1 => index 3
    expect(negBeat.beatIndex).toBe(3);
    expect(negBeat.pulse).toBeCloseTo(1, 5);

    // Stop at beat 2 for 0.5s delays beat 3 from 1.5s to 2.0s
    const stoppedBeat3 = computeSongBeatPulse(
      2.0,
      0,
      0,
      bpms,
      [{ beat: 2, durationSec: 0.5 }],
    );
    expect(stoppedBeat3.beatIndex).toBe(3);
    expect(stoppedBeat3.pulse).toBeCloseTo(1, 5);

    // Non-finite inputs fail closed
    expect(computeSongBeatPulse(Number.NaN, 0, 0, bpms, [])).toEqual({
      beatIndex: 0,
      isDownbeat: true,
      pulse: 0,
    });
    expect(computeSongBeatPulse(0.5, Number.NaN, 0, bpms, []).beatIndex).toBe(1);

    // Loop-end resolution covers explicit window, #SAMPLESTART-only, full-track, and short clips
    expect(resolveLoopEndSec({ startSec: 10, endSec: 25 }, 48)).toBe(25);
    expect(resolveLoopEndSec({ startSec: 12, endSec: null }, 48)).toBeCloseTo(47.85, 5);
    expect(resolveLoopEndSec({ startSec: 0, endSec: null }, 48)).toBeNull();
    expect(resolveLoopEndSec({ startSec: 47.2, endSec: null }, 48)).toBeNull();
  });

  it("responds immediately to live offset nudges and loops chorus without seek-thrashing", async () => {
    const audio = makeFakeTimingAudio({ duration: 48, readyState: 4 });
    let now = 1000;
    let nextFrameId = 1;
    const frames = new Map<number, () => void>();
    const cancelled: number[] = [];
    const states: PreviewPlaybackState[] = [];
    const pulses: Array<SongBeatPulse | null> = [];
    const errors: Array<string | null> = [];

    const runner = createSongTimingPreviewRunner({
      audioUrl: "blob:song-1",
      smText: "#BPMS:0.000=120.000;\n#SAMPLESTART:10.0;\n#SAMPLELENGTH:8.0;\n",
      durationSec: 48,
      initialSongOffsetSec: 0,
      initialGlobalAudioOffsetMs: 0,
      bpms: [{ beat: 0, bpm: 120 }],
      stops: [],
      createAudio: () => audio,
      nowMs: () => now,
      scheduleFrame: (cb) => {
        const id = nextFrameId++;
        frames.set(id, cb);
        return id;
      },
      cancelFrame: (id) => {
        cancelled.push(id);
        frames.delete(id);
      },
      onStateChange: (s) => states.push(s),
      onBeatPulse: (p) => pulses.push(p),
      onError: (e) => errors.push(e),
    });

    const runNextFrame = () => {
      const first = frames.entries().next().value as [number, () => void] | undefined;
      expect(first).toBeDefined();
      frames.delete(first![0]);
      first![1]();
    };

    const stepMs = (deltaMs: number) => {
      now += deltaMs;
      audio.setRawCurrentTime(Number((audio.currentTime + deltaMs / 1000).toFixed(6)));
      runNextFrame();
    };

    runner.toggle();
    await Promise.resolve();
    expect(states).toEqual(["loading", "playing"]);
    expect(audio.seekCalls).toEqual([10]);
    expect(audio.loop).toBe(false);
    expect(pulses.at(-1)?.beatIndex).toBe(0);
    expect(pulses.at(-1)?.pulse).toBeCloseTo(1, 5);

    // Live offset nudge (+50 ms) shifts beat pulse WITHOUT restarting audio
    const playCallsBeforeNudge = audio.playCalls;
    runner.setSongOffsetSec(0.05);
    for (let i = 0; i < 9; i += 1) {
      stepMs(50); // 10.00s -> 10.45s
    }
    expect(audio.playCalls).toBe(playCallsBeforeNudge);
    expect(pulses.at(-1)?.beatIndex).toBe(1);
    expect(pulses.at(-1)?.pulse).toBeCloseTo(1, 5);

    // Global Bluetooth offset update also shifts beat pulse live
    runner.setGlobalAudioOffsetMs(50);
    stepMs(50); // 10.50s - 0.05 (global) + 0.05 (song) = 10.50s => beat 21 (index 1)
    expect(pulses.at(-1)?.beatIndex).toBe(1);
    expect(pulses.at(-1)?.pulse).toBeCloseTo(1, 5);

    // Reaching endSec (18.0s) wraps back to startSec (10.0s) and stays playing
    now = 2000;
    audio.setRawCurrentTime(18.05);
    runNextFrame();
    expect(states).toEqual(["loading", "playing"]);
    expect(audio.seekCalls).toEqual([10, 10]);

    // Stop cancels pending frame, destroys audio listeners, and emits idle + null pulse
    runner.stop();
    expect(states).toEqual(["loading", "playing", "idle"]);
    expect(pulses.at(-1)).toBeNull();
    expect(frames.size).toBe(0);
    expect(cancelled.length).toBeGreaterThanOrEqual(1);
    expect(audio.listenerCount("playing")).toBe(0);
    expect(errors.every((e) => e === null)).toBe(true);
    runner.destroy();
  });

  it("blocks loop-seek thrashing while audio.seeking or inside cooldown when currentTime lags at endSec", async () => {
    const audio = makeFakeTimingAudio({
      duration: 48,
      readyState: 4,
      holdSeekingOnSeek: true,
    });
    let now = 1000;
    let nextFrameId = 1;
    const frames = new Map<number, () => void>();
    const runner = createSongTimingPreviewRunner({
      audioUrl: "blob:lagging-seek",
      smText: "#SAMPLESTART:10.0;\n#SAMPLELENGTH:8.0;\n",
      durationSec: 48,
      initialSongOffsetSec: 0,
      initialGlobalAudioOffsetMs: 0,
      bpms: [{ beat: 0, bpm: 120 }],
      stops: [],
      createAudio: () => audio,
      nowMs: () => now,
      scheduleFrame: (cb) => {
        const id = nextFrameId++;
        frames.set(id, cb);
        return id;
      },
      cancelFrame: (id) => {
        frames.delete(id);
      },
      onStateChange: () => {},
      onBeatPulse: () => {},
      onError: () => {},
    });

    const runNextFrame = () => {
      const first = frames.entries().next().value as [number, () => void] | undefined;
      expect(first).toBeDefined();
      frames.delete(first![0]);
      first![1]();
    };

    runner.toggle();
    // Initial seek set audio.seeking = true; settle it at startSec = 10
    audio.seeking = false;
    audio.setRawCurrentTime(10);
    await Promise.resolve();
    expect(audio.seekCalls).toEqual([10]);

    // Trigger loop wrap at 18.05s: holdSeekingOnSeek leaves currentTime stuck at 18.05 & audio.seeking = true!
    now = 2000;
    audio.setRawCurrentTime(18.05);
    runNextFrame();
    expect(audio.seekCalls).toEqual([10, 10]);
    expect(audio.seeking).toBe(true);
    expect(audio.currentTime).toBe(18.05);

    // Next frame while audio.seeking === true with currentTime still at 18.05 MUST NOT re-seek
    now = 2050;
    runNextFrame();
    expect(audio.seekCalls).toEqual([10, 10]);

    // Even if audio.seeking clears inside 300ms cooldown with lagging currentTime 18.05, MUST NOT re-seek
    audio.seeking = false;
    now = 2150;
    runNextFrame();
    expect(audio.seekCalls).toEqual([10, 10]);

    // Once cooldown expires AND currentTime is still past endSec (2400 - 2000 >= 300), recovery seek is allowed
    now = 2400;
    runNextFrame();
    expect(audio.seekCalls).toEqual([10, 10, 10]);
    runner.destroy();
  });

  it("handles #SAMPLESTART-only loops, duration=0/stale re-cues, sync loop-seek errors, and playback errors", async () => {
    // 1. #SAMPLESTART > 0 without #SAMPLELENGTH loops at duration - 0.15 instead of dying at EOF
    const startOnlyAudio = makeFakeTimingAudio({ duration: 40, readyState: 4 });
    let now = 1000;
    const startOnlyFrames: Array<() => void> = [];
    const startOnlyRunner = createSongTimingPreviewRunner({
      audioUrl: "blob:start-only",
      smText: "#SAMPLESTART:12.0;\n",
      durationSec: 40,
      initialSongOffsetSec: 0,
      initialGlobalAudioOffsetMs: 0,
      bpms: [{ beat: 0, bpm: 120 }],
      stops: [],
      createAudio: () => startOnlyAudio,
      nowMs: () => now,
      scheduleFrame: (cb) => {
        startOnlyFrames.push(cb);
        return startOnlyFrames.length;
      },
      cancelFrame: () => {},
      onStateChange: () => {},
      onBeatPulse: () => {},
      onError: () => {},
    });
    startOnlyRunner.toggle();
    await Promise.resolve();
    expect(startOnlyAudio.loop).toBe(false);
    expect(startOnlyAudio.seekCalls).toEqual([12]);
    now = 2000;
    startOnlyAudio.setRawCurrentTime(39.9);
    startOnlyFrames.shift()!();
    expect(startOnlyAudio.seekCalls).toEqual([12, 12]);
    startOnlyRunner.destroy();

    // 2. Sync error during loop-wrap seek leaves beatPulse null (no stale lit pulse) and stops rAF
    const loopErrAudio = makeFakeTimingAudio({
      duration: 48,
      readyState: 4,
      emitSyncErrorOnSeekAfter: 2,
    });
    const loopErrFrames: Array<() => void> = [];
    const loopErrPulses: Array<SongBeatPulse | null> = [];
    const loopErrMsgs: Array<string | null> = [];
    const loopErrRunner = createSongTimingPreviewRunner({
      audioUrl: "blob:loop-err",
      smText: "#SAMPLESTART:10.0;\n#SAMPLELENGTH:8.0;\n",
      durationSec: 48,
      initialSongOffsetSec: 0,
      initialGlobalAudioOffsetMs: 0,
      bpms: [{ beat: 0, bpm: 120 }],
      stops: [],
      createAudio: () => loopErrAudio,
      nowMs: () => 2000,
      scheduleFrame: (cb) => {
        loopErrFrames.push(cb);
        return loopErrFrames.length;
      },
      cancelFrame: () => {},
      onStateChange: () => {},
      onBeatPulse: (p) => loopErrPulses.push(p),
      onError: (e) => loopErrMsgs.push(e),
    });
    loopErrRunner.toggle();
    await Promise.resolve();
    loopErrAudio.setRawCurrentTime(18.05);
    const frameCountBeforeErr = loopErrFrames.length;
    loopErrFrames.shift()!();
    expect(loopErrPulses.at(-1)).toBeNull();
    expect(loopErrMsgs.at(-1)).toBe(SONG_TIMING_PREVIEW_ERROR);
    expect(loopErrFrames.length).toBe(frameCountBeforeErr - 1);
    loopErrRunner.destroy();

    // 3. Stale initialDurationSec > real short clip switches cleanly to native loop and re-cues to 0
    const staleAudio = makeFakeTimingAudio({ duration: 1.5, readyState: 0 });
    const staleRunner = createSongTimingPreviewRunner({
      audioUrl: "blob:stale-short",
      smText: "#SAMPLESTART:25.0;\n#SAMPLELENGTH:10.0;\n",
      durationSec: 60,
      initialSongOffsetSec: 0,
      initialGlobalAudioOffsetMs: 0,
      bpms: [{ beat: 0, bpm: 120 }],
      stops: [],
      createAudio: () => staleAudio,
      onStateChange: () => {},
      onBeatPulse: () => {},
      onError: () => {},
    });
    staleRunner.toggle();
    staleAudio.readyState = 4;
    staleAudio.emit("loadedmetadata");
    await Promise.resolve();
    expect(staleAudio.loop).toBe(true);
    expect(staleAudio.currentTime).toBe(0);
    staleRunner.destroy();

    // 4. Missing audioUrl, sync src error, sync initial seek error, AbortError, and NotAllowedError
    const missingErrors: Array<string | null> = [];
    const missingRunner = createSongTimingPreviewRunner({
      audioUrl: "",
      smText: "",
      durationSec: 40,
      initialSongOffsetSec: 0,
      initialGlobalAudioOffsetMs: 0,
      bpms: [{ beat: 0, bpm: 120 }],
      stops: [],
      onStateChange: () => {},
      onBeatPulse: () => {},
      onError: (e) => missingErrors.push(e),
    });
    missingRunner.toggle();
    expect(missingErrors).toEqual([SONG_TIMING_PREVIEW_ERROR]);
    missingRunner.destroy();

    const srcErrAudio = makeFakeTimingAudio({ emitSyncErrorOnSrc: true });
    const srcErrors: Array<string | null> = [];
    const srcRunner = createSongTimingPreviewRunner({
      audioUrl: "blob:bad",
      smText: "#SAMPLESTART:10.0;\n#SAMPLELENGTH:8.0;\n",
      durationSec: 48,
      initialSongOffsetSec: 0,
      initialGlobalAudioOffsetMs: 0,
      bpms: [{ beat: 0, bpm: 120 }],
      stops: [],
      createAudio: () => srcErrAudio,
      onStateChange: () => {},
      onBeatPulse: () => {},
      onError: (e) => srcErrors.push(e),
    });
    srcRunner.toggle();
    await Promise.resolve();
    expect(srcErrAudio.playCalls).toBe(0);
    expect(srcErrors.at(-1)).toBe(SONG_TIMING_PREVIEW_ERROR);
    expect(srcErrAudio.listenerCount("error")).toBe(0);
    srcRunner.destroy();

    const seekErrAudio = makeFakeTimingAudio({
      duration: 48,
      readyState: 4,
      emitSyncErrorOnSeek: true,
    });
    const seekErrors: Array<string | null> = [];
    const seekRunner = createSongTimingPreviewRunner({
      audioUrl: "blob:seek-bad",
      smText: "#SAMPLESTART:10.0;\n#SAMPLELENGTH:8.0;\n",
      durationSec: 48,
      initialSongOffsetSec: 0,
      initialGlobalAudioOffsetMs: 0,
      bpms: [{ beat: 0, bpm: 120 }],
      stops: [],
      createAudio: () => seekErrAudio,
      onStateChange: () => {},
      onBeatPulse: () => {},
      onError: (e) => seekErrors.push(e),
    });
    seekRunner.toggle();
    await Promise.resolve();
    expect(seekErrAudio.playCalls).toBe(0);
    expect(seekErrors.at(-1)).toBe(SONG_TIMING_PREVIEW_ERROR);
    seekRunner.destroy();

    const abortAudio = makeFakeTimingAudio({
      playReject: Object.assign(new Error("aborted"), { name: "AbortError" }),
    });
    const abortErrors: Array<string | null> = [];
    const abortRunner = createSongTimingPreviewRunner({
      audioUrl: "blob:abort",
      smText: "",
      durationSec: 1.5,
      initialSongOffsetSec: 0,
      initialGlobalAudioOffsetMs: 0,
      bpms: [{ beat: 0, bpm: 120 }],
      stops: [],
      createAudio: () => abortAudio,
      onStateChange: () => {},
      onBeatPulse: () => {},
      onError: (e) => abortErrors.push(e),
    });
    abortRunner.toggle();
    await Promise.resolve();
    await Promise.resolve();
    expect(abortAudio.loop).toBe(true);
    expect(abortErrors.every((e) => e === null)).toBe(true);
    abortRunner.destroy();

    const deniedAudio = makeFakeTimingAudio({
      playReject: Object.assign(new Error("denied"), { name: "NotAllowedError" }),
    });
    const deniedErrors: Array<string | null> = [];
    const deniedRunner = createSongTimingPreviewRunner({
      audioUrl: "blob:denied",
      smText: "",
      durationSec: 48,
      initialSongOffsetSec: 0,
      initialGlobalAudioOffsetMs: 0,
      bpms: [{ beat: 0, bpm: 120 }],
      stops: [],
      createAudio: () => deniedAudio,
      onStateChange: () => {},
      onBeatPulse: () => {},
      onError: (e) => deniedErrors.push(e),
    });
    deniedRunner.toggle();
    await Promise.resolve();
    await Promise.resolve();
    expect(deniedErrors.at(-1)).toBe(SONG_TIMING_PREVIEW_ERROR);
    deniedRunner.destroy();
  });

  it("renders SongTimingPanelView states with WCAG 2.5.3 Label-in-Name, reduced-motion, and clean disabled/collapsed guards", () => {
    const baseProps = {
      open: true,
      panelId: "timing-panel-1",
      effectiveOffsetMs: 25,
      offsetDeltaMs: 0,
      minDeltaMs: -200,
      maxDeltaMs: 200,
      disabled: false,
      previewDisabled: false,
      canPreview: true,
      beatPulse: { beatIndex: 0 as const, isDownbeat: true, pulse: 0.9 },
      previewError: null,
      onToggleOpen: () => {},
      onTogglePreview: () => {},
      onStepDelta: () => {},
      onResetDelta: () => {},
    };

    const closedHtml = renderToStaticMarkup(
      createElement(SongTimingPanelView, { ...baseProps, open: false, previewState: "idle" }),
    );
    expect(closedHtml).toContain('aria-expanded="false"');
    expect(closedHtml).not.toContain("aria-controls=");
    expect(closedHtml).not.toContain("timing-panel-1");

    const idleHtml = renderToStaticMarkup(
      createElement(SongTimingPanelView, { ...baseProps, previewState: "idle" }),
    );
    expect(idleHtml).toContain('aria-expanded="true"');
    expect(idleHtml).toContain('aria-controls="timing-panel-1"');
    expect(idleHtml).toContain('aria-label="Listen to song timing"');
    expect(idleHtml).toContain("min-w-[118px]");
    expect(idleHtml).toContain(">Listen<");
    expect(idleHtml).not.toContain("aria-busy=");

    const previewDisabledHtml = renderToStaticMarkup(
      createElement(SongTimingPanelView, {
        ...baseProps,
        previewDisabled: true,
        previewState: "idle",
      }),
    );
    const listenBtn = previewDisabledHtml.match(
      /<button\b[^>]*aria-label="Listen to song timing"[^>]*>/,
    )?.[0];
    expect(listenBtn).toContain('disabled=""');

    const noAudioHtml = renderToStaticMarkup(
      createElement(SongTimingPanelView, {
        ...baseProps,
        canPreview: false,
        previewState: "idle",
      }),
    );
    expect(noAudioHtml).not.toContain("Listen to song timing");
    expect(noAudioHtml).toContain("−5 ms");

    const loadingHtml = renderToStaticMarkup(
      createElement(SongTimingPanelView, { ...baseProps, previewState: "loading" }),
    );
    expect(loadingHtml).toContain('aria-busy="true"');
    expect(loadingHtml).toContain('aria-label="Loading… song timing"');
    expect(loadingHtml).toContain("bg-[#1E293B]");
    expect(loadingHtml).toContain(">Loading…<");

    const playingHtml = renderToStaticMarkup(
      createElement(SongTimingPanelView, { ...baseProps, previewState: "playing" }),
    );
    expect(playingHtml).toContain('aria-label="Stop song timing"');
    expect(playingHtml).toContain(">Stop<");
    expect(playingHtml).toContain("background-color:#38BDF8");
    expect(playingHtml).toContain("transform:scale(1.405)");

    const reducedMotionHtml = renderToStaticMarkup(
      createElement(SongTimingPanelView, {
        ...baseProps,
        previewState: "playing",
        reducedMotion: true,
      }),
    );
    expect(reducedMotionHtml).toContain("background-color:#38BDF8");
    expect(reducedMotionHtml).not.toContain("scale(1.405)");
    expect(reducedMotionHtml).toContain("box-shadow:none");

    const errorHtml = renderToStaticMarkup(
      createElement(SongTimingPanelView, {
        ...baseProps,
        previewState: "idle",
        previewError: SONG_TIMING_PREVIEW_ERROR,
      }),
    );
    expect(errorHtml).toContain(
      "Preview isn&#x27;t available right now. You can still adjust timing manually.",
    );
  });
});
