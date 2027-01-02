import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { SongSamplePreviewButton } from "../src/components/SongSamplePreviewButton";
import {
  buildPrepDifficultyOptions,
  computeSamplePreviewProgress,
  createSongSamplePreviewRunner,
  pickInitialPrepDifficulty,
  readSmSampleWindow,
  SONG_PREP_PREVIEW_ERROR,
} from "../src/hooks/useSongSamplePreview";
import {
  LibraryScreen,
  nextLibrarySort,
  sortLibrarySongs,
} from "../src/screens/LibraryScreen";
import type {
  PreviewAudioLike,
  PreviewPlaybackState,
} from "../src/services/previewAudio";
import { SAMPLE_SONGS } from "./_smokeFixtures";
import type { LibrarySong } from "../src/types/song";

function makeFakePreviewAudio(
  opts: {
    playImpl?: () => Promise<void>;
    syncErrorOnSrc?: boolean;
  } = {},
) {
  const listeners = new Map<string, Set<() => void>>();
  let srcVal = "";
  let paused = true;
  let currentTime = 0;
  let duration = Number.NaN;
  let readyState = 0;
  let loadCalls = 0;
  let pauseCalls = 0;
  const attrs = new Map<string, string>();

  const emit = (type: string) => {
    for (const fn of Array.from(listeners.get(type) ?? [])) {
      fn();
    }
  };

  const audio: PreviewAudioLike = {
    get src() {
      return srcVal;
    },
    set src(v: string) {
      srcVal = v;
      if (opts.syncErrorOnSrc) {
        emit("error");
      }
    },
    preload: "",
    get paused() {
      return paused;
    },
    get readyState() {
      return readyState;
    },
    get currentTime() {
      return currentTime;
    },
    set currentTime(v: number) {
      currentTime = v;
    },
    get duration() {
      return duration;
    },
    get seekable() {
      const end = Number.isFinite(duration) && duration > 0 ? duration : 0;
      return {
        length: readyState >= 1 && end > 0 ? 1 : 0,
        start: () => 0,
        end: () => end,
      };
    },
    setAttribute(name: string, value: string) {
      attrs.set(name, value);
    },
    removeAttribute(name: string) {
      attrs.delete(name);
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
      paused = false;
      if (opts.playImpl) {
        return opts.playImpl().catch((err) => {
          paused = true;
          throw err;
        });
      }
      return Promise.resolve();
    },
    pause() {
      pauseCalls += 1;
      const wasPlaying = !paused;
      paused = true;
      if (wasPlaying) {
        emit("pause");
      }
    },
    load() {
      loadCalls += 1;
    },
  };

  return {
    audio,
    emit,
    setMeta(nextDur: number, nextReady = 4) {
      duration = nextDur;
      readyState = nextReady;
    },
    setCurrentTime(sec: number) {
      currentTime = sec;
    },
    stats: () => ({
      src: srcVal,
      paused,
      currentTime,
      duration,
      loadCalls,
      pauseCalls,
      listenerCount: Array.from(listeners.values()).reduce(
        (sum, set) => sum + set.size,
        0,
      ),
    }),
  };
}

const flushMicrotasks = () => new Promise<void>((r) => queueMicrotask(r));

describe("SongPrepSheet chorus sample preview helpers & runtime runner", () => {
  it("parses #SAMPLESTART and #SAMPLELENGTH strictly with comment stripping and boundary clamping", () => {
    const sm = [
      "// #SAMPLESTART:99;",
      "#TITLE:Test;",
      "#SAMPLESTART:26.693;",
      "#SAMPLELENGTH:17.777;",
    ].join("\n");
    expect(readSmSampleWindow(sm, 60)).toEqual({
      startSec: 26.693,
      endSec: 44.47,
    });

    // End clamps to song duration when sample length exceeds remaining tail
    expect(readSmSampleWindow(sm, 35)).toEqual({
      startSec: 26.693,
      endSec: 35,
    });

    // Exact duration - 2 boundary and past-end start fall back to 0
    expect(readSmSampleWindow("#SAMPLESTART:46;#SAMPLELENGTH:12;", 48)).toEqual({
      startSec: 0,
      endSec: 12,
    });
    expect(readSmSampleWindow("#SAMPLESTART:45.9;#SAMPLELENGTH:12;", 48)).toEqual({
      startSec: 45.9,
      endSec: 48,
    });

    // Ultra-short songs (<2s) fall back to start 0 cleanly
    expect(readSmSampleWindow("#SAMPLESTART:0.5;#SAMPLELENGTH:3;", 1.5)).toEqual({
      startSec: 0,
      endSec: 1.5,
    });
    expect(readSmSampleWindow("#SAMPLESTART:0.5;#SAMPLELENGTH:3;", 0.8)).toEqual({
      startSec: 0,
      endSec: null,
    });

    // Strict numeric validation: rejects trailing garbage, commas, Infinity, NaN, <3s, and normalizes -0
    expect(readSmSampleWindow("#SAMPLESTART:12abc;#SAMPLELENGTH:2.999;", 48)).toEqual({
      startSec: 0,
      endSec: null,
    });
    expect(readSmSampleWindow("#SAMPLESTART:1,000;#SAMPLELENGTH:3.0;", 48)).toEqual({
      startSec: 0,
      endSec: 3,
    });
    expect(readSmSampleWindow("#SAMPLESTART:Infinity;#SAMPLELENGTH:NaN;", 48)).toEqual({
      startSec: 0,
      endSec: null,
    });
    expect(readSmSampleWindow("#SAMPLESTART:1e1;#SAMPLELENGTH:1.5e1;", 60)).toEqual({
      startSec: 10,
      endSec: 25,
    });
    const negZero = readSmSampleWindow("#SAMPLESTART:-0;#SAMPLELENGTH:10;", 48);
    expect(Object.is(negZero.startSec, 0)).toBe(true);
    expect(negZero.endSec).toBe(10);
    expect(readSmSampleWindow("", 0)).toEqual({ startSec: 0, endSec: null });
  });

  it("computes clamped sample preview progress across start, mid, end, and invalid inputs", () => {
    const win = { startSec: 20, endSec: 40 };
    expect(computeSamplePreviewProgress(20, win, 60)).toBe(0);
    expect(computeSamplePreviewProgress(30, win, 60)).toBeCloseTo(0.5, 6);
    expect(computeSamplePreviewProgress(45, win, 60)).toBe(1);
    expect(computeSamplePreviewProgress(10, win, 60)).toBe(0);
    expect(computeSamplePreviewProgress(Number.NaN, win, 60)).toBe(0);
    expect(
      computeSamplePreviewProgress(35, { startSec: 10, endSec: null }, 60),
    ).toBeCloseTo(0.5, 6);
    expect(
      computeSamplePreviewProgress(10, { startSec: 10, endSec: null }, 0),
    ).toBe(0);
  });

  it("runs chorus preview lifecycle: cues #SAMPLESTART, reports live progress, stops at endSec, and tears down cleanly", async () => {
    const fake = makeFakePreviewAudio();
    const states: PreviewPlaybackState[] = [];
    const progresses: number[] = [];
    const errors: Array<string | null> = [];
    const configureSession = vi.fn();

    const runner = createSongSamplePreviewRunner({
      audioUrl: "./samples/demo.mp3",
      smText: "#SAMPLESTART:20;#SAMPLELENGTH:10;",
      initialDurationSec: 60,
      createAudio: () => fake.audio,
      configureSession,
      onStateChange: (s) => states.push(s),
      onProgressChange: (p) => progresses.push(p),
      onError: (e) => errors.push(e),
    });

    runner.toggle();
    expect(configureSession).toHaveBeenCalledTimes(1);
    expect(states).toEqual(["loading"]);

    // Metadata arrives -> flushes pending seek to 20s and enters playing
    fake.setMeta(60, 4);
    fake.emit("loadedmetadata");
    await flushMicrotasks();
    expect(fake.stats().currentTime).toBe(20);
    expect(states).toEqual(["loading", "playing"]);

    // Mid-chorus timeupdate advances progress cleanly to 0.5
    fake.setCurrentTime(25);
    fake.emit("timeupdate");
    expect(progresses.at(-1)).toBeCloseTo(0.5, 5);

    // Reaching endSec (30s) stops immediately, emits idle ONCE (no duplicate re-entrancy), and destroys audio
    fake.setCurrentTime(30.1);
    fake.emit("timeupdate");
    expect(states).toEqual(["loading", "playing", "idle"]);
    expect(progresses.at(-1)).toBe(0);
    expect(fake.stats().paused).toBe(true);
    await flushMicrotasks();
    expect(fake.stats().listenerCount).toBe(0);
    expect(fake.stats().src).toBe("");
    expect(errors.every((e) => e === null)).toBe(true);

    // Mid-playback duration refinement updates endSec without re-seeking, and stop()/destroy() cleanly halt
    const fakeMid = makeFakePreviewAudio();
    const midStates: PreviewPlaybackState[] = [];
    const midRunner = createSongSamplePreviewRunner({
      audioUrl: "./samples/mid.mp3",
      smText: "#SAMPLESTART:10;#SAMPLELENGTH:15;",
      initialDurationSec: 40,
      createAudio: () => fakeMid.audio,
      configureSession: () => {},
      onStateChange: (s) => midStates.push(s),
      onProgressChange: () => {},
      onError: () => {},
    });
    midRunner.toggle();
    fakeMid.setMeta(40, 4);
    fakeMid.emit("loadedmetadata");
    await flushMicrotasks();
    expect(fakeMid.stats().currentTime).toBe(10);
    // Mid-playback durationchange shrinks duration to 20s -> must NOT jump currentTime back to 10s
    fakeMid.setCurrentTime(14);
    fakeMid.setMeta(20, 4);
    fakeMid.emit("durationchange");
    expect(fakeMid.stats().currentTime).toBe(14);
    midRunner.stop();
    expect(midStates).toEqual(["loading", "playing", "idle"]);
    expect(fakeMid.stats().listenerCount).toBe(0);
    midRunner.destroy();
    midRunner.toggle(); // no-op after destroy
    expect(midStates).toEqual(["loading", "playing", "idle"]);
  });

  it("refines window on loadedmetadata when initialDurationSec === 0 or stale > real duration", async () => {
    // Case A: durationSec === 0 with #SAMPLESTART:47.5;#SAMPLELENGTH:12; and real 48s audio -> cues 0 and stops at 12s
    const fakeZero = makeFakePreviewAudio();
    const statesZero: PreviewPlaybackState[] = [];
    const progZero: number[] = [];
    const runnerZero = createSongSamplePreviewRunner({
      audioUrl: "./samples/zero.mp3",
      smText: "#SAMPLESTART:47.5;#SAMPLELENGTH:12;",
      initialDurationSec: 0,
      createAudio: () => fakeZero.audio,
      configureSession: () => {},
      onStateChange: (s) => statesZero.push(s),
      onProgressChange: (p) => progZero.push(p),
      onError: () => {},
    });

    runnerZero.toggle();
    fakeZero.setMeta(48, 4);
    fakeZero.emit("loadedmetadata");
    await flushMicrotasks();
    expect(statesZero.at(-1)).toBe("playing");

    fakeZero.setCurrentTime(6);
    fakeZero.emit("timeupdate");
    expect(progZero.at(-1)).toBeCloseTo(0.5, 5);

    fakeZero.setCurrentTime(12.2);
    fakeZero.emit("timeupdate");
    expect(statesZero.at(-1)).toBe("idle");
    await flushMicrotasks();
    expect(fakeZero.stats().listenerCount).toBe(0);

    // Case B: stale initialDurationSec = 60 > real 40s with #SAMPLESTART:45;#SAMPLELENGTH:15; -> re-cues back to 0 (NOT EOF!)
    const fakeStale = makeFakePreviewAudio();
    const statesStale: PreviewPlaybackState[] = [];
    const runnerStale = createSongSamplePreviewRunner({
      audioUrl: "./samples/stale.mp3",
      smText: "#SAMPLESTART:45;#SAMPLELENGTH:15;",
      initialDurationSec: 60,
      createAudio: () => fakeStale.audio,
      configureSession: () => {},
      onStateChange: (s) => statesStale.push(s),
      onProgressChange: () => {},
      onError: () => {},
    });

    runnerStale.toggle();
    fakeStale.setMeta(40, 4);
    fakeStale.emit("loadedmetadata");
    await flushMicrotasks();
    expect(fakeStale.stats().currentTime).toBe(0);
    expect(statesStale.at(-1)).toBe("playing");
    runnerStale.destroy();
  });

  it("handles rapid toggle cancel, AbortError silence, format-error mapping, sync error, and stop/destroy", async () => {
    // Rapid toggle while loading destroys cleanly without error
    let rejectPlay!: (err: Error) => void;
    const fakeCancel = makeFakePreviewAudio({
      playImpl: () =>
        new Promise<void>((_res, rej) => {
          rejectPlay = rej;
        }),
    });
    const cancelErrors: Array<string | null> = [];
    const cancelStates: PreviewPlaybackState[] = [];
    const rCancel = createSongSamplePreviewRunner({
      audioUrl: "./samples/a.mp3",
      smText: "",
      initialDurationSec: 30,
      createAudio: () => fakeCancel.audio,
      configureSession: () => {},
      onStateChange: (s) => cancelStates.push(s),
      onProgressChange: () => {},
      onError: (e) => cancelErrors.push(e),
    });
    rCancel.toggle();
    expect(cancelStates).toEqual(["loading"]);
    rCancel.toggle(); // second tap stops synchronously
    expect(cancelStates).toEqual(["loading", "idle"]);
    expect(fakeCancel.stats().listenerCount).toBe(0);
    const abortErr = new Error("Aborted");
    abortErr.name = "AbortError";
    rejectPlay(abortErr);
    await flushMicrotasks();
    expect(cancelErrors.every((e) => e === null)).toBe(true);

    // Media error maps PREVIEW_FORMAT_ERROR -> SONG_PREP_PREVIEW_ERROR cleanly even with deferred teardown
    const fakeErr = makeFakePreviewAudio();
    const mappedErrors: Array<string | null> = [];
    const rErr = createSongSamplePreviewRunner({
      audioUrl: "./samples/bad.flac",
      smText: "",
      initialDurationSec: 30,
      createAudio: () => fakeErr.audio,
      configureSession: () => {},
      onStateChange: () => {},
      onProgressChange: () => {},
      onError: (e) => mappedErrors.push(e),
    });
    rErr.toggle();
    fakeErr.emit("error");
    expect(mappedErrors.at(-1)).toBe(SONG_PREP_PREVIEW_ERROR);
    await flushMicrotasks();
    expect(fakeErr.stats().listenerCount).toBe(0);

    // Synchronous error during src assignment never leaves a dead activeCtrl and allows clean retry
    let syncAttempt = 0;
    const fakeSyncFirst = makeFakePreviewAudio({ syncErrorOnSrc: true });
    const fakeSyncRetry = makeFakePreviewAudio();
    const syncErrors: Array<string | null> = [];
    const syncStates: PreviewPlaybackState[] = [];
    const rSync = createSongSamplePreviewRunner({
      audioUrl: "./samples/sync.mp3",
      smText: "",
      initialDurationSec: 30,
      createAudio: () => (++syncAttempt === 1 ? fakeSyncFirst.audio : fakeSyncRetry.audio),
      configureSession: () => {},
      onStateChange: (s) => syncStates.push(s),
      onProgressChange: () => {},
      onError: (e) => syncErrors.push(e),
    });
    rSync.toggle();
    expect(syncErrors.at(-1)).toBe(SONG_PREP_PREVIEW_ERROR);
    await flushMicrotasks();
    expect(fakeSyncFirst.stats().listenerCount).toBe(0);
    // Retrying after sync error creates a fresh healthy preview session
    rSync.toggle();
    expect(syncStates.at(-1)).toBe("loading");
    fakeSyncRetry.setMeta(30, 4);
    fakeSyncRetry.emit("loadedmetadata");
    await flushMicrotasks();
    expect(syncStates.at(-1)).toBe("playing");
    rSync.destroy();

    // Non-format play() rejection (e.g., NotAllowedError) also maps to SongPrepSheet-accurate copy
    const fakeDenied = makeFakePreviewAudio({
      playImpl: () => Promise.reject(Object.assign(new Error("denied"), { name: "NotAllowedError" })),
    });
    const deniedErrors: Array<string | null> = [];
    const rDenied = createSongSamplePreviewRunner({
      audioUrl: "./samples/denied.mp3",
      smText: "",
      initialDurationSec: 30,
      createAudio: () => fakeDenied.audio,
      configureSession: () => {},
      onStateChange: () => {},
      onProgressChange: () => {},
      onError: (e) => deniedErrors.push(e),
    });
    rDenied.toggle();
    await flushMicrotasks();
    await flushMicrotasks();
    expect(deniedErrors.at(-1)).toBe(SONG_PREP_PREVIEW_ERROR);
    rDenied.destroy();

    // Synchronous error during initial seek() aborts before toggle() so error is NOT wiped
    const fakeSeekErr = makeFakePreviewAudio();
    let seekTriggeredErr = false;
    fakeSeekErr.setMeta(48, 4);
    const origSeekProp = Object.getOwnPropertyDescriptor(fakeSeekErr.audio, "currentTime");
    Object.defineProperty(fakeSeekErr.audio, "currentTime", {
      configurable: true,
      get: () => origSeekProp?.get?.call(fakeSeekErr.audio) ?? 0,
      set: (v: number) => {
        if (!seekTriggeredErr && v > 0) {
          seekTriggeredErr = true;
          fakeSeekErr.emit("error");
          return;
        }
        origSeekProp?.set?.call(fakeSeekErr.audio, v);
      },
    });
    const seekErrors: Array<string | null> = [];
    const rSeekErr = createSongSamplePreviewRunner({
      audioUrl: "./samples/seekerr.mp3",
      smText: "#SAMPLESTART:12;#SAMPLELENGTH:10;",
      initialDurationSec: 48,
      createAudio: () => fakeSeekErr.audio,
      configureSession: () => {},
      onStateChange: () => {},
      onProgressChange: () => {},
      onError: (e) => seekErrors.push(e),
    });
    rSeekErr.toggle();
    await flushMicrotasks();
    expect(seekTriggeredErr).toBe(true);
    expect(seekErrors.at(-1)).toBe(SONG_PREP_PREVIEW_ERROR);
    expect(fakeSeekErr.stats().paused).toBe(true);
    rSeekErr.destroy();
  });

  it("builds prep difficulty options, renders SongSamplePreviewButton states, and sorts LibraryScreen cleanly", () => {
    const opts = buildPrepDifficultyOptions(SAMPLE_SONGS[1]);
    expect(opts.map((o) => o.difficulty)).toEqual(["Easy", "Hard"]);
    expect(pickInitialPrepDifficulty(opts, "Easy")).toBe("Easy");
    expect(pickInitialPrepDifficulty(opts, "Challenge")).toBe("Hard");
    expect(
      pickInitialPrepDifficulty([{ difficulty: "Medium", meter: 5, noteCount: 10 }]),
    ).toBe("Medium");
    expect(buildPrepDifficultyOptions({ smText: "", difficulties: [] })).toEqual([
      { difficulty: "Hard", meter: 1, noteCount: null },
    ]);

    const idleHtml = renderToStaticMarkup(
      createElement(SongSamplePreviewButton, {
        audioUrl: "./samples/demo.mp3",
        previewState: "idle",
        previewProgress: 0,
        onToggle: () => {},
      }),
    );
    expect(idleHtml).toContain('aria-label="Preview song"');
    expect(idleHtml).toContain("min-w-[118px]");
    expect(idleHtml).toContain("min-h-[44px]");
    expect(idleHtml).toContain(">Preview<");
    expect(idleHtml).not.toContain("aria-busy=");

    const loadingHtml = renderToStaticMarkup(
      createElement(SongSamplePreviewButton, {
        audioUrl: "./samples/demo.mp3",
        previewState: "loading",
        previewProgress: 0,
        onToggle: () => {},
      }),
    );
    expect(loadingHtml).toContain('aria-busy="true"');
    expect(loadingHtml).toContain('aria-label="Loading… song preview"');
    expect(loadingHtml).toContain(">Loading…<");

    const playingHtml = renderToStaticMarkup(
      createElement(SongSamplePreviewButton, {
        audioUrl: "./samples/demo.mp3",
        previewState: "playing",
        previewProgress: 0.42,
        onToggle: () => {},
      }),
    );
    expect(playingHtml).toContain('aria-label="Stop song preview"');
    expect(playingHtml).toContain(">Stop<");
    expect(playingHtml).toContain("scaleX(0.42)");

    const disabledHtml = renderToStaticMarkup(
      createElement(SongSamplePreviewButton, {
        audioUrl: "",
        previewState: "idle",
        previewProgress: 0,
        onToggle: () => {},
      }),
    );
    expect(disabledHtml).toContain('disabled=""');
    expect(disabledHtml).toContain("disabled:cursor-not-allowed");

    // Library sorting & edge BPM handling
    expect(nextLibrarySort("recent")).toBe("title");
    expect(nextLibrarySort("title")).toBe("bpm");
    expect(nextLibrarySort("bpm")).toBe("recent");

    const makeSong = (id: string, title: string, bpm: number): LibrarySong => ({
      ...SAMPLE_SONGS[0],
      id,
      title,
      bpm,
    });
    const list = [
      makeSong("1", "Zeta Groove", 120),
      makeSong("2", "alpha pulse", 175),
      makeSong("3", "Beta Wave", 175),
      makeSong("4", "Zero BPM", 0),
      makeSong("5", "Neg BPM", -10),
      makeSong("6", "Inf BPM", Number.POSITIVE_INFINITY),
      makeSong("7", "NaN BPM", Number.NaN),
    ];
    const snapshotIds = list.map((s) => s.id);
    expect(sortLibrarySongs(list, "recent").map((s) => s.id)).toEqual(snapshotIds);
    expect(sortLibrarySongs(list, "title").map((s) => s.title)).toEqual([
      "alpha pulse",
      "Beta Wave",
      "Inf BPM",
      "NaN BPM",
      "Neg BPM",
      "Zero BPM",
      "Zeta Groove",
    ]);
    expect(sortLibrarySongs(list, "bpm").map((s) => s.title)).toEqual([
      "alpha pulse",
      "Beta Wave",
      "Zeta Groove",
      "Inf BPM",
      "NaN BPM",
      "Neg BPM",
      "Zero BPM",
    ]);
    expect(list.map((s) => s.id)).toEqual(snapshotIds);

    // 3 songs -> no search, no sort
    const threeHtml = renderToStaticMarkup(
      createElement(LibraryScreen, {
        songs: list.slice(0, 3),
        personalBests: {},
        loading: false,
        onPlaySong: () => {},
        onEditSong: () => {},
        onGoToGenerate: () => {},
      }),
    );
    expect(threeHtml).not.toContain('aria-label="Sort: Recent"');
    expect(threeHtml).not.toContain('aria-label="Search songs"');

    // 4+ songs -> Search + >=44px zero-jitter Sort button + live status announcer
    const fourHtml = renderToStaticMarkup(
      createElement(LibraryScreen, {
        songs: list.slice(0, 4),
        personalBests: {},
        loading: false,
        onPlaySong: () => {},
        onEditSong: () => {},
        onGoToGenerate: () => {},
      }),
    );
    expect(fourHtml).toContain('aria-label="Search songs"');
    expect(fourHtml).toContain('placeholder="Search songs"');
    expect(fourHtml).toContain("pr-3");
    const sortBtn = fourHtml.match(
      /<button\b[^>]*aria-label="Sort: Recent"[^>]*>(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(sortBtn, "Missing LibraryScreen Sort button").not.toBeNull();
    expect(sortBtn![0]).toContain("min-h-[44px]");
    expect(sortBtn![0]).toContain("min-w-[92px]");
    expect(sortBtn![0]).toContain("focus-visible:ring-2");
    expect(sortBtn![0]).toContain(">Recent<");
    expect(fourHtml).toMatch(/<span\b[^>]*role="status"[^>]*aria-live="polite"[^>]*class="sr-only"/);
  });
});
