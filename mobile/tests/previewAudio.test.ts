import { describe, expect, it, vi } from "vitest";
import {
  PREVIEW_FORMAT_ERROR,
  clampPreviewTime,
  createPreviewAudioController,
  resolvePreviewAudioErrorMessage,
  stepPreviewTime,
  type PreviewAudioLike,
  type PreviewPlaybackState,
  type PreviewSeekableLike,
} from "../src/services/previewAudio";

const ALL_EVENTS = [
  "loadedmetadata",
  "durationchange",
  "loadeddata",
  "canplay",
  "seeked",
  "timeupdate",
  "waiting",
  "playing",
  "pause",
  "ended",
  "error",
] as const;

function makeSeekable(ranges: Array<[number, number]>): PreviewSeekableLike {
  return {
    length: ranges.length,
    start: (i) => ranges[i]?.[0] ?? 0,
    end: (i) => ranges[i]?.[1] ?? 0,
  };
}

class FakePreviewAudio implements PreviewAudioLike {
  preload = "";
  paused = true;
  seeking = false;
  readyState = 0;
  duration = Number.NaN;
  seekable: PreviewSeekableLike = makeSeekable([]);
  private _currentTime = 0;
  private _src = "";
  readonly ops: string[] = [];
  readonly listeners = new Map<string, Set<() => void>>();
  playImpl: () => Promise<void> | void = () => {
    this.paused = false;
    return Promise.resolve();
  };

  get src(): string {
    return this._src;
  }

  set src(val: string) {
    this._src = val;
    this.ops.push(`set-src:${val}`);
  }

  get currentTime(): number {
    return this._currentTime;
  }

  set currentTime(val: number) {
    if (this.readyState < 1) {
      throw new DOMException("No metadata yet", "InvalidStateError");
    }
    this._currentTime = val;
    this.ops.push(`seek:${val}`);
  }

  setAttribute(name: string, value: string): void {
    this.ops.push(`attr:${name}=${value}`);
  }

  removeAttribute(name: string): void {
    if (name === "src") this._src = "";
    this.ops.push(`remove:${name}`);
  }

  addEventListener(type: string, listener: () => void): void {
    let set = this.listeners.get(type);
    if (!set) {
      set = new Set();
      this.listeners.set(type, set);
    }
    set.add(listener);
    this.ops.push(`on:${type}`);
  }

  removeEventListener(type: string, listener: () => void): void {
    const set = this.listeners.get(type);
    set?.delete(listener);
    if (set && set.size === 0) {
      this.listeners.delete(type);
    }
    this.ops.push(`off:${type}`);
  }

  emit(type: string): void {
    for (const fn of [...(this.listeners.get(type) ?? [])]) {
      fn();
    }
  }

  play(): Promise<void> | void {
    this.ops.push("play");
    return this.playImpl();
  }

  pause(): void {
    this.paused = true;
    this.ops.push("pause");
    this.emit("pause");
  }

  load(): void {
    this.ops.push("load");
  }
}

describe("previewAudio controller", () => {
  it("attaches ALL 11 listeners and playsinline before src, and removes ALL listeners before teardown reset", () => {
    const audio = new FakePreviewAudio();
    const states: PreviewPlaybackState[] = [];
    const errors: Array<string | null> = [];

    const ctrl = createPreviewAudioController(audio, "blob:song-1", {
      initialDurationSec: 120,
      configureSession: () => {},
      onStateChange: (s) => states.push(s),
      onTimeChange: () => {},
      onDurationChange: () => {},
      onError: (e) => errors.push(e),
    });

    const srcIdx = audio.ops.indexOf("set-src:blob:song-1");
    expect(srcIdx).toBeGreaterThan(0);
    expect(audio.ops.indexOf("attr:playsinline=true")).toBeLessThan(srcIdx);
    for (const ev of ALL_EVENTS) {
      const idx = audio.ops.indexOf(`on:${ev}`);
      expect(idx, `Listener ${ev} must attach before src`).toBeGreaterThan(-1);
      expect(idx, `Listener ${ev} must attach before src`).toBeLessThan(srcIdx);
    }
    expect(audio.preload).toBe("auto");

    audio.ops.length = 0;
    ctrl.destroy();
    const pauseIdx = audio.ops.indexOf("pause");
    const removeIdx = audio.ops.indexOf("remove:src");
    const loadIdx = audio.ops.indexOf("load");
    expect(audio.listeners.size).toBe(0);
    for (const ev of ALL_EVENTS) {
      const offIdx = audio.ops.indexOf(`off:${ev}`);
      expect(offIdx, `Listener ${ev} must detach before pause`).toBeGreaterThan(-1);
      expect(offIdx, `Listener ${ev} must detach before pause`).toBeLessThan(pauseIdx);
      expect(offIdx, `Listener ${ev} must detach before remove:src`).toBeLessThan(removeIdx);
    }
    expect(removeIdx).toBeLessThan(loadIdx);
    expect(states).toEqual([]);
    expect(errors).toEqual([]);
  });

  it("defers seeks when readyState=0 or iOS seekable is empty, and flushes once seekable covers target", async () => {
    const audio = new FakePreviewAudio();
    const times: number[] = [];

    const ctrl = createPreviewAudioController(audio, "blob:song-2", {
      initialDurationSec: 95,
      configureSession: () => {},
      onStateChange: () => {},
      onTimeChange: (t) => times.push(t),
      onDurationChange: () => {},
      onError: () => {},
    });

    // Rapid double-tap +10s before metadata: never throws, accumulates to 20s
    ctrl.step(10);
    ctrl.step(10);
    expect(times).toEqual([10, 20]);
    expect(audio.ops.filter((o) => o.startsWith("seek:"))).toEqual([]);

    // iOS WKWebView case: loadedmetadata fires with readyState=1 and EMPTY seekable!
    // Seek must NOT be silently dropped; pendingSeek stays queued.
    audio.readyState = 1;
    audio.duration = 95;
    audio.seekable = makeSeekable([]);
    audio.emit("loadedmetadata");
    expect(audio.ops.filter((o) => o.startsWith("seek:"))).toEqual([]);
    audio.emit("timeupdate");
    expect(times[times.length - 1]).toBe(20);

    // Once seekable range arrives on canplay, pending 20s seek flushes cleanly
    audio.readyState = 3;
    audio.seekable = makeSeekable([[0, 95]]);
    audio.emit("canplay");
    expect(audio.currentTime).toBe(20);

    // Also verify flushing via seeked and play().then when a seek was queued before seekable covered it
    audio.readyState = 1;
    audio.seekable = makeSeekable([[0, 25]]);
    ctrl.seek(50);
    expect(audio.currentTime).toBe(20);
    audio.seekable = makeSeekable([[0, 95]]);
    audio.emit("seeked");
    expect(audio.currentTime).toBe(50);

    audio.readyState = 1;
    audio.seekable = makeSeekable([]);
    ctrl.seek(70);
    audio.readyState = 3;
    audio.seekable = makeSeekable([[0, 95]]);
    ctrl.toggle();
    await Promise.resolve();
    expect(audio.currentTime).toBe(70);

    // Rapid +10s/-10s taps while playing with audio.seeking=true accumulate on synchronous currentTimeSec
    audio.paused = false;
    audio.seeking = true;
    ctrl.step(10);
    ctrl.step(10);
    expect(audio.currentTime).toBe(90);
    audio.emit("timeupdate");
    expect(times[times.length - 1]).toBe(90);

    ctrl.destroy();
  });

  it("never writes currentTime when duration is unknown (0)", () => {
    const audio = new FakePreviewAudio();
    audio.readyState = 3;
    audio.seekable = makeSeekable([[0, 100]]);
    const times: number[] = [];

    const ctrl = createPreviewAudioController(audio, "blob:unknown-dur", {
      initialDurationSec: 0,
      configureSession: () => {},
      onStateChange: () => {},
      onTimeChange: (t) => times.push(t),
      onDurationChange: () => {},
      onError: () => {},
    });

    ctrl.seek(15);
    ctrl.step(10);
    expect(times).toEqual([]);
    expect(audio.ops.filter((o) => o.startsWith("seek:"))).toEqual([]);
    ctrl.destroy();
  });

  it("handles play() races, waiting->canplay readyState gating, ended reset, sync throws, and rejection errors", async () => {
    const audio = new FakePreviewAudio();
    audio.readyState = 3;
    audio.duration = 60;
    audio.seekable = makeSeekable([[0, 60]]);
    const states: PreviewPlaybackState[] = [];
    const times: number[] = [];
    const errors: Array<string | null> = [];
    const configureSession = vi.fn();

    let resolvePlay!: () => void;
    audio.playImpl = () =>
      new Promise<void>((res) => {
        resolvePlay = res;
      });

    const ctrl = createPreviewAudioController(audio, "blob:song-3", {
      initialDurationSec: 60,
      configureSession,
      onStateChange: (s) => states.push(s),
      onTimeChange: (t) => times.push(t),
      onDurationChange: () => {},
      onError: (e) => errors.push(e),
    });

    // Tap Play -> enters loading and configures iOS playback session
    ctrl.toggle();
    expect(configureSession).toHaveBeenCalledTimes(1);
    expect(states).toEqual(["loading"]);

    // Tapping again while loading cancels cleanly; stale resolve ignored
    ctrl.toggle();
    expect(states).toEqual(["loading", "idle"]);
    resolvePlay();
    await Promise.resolve();
    expect(states).toEqual(["loading", "idle"]);

    // OS pause event during in-flight play() cancels resolution cleanly
    audio.playImpl = () =>
      new Promise<void>((res) => {
        resolvePlay = res;
      });
    ctrl.toggle();
    expect(states[states.length - 1]).toBe("loading");
    audio.paused = true;
    audio.emit("pause");
    expect(states[states.length - 1]).toBe("idle");
    audio.paused = false;
    resolvePlay();
    await Promise.resolve();
    expect(states[states.length - 1]).toBe("idle");

    // waiting -> canplay stays loading at readyState=2, recovers to playing at readyState=3
    audio.emit("playing");
    expect(states[states.length - 1]).toBe("playing");
    audio.readyState = 2;
    audio.emit("waiting");
    expect(states[states.length - 1]).toBe("loading");
    audio.emit("canplay");
    expect(states[states.length - 1]).toBe("loading");
    audio.readyState = 3;
    audio.emit("canplay");
    expect(states[states.length - 1]).toBe("playing");

    // ended clears pending seek, resets time to 0, and returns to idle
    audio.readyState = 0;
    ctrl.seek(35);
    audio.emit("ended");
    expect(states[states.length - 1]).toBe("idle");
    expect(times[times.length - 1]).toBe(0);
    audio.readyState = 3;
    audio.emit("loadedmetadata");
    expect(audio.currentTime).toBe(0);

    // play() throwing synchronously surfaces fallback error
    audio.paused = true;
    audio.playImpl = () => {
      throw new DOMException("unsupported", "NotSupportedError");
    };
    ctrl.toggle();
    expect(states[states.length - 1]).toBe("idle");
    expect(errors[errors.length - 1]).toBe(PREVIEW_FORMAT_ERROR);

    // play() rejecting with AbortError stays silent; NotSupportedError surfaces friendly message
    const errCountBeforeAbort = errors.length;
    audio.playImpl = () =>
      Promise.reject(new DOMException("aborted", "AbortError"));
    ctrl.toggle();
    await Promise.resolve();
    await Promise.resolve();
    expect(states[states.length - 1]).toBe("idle");
    // Only the initial onError(null) clear was emitted, no error string
    expect(errors.slice(errCountBeforeAbort)).toEqual([null]);

    audio.playImpl = () =>
      Promise.reject(new DOMException("unsupported", "NotSupportedError"));
    ctrl.toggle();
    await Promise.resolve();
    await Promise.resolve();
    expect(errors[errors.length - 1]).toBe(PREVIEW_FORMAT_ERROR);

    // Media error event surfaces friendly fallback
    audio.emit("error");
    expect(errors[errors.length - 1]).toBe(PREVIEW_FORMAT_ERROR);

    ctrl.destroy();
  });

  it("clamps time and resolves AbortError vs NotSupportedError messages cleanly", () => {
    expect(clampPreviewTime(-5, 95)).toBe(0);
    expect(clampPreviewTime(120, 95)).toBe(95);
    expect(clampPreviewTime(Number.NaN, 95)).toBe(0);
    expect(stepPreviewTime(4, -10, 95)).toBe(0);
    expect(stepPreviewTime(12, 10, 95)).toBe(22);
    expect(stepPreviewTime(90, 10, 95)).toBe(95);
    expect(resolvePreviewAudioErrorMessage({ name: "AbortError" })).toBeNull();
    expect(resolvePreviewAudioErrorMessage({ name: "NotSupportedError" })).toBe(
      PREVIEW_FORMAT_ERROR,
    );
    expect(resolvePreviewAudioErrorMessage(new Error("boom"))).toContain(
      "Tap Play to try again",
    );
  });
});
