import {
  applyAudioSeekIfReady,
  configurePlaybackAudioSession,
} from "@chart/chartConstants";

export type PreviewPlaybackState = "idle" | "loading" | "playing";

export interface PreviewSeekableLike {
  readonly length: number;
  start(index: number): number;
  end(index: number): number;
}

export interface PreviewAudioLike {
  src: string;
  preload: string;
  paused: boolean;
  seeking?: boolean;
  readyState: number;
  currentTime: number;
  duration: number;
  seekable?: PreviewSeekableLike;
  setAttribute(name: string, value: string): void;
  removeAttribute(name: string): void;
  addEventListener(type: string, listener: () => void): void;
  removeEventListener(type: string, listener: () => void): void;
  play(): Promise<void> | void;
  pause(): void;
  load(): void;
}

export interface PreviewAudioCallbacks {
  initialDurationSec?: number;
  configureSession?: () => void;
  onStateChange: (state: PreviewPlaybackState) => void;
  onTimeChange: (sec: number) => void;
  onDurationChange: (sec: number) => void;
  onError: (msg: string | null) => void;
}

export interface PreviewAudioController {
  toggle: () => void;
  seek: (nextSec: number) => void;
  step: (deltaSec: number) => void;
  stop: () => void;
  destroy: () => void;
}

export const PREVIEW_FORMAT_ERROR =
  "Preview isn't available for this format here, but you can still generate a chart.";

export function clampPreviewTime(sec: number, durationSec: number): number {
  const safeMax =
    Number.isFinite(durationSec) && durationSec > 0 ? durationSec : 0;
  if (!Number.isFinite(sec) || sec <= 0) return 0;
  return Math.min(sec, safeMax);
}

export function stepPreviewTime(
  currentSec: number,
  deltaSec: number,
  durationSec: number,
): number {
  const base = Number.isFinite(currentSec) ? currentSec : 0;
  return clampPreviewTime(base + deltaSec, durationSec);
}

export function resolvePreviewAudioErrorMessage(err: unknown): string | null {
  if (err && typeof err === "object") {
    const name = (err as { name?: unknown }).name;
    if (name === "AbortError") {
      return null;
    }
    if (name === "NotSupportedError") {
      return PREVIEW_FORMAT_ERROR;
    }
  }
  return "Could not play audio preview. Tap Play to try again.";
}

/**
 * Bind an HTMLAudioElement for reliable mobile WebView pre-generation song
 * preview: attaches all listeners before setting `src`, queues seeks issued
 * while `readyState === 0`, tracks synchronous seek position for rapid skip
 * taps, guards against stale `play()` promises after OS interruptions, recovers
 * from post-seek `waiting` states, and strips listeners before teardown reset.
 */
export function createPreviewAudioController(
  audio: PreviewAudioLike,
  src: string,
  callbacks: PreviewAudioCallbacks,
): PreviewAudioController {
  const configureSession =
    callbacks.configureSession ?? configurePlaybackAudioSession;

  let seq = 0;
  let state: PreviewPlaybackState = "idle";
  let currentTimeSec = 0;
  let durationSec =
    callbacks.initialDurationSec &&
    Number.isFinite(callbacks.initialDurationSec) &&
    callbacks.initialDurationSec > 0
      ? callbacks.initialDurationSec
      : 0;
  let pendingSeekSec: number | null = null;
  let destroyed = false;

  const setState = (next: PreviewPlaybackState) => {
    if (destroyed || state === next) return;
    state = next;
    callbacks.onStateChange(next);
  };

  const applyTimeToAudio = (targetSec: number): boolean => {
    if (durationSec <= 0) {
      return false;
    }
    return applyAudioSeekIfReady(audio as unknown as HTMLAudioElement, targetSec);
  };

  const flushPendingSeek = () => {
    if (destroyed || pendingSeekSec === null) return;
    if (audio.readyState < 1 || durationSec <= 0) return;
    const clamped = clampPreviewTime(pendingSeekSec, durationSec);
    if (applyTimeToAudio(clamped)) {
      pendingSeekSec = null;
      currentTimeSec = clamped;
      callbacks.onTimeChange(clamped);
    }
  };

  const syncDuration = () => {
    if (destroyed) return;
    if (Number.isFinite(audio.duration) && audio.duration > 0) {
      durationSec = audio.duration;
      callbacks.onDurationChange(audio.duration);
    }
    flushPendingSeek();
  };

  const onCanPlayOrSeeked = () => {
    if (destroyed) return;
    flushPendingSeek();
    if (state === "loading" && !audio.paused && audio.readyState >= 3) {
      callbacks.onError(null);
      setState("playing");
    }
  };

  const onTimeUpdate = () => {
    if (destroyed) return;
    if (audio.seeking || pendingSeekSec !== null) return;
    if (Number.isFinite(audio.currentTime)) {
      currentTimeSec = audio.currentTime;
      callbacks.onTimeChange(audio.currentTime);
    }
  };

  const onWaiting = () => {
    if (destroyed) return;
    if (!audio.paused) {
      setState("loading");
    }
  };

  const onPlaying = () => {
    if (destroyed) return;
    callbacks.onError(null);
    setState("playing");
  };

  const onPause = () => {
    if (destroyed) return;
    seq += 1;
    setState("idle");
  };

  const onEnded = () => {
    if (destroyed) return;
    seq += 1;
    pendingSeekSec = null;
    currentTimeSec = 0;
    setState("idle");
    callbacks.onTimeChange(0);
  };

  const onError = () => {
    if (destroyed) return;
    seq += 1;
    pendingSeekSec = null;
    setState("idle");
    callbacks.onError(PREVIEW_FORMAT_ERROR);
  };

  // Configure attributes and attach every listener BEFORE assigning `audio.src`
  // so fast cached/blob loads can never miss `loadedmetadata` or `error`.
  audio.setAttribute("playsinline", "true");
  audio.preload = "auto";
  audio.addEventListener("loadedmetadata", syncDuration);
  audio.addEventListener("durationchange", syncDuration);
  audio.addEventListener("loadeddata", onCanPlayOrSeeked);
  audio.addEventListener("canplay", onCanPlayOrSeeked);
  audio.addEventListener("seeked", onCanPlayOrSeeked);
  audio.addEventListener("timeupdate", onTimeUpdate);
  audio.addEventListener("waiting", onWaiting);
  audio.addEventListener("playing", onPlaying);
  audio.addEventListener("pause", onPause);
  audio.addEventListener("ended", onEnded);
  audio.addEventListener("error", onError);
  audio.src = src;

  const stop = () => {
    if (destroyed) return;
    seq += 1;
    if (!audio.paused) {
      audio.pause();
    }
    setState("idle");
  };

  const toggle = () => {
    if (destroyed) return;
    if (state === "playing" || state === "loading" || !audio.paused) {
      stop();
      return;
    }

    configureSession();
    callbacks.onError(null);
    const mySeq = seq + 1;
    seq = mySeq;
    setState("loading");

    try {
      const playPromise = audio.play();
      if (playPromise && typeof playPromise.then === "function") {
        playPromise
          .then(() => {
            if (destroyed || seq !== mySeq || audio.paused) return;
            flushPendingSeek();
            setState("playing");
          })
          .catch((err) => {
            if (destroyed || seq !== mySeq) return;
            setState("idle");
            const msg = resolvePreviewAudioErrorMessage(err);
            if (msg) callbacks.onError(msg);
          });
      } else if (!audio.paused) {
        flushPendingSeek();
        setState("playing");
      }
    } catch (err) {
      if (destroyed || seq !== mySeq) return;
      setState("idle");
      const msg = resolvePreviewAudioErrorMessage(err);
      if (msg) callbacks.onError(msg);
    }
  };

  const seek = (nextSec: number) => {
    if (destroyed || durationSec <= 0) return;
    const clamped = clampPreviewTime(nextSec, durationSec);
    currentTimeSec = clamped;
    callbacks.onTimeChange(clamped);
    if (audio.readyState >= 1) {
      if (applyTimeToAudio(clamped)) {
        pendingSeekSec = null;
      } else {
        pendingSeekSec = clamped;
      }
    } else {
      pendingSeekSec = clamped;
    }
  };

  const step = (deltaSec: number) => {
    if (destroyed || durationSec <= 0) return;
    // Anchor on pending seek or live currentTime when ready so rapid +10s/-10s
    // taps accumulate cleanly even between 250ms `timeupdate` ticks.
    const liveBase =
      pendingSeekSec !== null
        ? pendingSeekSec
        : audio.readyState >= 1 &&
            !audio.seeking &&
            Number.isFinite(audio.currentTime) &&
            !audio.paused
          ? audio.currentTime
          : currentTimeSec;
    seek(stepPreviewTime(liveBase, deltaSec, durationSec));
  };

  const destroy = () => {
    if (destroyed) return;
    destroyed = true;
    seq += 1;
    pendingSeekSec = null;
    // Detach ALL listeners before pausing/clearing src so teardown never
    // triggers spurious pause or media-error callbacks.
    audio.removeEventListener("loadedmetadata", syncDuration);
    audio.removeEventListener("durationchange", syncDuration);
    audio.removeEventListener("loadeddata", onCanPlayOrSeeked);
    audio.removeEventListener("canplay", onCanPlayOrSeeked);
    audio.removeEventListener("seeked", onCanPlayOrSeeked);
    audio.removeEventListener("timeupdate", onTimeUpdate);
    audio.removeEventListener("waiting", onWaiting);
    audio.removeEventListener("playing", onPlaying);
    audio.removeEventListener("pause", onPause);
    audio.removeEventListener("ended", onEnded);
    audio.removeEventListener("error", onError);
    try {
      audio.pause();
    } catch {
      // Ignore pause errors in non-DOM test environments
    }
    try {
      audio.removeAttribute("src");
      audio.load();
    } catch {
      // Ignore media reset errors in non-DOM test environments
    }
  };

  return { toggle, seek, step, stop, destroy };
}
