import { useCallback, useEffect, useRef, useState } from "react";
import { parseSm, type DifficultyName } from "@chart/SmParser";
import {
  createPreviewAudioController,
  type PreviewAudioController,
  type PreviewAudioLike,
  type PreviewPlaybackState,
} from "../services/previewAudio";
import type { LibrarySong } from "../types/song";

export interface PrepDifficultyOption {
  difficulty: DifficultyName;
  meter: number;
  noteCount: number | null;
}

export function buildPrepDifficultyOptions(
  song: Pick<LibrarySong, "difficulties" | "smText">,
): PrepDifficultyOption[] {
  const parsed = song.smText ? parseSm(song.smText) : null;
  if (parsed && parsed.charts.length > 0) {
    return parsed.charts.map((c) => ({
      difficulty: c.difficulty,
      meter: c.meter,
      noteCount: c.notes.filter((n) => n.kind !== "mine").length,
    }));
  }
  if (song.difficulties.length > 0) {
    return song.difficulties.map((d) => ({
      difficulty: d.difficulty,
      meter: d.meter,
      noteCount: null,
    }));
  }
  return [{ difficulty: "Hard", meter: 1, noteCount: null }];
}

export function pickInitialPrepDifficulty(
  options: readonly PrepDifficultyOption[],
  preferred?: DifficultyName,
): DifficultyName {
  if (preferred && options.some((o) => o.difficulty === preferred)) {
    return preferred;
  }
  if (options.some((o) => o.difficulty === "Hard")) return "Hard";
  if (options.some((o) => o.difficulty === "Medium")) return "Medium";
  return options[options.length - 1]?.difficulty ?? "Hard";
}

export const SONG_PREP_PREVIEW_ERROR =
  "Preview isn't available right now. Tap Play to start the song.";

export interface SongSampleWindow {
  startSec: number;
  endSec: number | null;
}

const MIN_SAMPLE_LENGTH_SEC = 3;
const MIN_TAIL_REMAINING_SEC = 2;

function readSmFloatHeader(
  cleanedSmText: string,
  tag: "SAMPLESTART" | "SAMPLELENGTH",
): number | null {
  if (!cleanedSmText) return null;
  const pattern =
    tag === "SAMPLESTART" ? /#SAMPLESTART:([^;]*);/i : /#SAMPLELENGTH:([^;]*);/i;
  const match = cleanedSmText.match(pattern);
  if (!match) return null;
  const raw = match[1].trim();
  if (!raw) return null;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed) || parsed < 0) return null;
  return parsed === 0 ? 0 : parsed;
}

/**
 * Parse `#SAMPLESTART` and `#SAMPLELENGTH` from `.sm` text and clamp them
 * safely against song duration so chorus previews never start past the end.
 */
export function readSmSampleWindow(
  smText: string,
  durationSec: number,
): SongSampleWindow {
  const cleaned = smText ? smText.replace(/\/\/[^\r\n]*/g, "") : "";
  const safeDur =
    Number.isFinite(durationSec) && durationSec > 0 ? durationSec : 0;
  const rawStart = readSmFloatHeader(cleaned, "SAMPLESTART");
  let startSec = rawStart !== null ? rawStart : 0;
  if (safeDur > 0 && startSec >= Math.max(0, safeDur - MIN_TAIL_REMAINING_SEC)) {
    startSec = 0;
  }

  const rawLen = readSmFloatHeader(cleaned, "SAMPLELENGTH");
  let endSec: number | null = null;
  if (rawLen !== null && rawLen >= MIN_SAMPLE_LENGTH_SEC) {
    const candidateEnd = startSec + rawLen;
    const boundedEnd = safeDur > 0 ? Math.min(candidateEnd, safeDur) : candidateEnd;
    if (boundedEnd > startSec + 1) {
      endSec = boundedEnd;
    }
  }

  return { startSec, endSec };
}

export function computeSamplePreviewProgress(
  currentSec: number,
  window: SongSampleWindow,
  durationSec: number,
): number {
  if (!Number.isFinite(currentSec)) return 0;
  const safeDur =
    Number.isFinite(durationSec) && durationSec > 0 ? durationSec : 0;
  const end =
    window.endSec !== null
      ? window.endSec
      : safeDur > window.startSec
        ? safeDur
        : 0;
  const span = end - window.startSec;
  if (span <= 0) return 0;
  return Math.max(0, Math.min(1, (currentSec - window.startSec) / span));
}

export interface SongSamplePreviewRunnerOptions {
  audioUrl: string;
  smText: string;
  initialDurationSec: number;
  createAudio?: () => PreviewAudioLike | null;
  configureSession?: () => void;
  onStateChange: (state: PreviewPlaybackState) => void;
  onProgressChange: (progress: number) => void;
  onError: (msg: string | null) => void;
}

export interface SongSamplePreviewRunner {
  toggle: () => void;
  stop: () => void;
  destroy: () => void;
}

function defaultCreateAudio(): PreviewAudioLike | null {
  if (typeof window === "undefined" || typeof Audio === "undefined") {
    return null;
  }
  return new Audio();
}

/**
 * Pure stateful chorus-preview runner decoupled from React renders so live
 * `loadedmetadata` duration refinements never get overwritten on re-render,
 * stale `initialDurationSec` props re-cue cleanly back to 0 when past EOF,
 * and `destroy()` defers via microtask on async `idle` transitions so `onError`
 * always delivers before teardown.
 */
export function createSongSamplePreviewRunner(
  options: SongSamplePreviewRunnerOptions,
): SongSamplePreviewRunner {
  const createAudio = options.createAudio ?? defaultCreateAudio;

  let activeCtrl: PreviewAudioController | null = null;
  let sessionId = 0;
  let destroyed = false;

  const scheduleDestroy = (ctrl: PreviewAudioController) => {
    queueMicrotask(() => {
      ctrl.destroy();
    });
  };

  const stop = () => {
    sessionId += 1;
    const prev = activeCtrl;
    activeCtrl = null;
    if (prev) {
      prev.destroy();
    }
    if (!destroyed) {
      options.onStateChange("idle");
      options.onProgressChange(0);
      options.onError(null);
    }
  };

  const destroy = () => {
    destroyed = true;
    sessionId += 1;
    const prev = activeCtrl;
    activeCtrl = null;
    if (prev) {
      prev.destroy();
    }
  };

  const toggle = () => {
    if (destroyed || !options.audioUrl) return;
    if (activeCtrl) {
      stop();
      return;
    }

    const audio = createAudio();
    if (!audio) return;

    const mySession = ++sessionId;
    let resolvedDurationSec =
      Number.isFinite(options.initialDurationSec) &&
      options.initialDurationSec > 0
        ? options.initialDurationSec
        : 0;
    let activeWindow = readSmSampleWindow(options.smText, resolvedDurationSec);
    let cuedStartSec = 0;
    let hasStartedPlaying = false;
    let pendingInitialSeek = false;

    options.onError(null);
    options.onProgressChange(0);

    let ctrl!: PreviewAudioController;
    let endedSynchronously = false;

    ctrl = createPreviewAudioController(audio, options.audioUrl, {
      initialDurationSec: resolvedDurationSec,
      configureSession: options.configureSession,
      onStateChange: (next) => {
        if (destroyed || sessionId !== mySession) return;
        if (next === "playing") {
          hasStartedPlaying = true;
          options.onStateChange("playing");
          return;
        }
        if (next === "loading") {
          options.onStateChange("loading");
          return;
        }
        if (activeCtrl === ctrl) {
          activeCtrl = null;
        } else {
          endedSynchronously = true;
        }
        options.onStateChange("idle");
        options.onProgressChange(0);
        scheduleDestroy(ctrl);
      },
      onTimeChange: (sec) => {
        if (destroyed || sessionId !== mySession || activeCtrl !== ctrl) return;
        if (pendingInitialSeek) return;
        if (activeWindow.endSec !== null && sec >= activeWindow.endSec) {
          sessionId += 1;
          activeCtrl = null;
          ctrl.stop();
          options.onStateChange("idle");
          options.onProgressChange(0);
          scheduleDestroy(ctrl);
          return;
        }
        options.onProgressChange(
          computeSamplePreviewProgress(sec, activeWindow, resolvedDurationSec),
        );
      },
      onDurationChange: (dur) => {
        if (
          destroyed ||
          sessionId !== mySession ||
          (activeCtrl !== ctrl && (activeCtrl !== null || endedSynchronously))
        ) {
          return;
        }
        if (!Number.isFinite(dur) || dur <= 0) return;
        resolvedDurationSec = dur;
        const refined = readSmSampleWindow(options.smText, dur);
        activeWindow = refined;
        if (
          activeCtrl === ctrl &&
          !hasStartedPlaying &&
          refined.startSec !== cuedStartSec
        ) {
          cuedStartSec = refined.startSec;
          pendingInitialSeek = true;
          ctrl.seek(refined.startSec);
          pendingInitialSeek = false;
        }
      },
      onError: (msg) => {
        if (destroyed || sessionId !== mySession) return;
        if (msg) {
          endedSynchronously = true;
          if (activeCtrl === ctrl) {
            activeCtrl = null;
          }
          options.onError(SONG_PREP_PREVIEW_ERROR);
          return;
        }
        options.onError(null);
      },
    });

    if (endedSynchronously) {
      scheduleDestroy(ctrl);
      return;
    }

    activeCtrl = ctrl;
    if (resolvedDurationSec > 0 && activeWindow.startSec > 0) {
      cuedStartSec = activeWindow.startSec;
      pendingInitialSeek = true;
      ctrl.seek(activeWindow.startSec);
      pendingInitialSeek = false;
      if (endedSynchronously || destroyed || sessionId !== mySession || activeCtrl !== ctrl) {
        scheduleDestroy(ctrl);
        return;
      }
    }
    ctrl.toggle();
  };

  return { toggle, stop, destroy };
}

export interface UseSongSamplePreviewOptions {
  audioUrl: string;
  smText: string;
  durationSec: number;
  disabled: boolean;
}

export interface SongSamplePreviewHandle {
  previewState: PreviewPlaybackState;
  previewProgress: number;
  previewError: string | null;
  togglePreview: () => void;
  stopPreview: () => void;
}

export function useSongSamplePreview({
  audioUrl,
  smText,
  durationSec,
  disabled,
}: UseSongSamplePreviewOptions): SongSamplePreviewHandle {
  const runnerRef = useRef<SongSamplePreviewRunner | null>(null);
  const [previewState, setPreviewState] =
    useState<PreviewPlaybackState>("idle");
  const [previewProgress, setPreviewProgress] = useState<number>(0);
  const [previewError, setPreviewError] = useState<string | null>(null);

  useEffect(() => {
    setPreviewState("idle");
    setPreviewProgress(0);
    setPreviewError(null);
    const runner = createSongSamplePreviewRunner({
      audioUrl,
      smText,
      initialDurationSec: durationSec,
      onStateChange: setPreviewState,
      onProgressChange: setPreviewProgress,
      onError: setPreviewError,
    });
    runnerRef.current = runner;
    return () => {
      runner.destroy();
      if (runnerRef.current === runner) {
        runnerRef.current = null;
      }
    };
  }, [audioUrl, durationSec, smText]);

  useEffect(() => {
    if (disabled) {
      runnerRef.current?.stop();
    }
  }, [disabled]);

  const stopPreview = useCallback(() => {
    runnerRef.current?.stop();
  }, []);

  const togglePreview = useCallback(() => {
    if (disabled) return;
    runnerRef.current?.toggle();
  }, [disabled]);

  return {
    previewState,
    previewProgress,
    previewError,
    togglePreview,
    stopPreview,
  };
}
