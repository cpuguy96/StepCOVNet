import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { applyAudioOffsetSec } from "@chart/chartConstants";
import {
  advanceSmoothAudioClock,
  createSmoothAudioClock,
  resetSmoothAudioClock,
} from "@chart/PlaybackClock";
import {
  parseSm,
  timeSecToBeat,
  type BpmSegment,
  type StopSegment,
} from "@chart/SmParser";
import {
  createPreviewAudioController,
  type PreviewAudioController,
  type PreviewAudioLike,
  type PreviewPlaybackState,
} from "../services/previewAudio";
import {
  readSmSampleWindow,
  type SongSampleWindow,
} from "./useSongSamplePreview";

export const SONG_TIMING_PREVIEW_ERROR =
  "Preview isn't available right now. You can still adjust timing manually.";

const BEAT_PULSE_DECAY_SEC = 0.16;
const BEAT_SNAP_EPS = 1e-6;
const MIN_LOOP_SPAN_SEC = 1.0;
const LOOP_SEEK_COOLDOWN_MS = 300;
const PULSE_EPS = 0.015;

export interface SongBeatPulse {
  /** Active beat in a 4-beat measure (0 = downbeat, 1..3 = beats 2..4). */
  beatIndex: 0 | 1 | 2 | 3;
  /** True on measure downbeat (`beatIndex === 0`). */
  isDownbeat: boolean;
  /** Smooth beat glow intensity in [0, 1]. */
  pulse: number;
}

export interface TimingAudioLike extends PreviewAudioLike {
  ended?: boolean;
  loop?: boolean;
  playbackRate?: number;
}

/**
 * Resolve active BPM at `beatPos`, matching `SmParser.normalizePositiveBpms`
 * even when callers pass unsorted, negative-beat, or partially invalid segments.
 */
export function resolveBpmAtBeat(
  beatPos: number,
  bpms: readonly BpmSegment[],
): number {
  let earliestBeat = Infinity;
  let earliestBpm = 120;
  let bestBeat = -Infinity;
  let bestBpm = 120;
  for (const seg of bpms) {
    if (!Number.isFinite(seg.beat) || !Number.isFinite(seg.bpm) || seg.bpm <= 0) {
      continue;
    }
    if (seg.beat < earliestBeat) {
      earliestBeat = seg.beat;
      earliestBpm = seg.bpm;
    }
    if (seg.beat <= beatPos + BEAT_SNAP_EPS && seg.beat >= bestBeat) {
      bestBeat = seg.beat;
      bestBpm = seg.bpm;
    }
  }
  return bestBeat > -Infinity ? bestBpm : earliestBpm;
}

/**
 * Compute live 4-beat measure pulse synced 1:1 with PlayAlongScreen:
 * `effectiveTime = applyAudioOffsetSec(audioTimeSec, globalAudioOffsetMs)`
 * `beatPos = timeSecToBeat(effectiveTime, songOffsetSec, bpms, stops)`
 */
export function computeSongBeatPulse(
  audioTimeSec: number,
  songOffsetSec: number,
  globalAudioOffsetMs: number,
  bpms: readonly BpmSegment[],
  stops: readonly StopSegment[],
): SongBeatPulse {
  if (!Number.isFinite(audioTimeSec)) {
    return { beatIndex: 0, isDownbeat: true, pulse: 0 };
  }
  const safeSongOffset = Number.isFinite(songOffsetSec) ? songOffsetSec : 0;
  const effectiveTime = applyAudioOffsetSec(audioTimeSec, globalAudioOffsetMs);
  const beatPos = timeSecToBeat(effectiveTime, safeSongOffset, bpms, stops);
  if (!Number.isFinite(beatPos)) {
    return { beatIndex: 0, isDownbeat: true, pulse: 0 };
  }
  const snappedBeat = Math.floor(beatPos + BEAT_SNAP_EPS);
  const beatIndex = (((snappedBeat % 4) + 4) % 4) as 0 | 1 | 2 | 3;
  const beatFrac = Math.max(0, beatPos - snappedBeat);
  const activeBpm = resolveBpmAtBeat(beatPos, bpms);
  const secSinceBeat = (beatFrac * 60) / activeBpm;
  if (secSinceBeat >= BEAT_PULSE_DECAY_SEC) {
    return { beatIndex, isDownbeat: beatIndex === 0, pulse: 0 };
  }
  const frac = 1 - secSinceBeat / BEAT_PULSE_DECAY_SEC;
  const pulse = Math.max(0, Math.min(1, frac * frac));
  return { beatIndex, isDownbeat: beatIndex === 0, pulse };
}

export interface SongTimingPreviewRunnerOptions {
  audioUrl: string;
  smText: string;
  durationSec: number;
  initialSongOffsetSec: number;
  initialGlobalAudioOffsetMs: number;
  bpms: readonly BpmSegment[];
  stops: readonly StopSegment[];
  createAudio?: () => TimingAudioLike | null;
  nowMs?: () => number;
  scheduleFrame?: (cb: () => void) => number;
  cancelFrame?: (id: number) => void;
  onStateChange: (state: PreviewPlaybackState) => void;
  onBeatPulse: (pulse: SongBeatPulse | null) => void;
  onError: (msg: string | null) => void;
}

export interface SongTimingPreviewRunner {
  toggle: () => void;
  stop: () => void;
  setSongOffsetSec: (nextOffsetSec: number) => void;
  setGlobalAudioOffsetMs: (nextMs: number) => void;
  destroy: () => void;
}

export const IDLE_BEAT_PULSE: SongBeatPulse = { beatIndex: 0, isDownbeat: true, pulse: 0 };

function defaultCreateTimingAudio(): TimingAudioLike | null {
  return typeof window !== "undefined" && typeof Audio !== "undefined" ? new Audio() : null;
}

function defaultScheduleFrame(cb: () => void): number {
  return typeof window !== "undefined" && window.requestAnimationFrame
    ? window.requestAnimationFrame(() => cb())
    : 0;
}

function defaultCancelFrame(id: number): void {
  if (id && typeof window !== "undefined" && window.cancelAnimationFrame) {
    window.cancelAnimationFrame(id);
  }
}

/**
 * Determine the manual loop-wrap point for `#SAMPLESTART` / `#SAMPLELENGTH`
 * windows. Returns `null` when native `audio.loop = true` should handle looping
 * (whole-track playback from 0, ultra-short clips, or unknown duration).
 */
export function resolveLoopEndSec(
  window: SongSampleWindow,
  durationSec: number,
): number | null {
  if (durationSec <= 0) return null;
  if (window.endSec !== null) {
    if (window.startSec === 0 && window.endSec >= durationSec) {
      return null;
    }
    const candidate = Math.min(window.endSec, durationSec - 0.15);
    return candidate > window.startSec + MIN_LOOP_SPAN_SEC ? candidate : null;
  }
  if (window.startSec > 0) {
    const candidate = durationSec - 0.15;
    return candidate > window.startSec + MIN_LOOP_SPAN_SEC ? candidate : null;
  }
  return null;
}

/**
 * Pure, DOM-independent runner for live beat-synced Song Timing audition:
 * - Plays the song's `#SAMPLESTART` chorus through `<audio>` (`HTMLAudioElement`)
 *   using `SmoothAudioClock` (matching Bluetooth A2DP latency 1:1 with PlayAlongScreen).
 * - Loops continuously (via `loopEnd` seek or native `audio.loop`) so players can
 *   nudge `−5 ms` / `+5 ms` without interruption.
 * - Live offset changes shift the visual beat pulse immediately on the next frame.
 */
export function createSongTimingPreviewRunner(
  options: SongTimingPreviewRunnerOptions,
): SongTimingPreviewRunner {
  const createAudio = options.createAudio ?? defaultCreateTimingAudio;
  const readNowMs =
    options.nowMs ??
    (() => (typeof performance !== "undefined" ? performance.now() : Date.now()));
  const scheduleFrame = options.scheduleFrame ?? defaultScheduleFrame;
  const cancelFrame = options.cancelFrame ?? defaultCancelFrame;

  const initialDurationSec =
    Number.isFinite(options.durationSec) && options.durationSec > 0
      ? options.durationSec
      : 0;

  let activeCtrl: PreviewAudioController | null = null;
  let clock = createSmoothAudioClock();
  let rafId = 0;
  let sessionId = 0;
  let destroyed = false;
  let songOffsetSec = Number.isFinite(options.initialSongOffsetSec)
    ? options.initialSongOffsetSec
    : 0;
  let globalAudioOffsetMs = Number.isFinite(options.initialGlobalAudioOffsetMs)
    ? options.initialGlobalAudioOffsetMs
    : 0;

  const stopFrameLoop = () => {
    if (rafId) {
      cancelFrame(rafId);
      rafId = 0;
    }
  };

  const scheduleDestroy = (ctrl: PreviewAudioController) => {
    queueMicrotask(() => {
      ctrl.destroy();
    });
  };

  const teardownActive = (clearError: boolean, emitIdle: boolean) => {
    sessionId += 1;
    stopFrameLoop();
    const prev = activeCtrl;
    activeCtrl = null;
    if (prev) {
      prev.destroy();
    }
    if (emitIdle) {
      options.onStateChange("idle");
      options.onBeatPulse(null);
      if (clearError) {
        options.onError(null);
      }
    }
  };

  const stop = () => {
    if (destroyed) return;
    teardownActive(true, true);
  };

  const destroy = () => {
    if (destroyed) return;
    destroyed = true;
    teardownActive(false, false);
  };

  const setSongOffsetSec = (nextOffsetSec: number) => {
    songOffsetSec = Number.isFinite(nextOffsetSec) ? nextOffsetSec : 0;
  };

  const setGlobalAudioOffsetMs = (nextMs: number) => {
    globalAudioOffsetMs = Number.isFinite(nextMs) ? nextMs : 0;
  };

  const toggle = () => {
    if (destroyed) return;
    if (activeCtrl) {
      stop();
      return;
    }
    if (!options.audioUrl) {
      options.onError(SONG_TIMING_PREVIEW_ERROR);
      return;
    }

    const audio = createAudio();
    if (!audio) {
      options.onError(SONG_TIMING_PREVIEW_ERROR);
      return;
    }

    options.onError(null);
    const mySession = ++sessionId;
    let resolvedDurationSec = initialDurationSec;
    let activeWindow: SongSampleWindow = readSmSampleWindow(
      options.smText,
      resolvedDurationSec,
    );
    let cuedStartSec = 0;
    let hasStartedPlaying = false;
    let endedSynchronously = false;
    let lastLoopSeekMs = -Infinity;
    clock = createSmoothAudioClock();

    const syncNativeLoopFlag = () => {
      const loopEnd = resolveLoopEndSec(activeWindow, resolvedDurationSec);
      audio.loop = loopEnd === null;
    };
    syncNativeLoopFlag();

    let ctrl!: PreviewAudioController;

    const tickFrame = () => {
      rafId = 0;
      if (destroyed || sessionId !== mySession || activeCtrl !== ctrl) return;
      const now = readNowMs();
      const pausedOrEnded = Boolean(audio.paused || audio.ended);
      const isSeeking = Boolean(audio.seeking);
      const loopEnd = resolveLoopEndSec(activeWindow, resolvedDurationSec);
      const audioTime = Number.isFinite(audio.currentTime)
        ? audio.currentTime
        : 0;
      const inLoopCooldown = now - lastLoopSeekMs < LOOP_SEEK_COOLDOWN_MS;
      // Ignore lagging pre-seek audio.currentTime while a loop wrap settles
      const stalePreWrap =
        inLoopCooldown && loopEnd !== null && audioTime >= loopEnd - 0.1;
      const freezeClock = pausedOrEnded || isSeeking || stalePreWrap;
      const canExtrapolate = !freezeClock && audio.readyState >= 2;
      const rawSec =
        isSeeking || stalePreWrap ? clock.smoothedTime : audioTime;
      const smoothed = advanceSmoothAudioClock(
        clock,
        rawSec,
        now,
        audio.playbackRate || 1,
        freezeClock,
        canExtrapolate,
      );

      if (
        loopEnd !== null &&
        !pausedOrEnded &&
        !isSeeking &&
        !inLoopCooldown &&
        smoothed >= loopEnd
      ) {
        lastLoopSeekMs = now;
        ctrl.seek(activeWindow.startSec);
        if (destroyed || sessionId !== mySession || activeCtrl !== ctrl) return;
        resetSmoothAudioClock(clock, activeWindow.startSec, now, true);
        options.onBeatPulse(
          computeSongBeatPulse(activeWindow.startSec, songOffsetSec, globalAudioOffsetMs, options.bpms, options.stops),
        );
      } else {
        options.onBeatPulse(
          computeSongBeatPulse(smoothed, songOffsetSec, globalAudioOffsetMs, options.bpms, options.stops),
        );
      }

      if (!destroyed && sessionId === mySession && activeCtrl === ctrl) {
        rafId = scheduleFrame(tickFrame);
      }
    };

    const startFrameLoop = () => {
      stopFrameLoop();
      const now = readNowMs();
      const rawTime = Number.isFinite(audio.currentTime) ? audio.currentTime : activeWindow.startSec;
      const startTime = cuedStartSec > 0 && rawTime < 0.05 ? cuedStartSec : rawTime;
      resetSmoothAudioClock(clock, startTime, now, true);
      options.onBeatPulse(
        computeSongBeatPulse(startTime, songOffsetSec, globalAudioOffsetMs, options.bpms, options.stops),
      );
      rafId = scheduleFrame(tickFrame);
    };

    ctrl = createPreviewAudioController(audio, options.audioUrl, {
      initialDurationSec: resolvedDurationSec || undefined,
      onStateChange: (next) => {
        if (destroyed || sessionId !== mySession) return;
        if (next === "playing") {
          hasStartedPlaying = true;
          options.onStateChange("playing");
          startFrameLoop();
          return;
        }
        if (next === "loading") {
          stopFrameLoop();
          options.onStateChange("loading");
          return;
        }
        stopFrameLoop();
        if (activeCtrl === ctrl) {
          activeCtrl = null;
        } else {
          endedSynchronously = true;
        }
        options.onStateChange("idle");
        options.onBeatPulse(null);
        scheduleDestroy(ctrl);
      },
      onTimeChange: () => {
        // Driven smoothly at 60/120fps via SmoothAudioClock in requestAnimationFrame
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
        syncNativeLoopFlag();
        if (
          activeCtrl === ctrl &&
          !hasStartedPlaying &&
          refined.startSec !== cuedStartSec
        ) {
          cuedStartSec = refined.startSec;
          ctrl.seek(refined.startSec);
        }
      },
      onError: (msg) => {
        if (destroyed || sessionId !== mySession) return;
        if (msg) {
          stopFrameLoop();
          endedSynchronously = true;
          if (activeCtrl === ctrl) {
            activeCtrl = null;
          }
          options.onBeatPulse(null);
          options.onError(SONG_TIMING_PREVIEW_ERROR);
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
      ctrl.seek(activeWindow.startSec);
      if (endedSynchronously || destroyed || sessionId !== mySession || activeCtrl !== ctrl) {
        scheduleDestroy(ctrl);
        return;
      }
    }
    ctrl.toggle();
  };

  return { toggle, stop, setSongOffsetSec, setGlobalAudioOffsetMs, destroy };
}

export interface UseSongTimingPreviewOptions {
  audioUrl: string;
  smText: string;
  durationSec: number;
  songOffsetSec: number;
  globalAudioOffsetMs: number;
  /** True only while the timing panel is open (defers `.sm` parsing while collapsed). */
  active: boolean;
  disabled: boolean;
}

export interface SongTimingPreviewHandle {
  previewState: PreviewPlaybackState;
  beatPulse: SongBeatPulse;
  previewError: string | null;
  togglePreview: () => void;
  stopPreview: () => void;
}

const DEFAULT_TIMING: { bpms: BpmSegment[]; stops: StopSegment[] } = {
  bpms: [{ beat: 0, bpm: 120 }],
  stops: [],
};

export function useSongTimingPreview({
  audioUrl,
  smText,
  durationSec,
  songOffsetSec,
  globalAudioOffsetMs,
  active,
  disabled,
}: UseSongTimingPreviewOptions): SongTimingPreviewHandle {
  const parsedTiming = useMemo(() => {
    if (!active || !smText) return DEFAULT_TIMING;
    const parsed = parseSm(smText);
    return { bpms: parsed.bpms, stops: parsed.stops };
  }, [active, smText]);

  const [previewState, setPreviewState] = useState<PreviewPlaybackState>("idle");
  const [beatPulse, setBeatPulse] = useState<SongBeatPulse>(IDLE_BEAT_PULSE);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const runnerRef = useRef<SongTimingPreviewRunner | null>(null);
  const songOffsetRef = useRef<number>(songOffsetSec);
  const globalOffsetRef = useRef<number>(globalAudioOffsetMs);
  songOffsetRef.current = songOffsetSec;
  globalOffsetRef.current = globalAudioOffsetMs;

  useEffect(() => {
    if (!active) {
      setPreviewState("idle");
      setBeatPulse(IDLE_BEAT_PULSE);
      setPreviewError(null);
      return;
    }

    const runner = createSongTimingPreviewRunner({
      audioUrl,
      smText,
      durationSec,
      initialSongOffsetSec: songOffsetRef.current,
      initialGlobalAudioOffsetMs: globalOffsetRef.current,
      bpms: parsedTiming.bpms,
      stops: parsedTiming.stops,
      onStateChange: setPreviewState,
      onBeatPulse: (next) => {
        const target = next ?? IDLE_BEAT_PULSE;
        setBeatPulse((prev) =>
          prev.beatIndex === target.beatIndex &&
          prev.isDownbeat === target.isDownbeat &&
          (prev.pulse === target.pulse ||
            (target.pulse !== 0 && Math.abs(prev.pulse - target.pulse) < PULSE_EPS))
            ? prev
            : target,
        );
      },
      onError: setPreviewError,
    });
    runnerRef.current = runner;
    setPreviewState("idle");
    setBeatPulse(IDLE_BEAT_PULSE);
    setPreviewError(null);
    return () => {
      runner.destroy();
      if (runnerRef.current === runner) runnerRef.current = null;
    };
  }, [active, audioUrl, durationSec, parsedTiming, smText]);

  useEffect(() => {
    runnerRef.current?.setSongOffsetSec(songOffsetSec);
  }, [songOffsetSec]);

  useEffect(() => {
    runnerRef.current?.setGlobalAudioOffsetMs(globalAudioOffsetMs);
  }, [globalAudioOffsetMs]);

  useEffect(() => {
    if (disabled) runnerRef.current?.stop();
  }, [disabled]);

  const stopPreview = useCallback(() => {
    runnerRef.current?.stop();
  }, []);

  const togglePreview = useCallback(() => {
    if (disabled) return;
    runnerRef.current?.toggle();
  }, [disabled]);

  return { previewState, beatPulse, previewError, togglePreview, stopPreview };
}
