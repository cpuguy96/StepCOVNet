export interface SilentClockState {
  active: boolean;
  anchorTimeSec: number;
  anchorPerfMs: number;
}

export interface SmoothAudioClock {
  lastAudioTime: number;
  lastAudioChangeMs: number;
  lastPerfMs: number;
  smoothedTime: number;
  pendingDrift: number;
  wasPlaying: boolean;
}

export function createSmoothAudioClock(): SmoothAudioClock {
  return {
    lastAudioTime: 0,
    lastAudioChangeMs: 0,
    lastPerfMs: 0,
    smoothedTime: 0,
    pendingDrift: 0,
    wasPlaying: false,
  };
}

export function resetSmoothAudioClock(
  clock: SmoothAudioClock,
  timeSec: number,
  nowMs: number,
  wasPlaying = false,
): void {
  const safe = Number.isFinite(timeSec) ? Math.max(0, timeSec) : 0;
  const safeNow = Number.isFinite(nowMs) ? nowMs : 0;
  clock.lastAudioTime = safe;
  clock.lastAudioChangeMs = safeNow;
  clock.lastPerfMs = safeNow;
  clock.smoothedTime = safe;
  clock.pendingDrift = 0;
  clock.wasPlaying = wasPlaying;
}

/**
 * Phase-locked loop (PLL) playback clock over HTMLAudioElement.currentTime.
 *
 * Mobile browsers (iOS Safari / Android Chrome) often update audio.currentTime
 * in coarse 100–250 ms bursts with ±20 ms jitter. Advancing smoothly on
 * performance.now() and gently bleeding filtered drift across rAF frames
 * eliminates 50 ms freeze-and-teleport stutter at 60/90/120 Hz while staying
 * tightly phase-locked to real audio and snapping immediately on seeks or loop wraps.
 */
export function advanceSmoothAudioClock(
  clock: SmoothAudioClock,
  rawAudioSec: number,
  nowMs: number,
  playbackRate: number,
  pausedOrEnded: boolean,
  canExtrapolate: boolean,
): number {
  const raw = Number.isFinite(rawAudioSec) ? Math.max(0, rawAudioSec) : 0;
  const rate =
    Number.isFinite(playbackRate) && playbackRate > 0 ? playbackRate : 1;
  const safeNow = Number.isFinite(nowMs)
    ? nowMs
    : Number.isFinite(clock.lastPerfMs)
      ? clock.lastPerfMs
      : 0;

  if (pausedOrEnded) {
    // Hold smoothedTime steady on normal pause so arrows never snap backward
    // to a lagging quantized mobile audio.currentTime; snap on larger seek/reset gaps.
    if (Math.abs(raw - clock.smoothedTime) <= 0.25) {
      clock.lastAudioTime = raw;
      clock.lastAudioChangeMs = safeNow;
      clock.lastPerfMs = safeNow;
      clock.pendingDrift = 0;
      clock.wasPlaying = false;
      return clock.smoothedTime;
    }
    resetSmoothAudioClock(clock, raw, safeNow, false);
    return raw;
  }

  if (!clock.wasPlaying) {
    // Smoothly resume from the frozen pause position without a back-and-forth jump
    if (Math.abs(raw - clock.smoothedTime) <= 0.25) {
      clock.lastAudioTime = raw;
      clock.lastAudioChangeMs = safeNow;
      clock.lastPerfMs = safeNow;
      clock.pendingDrift = raw - clock.smoothedTime;
      clock.wasPlaying = true;
      return clock.smoothedTime;
    }
    resetSmoothAudioClock(clock, raw, safeNow, true);
    return raw;
  }

  if (
    !Number.isFinite(clock.smoothedTime) ||
    !Number.isFinite(clock.pendingDrift)
  ) {
    resetSmoothAudioClock(clock, raw, safeNow, true);
    return raw;
  }

  const prevPerfMs = Number.isFinite(clock.lastPerfMs)
    ? clock.lastPerfMs
    : safeNow;
  const dtSec = Math.min(0.1, Math.max(0, (safeNow - prevPerfMs) / 1000));
  clock.lastPerfMs = safeNow;

  if (raw !== clock.lastAudioTime) {
    clock.lastAudioTime = raw;
    clock.lastAudioChangeMs = safeNow;
    const predicted = clock.smoothedTime + dtSec * rate;
    const drift = raw - predicted;

    // Large discontinuity (real seek, Watch loop wrap, or resume from background tab).
    // Kept strictly above the 0.25s pause-hold tolerance + 0.10s single-frame dt clamp so
    // resuming from quantized mobile audio lag never triggers a backward snap on the first tick.
    if (Math.abs(drift) > 0.4) {
      clock.smoothedTime = raw;
      clock.pendingDrift = 0;
      return raw;
    }

    // Low-pass filter residual drift so symmetric mobile jitter cancels while real offsets converge
    clock.pendingDrift = clock.pendingDrift * 0.4 + drift * 0.6;
  } else if (!canExtrapolate) {
    return clock.smoothedTime;
  } else {
    // Hold steady if audio genuinely stalls/buffers longer than 450 ms
    if (!Number.isFinite(clock.lastAudioChangeMs)) {
      clock.lastAudioChangeMs = safeNow;
    }
    const sinceAudioTickSec = (safeNow - clock.lastAudioChangeMs) / 1000;
    if (sinceAudioTickSec > 0.45) {
      return clock.smoothedTime;
    }
  }

  // Apply gentle ±15% max speed bend per frame to absorb pendingDrift imperceptibly
  const maxPull = dtSec * 0.15 * rate;
  const pull = Math.max(
    -maxPull,
    Math.min(maxPull, clock.pendingDrift * Math.min(1, dtSec * 5)),
  );
  clock.pendingDrift -= pull;
  clock.smoothedTime = Math.max(
    clock.smoothedTime,
    clock.smoothedTime + dtSec * rate + pull,
  );
  return clock.smoothedTime;
}

export function createSilentClock(): SilentClockState {
  return {
    active: false,
    anchorTimeSec: 0,
    anchorPerfMs: 0,
  };
}

export function startSilentClock(
  clock: SilentClockState,
  startTimeSec: number,
  nowMs: number,
): void {
  clock.active = true;
  clock.anchorTimeSec = Math.max(0, Number.isFinite(startTimeSec) ? startTimeSec : 0);
  clock.anchorPerfMs = Number.isFinite(nowMs) ? nowMs : 0;
}

export function stopSilentClock(clock: SilentClockState): void {
  clock.active = false;
  clock.anchorTimeSec = 0;
  clock.anchorPerfMs = 0;
}

/**
 * Computes the current song position in seconds while muted Watch mode runs
 * on a wall-clock fallback (when browser autoplay policy blocks <audio>.play()).
 * Wraps cleanly at `durationSec` when `loop` is enabled.
 */
export function readSilentClockSec(
  clock: SilentClockState,
  nowMs: number,
  durationSec: number,
  loop: boolean,
): number {
  if (!clock.active) return 0;
  const safeAnchorTime = Number.isFinite(clock.anchorTimeSec)
    ? Math.max(0, clock.anchorTimeSec)
    : 0;
  const safeAnchorPerf = Number.isFinite(clock.anchorPerfMs)
    ? clock.anchorPerfMs
    : 0;
  const safeNow = Number.isFinite(nowMs) ? nowMs : safeAnchorPerf;
  const rawElapsed = (safeNow - safeAnchorPerf) / 1000;
  const elapsed =
    Number.isFinite(rawElapsed) && rawElapsed > 0 ? rawElapsed : 0;
  const raw = safeAnchorTime + elapsed;
  const hasFiniteDuration = Number.isFinite(durationSec) && durationSec > 0;
  if (loop && hasFiniteDuration && raw >= durationSec) {
    const wrapped = raw % durationSec;
    clock.anchorTimeSec = wrapped;
    clock.anchorPerfMs = safeNow;
    return wrapped;
  }
  return hasFiniteDuration ? Math.min(raw, durationSec) : raw;
}

/**
 * Clamps a seek/handoff timestamp so seeking <audio> never lands past duration.
 */
export function clampAudioSeekSec(
  targetSec: number,
  audioDuration: number,
): number {
  const safe = Math.max(0, Number.isFinite(targetSec) ? targetSec : 0);
  if (Number.isFinite(audioDuration) && audioDuration > 0) {
    return Math.min(safe, Math.max(0, audioDuration - 0.05));
  }
  return safe;
}

/**
 * Resolves the starting timestamp when engaging the silent Watch clock fallback,
 * preserving any explicit handoff or pre-metadata pending seek.
 */
export function resolveSilentFallbackStartSec(
  startSecOverride: number | undefined,
  pendingSeekSec: number | null,
  audioCurrentTime: number,
): number {
  const candidate =
    startSecOverride !== undefined
      ? startSecOverride
      : pendingSeekSec !== null
        ? pendingSeekSec
        : audioCurrentTime;
  return Number.isFinite(candidate) ? Math.max(0, candidate) : 0;
}
