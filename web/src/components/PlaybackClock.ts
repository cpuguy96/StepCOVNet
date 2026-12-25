export interface SilentClockState {
  active: boolean;
  anchorTimeSec: number;
  anchorPerfMs: number;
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
  clock.anchorPerfMs = nowMs;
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
  const elapsed = Math.max(0, (nowMs - clock.anchorPerfMs) / 1000);
  const raw = clock.anchorTimeSec + elapsed;
  if (loop && durationSec > 0 && raw >= durationSec) {
    const wrapped = raw % durationSec;
    clock.anchorTimeSec = wrapped;
    clock.anchorPerfMs = nowMs;
    return wrapped;
  }
  return durationSec > 0 ? Math.min(raw, durationSec) : raw;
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
