import {
  applyAudioOffsetSec,
  clampAudioOffsetMs,
} from "@chart/chartConstants";

/**
 * 96 BPM (625 ms per beat) gives a natural groove while providing +/-312.5 ms of
 * unambiguous wraparound headroom — cleanly covering Bluetooth A2DP latencies
 * across [-250 ms, +250 ms] with zero wrap ambiguity.
 */
export const CALIBRATION_BPM = 96;
export const CALIBRATION_BEAT_SEC = 60 / CALIBRATION_BPM;
export const CALIBRATION_TARGET_TAPS = 8;
export const CALIBRATION_WARMUP_TAPS = 2;
export const CALIBRATION_STEP_MS = 5;

/**
 * Signed phase error (ms) between a tap measured on the `<audio>` playback clock
 * and the nearest scheduled beat.
 *
 * Positive values mean the tap occurred AFTER the nominal audio timestamp — which
 * happens when Bluetooth headphones delay audio output by +L ms (matching
 * `applyAudioOffsetSec(playbackTimeSec, audioOffsetMs) = playbackTimeSec - offset / 1000`).
 */
export function wrapBeatPhaseErrorMs(
  playbackTimeSec: number,
  beatSec = CALIBRATION_BEAT_SEC,
): number {
  if (!Number.isFinite(playbackTimeSec) || !Number.isFinite(beatSec) || beatSec <= 0) {
    return 0;
  }
  const nearestBeat = Math.round(playbackTimeSec / beatSec);
  const deltaSec = playbackTimeSec - nearestBeat * beatSec;
  const deltaMs = deltaSec * 1000;
  return Object.is(deltaMs, -0) ? 0 : deltaMs;
}

/**
 * Compute an outlier-resistant calibrated audio offset (ms) from raw tap timestamps
 * collected on the `<audio>` clock:
 * - Drops the first `CALIBRATION_WARMUP_TAPS` reaction taps when enough samples exist.
 * - Converts each tap to signed nearest-beat phase error (ms).
 * - Trims 1 min and 1 max outlier when >= 5 steady samples remain, then takes the median.
 * - Snaps cleanly to 5 ms steps and clamps to [-250, +250] ms.
 */
export function computeCalibratedOffsetMs(
  tapPlaybackTimesSec: readonly number[],
  beatSec = CALIBRATION_BEAT_SEC,
): number | null {
  const finite = tapPlaybackTimesSec.filter((t) => Number.isFinite(t));
  if (finite.length < 3) return null;

  const steady =
    finite.length > CALIBRATION_WARMUP_TAPS + 2
      ? finite.slice(CALIBRATION_WARMUP_TAPS)
      : finite;

  const sorted = steady
    .map((t) => wrapBeatPhaseErrorMs(t, beatSec))
    .sort((a, b) => a - b);

  const trimmed = sorted.length >= 5 ? sorted.slice(1, -1) : sorted;
  const mid = Math.floor(trimmed.length / 2);
  const median =
    trimmed.length % 2 === 1
      ? trimmed[mid]
      : (trimmed[mid - 1] + trimmed[mid]) / 2;

  const snapped = Math.round(median / CALIBRATION_STEP_MS) * CALIBRATION_STEP_MS;
  const clamped = clampAudioOffsetMs(snapped);
  return Object.is(clamped, -0) ? 0 : clamped;
}

/**
 * Compute visual beat pulse intensity in [0, 1] for the post-tap live verification
 * preview, aligned with `applyAudioOffsetSec` so the player sees the ring pulse
 * lock onto the clicks they hear through their headphones.
 */
export function computeVisualBeatPulse(
  playbackTimeSec: number,
  audioOffsetMs: number,
  beatSec = CALIBRATION_BEAT_SEC,
): number {
  if (!Number.isFinite(playbackTimeSec) || !Number.isFinite(beatSec) || beatSec <= 0) {
    return 0;
  }
  const effectiveSec = applyAudioOffsetSec(playbackTimeSec, audioOffsetMs);
  const phase = ((effectiveSec % beatSec) + beatSec) % beatSec;
  const decaySec = 0.14;
  if (phase >= decaySec) return 0;
  const frac = 1 - phase / decaySec;
  return frac * frac;
}

function writeAscii(view: DataView, offset: number, text: string): void {
  for (let i = 0; i < text.length; i++) {
    view.setUint8(offset + i, text.charCodeAt(i));
  }
}

/**
 * Synthesize a seamless 4-beat loopable 16-bit mono PCM WAV click track in memory
 * so Audio Sync calibration plays through the EXACT same `<audio>` (`HTMLAudioElement`)
 * media pipeline as real songs (matching Android Bluetooth A2DP buffer latency 1:1).
 */
export function buildMetronomeWavBytes(options?: {
  bpm?: number;
  beats?: number;
  sampleRate?: number;
}): Uint8Array {
  const bpm = options?.bpm ?? CALIBRATION_BPM;
  const beats = options?.beats ?? 4;
  const sampleRate = options?.sampleRate ?? 22050;
  const beatSamples = Math.max(1, Math.round((60 / bpm) * sampleRate));
  const totalSamples = beatSamples * beats;
  const dataBytes = totalSamples * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeAscii(view, 36, "data");
  view.setUint32(40, dataBytes, true);

  const clickSamples = Math.min(beatSamples, Math.round(sampleRate * 0.028));
  const attackSamples = Math.max(1, Math.round(sampleRate * 0.001));

  for (let b = 0; b < beats; b++) {
    const startSample = b * beatSamples;
    const freqHz = b === 0 ? 1040 : 780;
    const amp = b === 0 ? 0.82 : 0.64;
    for (let i = 0; i < clickSamples; i++) {
      const t = i / sampleRate;
      const env =
        (i < attackSamples ? i / attackSamples : 1) * Math.exp(-t * 155);
      const tone =
        0.72 * Math.sin(2 * Math.PI * freqHz * t) +
        0.28 * Math.sin(2 * Math.PI * freqHz * 2 * t);
      const sample = Math.max(-1, Math.min(1, tone * env * amp));
      view.setInt16(44 + (startSample + i) * 2, Math.round(sample * 32767), true);
    }
  }

  return new Uint8Array(buffer);
}

export function createMetronomeWavBlob(options?: {
  bpm?: number;
  beats?: number;
  sampleRate?: number;
}): Blob {
  const bytes = buildMetronomeWavBytes(options);
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return new Blob([copy], { type: "audio/wav" });
}
