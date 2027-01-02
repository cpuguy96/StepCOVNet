import type { RefObject } from "react";
import type { ScrollDirection } from "./ChartCanvasRenderer";
import type { GameResultsSummary, LaneIndex, LetterGrade } from "./GameEngine";
import type { DifficultyName, ParsedChart } from "./SmParser";

export type { GameResultsSummary, ScrollDirection };

export type StudioPlayMode = "watch" | "play";

export type StagePhase = "before" | "playing" | "paused" | "results";

export const SCROLL_DIRECTION_STORAGE_KEY = "stepcovnet_scroll_dir";

/**
 * Detect true touch-first mobile devices using W3C Media Queries Level 4
 * `(pointer: coarse) and (hover: none)` — strictly excluding shrunk desktop
 * browser windows (fine mouse/trackpad pointer + hover) and touch laptops
 * whose primary pointer is still a mouse/trackpad.
 */
export function isTouchFirstDevice(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return window.matchMedia("(pointer: coarse) and (hover: none)").matches;
}

export function resolveDefaultScrollDirection(
  explicitDefault?: ScrollDirection,
): ScrollDirection {
  if (explicitDefault) return explicitDefault;
  return isTouchFirstDevice() ? "down" : "up";
}

export function readStoredScrollDirection(
  fallback: ScrollDirection = "up",
): ScrollDirection {
  if (typeof window === "undefined") return fallback;
  try {
    const raw = window.localStorage.getItem(SCROLL_DIRECTION_STORAGE_KEY);
    if (raw === "up" || raw === "down") return raw;
  } catch {
    // Ignore storage access errors in restricted browsing modes.
  }
  return fallback;
}

export function writeStoredScrollDirection(direction: ScrollDirection): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(SCROLL_DIRECTION_STORAGE_KEY, direction);
  } catch {
    // Ignore storage access errors in restricted browsing modes.
  }
}

export interface FinishResultMeta {
  difficulty: DifficultyName;
  speed: number;
}

export interface ChartTrackOption {
  id: string;
  title: string;
  bpm?: number;
}

export interface ChartPreviewerProps {
  chartId?: string;
  title: string;
  smText: string;
  audioUrl: string;
  audioFilename: string;
  audioBlob?: Blob | null;
  bannerUrl?: string;
  backgroundUrl?: string;
  jacketUrl?: string;
  bannerData?: Uint8Array | null;
  backgroundData?: Uint8Array | null;
  jacketData?: Uint8Array | null;
  jacketFilename?: string;
  defaultDifficulty?: DifficultyName;
  onDifficultyChange?: (difficulty: DifficultyName) => void;
  defaultScrollDirection?: ScrollDirection;
  playMode?: StudioPlayMode;
  initialPlayMode?: StudioPlayMode;
  onPlayModeChange?: (mode: StudioPlayMode) => void;
  onExitPlayAlong?: () => void;
  onPlayingChange?: (playing: boolean) => void;
  onStatusToast?: (msg: string) => void;
  downloadTriggerRef?: RefObject<(() => void) | null>;
  onDownloadingChange?: (downloading: boolean) => void;
  hideDesktopExport?: boolean;
  tracks?: ReadonlyArray<ChartTrackOption>;
  activeTrackId?: string;
  onSelectTrack?: (trackId: string) => void;
  audioOffsetMs?: number;
  onTapHaptic?: () => void;
  onFinishResult?: (summary: GameResultsSummary, meta: FinishResultMeta) => void;
  onExportZip?: () => Promise<void> | void;
  /** Inline container layout context: compact homepage widget vs wide Desktop Studio stage. */
  inlineLayout?: "web" | "studio";
  /** Yield primary #2563EB Play CTA when an adjacent Desktop Studio pane owns primary focus (e.g., dirty Generate). */
  primaryCtaYields?: boolean;
  /** Notify parent whenever inline/full-screen pause or results phase changes (for single-CTA coordination). */
  onStagePhaseChange?: (phase: "before" | "playing" | "paused" | "results") => void;
  /** Optional callback to open desktop full-screen state or read it externally. */
  onFullStageChange?: (fullStage: boolean) => void;
  /** Optional mobile (`<640px`) header `⋯` menu coordination for compact web homepage preview. */
  mobileOptionsMenuId?: string;
  mobileOptionsTriggerRef?: RefObject<HTMLButtonElement | null>;
  mobileOptionsOpen?: boolean;
  onMobileOptionsOpenChange?: (open: boolean) => void;
  /** Optional override for the mobile preview popover Export button label (defaults to "Export (.zip)"). */
  mobileExportLabel?: string;
}

export const MIN_SPEED = 0.5;
export const MAX_SPEED = 4.0;
export const SPEED_STEP = 0.25;
export const DEFAULT_SPEED = 1.0;
export const DEFAULT_VOLUME = 0.5;
export const TARGET_FIRST_NOTE_RUNWAY_SEC = 1.0;

export function computeLeadInSec(chart: ParsedChart | undefined): number {
  const firstNote = chart?.notes.find((n) => n.kind !== "mine");
  if (!firstNote) return 0;
  return Math.max(0, TARGET_FIRST_NOTE_RUNWAY_SEC - firstNote.timeSec);
}

/**
 * Resolve the exact mid-song resume timestamp safely even if iOS Safari / WKWebView
 * evicted a paused `<audio>` buffer (`readyState === 0` / `currentTime === 0`) or a
 * pending seek has not yet flushed.
 */
export function resolveResumePositionSec(
  audio: Pick<HTMLAudioElement, "currentTime" | "readyState" | "networkState" | "error">,
  pendingSeekSec: number | null,
  lastUiTimeSec: number,
): number {
  const safeUi =
    Number.isFinite(lastUiTimeSec) && lastUiTimeSec > 0 ? lastUiTimeSec : 0;
  if (
    pendingSeekSec !== null &&
    Number.isFinite(pendingSeekSec) &&
    pendingSeekSec >= 0
  ) {
    return pendingSeekSec;
  }
  const audioPosValid =
    !needsAudioReload(audio as HTMLAudioElement) &&
    audio.readyState >= 1 &&
    Number.isFinite(audio.currentTime) &&
    (audio.currentTime > 0.02 || safeUi <= 0.1);
  return Math.max(0, audioPosValid ? audio.currentTime : safeUi);
}

export function needsAudioReload(audio: HTMLAudioElement): boolean {
  return (
    Boolean(audio.error) ||
    (audio.readyState === 0 &&
      audio.networkState === HTMLMediaElement.NETWORK_NO_SOURCE)
  );
}

/**
 * Ask WebKit/Safari (iOS 17+ / WKWebView) for playback audio session semantics
 * so audio plays reliably even when the hardware silent switch is enabled.
 */
export function configurePlaybackAudioSession(): void {
  if (typeof navigator === "undefined") return;
  try {
    const audioSession = (
      navigator as Navigator & { audioSession?: { type?: string } }
    ).audioSession;
    if (audioSession && audioSession.type !== "playback") {
      audioSession.type = "playback";
    }
  } catch {
    // Ignore browsers where AudioSession is read-only or unavailable
  }
}

/**
 * Safely rewind `<audio>` to `0` without throwing `InvalidStateError` on strict
 * WebKit/Safari when `readyState === 0` (`HAVE_NOTHING`) or issuing no-op seeks.
 */
export function resetAudioToStart(audio: HTMLAudioElement): void {
  if (audio.readyState < 1) return;
  try {
    if (audio.currentTime !== 0) {
      audio.currentTime = 0;
    }
  } catch {
    // Ignore InvalidStateError before a seekable range exists
  }
}

export function isNotAllowedMediaError(err: unknown): boolean {
  if (!err || typeof err !== "object") return false;
  return (err as { name?: unknown }).name === "NotAllowedError";
}

/**
 * Apply a seek only once `<audio>` has a seekable range (or sufficient data) so
 * iOS Safari / WKWebView never silently discards a Watch-handoff seek during
 * `loadedmetadata` while `seekable.length === 0`.
 * Returns `true` when the pending seek can safely be cleared.
 */
export function applyAudioSeekIfReady(
  audio: HTMLAudioElement,
  targetSec: number,
): boolean {
  const safeTarget = Number.isFinite(targetSec) ? Math.max(0, targetSec) : 0;
  const clamped =
    Number.isFinite(audio.duration) && audio.duration > 0
      ? Math.min(safeTarget, Math.max(0, audio.duration - 0.05))
      : safeTarget;
  if (audio.readyState < 1) {
    return false;
  }
  const seekable = audio.seekable;
  const hasSeekable = Boolean(seekable && seekable.length > 0);
  if (!hasSeekable && audio.readyState < 3 && clamped > 0.05) {
    return false;
  }
  let effectiveTarget = clamped;
  if (hasSeekable && seekable) {
    let covered = false;
    let maxEnd = 0;
    for (let i = 0; i < seekable.length; i++) {
      const start = seekable.start(i);
      const end = seekable.end(i);
      if (Number.isFinite(end) && end > maxEnd) maxEnd = end;
      if (effectiveTarget >= start - 0.05 && effectiveTarget <= end + 0.05) {
        covered = true;
        break;
      }
    }
    if (!covered) {
      if (audio.readyState < 4) {
        return false;
      }
      effectiveTarget = Math.min(effectiveTarget, maxEnd);
    }
  }
  try {
    audio.currentTime = effectiveTarget;
  } catch {
    return audio.readyState >= 3;
  }
  if (Math.abs(audio.currentTime - effectiveTarget) > 0.5) {
    // WebKit silently ignored the seek before buffered range became seekable;
    // keep retrying until HAVE_ENOUGH_DATA so we neither drop early nor trap forever.
    return audio.readyState >= 4;
  }
  return true;
}

export interface GesturePrimeOptions {
  volumeAdjustable: boolean;
  /** When true (mid-song resume), preserve current playback position instead of rewinding to 0. */
  preservePosition?: boolean;
  shouldStayPaused: () => boolean;
  isIntentActive: () => boolean;
  restoreVolume: () => number;
  restoreMuted: () => boolean;
  onSuppressPrimePause: () => void;
  onClearPrimePause?: () => void;
  onUnlocked: () => void;
  onSettled: () => void;
}

/**
 * Unlock `<audio>` for unmuted playback inside a synchronous user gesture so delayed
 * Play Along launches (`Get ready · 3-2-1` + runway) succeed on iOS Safari / WKWebView
 * as well as desktop browsers without audible blips or destructive `audio.load()`.
 */
export function primeAudioElementForGesture(
  audio: HTMLAudioElement,
  opts: GesturePrimeOptions,
): Promise<void> {
  configurePlaybackAudioSession();
  audio.muted = false;

  if (!opts.volumeAdjustable) {
    // iOS / iPadOS keeps HTMLMediaElement.volume read-only (1.0). Calling unmuted play()
    // synchronously clears WebKit's unmuted user-gesture gate before returning the Promise,
    // and immediately pausing on the same tick prevents any audible blip.
    let playPromise: Promise<void> | undefined;
    try {
      playPromise = audio.play();
    } catch (err) {
      if (!isNotAllowedMediaError(err)) {
        opts.onUnlocked();
      }
      if (opts.isIntentActive()) {
        audio.muted = opts.restoreMuted();
        opts.onSettled();
      }
      return Promise.resolve();
    }
    if (!audio.paused) {
      opts.onSuppressPrimePause();
    }
    audio.pause();
    if (!opts.preservePosition) {
      resetAudioToStart(audio);
    }

    if (!playPromise || typeof playPromise.then !== "function") {
      opts.onUnlocked();
      if (opts.isIntentActive()) {
        audio.muted = opts.restoreMuted();
        opts.onSettled();
      }
      return Promise.resolve();
    }

    return playPromise
      .then(() => {
        opts.onUnlocked();
        if (opts.shouldStayPaused()) {
          if (!audio.paused) {
            opts.onSuppressPrimePause();
          }
          audio.pause();
          if (!opts.preservePosition) {
            resetAudioToStart(audio);
          }
        }
      })
      .catch((err) => {
        if (isNotAllowedMediaError(err)) {
          opts.onClearPrimePause?.();
        } else {
          opts.onUnlocked();
        }
      })
      .finally(() => {
        if (opts.isIntentActive()) {
          audio.muted = opts.restoreMuted();
          opts.onSettled();
        }
      });
  }

  audio.volume = 0;
  let playPromise: Promise<void> | undefined;
  try {
    playPromise = audio.play();
  } catch {
    if (opts.isIntentActive()) {
      audio.volume = opts.restoreVolume();
      audio.muted = opts.restoreMuted();
      opts.onSettled();
    }
    return Promise.resolve();
  }

  if (!playPromise || typeof playPromise.then !== "function") {
    opts.onUnlocked();
    if (opts.shouldStayPaused()) {
      if (!audio.paused) {
        opts.onSuppressPrimePause();
      }
      audio.pause();
      if (!opts.preservePosition) {
        resetAudioToStart(audio);
      }
    }
    if (opts.isIntentActive()) {
      audio.volume = opts.restoreVolume();
      audio.muted = opts.restoreMuted();
      opts.onSettled();
    }
    return Promise.resolve();
  }

  return playPromise
    .then(() => {
      opts.onUnlocked();
      if (opts.shouldStayPaused()) {
        if (!audio.paused) {
          opts.onSuppressPrimePause();
        }
        audio.pause();
        if (!opts.preservePosition) {
          resetAudioToStart(audio);
        }
      }
    })
    .catch(() => {})
    .finally(() => {
      if (opts.isIntentActive()) {
        audio.volume = opts.restoreVolume();
        audio.muted = opts.restoreMuted();
        opts.onSettled();
      }
    });
}

export function clampSpeed(value: number): number {
  const snapped = Math.round(value / SPEED_STEP) * SPEED_STEP;
  return Math.min(MAX_SPEED, Math.max(MIN_SPEED, snapped));
}

export function formatSpeed(speed: number): string {
  return Number.isInteger(speed * 2)
    ? `${speed.toFixed(1)}x`
    : `${speed.toFixed(2)}x`;
}

export const MIN_AUDIO_OFFSET_MS = -250;
export const MAX_AUDIO_OFFSET_MS = 250;
export const SUGGESTED_OFFSET_THRESHOLD_MS = 15;

export function clampAudioOffsetMs(ms: number): number {
  if (!Number.isFinite(ms)) return 0;
  const clamped = Math.min(
    MAX_AUDIO_OFFSET_MS,
    Math.max(MIN_AUDIO_OFFSET_MS, ms),
  );
  return Object.is(clamped, -0) ? 0 : clamped;
}

/**
 * Convert raw audio playback time (seconds) into effective chart/judgement/render time.
 * Positive audioOffsetMs compensates for late audio output (e.g. Bluetooth earbuds playing
 * audio +150ms late, making user taps register +150ms late).
 */
export function applyAudioOffsetSec(
  playbackTimeSec: number,
  audioOffsetMs: number,
): number {
  const safeTime = Number.isFinite(playbackTimeSec) ? playbackTimeSec : 0;
  return safeTime - clampAudioOffsetMs(audioOffsetMs) / 1000;
}

/**
 * Suggest a calibrated audioOffsetMs from the player's current offset and run meanOffsetMs.
 * Returns null when meanOffsetMs is null, non-finite, or smaller than 15 ms in magnitude.
 */
export function computeSuggestedAudioOffsetMs(
  currentOffsetMs: number,
  meanOffsetMs: number | null,
): number | null {
  if (meanOffsetMs === null || !Number.isFinite(meanOffsetMs)) return null;
  if (Math.abs(meanOffsetMs) < SUGGESTED_OFFSET_THRESHOLD_MS) return null;
  const safeCurrent = clampAudioOffsetMs(currentOffsetMs);
  const next = clampAudioOffsetMs(Math.round(safeCurrent + meanOffsetMs));
  return Object.is(next, -0) ? 0 : next;
}

export function isExportCancelledError(err: unknown): boolean {
  if (typeof err === "string") {
    return /\bcancel(?:ed|led|lation)?\b/i.test(err);
  }
  if (!err || typeof err !== "object") return false;
  const record = err as { name?: unknown; message?: unknown; code?: unknown };
  if (record.name === "AbortError") return true;
  if (record.code === "ABORT_ERR" || record.code === "ERR_CANCELED") return true;
  if (
    typeof record.message === "string" &&
    /\bcancel(?:ed|led|lation)?\b/i.test(record.message)
  ) {
    return true;
  }
  return false;
}

export async function runCustomExportZip(
  onExportZip: () => Promise<void> | void,
  callbacks: {
    isBusy: () => boolean;
    setBusy: (busy: boolean) => void;
    onErrorToast?: (msg: string) => void;
  },
): Promise<boolean> {
  if (callbacks.isBusy()) return false;
  callbacks.setBusy(true);
  try {
    await onExportZip();
    return true;
  } catch (err) {
    if (!isExportCancelledError(err)) {
      callbacks.onErrorToast?.(
        err instanceof Error && err.message
          ? err.message
          : "Could not export chart.",
      );
    }
    return false;
  } finally {
    callbacks.setBusy(false);
  }
}

export function triggerTapHaptic(onTapHaptic?: () => void): void {
  if (onTapHaptic) {
    try {
      onTapHaptic();
    } catch {
      // Ignore native haptic callback failures on unsupported devices.
    }
    return;
  }
  try {
    navigator.vibrate?.(6);
  } catch {
    // Ignore vibration API errors in restricted browser contexts.
  }
}

export function triggerHoldCompleteHaptic(onHoldHaptic?: () => void): void {
  if (onHoldHaptic) {
    try {
      onHoldHaptic();
    } catch {
      // Ignore native haptic callback failures on unsupported devices.
    }
    return;
  }
  try {
    navigator.vibrate?.(14);
  } catch {
    // Ignore vibration API errors in restricted browser contexts.
  }
}

export interface FinishResultReporter {
  reset: () => void;
  emit: (
    summary: GameResultsSummary,
    meta: FinishResultMeta,
    callback?: (summary: GameResultsSummary, meta: FinishResultMeta) => void,
  ) => boolean;
}

export function createFinishResultReporter(): FinishResultReporter {
  let reported = false;
  return {
    reset() {
      reported = false;
    },
    emit(summary, meta, callback) {
      if (reported || summary.judgedCount <= 0) return false;
      reported = true;
      callback?.(summary, meta);
      return true;
    },
  };
}

export function formatSignedOffsetMs(ms: number): string {
  const rounded = Math.round(ms);
  if (rounded > 0) return `+${rounded} ms`;
  if (rounded < 0) return `${rounded} ms`;
  return "0 ms";
}

export interface PlainTimingSummary {
  label: string;
  description: string;
  tone: "emerald" | "cyan" | "amber" | "muted";
}

/**
 * Convert raw signed average timing error (ms) into plain-English player feedback
 * so players immediately understand whether they tapped ahead of or behind the beat.
 */
export function formatPlainTimingSummary(
  meanOffsetMs: number | null,
): PlainTimingSummary {
  if (meanOffsetMs === null || !Number.isFinite(meanOffsetMs)) {
    return {
      label: "--",
      description: "No timed hits recorded yet.",
      tone: "muted",
    };
  }
  const rounded = Math.round(meanOffsetMs);
  if (Math.abs(rounded) < 5) {
    return {
      label: "On beat",
      description: "Right on the beat with steady timing throughout.",
      tone: "emerald",
    };
  }
  const absMs = Math.abs(rounded);
  if (rounded < 0) {
    return {
      label: `${absMs} ms early`,
      description: `You tended to tap about ${absMs} ms ahead of the beat.`,
      tone: "cyan",
    };
  }
  return {
    label: `${absMs} ms late`,
    description: `You tended to tap about ${absMs} ms behind the beat.`,
    tone: "amber",
  };
}

export interface TimingBreakdown {
  counts: {
    marvelous: number;
    perfect: number;
    great: number;
    good: number;
    miss: number;
  };
  judgedTotal: number;
  hitsTotal: number;
  notesHit: number;
  totalNotes: number;
  missedNotes: number;
  extraTaps: number;
  earlyCount: number;
  onBeatCount: number;
  lateCount: number;
  timingTotal: number;
  earlyPct: number;
  onBeatPct: number;
  latePct: number;
}

function toNonNegativeInt(value: number): number {
  return Number.isFinite(value) ? Math.max(0, Math.round(value)) : 0;
}

/**
 * Shared Results summary math across Desktop Inline, Desktop Full-Screen/Studio,
 * Mobile Web, and Mobile App:
 * - Anchors `Notes Hit` strictly to `summary.totalNotes` (matching `Max Combo`),
 *   keeping strict conservation even for legacy/malformed summaries where `counts.miss` exceeds missed notes.
 * - Derives `onBeatCount = hitsTotal - earlyCount - lateCount` (Marvelous hits
 *   excluded from early/late) so `Early + On beat + Late === hitsTotal` (100% of hits).
 */
export function computeTimingBreakdown(
  summary: Pick<
    GameResultsSummary,
    "counts" | "earlyCount" | "lateCount" | "totalNotes"
  >,
): TimingBreakdown {
  const marvelous = toNonNegativeInt(summary.counts.marvelous);
  const perfect = toNonNegativeInt(summary.counts.perfect);
  const great = toNonNegativeInt(summary.counts.great);
  const good = toNonNegativeInt(summary.counts.good);
  const miss = toNonNegativeInt(summary.counts.miss);
  const hitsTotal = marvelous + perfect + great + good;
  const judgedTotal = hitsTotal + miss;
  const rawTotalNotes = toNonNegativeInt(summary.totalNotes);
  const totalNotes = rawTotalNotes > 0 ? rawTotalNotes : judgedTotal;
  const notesHit =
    totalNotes > 0 ? Math.min(hitsTotal, totalNotes) : hitsTotal;
  const missedNotes = Math.max(0, totalNotes - notesHit);
  const extraTaps = Math.max(0, miss - missedNotes);

  const earlyCount = Math.min(toNonNegativeInt(summary.earlyCount), hitsTotal);
  const lateCount = Math.min(
    toNonNegativeInt(summary.lateCount),
    Math.max(0, hitsTotal - earlyCount),
  );
  const onBeatCount = hitsTotal - earlyCount - lateCount;
  const timingTotal = hitsTotal;

  const earlyPct = timingTotal > 0 ? (earlyCount / timingTotal) * 100 : 0;
  const onBeatPct = timingTotal > 0 ? (onBeatCount / timingTotal) * 100 : 0;
  const latePct = timingTotal > 0 ? (lateCount / timingTotal) * 100 : 0;

  return {
    counts: { marvelous, perfect, great, good, miss },
    judgedTotal,
    hitsTotal,
    notesHit,
    totalNotes,
    missedNotes,
    extraTaps,
    earlyCount,
    onBeatCount,
    lateCount,
    timingTotal,
    earlyPct,
    onBeatPct,
    latePct,
  };
}

/**
 * Defensive Miss breakdown detail for legacy/historical summaries where `counts.miss`
 * exceeded missed notes (`extraTaps > 0`; always `undefined` under canonical per-lane judging).
 */
export function formatMissDetail(
  missedNotes: number,
  extraTaps: number,
): string | undefined {
  const extra = toNonNegativeInt(extraTaps);
  if (extra <= 0) return undefined;
  const missed = toNonNegativeInt(missedNotes);
  const extraLabel = `${extra} extra ${extra === 1 ? "tap" : "taps"}`;
  if (missed <= 0) return extraLabel;
  return `${missed} missed ${missed === 1 ? "note" : "notes"} · ${extraLabel}`;
}

export interface DifficultyChoice {
  difficulty: DifficultyName;
  meter: number;
}

/**
 * Pick the most helpful next difficulty to recommend on a results screen:
 * - If the player struggled (< 70% accuracy) and an easier chart exists, suggest one step down.
 * - Otherwise suggest one step harder when available.
 * - If already at the top difficulty, suggest the adjacent lower difficulty so there is always a next option.
 */
export function pickSuggestedDifficulty(
  charts: ReadonlyArray<DifficultyChoice>,
  currentDifficulty: DifficultyName | undefined,
  accuracyPct?: number,
): DifficultyChoice | null {
  if (charts.length <= 1 || !currentDifficulty) return null;
  const idx = charts.findIndex((c) => c.difficulty === currentDifficulty);
  if (idx < 0) return charts[0] ?? null;
  const struggled =
    typeof accuracyPct === "number" &&
    Number.isFinite(accuracyPct) &&
    accuracyPct < 70;
  if (struggled) {
    return idx > 0 ? charts[idx - 1] : null;
  }
  if (idx + 1 < charts.length) {
    return charts[idx + 1];
  }
  if (idx > 0) {
    return charts[idx - 1];
  }
  return null;
}

export function formatSec(sec: number): string {
  const clamped = Math.max(0, Math.floor(sec));
  const mm = Math.floor(clamped / 60);
  const ss = String(clamped % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

export type TransportShortcut = "mute" | "restart";

/**
 * Resolve non-lane transport shortcuts.
 * Requires Shift for Restart (Shift+R) and Mute (Shift+M) because bare R sits
 * right above D/F and bare M sits right below J/K during 4-panel play.
 */
export function resolveTransportShortcut(
  event: Pick<KeyboardEvent, "code" | "shiftKey" | "metaKey" | "ctrlKey" | "altKey">,
  mode: StudioPlayMode,
): TransportShortcut | null {
  if (event.metaKey || event.ctrlKey || event.altKey || !event.shiftKey) {
    return null;
  }
  if (event.code === "KeyM") return "mute";
  if (event.code === "KeyR" && mode === "play") return "restart";
  return null;
}

export function stepTrackIndex(
  currentIdx: number,
  delta: number,
  count: number,
): number {
  if (!Number.isInteger(count) || count <= 0) return -1;
  const safeIdx =
    Number.isInteger(currentIdx) && currentIdx >= 0 && currentIdx < count
      ? currentIdx
      : 0;
  return (((safeIdx + delta) % count) + count) % count;
}

export const MOBILE_DIFF_LABELS: Record<DifficultyName, string> = {
  Beginner: "Beg",
  Easy: "Easy",
  Medium: "Med",
  Hard: "Hard",
  Challenge: "Chal",
};

export const DIFF_DOT_COLORS: Record<DifficultyName, string> = {
  Beginner: "bg-[#38BDF8]",
  Easy: "bg-[#10B981]",
  Medium: "bg-[#F59E0B]",
  Hard: "bg-[#FF3B5C]",
  Challenge: "bg-[#A855F7]",
};

export const DIFF_TONAL_TEXT: Record<DifficultyName, string> = {
  Beginner: "text-[#7DD3FC]",
  Easy: "text-[#34D399]",
  Medium: "text-[#FBBF24]",
  Hard: "text-[#FF6B84]",
  Challenge: "text-[#C084FC]",
};

export const DIFFICULTY_STYLES: Record<
  DifficultyName,
  { active: string; hover: string }
> = {
  Beginner: {
    active: "border-[#38BDF8]/50 bg-[#38BDF8]/14 text-[#7DD3FC]",
    hover: "hover:border-[#38BDF8]/50 hover:text-[#BAE6FD]",
  },
  Easy: {
    active: "border-[#10B981]/50 bg-[#10B981]/14 text-[#34D399]",
    hover: "hover:border-[#10B981]/50 hover:text-[#A7F3D0]",
  },
  Medium: {
    active: "border-[#F59E0B]/50 bg-[#F59E0B]/14 text-[#FBBF24]",
    hover: "hover:border-[#F59E0B]/50 hover:text-[#FDE68A]",
  },
  Hard: {
    active: "border-[#FF3B5C]/50 bg-[#FF3B5C]/15 text-[#FF6B84]",
    hover: "hover:border-[#FF3B5C]/50 hover:text-[#FECDD3]",
  },
  Challenge: {
    active: "border-[#A855F7]/50 bg-[#A855F7]/16 text-[#C084FC]",
    hover: "hover:border-[#A855F7]/50 hover:text-[#E9D5FF]",
  },
};

export const PAD_META: ReadonlyArray<{
  col: LaneIndex;
  rotateDeg: number;
  ariaLabel: string;
  title: string;
}> = [
  {
    col: 0,
    rotateDeg: 180,
    ariaLabel: "Left arrow panel",
    title: "Left arrow or D",
  },
  {
    col: 1,
    rotateDeg: 90,
    ariaLabel: "Down arrow panel",
    title: "Down arrow or F",
  },
  {
    col: 2,
    rotateDeg: -90,
    ariaLabel: "Up arrow panel",
    title: "Up arrow or J",
  },
  {
    col: 3,
    rotateDeg: 0,
    ariaLabel: "Right arrow panel",
    title: "Right arrow or K",
  },
];

export const GRADE_COLORS: Record<LetterGrade, string> = {
  S: "text-[#38BDF8] border-[#38BDF8]/50 bg-[#38BDF8]/15",
  A: "text-[#10B981] border-[#10B981]/50 bg-[#10B981]/15",
  B: "text-[#60A5FA] border-[#60A5FA]/50 bg-[#60A5FA]/15",
  C: "text-[#F59E0B] border-[#F59E0B]/50 bg-[#F59E0B]/15",
  D: "text-[#FF3B5C] border-[#FF3B5C]/50 bg-[#FF3B5C]/15",
};
