import type { RefObject } from "react";
import type { ScrollDirection } from "./ChartCanvasRenderer";
import type { GameResultsSummary, LaneIndex, LetterGrade } from "./GameEngine";
import type { DifficultyName, ParsedChart } from "./SmParser";

export type { GameResultsSummary, ScrollDirection };

export type StudioPlayMode = "watch" | "play";

export const SCROLL_DIRECTION_STORAGE_KEY = "stepcovnet_scroll_dir";

export function readStoredScrollDirection(
  fallback: ScrollDirection = "up",
): ScrollDirection {
  if (typeof window === "undefined") return fallback;
  try {
    const raw = window.localStorage.getItem(SCROLL_DIRECTION_STORAGE_KEY);
    if (raw === "up" || raw === "down") return raw;
  } catch {}
  return fallback;
}

export function writeStoredScrollDirection(direction: ScrollDirection): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(SCROLL_DIRECTION_STORAGE_KEY, direction);
  } catch {}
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
  onApplySuggestedOffset?: (nextOffsetMs: number) => void;
  onTapHaptic?: () => void;
  onFinishResult?: (summary: GameResultsSummary, meta: FinishResultMeta) => void;
  onExportZip?: () => Promise<void> | void;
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

export function needsAudioReload(audio: HTMLAudioElement): boolean {
  return (
    Boolean(audio.error) ||
    (audio.readyState === 0 &&
      audio.networkState !== HTMLMediaElement.NETWORK_LOADING)
  );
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
    } catch {}
    return;
  }
  try {
    navigator.vibrate?.(6);
  } catch {}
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

export const DIFFICULTY_STYLES: Record<
  DifficultyName,
  { active: string; hover: string }
> = {
  Beginner: {
    active: "border-[#38BDF8] bg-[#38BDF8]/20 text-[#38BDF8]",
    hover: "hover:border-[#38BDF8]/50 hover:text-[#BAE6FD]",
  },
  Easy: {
    active: "border-[#22C55E] bg-[#22C55E]/20 text-[#4ADE80]",
    hover: "hover:border-[#22C55E]/50 hover:text-[#BBF7D0]",
  },
  Medium: {
    active: "border-[#F59E0B] bg-[#F59E0B]/20 text-[#FBBF24]",
    hover: "hover:border-[#F59E0B]/50 hover:text-[#FDE68A]",
  },
  Hard: {
    active: "border-[#FF3B5C] bg-[#FF3B5C]/20 text-[#FF5C77]",
    hover: "hover:border-[#FF3B5C]/50 hover:text-[#FECDD3]",
  },
  Challenge: {
    active: "border-[#A855F7] bg-[#A855F7]/20 text-[#C084FC]",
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
