import { formatSec } from "@chart/chartConstants";
import { PauseIcon, PlayIcon } from "./Icons";
import { formatBytes } from "../services/audioValidate";
import type { PreviewPlaybackState } from "../services/previewAudio";

const PREVIEW_JUMP_SEC = 10;

export interface AudioPreviewCardProps {
  filename: string;
  sizeBytes: number;
  previewState: PreviewPlaybackState;
  previewTime: number;
  previewDuration: number;
  fallbackDurationSec: number;
  previewError: string | null;
  onTogglePreview: () => void;
  onSeekPreview: (nextSec: number) => void;
  onStepPreview: (deltaSec: number) => void;
}

export function AudioPreviewCard({
  filename,
  sizeBytes,
  previewState,
  previewTime,
  previewDuration,
  fallbackDurationSec,
  previewError,
  onTogglePreview,
  onSeekPreview,
  onStepPreview,
}: AudioPreviewCardProps) {
  const previewPlaying = previewState === "playing";
  const previewLoading = previewState === "loading";
  const previewActive = previewPlaying || previewLoading;

  const knownDuration =
    Number.isFinite(previewDuration) && previewDuration > 0
      ? previewDuration
      : Number.isFinite(fallbackDurationSec) && fallbackDurationSec > 0
        ? fallbackDurationSec
        : 0;
  const safeDuration = Math.max(knownDuration, 1);
  const finitePreviewTime =
    Number.isFinite(previewTime) && previewTime > 0 ? previewTime : 0;
  const clampedPreviewTime = Math.min(finitePreviewTime, safeDuration);
  const progressPct =
    knownDuration > 0
      ? Math.max(0, Math.min(100, (clampedPreviewTime / knownDuration) * 100))
      : 0;

  return (
    <div
      role="region"
      aria-label="Audio preview"
      className="rounded-xl bg-[#070A10] border border-white/[0.08] p-3 space-y-2"
    >
      <div className="flex items-center justify-between gap-2 text-[12px]">
        <span className="inline-flex items-center gap-1.5 font-medium text-[#CBD5E1] min-w-0">
          <span
            aria-hidden="true"
            className={`w-2 h-2 rounded-full shrink-0 ${
              previewPlaying
                ? "bg-[#38BDF8] animate-pulse"
                : previewLoading
                  ? "bg-[#38BDF8]/70"
                  : "bg-[#64748B]"
            }`}
          />
          <span className="truncate">
            {previewLoading
              ? "Loading preview…"
              : previewPlaying
                ? "Playing preview"
                : "Audio preview"}
          </span>
        </span>
        <span className="text-[#34D399] font-medium sc-mono tabular-nums shrink-0">
          Ready · {formatBytes(sizeBytes)}
        </span>
      </div>

      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onTogglePreview}
          aria-busy={previewLoading || undefined}
          aria-label={
            previewActive ? "Pause audio preview" : "Play audio preview"
          }
          className={`w-11 h-11 rounded-full border inline-flex items-center justify-center shrink-0 cursor-pointer active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
            previewActive
              ? "bg-[#1E293B] border-white/[0.28] text-[#F8FAFC]"
              : "bg-[#131927] border-white/[0.16] active:bg-white/[0.1] text-[#F8FAFC]"
          }`}
        >
          {previewLoading ? (
            <span
              aria-hidden="true"
              className="w-4 h-4 rounded-full border-2 border-white/25 border-t-[#38BDF8] animate-spin"
            />
          ) : previewPlaying ? (
            <PauseIcon />
          ) : (
            <PlayIcon />
          )}
        </button>
        <div className="min-w-0 flex-1">
          <div
            title={filename}
            className="text-[13px] font-medium text-[#F8FAFC] truncate"
          >
            {filename}
          </div>
          <div className="relative flex items-center min-h-[44px] mt-0.5">
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-x-0 top-1/2 -translate-y-1/2 h-1.5 rounded-full bg-white/[0.12] overflow-hidden"
            >
              <div
                className="h-full rounded-full bg-[#38BDF8]"
                style={{ width: `${progressPct}%` }}
              />
            </div>
            <input
              type="range"
              min={0}
              max={safeDuration}
              step={0.1}
              disabled={knownDuration <= 0}
              value={clampedPreviewTime}
              aria-label="Preview audio position"
              aria-valuetext={
                knownDuration > 0
                  ? `${formatSec(clampedPreviewTime)} of ${formatSec(knownDuration)}`
                  : `${formatSec(clampedPreviewTime)} of unknown duration`
              }
              onChange={(e) => onSeekPreview(Number(e.target.value))}
              className="sc-preview-range relative z-10 w-full cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
            />
          </div>
        </div>
      </div>

      <div className="flex items-center justify-between gap-2 pt-0.5">
        <button
          type="button"
          disabled={knownDuration <= 0 || clampedPreviewTime <= 0}
          onClick={() => onStepPreview(-PREVIEW_JUMP_SEC)}
          aria-label="Rewind preview 10 seconds"
          className="min-w-[44px] min-h-[44px] px-2.5 rounded-lg bg-[#131927] border border-white/[0.1] active:bg-white/[0.08] text-[12px] font-medium sc-mono tabular-nums text-[#E2E8F0] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
        >
          −10s
        </button>
        <span className="text-[12px] sc-mono tabular-nums text-[#94A3B8]">
          <span aria-hidden="true">
            {formatSec(clampedPreviewTime)} /{" "}
            {knownDuration > 0 ? formatSec(knownDuration) : "–:––"}
          </span>
          <span className="sr-only">
            {knownDuration > 0
              ? `${formatSec(clampedPreviewTime)} of ${formatSec(knownDuration)}`
              : `${formatSec(clampedPreviewTime)} of unknown duration`}
          </span>
        </span>
        <button
          type="button"
          disabled={knownDuration <= 0 || clampedPreviewTime >= knownDuration}
          onClick={() => onStepPreview(PREVIEW_JUMP_SEC)}
          aria-label="Skip preview forward 10 seconds"
          className="min-w-[44px] min-h-[44px] px-2.5 rounded-lg bg-[#131927] border border-white/[0.1] active:bg-white/[0.08] text-[12px] font-medium sc-mono tabular-nums text-[#E2E8F0] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
        >
          +10s
        </button>
      </div>

      {previewError && (
        <p
          role="status"
          aria-live="polite"
          aria-atomic="true"
          className="rounded-lg border border-white/[0.1] bg-[#0B0F17] px-2.5 py-2 text-[12px] text-[#CBD5E1] leading-relaxed"
        >
          {previewError}
        </p>
      )}
    </div>
  );
}
