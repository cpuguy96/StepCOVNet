import type { PreviewPlaybackState } from "../services/previewAudio";
import { PauseIcon, PlayIcon } from "./Icons";

export interface SongSamplePreviewButtonProps {
  audioUrl: string;
  previewState: PreviewPlaybackState;
  previewProgress: number;
  onToggle: () => void;
}

export function SongSamplePreviewButton({
  audioUrl,
  previewState,
  previewProgress,
  onToggle,
}: SongSamplePreviewButtonProps) {
  const isPlaying = previewState === "playing";
  const isLoading = previewState === "loading";
  const isActive = isPlaying || isLoading;
  const safeProgress = Number.isFinite(previewProgress)
    ? Math.max(0, Math.min(1, previewProgress))
    : 0;

  return (
    <button
      type="button"
      disabled={!audioUrl}
      aria-busy={isLoading || undefined}
      aria-label={
        isLoading
          ? "Loading… song preview"
          : isPlaying
            ? "Stop song preview"
            : "Preview song"
      }
      onClick={onToggle}
      className={`relative overflow-hidden min-w-[118px] min-h-[44px] px-3.5 rounded-full border text-[13px] font-medium inline-flex items-center justify-center gap-2 shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
        isActive
          ? "bg-[#1E293B] border-[#38BDF8]/50 text-[#F8FAFC]"
          : "bg-[#0B0F17] border-white/[0.12] hover:border-white/[0.24] text-[#E2E8F0] hover:text-[#F8FAFC]"
      }`}
    >
      {isLoading ? (
        <span
          aria-hidden="true"
          className="w-3.5 h-3.5 rounded-full border-2 border-white/25 border-t-[#38BDF8] animate-spin"
        />
      ) : isPlaying ? (
        <PauseIcon />
      ) : (
        <PlayIcon />
      )}
      <span>{isLoading ? "Loading…" : isPlaying ? "Stop" : "Preview"}</span>
      {isPlaying && (
        <span
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-5 bottom-0 h-[2px] rounded-full bg-white/[0.1] overflow-hidden"
        >
          <span
            className="block h-full w-full origin-left bg-[#38BDF8]"
            style={{ transform: `scaleX(${safeProgress})` }}
          />
        </span>
      )}
    </button>
  );
}
