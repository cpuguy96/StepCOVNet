import type { ChangeEvent, RefObject } from "react";
import { formatSec, type StudioPlayMode } from "./chartConstants";

export interface ChartTransportRailProps {
  mode: StudioPlayMode;
  isPlaying: boolean;
  isMuted: boolean;
  volume: number;
  volumeAdjustable: boolean;
  currentTime: number;
  totalSec: number;
  progressFillRef?: RefObject<HTMLDivElement | null>;
  seekInputRef?: RefObject<HTMLInputElement | null>;
  downloading: boolean;
  hideDesktopExport: boolean;
  /** Hide the mobile-only bottom Export button when Export lives inside the compact header menu. */
  hideMobileExport?: boolean;
  /** Primary `<640px` bottom Play CTA (launches full-screen mobile Play stage directly). */
  onMobilePlay?: () => void;
  onTogglePlayback: () => void;
  onSeekStart?: () => void;
  onSeek: (e: ChangeEvent<HTMLInputElement>) => void;
  onSeekEnd?: () => void;
  onToggleMute: () => void;
  onVolumeChange: (e: ChangeEvent<HTMLInputElement>) => void;
  onDownloadZip: () => void;
}

export function ChartTransportRail({
  mode,
  isPlaying,
  isMuted,
  volume,
  volumeAdjustable,
  currentTime,
  totalSec,
  progressFillRef,
  seekInputRef,
  downloading,
  hideDesktopExport,
  hideMobileExport = false,
  onMobilePlay,
  onTogglePlayback,
  onSeekStart,
  onSeek,
  onSeekEnd,
  onToggleMute,
  onVolumeChange,
  onDownloadZip,
}: ChartTransportRailProps) {
  const safeTotal = Number.isFinite(totalSec) && totalSec > 0 ? totalSec : 0;
  const rawNow = Number.isFinite(currentTime) && currentTime > 0 ? currentTime : 0;
  const safeNow = Math.min(safeTotal, rawNow);
  const safeVol = Number.isFinite(volume)
    ? Math.max(0, Math.min(1, volume))
    : volume === Number.NEGATIVE_INFINITY
      ? 0
      : 1;
  const maxSec = Math.max(1, Math.round(safeTotal));
  const clampedNow = Math.min(maxSec, Math.max(0, Math.round(safeNow)));
  const displayedVolume = isMuted ? 0 : safeVol;
  const volumePct = Math.round(displayedVolume * 100);
  const timeValueText = `${formatSec(safeNow)} of ${formatSec(safeTotal)}`;

  return (
    <div className="space-y-1.5">
      <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-[#080B12] border border-white/[0.08]">
        <button
          type="button"
          onClick={(e) => {
            if (e.detail > 0) e.currentTarget.blur();
            onTogglePlayback();
          }}
          aria-label={isPlaying ? "Pause song" : "Play song"}
          title={isPlaying ? "Pause" : "Play"}
          className="w-11 h-11 sm:w-8 sm:h-8 rounded-lg bg-[#1E293B] hover:bg-[#273549] text-[#F8FAFC] shrink-0 inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
        >
          {isPlaying ? (
            <svg
              width="13"
              height="13"
              viewBox="0 0 24 24"
              fill="currentColor"
              aria-hidden="true"
            >
              <rect x="6" y="4" width="4" height="16" rx="1" />
              <rect x="14" y="4" width="4" height="16" rx="1" />
            </svg>
          ) : (
            <svg
              width="13"
              height="13"
              viewBox="0 0 24 24"
              fill="currentColor"
              aria-hidden="true"
              className="translate-x-[1px]"
            >
              <polygon points="6 4 20 12 6 20 6 4" />
            </svg>
          )}
        </button>

        <div className="flex items-center gap-1.5 sm:gap-2 flex-1 min-w-0">
          <span className="w-9 text-right text-xs sc-mono tabular-nums text-[#CBD5E1] shrink-0">
            {formatSec(safeNow)}
          </span>
          {mode === "play" ? (
            <div className="flex-1 min-w-0 h-11 sm:h-7 flex items-center">
              <div
                role="progressbar"
                aria-label="Song progress"
                aria-valuemin={0}
                aria-valuemax={maxSec}
                aria-valuenow={clampedNow}
                aria-valuetext={timeValueText}
                className="w-full h-1.5 rounded-full bg-white/[0.12] overflow-hidden pointer-events-none"
              >
                <div
                  ref={progressFillRef}
                  className="w-full h-full rounded-full bg-[#38BDF8] origin-left [transform:scaleX(0)] will-change-transform"
                />
              </div>
            </div>
          ) : (
            <div className="relative flex-1 min-w-0 h-11 sm:h-7 flex items-center">
              <div
                aria-hidden="true"
                className="w-full h-1.5 rounded-full bg-white/[0.12] overflow-hidden pointer-events-none"
              >
                <div
                  ref={progressFillRef}
                  className="w-full h-full rounded-full bg-[#38BDF8] origin-left [transform:scaleX(0)] will-change-transform"
                />
              </div>
              <input
                ref={seekInputRef}
                type="range"
                min={0}
                max={Math.max(1, safeTotal)}
                step="any"
                defaultValue={0}
                onPointerDown={(e) => {
                  if (e.pointerType === "mouse" && e.button !== 0) return;
                  onSeekStart?.();
                }}
                onChange={onSeek}
                onPointerUp={(e) => {
                  e.currentTarget.blur();
                  onSeekEnd?.();
                }}
                onPointerCancel={() => onSeekEnd?.()}
                onBlur={() => onSeekEnd?.()}
                aria-label="Song playback position"
                aria-valuetext={timeValueText}
                className="sc-seek-range absolute inset-0 w-full min-w-0 h-full m-0 cursor-pointer"
              />
            </div>
          )}
          <span className="w-9 text-left text-xs sc-mono tabular-nums text-[#94A3B8] shrink-0">
            {formatSec(safeTotal)}
          </span>
        </div>

        <div
          className="hidden min-[460px]:block w-px h-5 bg-white/[0.08] shrink-0"
          aria-hidden="true"
        />

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={(e) => {
              if (e.detail > 0) e.currentTarget.blur();
              onToggleMute();
            }}
            aria-label={isMuted ? "Unmute audio" : "Mute audio"}
            aria-keyshortcuts="Shift+M"
            title={isMuted ? "Unmute audio (Shift+M)" : "Mute audio (Shift+M)"}
            className={
              isMuted
                ? "w-11 h-11 sm:w-8 sm:h-8 rounded-lg bg-[#1E293B] text-[#7DD3FC] hover:text-[#F8FAFC] shrink-0 inline-flex items-center justify-center transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                : "w-11 h-11 sm:w-8 sm:h-8 rounded-lg text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.06] shrink-0 inline-flex items-center justify-center transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            }
          >
            {displayedVolume === 0 ? (
              <svg
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                <line x1="23" y1="9" x2="17" y2="15" />
                <line x1="17" y1="9" x2="23" y2="15" />
              </svg>
            ) : displayedVolume < 0.5 ? (
              <svg
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
              </svg>
            ) : (
              <svg
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
                <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
              </svg>
            )}
          </button>
          {volumeAdjustable && (
            <div className="hidden min-[460px]:flex items-center w-14 sm:w-16 min-w-0">
              <input
                type="range"
                min={0}
                max={1}
                step={0.02}
                value={displayedVolume}
                onChange={onVolumeChange}
                onPointerUp={(e) => e.currentTarget.blur()}
                aria-label="Audio volume"
                aria-valuetext={`${volumePct}%`}
                title={`Volume: ${volumePct}%`}
                style={{
                  background: `linear-gradient(to right, #CBD5E1 0%, #CBD5E1 ${volumePct}%, rgba(255,255,255,0.14) ${volumePct}%, rgba(255,255,255,0.14) 100%)`,
                }}
                className="sc-volume-range w-full min-w-0 h-1 rounded-full cursor-pointer"
              />
            </div>
          )}
        </div>
      </div>

      {onMobilePlay && (
        <button
          type="button"
          onClick={(e) => {
            e.currentTarget.blur();
            onMobilePlay();
          }}
          className="sm:hidden btn-accent w-full h-12 rounded-xl text-sm font-bold text-white shadow-[0_8px_24px_rgba(37,99,235,0.35)] cursor-pointer inline-flex items-center justify-center gap-2 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#06080C]"
        >
          <svg
            width="14"
            height="14"
            viewBox="0 0 24 24"
            fill="currentColor"
            aria-hidden="true"
            className="shrink-0"
          >
            <polygon points="12 2 16.5 7.5 7.5 7.5" />
            <polygon points="12 22 16.5 16.5 7.5 16.5" />
            <polygon points="2 12 7.5 7.5 7.5 16.5" />
            <polygon points="22 12 16.5 7.5 16.5 16.5" />
          </svg>
          <span>Play</span>
        </button>
      )}

      {!(hideDesktopExport && hideMobileExport) && (
        <button
          type="button"
          disabled={downloading}
          aria-busy={downloading || undefined}
          onClick={(e) => {
            if (e.detail > 0) e.currentTarget.blur();
            onDownloadZip();
          }}
          title="Export this song & chart folder (.zip) for StepMania"
          className={
            hideDesktopExport
              ? "sm:hidden w-full min-h-[44px] py-2.5 rounded-lg sc-card-elev border-[#334155] text-[#F8FAFC] hover:border-white/25 text-xs font-semibold transition cursor-pointer disabled:opacity-60 disabled:cursor-not-allowed inline-flex items-center justify-center gap-1.5 whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              : hideMobileExport
                ? "hidden sm:inline-flex w-full py-2 rounded-lg sc-card-elev border-[#334155] text-[#F8FAFC] hover:border-white/25 text-xs font-semibold transition cursor-pointer disabled:opacity-60 disabled:cursor-not-allowed items-center justify-center gap-1.5 whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                : "w-full min-h-[44px] sm:min-h-0 py-2.5 sm:py-2 rounded-lg sc-card-elev border-[#334155] text-[#F8FAFC] hover:border-white/25 text-xs font-semibold transition cursor-pointer disabled:opacity-60 disabled:cursor-not-allowed inline-flex items-center justify-center gap-1.5 whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          }
        >
          <svg
            width="13"
            height="13"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
            <polyline points="7 10 12 15 17 10" />
            <line x1="12" y1="15" x2="12" y2="3" />
          </svg>
          <span>{downloading ? "Exporting…" : "Export Chart"}</span>
        </button>
      )}
    </div>
  );
}
