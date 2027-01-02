import { useEffect, useState } from "react";
import { formatSignedOffsetMs } from "@chart/chartConstants";
import { PauseIcon, PlayIcon } from "./Icons";
import {
  useSongTimingPreview,
  type SongBeatPulse,
} from "../hooks/useSongTimingPreview";
import type { PreviewPlaybackState } from "../services/previewAudio";

export interface SongTimingPanelViewProps {
  open: boolean;
  panelId: string;
  effectiveOffsetMs: number;
  offsetDeltaMs: number;
  minDeltaMs: number;
  maxDeltaMs: number;
  disabled: boolean;
  previewDisabled: boolean;
  canPreview: boolean;
  previewState: PreviewPlaybackState;
  beatPulse: SongBeatPulse;
  previewError: string | null;
  reducedMotion?: boolean;
  onToggleOpen: () => void;
  onTogglePreview: () => void;
  onStepDelta: (deltaMs: number) => void;
  onResetDelta: () => void;
}

export interface SongTimingPanelProps {
  open: boolean;
  panelId: string;
  audioUrl: string;
  smText: string;
  durationSec: number;
  effectiveOffsetMs: number;
  globalAudioOffsetMs: number;
  offsetDeltaMs: number;
  minDeltaMs: number;
  maxDeltaMs: number;
  disabled: boolean;
  previewDisabled: boolean;
  onToggleOpen: () => void;
  onStepDelta: (deltaMs: number) => void;
  onResetDelta: () => void;
}

const MEASURE_BEATS = [0, 1, 2, 3] as const;

function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState<boolean>(() => {
    if (typeof window === "undefined" || !window.matchMedia) return false;
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  });

  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReduced(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReduced(e.matches);
    mq.addEventListener?.("change", onChange);
    return () => mq.removeEventListener?.("change", onChange);
  }, []);

  return reduced;
}

/**
 * Pure presentational view of the Song Timing accordion (isolated so beat-pulse
 * frames never re-render parent SongEditSheet inputs or actions).
 */
export function SongTimingPanelView({
  open,
  panelId,
  effectiveOffsetMs,
  offsetDeltaMs,
  minDeltaMs,
  maxDeltaMs,
  disabled,
  previewDisabled,
  canPreview,
  previewState,
  beatPulse,
  previewError,
  reducedMotion = false,
  onToggleOpen,
  onTogglePreview,
  onStepDelta,
  onResetDelta,
}: SongTimingPanelViewProps) {
  const isPlaying = previewState === "playing";
  const isLoading = previewState === "loading";
  const isActive = isPlaying || isLoading;
  const clampedPulse = Number.isFinite(beatPulse.pulse)
    ? Math.max(0, Math.min(1, beatPulse.pulse))
    : 0;

  return (
    <div className="rounded-2xl bg-[#0C1019] border border-white/[0.08] overflow-hidden">
      <button
        type="button"
        disabled={disabled}
        aria-expanded={open}
        aria-controls={open ? panelId : undefined}
        onClick={onToggleOpen}
        className={`w-full min-h-[48px] px-3.5 flex items-center justify-between gap-3 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 ${
          open ? "rounded-t-2xl" : "rounded-2xl"
        }`}
      >
        <span className="text-[14px] font-medium text-[#E2E8F0]">
          Song Timing
        </span>
        <span className="inline-flex items-center gap-2">
          <span className="text-[13px] font-semibold sc-mono tabular-nums text-[#F8FAFC]">
            {formatSignedOffsetMs(effectiveOffsetMs)}
          </span>
          <svg
            width="14"
            height="14"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
            className={`text-[#94A3B8] transition-transform ${
              open ? "rotate-180" : ""
            }`}
          >
            <polyline points="6 9 12 15 18 9" />
          </svg>
        </span>
      </button>
      <span
        className="sr-only"
        role="status"
        aria-live="polite"
        aria-atomic="true"
      >
        Song timing {formatSignedOffsetMs(effectiveOffsetMs)}
      </span>

      {open && (
        <div
          id={panelId}
          className="px-3.5 pb-3.5 pt-2.5 border-t border-white/[0.07] space-y-2.5"
        >
          {canPreview && (
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={disabled || previewDisabled}
                aria-busy={isLoading || undefined}
                aria-label={
                  isPlaying
                    ? "Stop song timing"
                    : isLoading
                      ? "Loading… song timing"
                      : "Listen to song timing"
                }
                onClick={onTogglePreview}
                className={`min-w-[118px] min-h-[44px] px-3 rounded-xl border text-[13px] font-medium whitespace-nowrap inline-flex items-center justify-center gap-1.5 shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                  isActive
                    ? "bg-[#1E293B] border-[#38BDF8]/50 text-[#F8FAFC]"
                    : "bg-[#131927] border-white/[0.12] text-[#E2E8F0] hover:text-[#F8FAFC]"
                }`}
              >
                {isLoading ? (
                  <span
                    aria-hidden="true"
                    className="w-3.5 h-3.5 rounded-full border-2 border-[#38BDF8]/30 border-t-[#38BDF8] animate-spin"
                  />
                ) : isPlaying ? (
                  <PauseIcon />
                ) : (
                  <PlayIcon />
                )}
                <span>
                  {isPlaying ? "Stop" : isLoading ? "Loading…" : "Listen"}
                </span>
              </button>

              {/* 4-beat live measure pulse indicator aligned 1:1 with PlayAlongScreen */}
              <div
                aria-hidden="true"
                className="flex-1 min-w-0 min-h-[44px] rounded-xl bg-[#070A10] border border-white/[0.08] px-2 flex items-center justify-around"
              >
                {MEASURE_BEATS.map((idx) => {
                  const isCurrent = isPlaying && beatPulse.beatIndex === idx;
                  const strength = isCurrent ? clampedPulse : 0;
                  const isDownbeat = idx === 0;
                  const scale =
                    isCurrent && !reducedMotion ? 1 + 0.45 * strength : 1;
                  const activeColor = isDownbeat ? "#38BDF8" : "#E2E8F0";
                  const glowColor = isDownbeat
                    ? "rgba(56, 189, 248, 0.72)"
                    : "rgba(226, 232, 240, 0.55)";
                  return (
                    <span
                      key={idx}
                      className="w-6 h-6 inline-flex items-center justify-center"
                    >
                      <span
                        className={`rounded-full will-change-transform ${
                          isDownbeat ? "w-3 h-3" : "w-2.5 h-2.5"
                        }`}
                        style={{
                          transform: `scale(${scale.toFixed(3)})`,
                          backgroundColor: isCurrent
                            ? activeColor
                            : isDownbeat
                              ? "rgba(148, 163, 184, 0.34)"
                              : "rgba(148, 163, 184, 0.22)",
                          boxShadow:
                            !reducedMotion && strength > 0.08
                              ? `0 0 ${(12 * strength).toFixed(1)}px ${glowColor}`
                              : "none",
                          opacity: isCurrent
                            ? reducedMotion
                              ? 1
                              : 0.65 + 0.35 * strength
                            : 1,
                        }}
                      />
                    </span>
                  );
                })}
              </div>
            </div>
          )}

          <div
            role="status"
            aria-live="polite"
            aria-atomic="true"
            className={
              previewError
                ? "rounded-xl bg-[#070A10] border border-white/[0.09] px-3 py-2 text-[12px] text-[#CBD5E1]"
                : "sr-only"
            }
          >
            {previewError ?? ""}
          </div>

          <div
            role="group"
            aria-label="Song timing"
            className="grid grid-cols-3 gap-2"
          >
            <button
              type="button"
              aria-label="Decrease song timing (−5 ms)"
              disabled={disabled || offsetDeltaMs <= minDeltaMs}
              onClick={() => onStepDelta(-5)}
              className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold sc-mono tabular-nums text-[#E2E8F0] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              −5 ms
            </button>
            <button
              type="button"
              aria-label="Reset song timing"
              disabled={disabled || offsetDeltaMs === 0}
              onClick={onResetDelta}
              className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-medium text-[#CBD5E1] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              Reset
            </button>
            <button
              type="button"
              aria-label="Increase song timing (+5 ms)"
              disabled={disabled || offsetDeltaMs >= maxDeltaMs}
              onClick={() => onStepDelta(5)}
              className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold sc-mono tabular-nums text-[#E2E8F0] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              +5 ms
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

/**
 * Self-contained Song Timing accordion that owns the 60/120fps preview hook so
 * live beat-pulse ticks never re-render parent SongEditSheet inputs or actions.
 */
export function SongTimingPanel({
  open,
  panelId,
  audioUrl,
  smText,
  durationSec,
  effectiveOffsetMs,
  globalAudioOffsetMs,
  offsetDeltaMs,
  minDeltaMs,
  maxDeltaMs,
  disabled,
  previewDisabled,
  onToggleOpen,
  onStepDelta,
  onResetDelta,
}: SongTimingPanelProps) {
  const reducedMotion = usePrefersReducedMotion();
  const canPreview = Boolean(audioUrl);
  const { previewState, beatPulse, previewError, togglePreview } =
    useSongTimingPreview({
      audioUrl,
      smText,
      durationSec,
      songOffsetSec: effectiveOffsetMs / 1000,
      globalAudioOffsetMs,
      active: open && canPreview,
      disabled: !open || disabled || previewDisabled,
    });

  return (
    <SongTimingPanelView
      open={open}
      panelId={panelId}
      effectiveOffsetMs={effectiveOffsetMs}
      offsetDeltaMs={offsetDeltaMs}
      minDeltaMs={minDeltaMs}
      maxDeltaMs={maxDeltaMs}
      disabled={disabled}
      previewDisabled={previewDisabled}
      canPreview={canPreview}
      previewState={previewState}
      beatPulse={beatPulse}
      previewError={previewError}
      reducedMotion={reducedMotion}
      onToggleOpen={onToggleOpen}
      onTogglePreview={togglePreview}
      onStepDelta={onStepDelta}
      onResetDelta={onResetDelta}
    />
  );
}
