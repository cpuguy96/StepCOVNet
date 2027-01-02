import { useEffect, useId, useRef, useState } from "react";
import type { ScrollDirection } from "./ChartCanvasRenderer";
import { DifficultyStepper } from "./DifficultyStepper";
import { DifficultyStrip } from "./DifficultyStrip";
import {
  DIFF_DOT_COLORS,
  DIFF_TONAL_TEXT,
  formatSec,
  formatSpeed,
  MAX_SPEED,
  MIN_SPEED,
  SPEED_STEP,
  stepTrackIndex,
  type ChartTrackOption,
  type DifficultyChoice,
} from "./chartConstants";
import type { DifficultyName } from "./SmParser";

export interface MobileBeforeOverlayProps {
  title: string;
  bpm: number;
  totalSec: number;
  charts: ReadonlyArray<DifficultyChoice>;
  activeDifficulty: DifficultyName;
  speed: number;
  scrollDirection: ScrollDirection;
  isMuted: boolean;
  onBack: () => void;
  onSelectDifficulty: (difficulty: DifficultyName) => void;
  onPlay: () => void;
  onOpenOptions: () => void;
}

/**
 * Mobile Web Full-Screen Before Start: empty 0:00 track behind --sc-scrim,
 * quiet top-left ‹ Back only (zero redundant top HUD/progress bar), and centered Ready Card.
 */
export function MobileBeforeOverlay({
  title,
  bpm,
  totalSec,
  charts,
  activeDifficulty,
  speed,
  scrollDirection,
  isMuted,
  onBack,
  onSelectDifficulty,
  onPlay,
  onOpenOptions,
}: MobileBeforeOverlayProps) {
  const isDown = scrollDirection === "down";
  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={title}
      className="absolute inset-0 z-20 flex flex-col justify-between bg-[#06080C]/60 backdrop-blur-[2px] pt-[max(0.5rem,env(safe-area-inset-top))] pb-[max(2.25rem,env(safe-area-inset-bottom))] pl-[max(1rem,env(safe-area-inset-left))] pr-[max(1rem,env(safe-area-inset-right))]"
      style={{ touchAction: "manipulation" }}
    >
      <div className="flex items-center justify-between">
        <button
          type="button"
          onClick={onBack}
          aria-label="Back"
          className="min-w-[44px] h-11 px-3 rounded-xl border border-white/[0.1] bg-[#0B0F17]/80 text-[#E2E8F0] hover:text-[#F8FAFC] inline-flex items-center justify-center gap-1.5 text-sm font-medium active:bg-white/[0.08] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
        >
          <svg
            width="16"
            height="16"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <polyline points="15 18 9 12 15 6" />
          </svg>
          <span>Back</span>
        </button>
      </div>

      <div className="w-full max-w-[320px] mx-auto rounded-2xl bg-[#0B101C]/96 border border-white/[0.14] p-4 space-y-4 shadow-2xl">
        <div className="text-center space-y-1">
          <h2 className="text-base font-bold text-[#F8FAFC] leading-snug [text-wrap:balance] line-clamp-2">
            {title}
          </h2>
          <div className="text-xs sc-mono tabular-nums text-[#94A3B8]">
            {Math.round(bpm)} BPM
            {totalSec > 0 ? ` · ${formatSec(totalSec)}` : ""}
          </div>
        </div>

        <DifficultyStepper
          charts={charts}
          selected={activeDifficulty}
          onSelect={onSelectDifficulty}
        />

        <div className="space-y-2 pt-0.5">
          <button
            type="button"
            onClick={onPlay}
            className="btn-accent w-full h-12 rounded-xl text-sm font-bold text-white shadow-lg cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0B101C]"
          >
            Play
          </button>
          <button
            type="button"
            onClick={onOpenOptions}
            className="w-full min-h-[44px] px-3.5 rounded-xl bg-[#131927] border border-white/[0.12] text-xs text-[#E2E8F0] flex items-center justify-between cursor-pointer active:bg-white/[0.08] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <span className="inline-flex items-center gap-2 font-semibold">
              <svg
                width="14"
                height="14"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <line x1="4" y1="21" x2="4" y2="14" />
                <line x1="4" y1="10" x2="4" y2="3" />
                <line x1="12" y1="21" x2="12" y2="12" />
                <line x1="12" y1="8" x2="12" y2="3" />
                <line x1="20" y1="21" x2="20" y2="16" />
                <line x1="20" y1="12" x2="20" y2="3" />
                <line x1="1" y1="14" x2="7" y2="14" />
                <line x1="9" y1="8" x2="15" y2="8" />
                <line x1="17" y1="16" x2="23" y2="16" />
              </svg>
              <span>Options</span>
            </span>
            <span className="inline-flex items-center gap-1.5 sc-mono tabular-nums text-[#94A3B8]">
              {isMuted && <span className="text-[#CBD5E1]">Muted</span>}
              <span>{formatSpeed(speed)}</span>
              <span>
                {isDown ? "↓" : "↑"} {isDown ? "Down" : "Up"}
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
              >
                <polyline points="9 18 15 12 9 6" />
              </svg>
            </span>
          </button>
        </div>
      </div>

      <div className="h-4" aria-hidden="true" />
    </div>
  );
}

export interface MobilePauseOptionsOverlayProps {
  mode: "pause" | "options";
  source: "before" | "pause";
  title: string;
  charts: ReadonlyArray<DifficultyChoice>;
  activeDifficulty: DifficultyName;
  meter?: number;
  tracks?: ReadonlyArray<ChartTrackOption>;
  activeTrackId?: string;
  speed: number;
  scrollDirection: ScrollDirection;
  isMuted: boolean;
  onResume: () => void;
  onRestart: () => void;
  onBackToSongs: () => void;
  onOpenOptions: () => void;
  onCloseOptions: () => void;
  onStepSpeed: (delta: number) => void;
  onSetDirection: (dir: ScrollDirection) => void;
  onSetMuted: (muted: boolean) => void;
  onCommitChanges: (next: {
    difficulty: DifficultyName;
    trackId?: string;
    shouldRestartPlay: boolean;
  }) => void;
}

/**
 * Mobile Web Full-Viewport Pause (3-row card) -> Options sheet (180px zero-shift rail,
 * hairline-only grouping, Gestalt Common Region inset box for mid-song Difficulty + Song).
 */
export function MobilePauseOptionsOverlay({
  mode,
  source,
  title,
  charts,
  activeDifficulty,
  meter,
  tracks,
  activeTrackId,
  speed,
  scrollDirection,
  isMuted,
  onResume,
  onRestart,
  onBackToSongs,
  onOpenOptions,
  onCloseOptions,
  onStepSpeed,
  onSetDirection,
  onSetMuted,
  onCommitChanges,
}: MobilePauseOptionsOverlayProps) {
  const [stagedDiff, setStagedDiff] = useState<DifficultyName>(activeDifficulty);
  const [stagedTrackId, setStagedTrackId] = useState<string | undefined>(
    activeTrackId,
  );

  useEffect(() => {
    setStagedDiff(activeDifficulty);
    setStagedTrackId(activeTrackId);
  }, [activeDifficulty, activeTrackId, mode, source]);

  const hasTracks = Boolean(tracks && tracks.length > 1);
  const stagedTrackIdx = hasTracks && tracks
    ? Math.max(
        0,
        tracks.findIndex((t) => t.id === stagedTrackId),
      )
    : 0;
  const stagedTrack = hasTracks && tracks ? tracks[stagedTrackIdx] : null;
  const midSong = source === "pause";
  const diffChanged = midSong && stagedDiff !== activeDifficulty;
  const songChanged =
    Boolean(hasTracks && stagedTrackId && stagedTrackId !== activeTrackId);
  const willRestart = midSong && (diffChanged || songChanged);

  if (mode === "pause") {
    return (
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Paused"
        className="absolute inset-0 z-30 flex items-center justify-center bg-[#06080C]/75 backdrop-blur-[2px] px-4 pt-[max(1rem,env(safe-area-inset-top))] pb-[max(2.25rem,env(safe-area-inset-bottom))]"
        style={{ touchAction: "manipulation" }}
      >
        <div className="w-full max-w-[316px] rounded-2xl bg-[#0B101C]/96 border border-white/[0.14] p-4 space-y-3.5 shadow-2xl">
          <div className="text-center space-y-1.5">
            <div className="text-base font-bold text-[#F8FAFC]">Paused</div>
            <div className="text-sm font-medium text-[#CBD5E1] leading-snug [text-wrap:balance] line-clamp-2">
              {title}
            </div>
            <div className="inline-flex items-center gap-1.5 text-xs">
              <span
                className={`w-1.5 h-1.5 rounded-full shrink-0 ${DIFF_DOT_COLORS[activeDifficulty]}`}
                aria-hidden="true"
              />
              <span className={`font-semibold ${DIFF_TONAL_TEXT[activeDifficulty]}`}>
                {activeDifficulty}
              </span>
              {meter !== undefined && (
                <span className="px-1.5 py-0.5 rounded bg-white/[0.08] sc-mono tabular-nums text-[#F8FAFC] leading-none">
                  Lv {meter}
                </span>
              )}
            </div>
          </div>

          <div className="space-y-2.5">
            <button
              type="button"
              onClick={onResume}
              className="btn-accent w-full h-12 rounded-xl text-sm font-bold text-white cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0B101C]"
            >
              Resume
            </button>

            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={onRestart}
                className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.14] text-xs font-semibold text-[#E2E8F0] inline-flex items-center justify-center gap-1.5 cursor-pointer active:bg-white/[0.08] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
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
                >
                  <polyline points="1 4 1 10 7 10" />
                  <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />
                </svg>
                <span>Restart</span>
              </button>
              <button
                type="button"
                onClick={onOpenOptions}
                className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.14] text-xs font-semibold text-[#E2E8F0] inline-flex items-center justify-center gap-1.5 cursor-pointer active:bg-white/[0.08] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <line x1="4" y1="21" x2="4" y2="14" />
                  <line x1="4" y1="10" x2="4" y2="3" />
                  <line x1="12" y1="21" x2="12" y2="12" />
                  <line x1="12" y1="8" x2="12" y2="3" />
                  <line x1="20" y1="21" x2="20" y2="16" />
                  <line x1="20" y1="12" x2="20" y2="3" />
                  <line x1="1" y1="14" x2="7" y2="14" />
                  <line x1="9" y1="8" x2="15" y2="8" />
                  <line x1="17" y1="16" x2="23" y2="16" />
                </svg>
                <span>Options</span>
              </button>
            </div>

            <button
              type="button"
              onClick={onBackToSongs}
              className="w-full min-h-[44px] rounded-xl bg-[#0B0F18] border border-white/[0.1] text-xs font-medium text-[#E2E8F0] hover:text-[#F8FAFC] active:bg-white/[0.08] inline-flex items-center justify-center gap-1.5 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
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
              >
                <polyline points="15 18 9 12 15 6" />
              </svg>
              <span>Back to songs</span>
            </button>
          </div>
        </div>
      </div>
    );
  }

  const showDifficultyRow = midSong && charts.length > 1;
  const showSongRow = hasTracks && Boolean(stagedTrack);
  const showSecondSection = showDifficultyRow || showSongRow;

  const stepStagedSong = (delta: number) => {
    if (!tracks || tracks.length <= 1) return;
    const nextIdx = stepTrackIndex(stagedTrackIdx, delta, tracks.length);
    if (nextIdx >= 0) {
      setStagedTrackId(tracks[nextIdx].id);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Options"
      className="absolute inset-0 z-30 flex items-center justify-center bg-[#06080C]/75 backdrop-blur-[2px] px-3 min-[360px]:px-4 pt-[max(1rem,env(safe-area-inset-top))] pb-[max(2.25rem,env(safe-area-inset-bottom))] overflow-y-auto"
      style={{ touchAction: "manipulation" }}
    >
      <div className="my-auto w-full max-w-[332px] rounded-2xl bg-[#0B101C]/96 border border-white/[0.14] p-3.5 min-[360px]:p-4 space-y-4 shadow-2xl">
        {/* Top bar: ‹ Back morphs to Cancel when dirty (0px shift) */}
        <div className="grid grid-cols-[1fr_auto_1fr] items-center">
          <button
            type="button"
            onClick={() => {
              setStagedDiff(activeDifficulty);
              setStagedTrackId(activeTrackId);
              onCloseOptions();
            }}
            className="justify-self-start min-w-[44px] h-11 px-3 rounded-xl border border-white/[0.1] bg-[#0B0F17]/80 text-[#E2E8F0] hover:text-[#F8FAFC] inline-flex items-center justify-center gap-1 text-xs font-medium active:bg-white/[0.08] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            {!willRestart && (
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
              >
                <polyline points="15 18 9 12 15 6" />
              </svg>
            )}
            <span>{willRestart ? "Cancel" : "Back"}</span>
          </button>
          <span className="text-base font-bold text-[#F8FAFC]">Options</span>
          <span />
        </div>

        {/* Live controls: crisp 14px labels + 180px zero-shift rail (no floating Playback header) */}
        <div className="space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-sm font-medium text-[#E2E8F0]">
              Scroll Speed
            </span>
            <div className="shrink-0 w-[156px] min-[360px]:w-[180px] flex items-center rounded-lg overflow-hidden bg-[#070A10] border border-white/[0.12] sc-mono tabular-nums text-xs">
              <button
                type="button"
                disabled={speed <= MIN_SPEED}
                onClick={() => onStepSpeed(-SPEED_STEP)}
                aria-label="Decrease scroll speed"
                className="w-11 shrink-0 h-11 rounded-l-lg flex items-center justify-center border-r border-white/[0.08] text-base text-[#E2E8F0] cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
              >
                −
              </button>
              <span
                aria-live="polite"
                className="flex-1 text-center font-semibold text-[#F8FAFC]"
              >
                {formatSpeed(speed)}
              </span>
              <button
                type="button"
                disabled={speed >= MAX_SPEED}
                onClick={() => onStepSpeed(SPEED_STEP)}
                aria-label="Increase scroll speed"
                className="w-11 shrink-0 h-11 rounded-r-lg flex items-center justify-center border-l border-white/[0.08] text-base text-[#E2E8F0] cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
              >
                +
              </button>
            </div>
          </div>

          <div className="flex items-center justify-between gap-2">
            <span className="text-sm font-medium text-[#E2E8F0]">Direction</span>
            <div className="shrink-0 w-[156px] min-[360px]:w-[180px] grid grid-cols-2 rounded-lg overflow-hidden bg-[#070A10] border border-white/[0.12] divide-x divide-white/[0.08]">
              <button
                type="button"
                aria-pressed={scrollDirection === "up"}
                onClick={() => onSetDirection("up")}
                className={`min-h-[44px] h-11 text-xs rounded-l-lg cursor-pointer transition inline-flex items-center justify-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 ${
                  scrollDirection === "up"
                    ? "bg-[#1E293B] text-[#F8FAFC] font-semibold"
                    : "text-[#94A3B8] font-medium"
                }`}
              >
                <span aria-hidden="true">↑</span>
                <span>Up</span>
              </button>
              <button
                type="button"
                aria-pressed={scrollDirection === "down"}
                onClick={() => onSetDirection("down")}
                className={`min-h-[44px] h-11 text-xs rounded-r-lg cursor-pointer transition inline-flex items-center justify-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 ${
                  scrollDirection === "down"
                    ? "bg-[#1E293B] text-[#F8FAFC] font-semibold"
                    : "text-[#94A3B8] font-medium"
                }`}
              >
                <span aria-hidden="true">↓</span>
                <span>Down</span>
              </button>
            </div>
          </div>

          <div className="flex items-center justify-between gap-2">
            <span className="text-sm font-medium text-[#E2E8F0]">Sound</span>
            <div className="shrink-0 w-[156px] min-[360px]:w-[180px] grid grid-cols-2 rounded-lg overflow-hidden bg-[#070A10] border border-white/[0.12] divide-x divide-white/[0.08]">
              <button
                type="button"
                aria-pressed={!isMuted}
                onClick={() => onSetMuted(false)}
                className={`min-h-[44px] h-11 text-xs rounded-l-lg cursor-pointer transition inline-flex items-center justify-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 ${
                  !isMuted
                    ? "bg-[#1E293B] text-[#F8FAFC] font-semibold"
                    : "text-[#94A3B8] font-medium"
                }`}
              >
                <span>On</span>
              </button>
              <button
                type="button"
                aria-pressed={isMuted}
                onClick={() => onSetMuted(true)}
                className={`min-h-[44px] h-11 text-xs rounded-r-lg cursor-pointer transition inline-flex items-center justify-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 ${
                  isMuted
                    ? "bg-[#1E293B] text-[#F8FAFC] font-semibold"
                    : "text-[#94A3B8] font-medium"
                }`}
              >
                <span>Off</span>
              </button>
            </div>
          </div>
        </div>

        {/* Hairline + Gestalt Common Region inset group for restart-causing controls */}
        {showSecondSection && (
          <div className="pt-3.5 border-t border-white/[0.08]">
            {midSong ? (
              <div className="space-y-2">
                <div
                  className={`rounded-xl p-2.5 min-[360px]:p-3 space-y-3 bg-[#06080C]/75 border transition-colors ${
                    willRestart ? "border-[#F59E0B]/50" : "border-white/[0.08]"
                  }`}
                >
                  {showDifficultyRow && (
                    <div className="flex flex-col gap-1.5 min-[360px]:flex-row min-[360px]:items-center min-[360px]:justify-between min-[360px]:gap-2">
                      <span className="text-sm font-medium text-[#E2E8F0]">
                        Difficulty
                      </span>
                      <DifficultyStepper
                        charts={charts}
                        selected={stagedDiff}
                        onSelect={setStagedDiff}
                        compact
                        className="w-full min-[360px]:w-[180px]"
                        dirty={diffChanged}
                      />
                    </div>
                  )}

                  {showSongRow && stagedTrack && (
                    <div className="space-y-1.5">
                      <div className="text-sm font-medium text-[#E2E8F0]">
                        Song
                      </div>
                      <div
                        className={`w-full flex items-stretch rounded-lg overflow-hidden bg-[#070A10] border text-[#E2E8F0] ${
                          songChanged
                            ? "border-[#F59E0B]/60"
                            : "border-white/[0.12]"
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => stepStagedSong(-1)}
                          aria-label="Previous song"
                          className="w-11 shrink-0 min-h-[44px] rounded-l-lg flex items-center justify-center border-r border-white/[0.08] cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                        >
                          <svg
                            width="16"
                            height="16"
                            viewBox="0 0 24 24"
                            fill="none"
                            stroke="currentColor"
                            strokeWidth="2.2"
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            aria-hidden="true"
                          >
                            <polyline points="15 18 9 12 15 6" />
                          </svg>
                        </button>
                        <span
                          aria-live="polite"
                          className="flex-1 min-w-0 flex items-center justify-center text-center text-xs font-medium leading-snug px-2 py-2 [text-wrap:balance]"
                        >
                          {stagedTrack.title}
                        </span>
                        <button
                          type="button"
                          onClick={() => stepStagedSong(1)}
                          aria-label="Next song"
                          className="w-11 shrink-0 min-h-[44px] rounded-r-lg flex items-center justify-center border-l border-white/[0.08] cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                        >
                          <svg
                            width="16"
                            height="16"
                            viewBox="0 0 24 24"
                            fill="none"
                            stroke="currentColor"
                            strokeWidth="2.2"
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            aria-hidden="true"
                          >
                            <polyline points="9 18 15 12 9 6" />
                          </svg>
                        </button>
                      </div>
                    </div>
                  )}
                </div>

                <div
                  className={`text-xs leading-snug px-0.5 flex items-center gap-1.5 ${
                    willRestart ? "text-[#FBBF24]" : "text-[#94A3B8]"
                  }`}
                >
                  <svg
                    width="12"
                    height="12"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2.2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    aria-hidden="true"
                    className="shrink-0"
                  >
                    <polyline points="1 4 1 10 7 10" />
                    <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />
                  </svg>
                  <span>
                    {willRestart
                      ? songChanged
                        ? "Starts new song from the start"
                        : `Starts over on ${stagedDiff}`
                      : hasTracks
                        ? "Switching difficulty or song starts over"
                        : "Starts the song over"}
                  </span>
                </div>
              </div>
            ) : (
              showSongRow &&
              stagedTrack && (
                <div className="space-y-1.5">
                  <div className="text-sm font-medium text-[#E2E8F0]">Song</div>
                  <div className="w-full flex items-stretch rounded-lg overflow-hidden bg-[#070A10] border border-white/[0.12] text-[#E2E8F0]">
                    <button
                      type="button"
                      onClick={() => stepStagedSong(-1)}
                      aria-label="Previous song"
                      className="w-11 shrink-0 min-h-[44px] rounded-l-lg flex items-center justify-center border-r border-white/[0.08] cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                    >
                      <svg
                        width="16"
                        height="16"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2.2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        aria-hidden="true"
                      >
                        <polyline points="15 18 9 12 15 6" />
                      </svg>
                    </button>
                    <span
                      aria-live="polite"
                      className="flex-1 min-w-0 flex items-center justify-center text-center text-xs font-medium leading-snug px-2 py-2 [text-wrap:balance]"
                    >
                      {stagedTrack.title}
                    </span>
                    <button
                      type="button"
                      onClick={() => stepStagedSong(1)}
                      aria-label="Next song"
                      className="w-11 shrink-0 min-h-[44px] rounded-r-lg flex items-center justify-center border-l border-white/[0.08] cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                    >
                      <svg
                        width="16"
                        height="16"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2.2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        aria-hidden="true"
                      >
                        <polyline points="9 18 15 12 9 6" />
                      </svg>
                    </button>
                  </div>
                </div>
              )
            )}
          </div>
        )}

        <button
          type="button"
          onClick={() =>
            onCommitChanges({
              difficulty: stagedDiff,
              trackId: stagedTrackId,
              shouldRestartPlay: willRestart,
            })
          }
          className="btn-accent w-full h-12 rounded-xl text-sm font-semibold text-white cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0B101C]"
        >
          {!midSong ? "Done" : willRestart ? "Apply & restart" : "Resume"}
        </button>
      </div>
    </div>
  );
}

export interface DesktopInlinePauseCardProps {
  currentTime: number;
  totalSec: number;
  onResume: () => void;
  onRestart: () => void;
  onEnterFullScreen: () => void;
}

/**
 * Compact Desktop Inline Pause card: stays inside StudioWidget / Desktop Studio Right Stage
 * over a canvas-scoped scrim while the live h-8 toolbar, song strip / Studio sidebar, and
 * bottom ChartTransportRail (Volume slider) remain un-dimmed and directly clickable.
 */
export function DesktopInlinePauseCard({
  currentTime,
  totalSec,
  onResume,
  onRestart,
  onEnterFullScreen,
}: DesktopInlinePauseCardProps) {
  return (
    <div
      role="region"
      aria-label="Paused"
      className="absolute inset-0 z-20 flex items-center justify-center p-4 bg-[#06080C]/65 backdrop-blur-[2px]"
    >
      <div className="w-full max-w-[264px] rounded-2xl bg-[#0B101C]/96 border border-white/[0.14] p-4 space-y-3.5 shadow-2xl">
        <div className="text-center space-y-1">
          <div className="text-base font-bold text-[#F8FAFC]">Paused</div>
          <div className="text-xs sc-mono tabular-nums text-[#94A3B8]">
            {formatSec(currentTime)} / {formatSec(totalSec)}
          </div>
        </div>
        <div className="space-y-2">
          <button
            type="button"
            onClick={(e) => {
              if (e.detail > 0) e.currentTarget.blur();
              onResume();
            }}
            className="btn-accent w-full h-10 px-3 rounded-xl text-xs font-semibold text-white inline-flex items-center justify-center gap-2 whitespace-nowrap cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0B101C]"
          >
            <span>Resume</span>
            <kbd className="px-1.5 py-0.5 rounded bg-black/28 text-xs sc-mono text-[#F8FAFC] leading-none shrink-0">
              Space
            </kbd>
          </button>
          <button
            type="button"
            onClick={(e) => {
              if (e.detail > 0) e.currentTarget.blur();
              onRestart();
            }}
            title="Restart song (Shift+R)"
            aria-keyshortcuts="Shift+R"
            className="w-full h-9 px-3 rounded-xl bg-[#131927] border border-white/[0.14] hover:border-white/[0.24] text-xs font-medium text-[#E2E8F0] inline-flex items-center justify-center gap-1.5 whitespace-nowrap cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
              <polyline points="1 4 1 10 7 10" />
              <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />
            </svg>
            <span>Restart</span>
          </button>
          <button
            type="button"
            onClick={(e) => {
              if (e.detail > 0) e.currentTarget.blur();
              onEnterFullScreen();
            }}
            className="w-full h-9 px-3 rounded-xl text-xs font-medium text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] inline-flex items-center justify-center gap-1.5 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <svg
              width="13"
              height="13"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.1"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <polyline points="15 3 21 3 21 9" />
              <polyline points="9 21 3 21 3 15" />
              <line x1="21" y1="3" x2="14" y2="10" />
              <line x1="3" y1="21" x2="10" y2="14" />
            </svg>
            <span>Full screen</span>
          </button>
        </div>
      </div>
    </div>
  );
}

export interface DesktopFullPauseOverlayProps {
  title: string;
  charts: ReadonlyArray<DifficultyChoice>;
  activeDifficulty: DifficultyName;
  meter?: number;
  tracks?: ReadonlyArray<ChartTrackOption>;
  activeTrackId?: string;
  speed: number;
  scrollDirection: ScrollDirection;
  isMuted: boolean;
  volume: number;
  volumeAdjustable: boolean;
  onResume: () => void;
  onRestart: () => void;
  onExitFullHeight: () => void;
  onStepSpeed: (delta: number) => void;
  onSetDirection: (dir: ScrollDirection) => void;
  onToggleMute: () => void;
  onVolumeChange: (nextVol: number) => void;
  onApplyRestart: (next: {
    difficulty: DifficultyName;
    trackId?: string;
  }) => void;
}

export type DesktopFullPauseEscapeAction =
  | "close-song-menu"
  | "revert-staged"
  | "exit-full-height";

/**
 * Resolve Escape inside Full-Screen Desktop Pause:
 * 1. Close an open Song listbox first.
 * 2. Revert dirty staged difficulty/song edits before exiting.
 * 3. Otherwise exit full height cleanly into Inline Pause (Space resumes).
 */
export function resolveDesktopFullPauseEscapeAction(state: {
  songMenuOpen: boolean;
  willRestart: boolean;
}): DesktopFullPauseEscapeAction {
  if (state.songMenuOpen) return "close-song-menu";
  if (state.willRestart) return "revert-staged";
  return "exit-full-height";
}

/**
 * Full-Screen Desktop 2-column landscape Pause & settings overlay (580-616px).
 * Covers the Zen HUD behind full-viewport --sc-scrim; Space resumes cleanly,
 * Enter applies dirty staged edits, and Esc closes the Song menu, reverts dirty
 * staged edits, or exits full height into Inline Pause.
 */
export function DesktopFullPauseOverlay({
  title,
  charts,
  activeDifficulty,
  meter,
  tracks,
  activeTrackId,
  speed,
  scrollDirection,
  isMuted,
  volume,
  volumeAdjustable,
  onResume,
  onRestart,
  onExitFullHeight,
  onStepSpeed,
  onSetDirection,
  onToggleMute,
  onVolumeChange,
  onApplyRestart,
}: DesktopFullPauseOverlayProps) {
  const [stagedDiff, setStagedDiff] = useState<DifficultyName>(activeDifficulty);
  const [stagedTrackId, setStagedTrackId] = useState<string | undefined>(
    activeTrackId,
  );
  const [songMenuOpen, setSongMenuOpen] = useState(false);
  const [activeSongIdx, setActiveSongIdx] = useState(0);
  const dialogRef = useRef<HTMLDivElement>(null);
  const songMenuRef = useRef<HTMLDivElement>(null);
  const songTriggerRef = useRef<HTMLButtonElement>(null);
  const songOptionRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const songListboxId = useId();

  useEffect(() => {
    setStagedDiff(activeDifficulty);
    setStagedTrackId(activeTrackId);
    setSongMenuOpen(false);
  }, [activeDifficulty, activeTrackId]);

  useEffect(() => {
    dialogRef.current?.focus();
  }, []);

  useEffect(() => {
    if (!songMenuOpen) return;
    songOptionRefs.current[activeSongIdx]?.scrollIntoView?.({
      block: "nearest",
    });
  }, [songMenuOpen, activeSongIdx]);

  const hasTracks = Boolean(tracks && tracks.length > 1);
  useEffect(() => {
    if (!hasTracks && songMenuOpen) setSongMenuOpen(false);
  }, [hasTracks, songMenuOpen]);
  const selectedTrackIdx =
    hasTracks && tracks
      ? Math.max(
          0,
          tracks.findIndex(
            (t) => t.id === (stagedTrackId ?? activeTrackId ?? tracks[0]?.id),
          ),
        )
      : 0;
  const selectedTrack = hasTracks && tracks ? tracks[selectedTrackIdx] : undefined;
  const diffChanged = stagedDiff !== activeDifficulty;
  const songChanged =
    Boolean(hasTracks && stagedTrackId && stagedTrackId !== activeTrackId);
  const willRestart = diffChanged || songChanged;
  const displayedVol = isMuted ? 0 : Math.round(volume * 100);

  useEffect(() => {
    if (!songMenuOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      if (
        songMenuRef.current &&
        e.target instanceof Node &&
        !songMenuRef.current.contains(e.target)
      ) {
        setSongMenuOpen(false);
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [songMenuOpen]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      const isRangeInput =
        tag === "INPUT" && (target as HTMLInputElement).type === "range";
      const isFormField =
        (!isRangeInput && tag === "INPUT") ||
        tag === "SELECT" ||
        tag === "TEXTAREA";
      const menuActive = Boolean(songMenuOpen && hasTracks && tracks);

      if (e.code === "Escape") {
        if (!menuActive && isFormField) return;
        e.preventDefault();
        e.stopPropagation();
        const action = resolveDesktopFullPauseEscapeAction({
          songMenuOpen: menuActive,
          willRestart,
        });
        if (action === "close-song-menu") {
          setSongMenuOpen(false);
          songTriggerRef.current?.focus();
        } else if (action === "revert-staged") {
          setStagedDiff(activeDifficulty);
          setStagedTrackId(activeTrackId);
          dialogRef.current?.focus();
        } else {
          onExitFullHeight();
        }
        return;
      }

      if (menuActive && tracks) {
        if (e.code === "ArrowDown") {
          e.preventDefault();
          e.stopPropagation();
          setActiveSongIdx((idx) => Math.min(tracks.length - 1, idx + 1));
          return;
        }
        if (e.code === "ArrowUp") {
          e.preventDefault();
          e.stopPropagation();
          setActiveSongIdx((idx) => Math.max(0, idx - 1));
          return;
        }
        if (e.code === "Home") {
          e.preventDefault();
          e.stopPropagation();
          setActiveSongIdx(0);
          return;
        }
        if (e.code === "End") {
          e.preventDefault();
          e.stopPropagation();
          setActiveSongIdx(tracks.length - 1);
          return;
        }
        if (e.code === "Enter" || e.code === "Space") {
          e.preventDefault();
          e.stopPropagation();
          const chosen = tracks[activeSongIdx];
          if (chosen) setStagedTrackId(chosen.id);
          setSongMenuOpen(false);
          songTriggerRef.current?.focus();
          return;
        }
        if (e.code === "Tab") {
          setSongMenuOpen(false);
        }
      }
      if (isFormField) return;
      if (e.code === "Tab" && dialogRef.current) {
        const focusables = Array.from(
          dialogRef.current.querySelectorAll<HTMLElement>(
            'button:not([disabled]), input:not([disabled]), [tabindex]:not([tabindex="-1"])',
          ),
        ).filter((el) => el.offsetParent !== null);
        if (focusables.length > 0) {
          const first = focusables[0];
          const last = focusables[focusables.length - 1];
          const active = document.activeElement as HTMLElement | null;
          if (e.shiftKey) {
            if (!active || active === first || !dialogRef.current.contains(active)) {
              e.preventDefault();
              last.focus();
            }
          } else if (!active || active === last || !dialogRef.current.contains(active)) {
            e.preventDefault();
            first.focus();
          }
        }
        return;
      }
      if (e.code === "Space" && !willRestart) {
        const onInteractive = Boolean(
          target?.closest?.("button, a, [role='button']"),
        );
        if (onInteractive) return;
        e.preventDefault();
        e.stopPropagation();
        onResume();
        return;
      }
      if (e.code === "Enter" && willRestart) {
        const onInteractive = Boolean(
          target?.closest?.("button, a, [role='button']"),
        );
        if (onInteractive) return;
        e.preventDefault();
        e.stopPropagation();
        onApplyRestart({ difficulty: stagedDiff, trackId: stagedTrackId });
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [
    activeDifficulty,
    activeSongIdx,
    activeTrackId,
    hasTracks,
    onApplyRestart,
    onExitFullHeight,
    onResume,
    songMenuOpen,
    stagedDiff,
    stagedTrackId,
    tracks,
    willRestart,
  ]);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Paused"
      className="absolute inset-0 z-30 flex items-center justify-center p-6 bg-[#06080C]/75 backdrop-blur-[2px]"
    >
      <div
        ref={dialogRef}
        tabIndex={-1}
        className="w-full max-w-[616px] rounded-2xl bg-[#0B101C]/96 border border-white/[0.14] shadow-2xl grid grid-cols-1 sm:grid-cols-[228px_1fr] focus:outline-none"
      >
        {/* Left column: Context + Actions */}
        <div className="p-5 flex flex-col justify-between gap-4 border-b sm:border-b-0 sm:border-r border-white/[0.08] bg-[#06080C]/35 rounded-t-2xl sm:rounded-t-none sm:rounded-l-2xl">
          <div className="space-y-1.5">
            <div className="text-base font-bold text-[#F8FAFC]">Paused</div>
            <div className="text-sm font-medium text-[#CBD5E1] leading-snug [text-wrap:balance] line-clamp-2">
              {title}
            </div>
            <div className="pt-0.5 inline-flex items-center gap-1.5 text-xs">
              <span
                className={`w-1.5 h-1.5 rounded-full shrink-0 ${DIFF_DOT_COLORS[activeDifficulty]}`}
                aria-hidden="true"
              />
              <span className={`font-semibold ${DIFF_TONAL_TEXT[activeDifficulty]}`}>
                {activeDifficulty}
              </span>
              {meter !== undefined && (
                <span className="px-1.5 py-0.5 rounded bg-white/[0.08] sc-mono tabular-nums text-[#F8FAFC] leading-none">
                  Lv {meter}
                </span>
              )}
            </div>
          </div>

          <div className="space-y-2">
            <button
              type="button"
              onClick={(e) => {
                if (e.detail > 0) e.currentTarget.blur();
                if (willRestart) {
                  onApplyRestart({
                    difficulty: stagedDiff,
                    trackId: stagedTrackId,
                  });
                } else {
                  onResume();
                }
              }}
              className="btn-accent w-full h-10 px-3 rounded-lg text-xs font-semibold text-white inline-flex items-center justify-center gap-2 whitespace-nowrap cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0B101C]"
            >
              <span>{willRestart ? "Apply & restart" : "Resume"}</span>
              <kbd className="px-1.5 py-0.5 rounded bg-black/28 text-xs sc-mono text-[#F8FAFC] leading-none shrink-0">
                {willRestart ? "Enter" : "Space"}
              </kbd>
            </button>

            <button
              type="button"
              onClick={(e) => {
                if (e.detail > 0) e.currentTarget.blur();
                onRestart();
              }}
              title="Restart song (Shift+R)"
              aria-keyshortcuts="Shift+R"
              className="w-full h-9 px-3 rounded-lg bg-[#131927] border border-white/[0.14] hover:border-white/[0.24] text-xs font-medium text-[#E2E8F0] inline-flex items-center justify-center gap-1.5 whitespace-nowrap cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
                <polyline points="1 4 1 10 7 10" />
                <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />
              </svg>
              <span>Restart</span>
            </button>

            <button
              type="button"
              onClick={(e) => {
                if (e.detail > 0) e.currentTarget.blur();
                onExitFullHeight();
              }}
              title={willRestart ? "Exit full height" : "Exit full height (Esc)"}
              aria-keyshortcuts={willRestart ? undefined : "Escape"}
              className="w-full h-9 px-3 rounded-lg text-xs font-medium text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] inline-flex items-center justify-center gap-1.5 whitespace-nowrap cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              <svg
                width="13"
                height="13"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.1"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
                className="shrink-0"
              >
                <polyline points="4 14 10 14 10 20" />
                <polyline points="20 10 14 10 14 4" />
                <line x1="14" y1="10" x2="21" y2="3" />
                <line x1="3" y1="21" x2="10" y2="14" />
              </svg>
              <span>Exit full height</span>
              {!willRestart && (
                <kbd className="px-1.5 py-0.5 rounded bg-white/[0.08] text-xs sc-mono text-[#94A3B8] leading-none shrink-0">
                  Esc
                </kbd>
              )}
            </button>
          </div>
        </div>

        {/* Right column: Direct mouse+keyboard desktop controls (zero orphan sub-headers) */}
        <div className="p-5 space-y-4">
          <div className="space-y-3">
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="space-y-1">
                <span className="font-medium text-[#E2E8F0]">Scroll Speed</span>
                <div className="h-8 flex items-center rounded-lg overflow-hidden bg-[#070A10] border border-white/[0.14] sc-mono tabular-nums">
                  <button
                    type="button"
                    disabled={speed <= MIN_SPEED}
                    onClick={(e) => {
                      if (e.detail > 0) e.currentTarget.blur();
                      onStepSpeed(-SPEED_STEP);
                    }}
                    aria-label="Decrease scroll speed"
                    className="w-8 h-full rounded-l-lg flex items-center justify-center border-r border-white/[0.08] text-[#CBD5E1] hover:text-white cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                  >
                    −
                  </button>
                  <span
                    aria-live="polite"
                    className="flex-1 text-center font-semibold text-[#F8FAFC]"
                  >
                    {formatSpeed(speed)}
                  </span>
                  <button
                    type="button"
                    disabled={speed >= MAX_SPEED}
                    onClick={(e) => {
                      if (e.detail > 0) e.currentTarget.blur();
                      onStepSpeed(SPEED_STEP);
                    }}
                    aria-label="Increase scroll speed"
                    className="w-8 h-full rounded-r-lg flex items-center justify-center border-l border-white/[0.08] text-[#CBD5E1] hover:text-white cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                  >
                    +
                  </button>
                </div>
              </div>

              <div className="space-y-1">
                <span className="font-medium text-[#E2E8F0]">Direction</span>
                <div className="h-8 grid grid-cols-2 p-0.5 rounded-lg bg-[#070A10] border border-white/[0.14]">
                  <button
                    type="button"
                    aria-pressed={scrollDirection === "up"}
                    onClick={(e) => {
                      if (e.detail > 0) e.currentTarget.blur();
                      onSetDirection("up");
                    }}
                    className={`rounded-md text-xs cursor-pointer inline-flex items-center justify-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10 ${
                      scrollDirection === "up"
                        ? "bg-[#1E293B] text-[#F8FAFC] font-semibold"
                        : "text-[#94A3B8] font-medium"
                    }`}
                  >
                    <span aria-hidden="true">↑</span>
                    <span>Up</span>
                  </button>
                  <button
                    type="button"
                    aria-pressed={scrollDirection === "down"}
                    onClick={(e) => {
                      if (e.detail > 0) e.currentTarget.blur();
                      onSetDirection("down");
                    }}
                    className={`rounded-md text-xs cursor-pointer inline-flex items-center justify-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10 ${
                      scrollDirection === "down"
                        ? "bg-[#1E293B] text-[#F8FAFC] font-semibold"
                        : "text-[#94A3B8] font-medium"
                    }`}
                  >
                    <span aria-hidden="true">↓</span>
                    <span>Down</span>
                  </button>
                </div>
              </div>
            </div>

            {volumeAdjustable && (
              <div className="space-y-1 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-medium text-[#E2E8F0]">Volume</span>
                  <span className="sc-mono tabular-nums font-semibold text-[#F8FAFC]">
                    {displayedVol}%
                  </span>
                </div>
                <div className="h-8 px-2.5 rounded-lg bg-[#070A10] border border-white/[0.14] flex items-center gap-2.5">
                  <button
                    type="button"
                    onClick={(e) => {
                      if (e.detail > 0) e.currentTarget.blur();
                      onToggleMute();
                    }}
                    aria-label={isMuted ? "Unmute audio" : "Mute audio"}
                    title={
                      isMuted ? "Unmute audio (Shift+M)" : "Mute audio (Shift+M)"
                    }
                    className="rounded p-0.5 -m-0.5 text-[#CBD5E1] hover:text-white cursor-pointer shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  >
                    {displayedVol === 0 ? (
                      <svg
                        width="15"
                        height="15"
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
                    ) : (
                      <svg
                        width="15"
                        height="15"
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
                    )}
                  </button>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    step={2}
                    value={displayedVol}
                    onChange={(e) =>
                      onVolumeChange(Number.parseFloat(e.target.value) / 100)
                    }
                    onPointerUp={(e) => e.currentTarget.blur()}
                    aria-label="Audio volume"
                    style={{
                      background: `linear-gradient(to right, #CBD5E1 0%, #CBD5E1 ${displayedVol}%, rgba(255,255,255,0.14) ${displayedVol}%, rgba(255,255,255,0.14) 100%)`,
                    }}
                    className="sc-volume-range flex-1 w-full min-w-0 h-1 rounded-full cursor-pointer"
                  />
                </div>
              </div>
            )}
          </div>

          {/* Gestalt Common Region inset group binding Difficulty + Song unmistakably (0px shift) */}
          {(charts.length > 1 || hasTracks) && (
            <div className="space-y-2 pt-3.5 border-t border-white/[0.08]">
              <div
                className={`rounded-xl p-2.5 space-y-2.5 bg-[#06080C]/75 border transition-colors ${
                  willRestart ? "border-[#F59E0B]/50" : "border-white/[0.08]"
                }`}
              >
                {charts.length > 1 && (
                  <DifficultyStrip
                    charts={charts}
                    selected={stagedDiff}
                    onSelect={setStagedDiff}
                  />
                )}

                {hasTracks && tracks && selectedTrack && (
                  <div ref={songMenuRef} className="relative">
                    <button
                      ref={songTriggerRef}
                      type="button"
                      aria-label={`Song: ${selectedTrack.title}`}
                      aria-haspopup="listbox"
                      aria-expanded={songMenuOpen}
                      aria-controls={songMenuOpen ? songListboxId : undefined}
                      aria-activedescendant={
                        songMenuOpen
                          ? `${songListboxId}-opt-${activeSongIdx}`
                          : undefined
                      }
                      onClick={(e) => {
                        if (e.detail > 0) e.currentTarget.blur();
                        setActiveSongIdx(selectedTrackIdx);
                        setSongMenuOpen((v) => !v);
                      }}
                      onKeyDown={(e) => {
                        if (
                          !songMenuOpen &&
                          (e.code === "ArrowDown" || e.code === "ArrowUp")
                        ) {
                          e.preventDefault();
                          e.stopPropagation();
                          setActiveSongIdx(selectedTrackIdx);
                          setSongMenuOpen(true);
                        }
                      }}
                      className={`w-full min-h-[36px] px-3 py-1.5 rounded-lg bg-[#070A10] border text-left text-xs font-medium text-[#F8FAFC] flex items-center justify-between gap-2 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                        songChanged
                          ? "border-[#F59E0B]/60 hover:border-[#F59E0B]/80"
                          : songMenuOpen
                            ? "border-white/[0.24] bg-[#0B101C]"
                            : "border-white/[0.14] hover:border-white/[0.24]"
                      }`}
                    >
                      <span className="min-w-0 flex-1 inline-flex items-center gap-2">
                        <svg
                          width="13"
                          height="13"
                          viewBox="0 0 24 24"
                          fill="none"
                          stroke="#94A3B8"
                          strokeWidth="2"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          aria-hidden="true"
                          className="shrink-0"
                        >
                          <path d="M9 18V5l12-2v13" />
                          <circle cx="6" cy="18" r="3" />
                          <circle cx="18" cy="16" r="3" />
                        </svg>
                        <span className="min-w-0 flex-1 leading-snug line-clamp-2 [text-wrap:balance]">
                          {selectedTrack.title}
                        </span>
                      </span>
                      <span className="inline-flex items-center gap-1.5 shrink-0">
                        {selectedTrack.bpm ? (
                          <span className="sc-mono tabular-nums text-xs text-[#94A3B8]">
                            {Math.round(selectedTrack.bpm)} BPM
                          </span>
                        ) : null}
                        <svg
                          width="12"
                          height="12"
                          viewBox="0 0 24 24"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth="2.4"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          aria-hidden="true"
                          className={`text-[#94A3B8] transition-transform duration-150 ${
                            songMenuOpen ? "rotate-180 text-[#F8FAFC]" : ""
                          }`}
                        >
                          <polyline points="6 9 12 15 18 9" />
                        </svg>
                      </span>
                    </button>

                    {songMenuOpen && (
                      <ul
                        id={songListboxId}
                        role="listbox"
                        aria-label="Available songs"
                        className="absolute left-0 right-0 bottom-full mb-1.5 z-50 max-h-52 overflow-y-auto rounded-xl bg-[#0B101C]/98 backdrop-blur-md border border-white/[0.16] shadow-[0_20px_44px_-12px_rgba(0,0,0,0.85)] p-1.5 space-y-0.5"
                      >
                        {tracks.map((t, idx) => {
                          const isSelected = t.id === selectedTrack.id;
                          const isHighlighted = idx === activeSongIdx;
                          return (
                            <li key={t.id} role="none">
                              <button
                                ref={(el) => {
                                  songOptionRefs.current[idx] = el;
                                }}
                                id={`${songListboxId}-opt-${idx}`}
                                type="button"
                                role="option"
                                aria-selected={isSelected}
                                onMouseEnter={() => setActiveSongIdx(idx)}
                                onClick={(e) => {
                                  if (e.detail > 0) e.currentTarget.blur();
                                  setStagedTrackId(t.id);
                                  setSongMenuOpen(false);
                                  if (e.detail > 0) {
                                    songTriggerRef.current?.blur();
                                  } else {
                                    songTriggerRef.current?.focus();
                                  }
                                }}
                                className={`w-full px-2.5 py-2 rounded-lg text-left text-xs flex items-center justify-between gap-2 transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 ${
                                  isSelected
                                    ? "bg-[#1E293B] border border-white/[0.16] text-[#F8FAFC] font-semibold"
                                    : isHighlighted
                                      ? "bg-white/[0.08] border border-transparent text-[#F8FAFC] font-medium"
                                      : "border border-transparent text-[#CBD5E1] hover:bg-white/[0.06] hover:text-[#F8FAFC] font-medium"
                                }`}
                              >
                                <span className="min-w-0 flex-1 inline-flex items-center gap-2">
                                  <svg
                                    width="12"
                                    height="12"
                                    viewBox="0 0 24 24"
                                    fill="none"
                                    stroke="#38BDF8"
                                    strokeWidth="2.5"
                                    strokeLinecap="round"
                                    strokeLinejoin="round"
                                    aria-hidden="true"
                                    className={`shrink-0 ${
                                      isSelected ? "opacity-100" : "opacity-0"
                                    }`}
                                  >
                                    <polyline points="20 6 9 17 4 12" />
                                  </svg>
                                  <span className="min-w-0 flex-1 leading-snug line-clamp-2 [text-wrap:balance]">
                                    {t.title}
                                  </span>
                                </span>
                                {t.bpm ? (
                                  <span className="sc-mono tabular-nums text-xs text-[#94A3B8] shrink-0">
                                    {Math.round(t.bpm)} BPM
                                  </span>
                                ) : null}
                              </button>
                            </li>
                          );
                        })}
                      </ul>
                    )}
                  </div>
                )}
              </div>

              <div className="flex items-center justify-between gap-2 text-xs min-h-[20px] px-0.5">
                <span
                  className={`inline-flex items-center gap-1.5 ${
                    willRestart ? "text-[#FBBF24]" : "text-[#94A3B8]"
                  }`}
                >
                  <svg
                    width="12"
                    height="12"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2.2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    aria-hidden="true"
                    className="shrink-0"
                  >
                    <polyline points="1 4 1 10 7 10" />
                    <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />
                  </svg>
                  <span>
                    {willRestart
                      ? songChanged
                        ? "Starts new song from the start"
                        : `Starts over on ${stagedDiff}`
                      : hasTracks
                        ? "Switching difficulty or song starts over"
                        : "Starts the song over"}
                  </span>
                </span>
                <button
                  type="button"
                  disabled={!willRestart}
                  aria-hidden={!willRestart}
                  tabIndex={willRestart ? 0 : -1}
                  title={willRestart ? "Undo staged changes (Esc)" : undefined}
                  aria-keyshortcuts={willRestart ? "Escape" : undefined}
                  onClick={(e) => {
                    if (e.detail > 0) e.currentTarget.blur();
                    setStagedDiff(activeDifficulty);
                    setStagedTrackId(activeTrackId);
                    setSongMenuOpen(false);
                  }}
                  className={`rounded px-1 -mx-1 text-xs font-medium text-[#7DD3FC] hover:text-[#BAE6FD] cursor-pointer shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                    willRestart ? "" : "invisible pointer-events-none"
                  }`}
                >
                  Undo
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
