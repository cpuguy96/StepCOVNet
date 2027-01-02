import { useEffect, useId, useRef, useState } from "react";
import type { ScrollDirection } from "./ChartCanvasRenderer";
import { DifficultyStepper } from "./DifficultyStepper";
import { useModalFocusRestore } from "./useModalFocusRestore";
import {
  DIFF_DOT_COLORS,
  DIFF_TONAL_TEXT,
  formatSpeed,
  MAX_SPEED,
  MIN_SPEED,
  SPEED_STEP,
  stepTrackIndex,
  type ChartTrackOption,
  type DifficultyChoice,
} from "./chartConstants";
import type { DifficultyName } from "./SmParser";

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
  const titleId = useId();
  const dialogRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setStagedDiff(activeDifficulty);
    setStagedTrackId(activeTrackId);
  }, [activeDifficulty, activeTrackId, mode, source]);

  useModalFocusRestore(dialogRef, dialogRef, mode);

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
        ref={dialogRef}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className="absolute inset-0 z-30 flex items-center justify-center bg-[#06080C]/75 backdrop-blur-[2px] px-4 pt-[max(1rem,env(safe-area-inset-top))] pb-[max(2.25rem,env(safe-area-inset-bottom))] focus:outline-none"
        style={{ touchAction: "manipulation" }}
      >
        <div className="w-full max-w-[316px] rounded-2xl bg-[#0B101C]/96 border border-white/[0.14] p-4 space-y-3.5 shadow-2xl">
          <div className="text-center space-y-1.5">
            <h2 id={titleId} className="text-base font-bold text-[#F8FAFC]">
              Paused
            </h2>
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
      ref={dialogRef}
      tabIndex={-1}
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      className="absolute inset-0 z-30 flex items-center justify-center bg-[#06080C]/75 backdrop-blur-[2px] px-3 min-[360px]:px-4 pt-[max(1rem,env(safe-area-inset-top))] pb-[max(2.25rem,env(safe-area-inset-bottom))] overflow-y-auto focus:outline-none"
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
          <h2 id={titleId} className="text-base font-bold text-[#F8FAFC]">
            Options
          </h2>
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
                role="status"
                aria-live="polite"
                aria-atomic="true"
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
            <div
              role="group"
              aria-label="Direction"
              className="shrink-0 w-[156px] min-[360px]:w-[180px] grid grid-cols-2 rounded-lg overflow-hidden bg-[#070A10] border border-white/[0.12] divide-x divide-white/[0.08]"
            >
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
            <div
              role="group"
              aria-label="Sound"
              className="shrink-0 w-[156px] min-[360px]:w-[180px] grid grid-cols-2 rounded-lg overflow-hidden bg-[#070A10] border border-white/[0.12] divide-x divide-white/[0.08]"
            >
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
                          role="status"
                          aria-live="polite"
                          aria-atomic="true"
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
                  <span role="status" aria-live="polite" aria-atomic="true">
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
                      role="status"
                      aria-live="polite"
                      aria-atomic="true"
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
