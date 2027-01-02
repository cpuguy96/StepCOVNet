import { useId, useRef } from "react";
import { DifficultyStepper } from "@chart/DifficultyStepper";
import {
  DIFF_TONAL_TEXT,
  formatSignedOffsetMs,
  formatSpeed,
  type DifficultyChoice,
} from "@chart/chartConstants";
import type { DifficultyName } from "@chart/SmParser";
import { useDialogFocus } from "../components/ChunkErrorBoundary";
import { BackIcon, PlayIcon, RestartIcon } from "../components/Icons";
import {
  MAX_AUDIO_OFFSET_MS,
  MAX_SCROLL_SPEED,
  MIN_AUDIO_OFFSET_MS,
  MIN_SCROLL_SPEED,
  SCROLL_SPEED_STEP,
} from "../services/settingsStore";
import type { ScrollDirection } from "../types/song";

export type PauseView = "pause" | "options";

export interface PlayPauseOverlayProps {
  songTitle: string;
  activeDifficulty: DifficultyName;
  activeMeter: number;
  autoplay: boolean;
  pauseView: PauseView;
  scrollSpeed: number;
  scrollDirection: ScrollDirection;
  audioOffsetMs: number;
  availableDifficulties: ReadonlyArray<DifficultyChoice>;
  stagedDifficulty: DifficultyName;
  onResume: () => void;
  onRestart: () => void;
  onOpenOptions: () => void;
  onCloseOptions: () => void;
  onSpeedStep: (delta: number) => void;
  onDirectionChange: (dir: ScrollDirection) => void;
  onOffsetStep: (deltaMs: number) => void;
  onStageDifficulty: (diff: DifficultyName) => void;
  onSelectDifficulty?: (diff: DifficultyName) => void;
  onExitLibrary: () => void;
}

/**
 * Full-viewport Play Along Pause & Pause -> Options modal overlay (z-30 covers Zen Top HUD cleanly).
 */
export function PlayPauseOverlay({
  songTitle,
  activeDifficulty,
  activeMeter,
  autoplay,
  pauseView,
  scrollSpeed,
  scrollDirection,
  audioOffsetMs,
  availableDifficulties,
  stagedDifficulty,
  onResume,
  onRestart,
  onOpenOptions,
  onCloseOptions,
  onSpeedStep,
  onDirectionChange,
  onOffsetStep,
  onStageDifficulty,
  onSelectDifficulty,
  onExitLibrary,
}: PlayPauseOverlayProps) {
  const titleId = useId();
  const dialogRef = useRef<HTMLDivElement | null>(null);
  useDialogFocus(true, dialogRef, { focusKey: pauseView });

  const difficultyChanged = stagedDifficulty !== activeDifficulty;

  return (
    <div
      ref={dialogRef}
      tabIndex={-1}
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      className="absolute inset-0 z-30 bg-[#06080C]/82 backdrop-blur-md flex flex-col px-3 min-[360px]:px-4 pt-safe-top pb-[calc(var(--sc-safe-bottom)+1rem)] [@media(max-height:500px)]:pt-[calc(var(--sc-safe-top)+0.5rem)] [@media(max-height:500px)]:pb-[calc(var(--sc-safe-bottom)+0.5rem)] sc-scroll focus:outline-none"
    >
      {pauseView === "pause" ? (
        <div className="my-auto w-full max-w-[340px] mx-auto rounded-2xl bg-[#0C1019] border border-white/[0.12] p-5 space-y-4 [@media(max-height:500px)]:p-3.5 [@media(max-height:500px)]:space-y-3 shadow-2xl">
          <div className="text-center space-y-1.5">
            <div aria-hidden="true" className="text-[12px] font-medium text-[#94A3B8]">
              Paused
            </div>
            <h2
              id={titleId}
              className="text-[19px] font-semibold text-[#F8FAFC] leading-snug break-words"
            >
              <span className="sr-only">Paused: </span>
              {songTitle}
            </h2>
            <div className="inline-flex flex-wrap items-center justify-center gap-1.5">
              <span
                className={`text-[13px] font-semibold ${DIFF_TONAL_TEXT[activeDifficulty]}`}
              >
                {activeDifficulty}
              </span>
              <span className="px-2 py-0.5 rounded-md bg-[#131927] border border-white/[0.08] text-[12px] font-semibold sc-mono tabular-nums text-[#F8FAFC]">
                Lv {activeMeter}
              </span>
              {autoplay && (
                <span className="px-2 py-0.5 rounded-md bg-[#38BDF8]/15 border border-[#38BDF8]/35 text-[12px] font-semibold text-[#7DD3FC]">
                  Autoplay
                </span>
              )}
            </div>
          </div>

          <div className="space-y-2.5">
            <button
              type="button"
              onClick={onResume}
              className="btn-accent w-full h-12 rounded-xl text-[15px] font-semibold text-white inline-flex items-center justify-center gap-2 cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0C1019]"
            >
              <PlayIcon />
              <span>Resume</span>
            </button>

            <div className="grid grid-cols-2 gap-2.5">
              <button
                type="button"
                onClick={onRestart}
                className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold text-[#F8FAFC] inline-flex items-center justify-center gap-1.5 cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <RestartIcon />
                <span>Restart</span>
              </button>

              <button
                type="button"
                onClick={onOpenOptions}
                className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                Options
              </button>
            </div>

            <button
              type="button"
              onClick={onExitLibrary}
              className="w-full min-h-[44px] rounded-xl bg-[#0B0F18] border border-white/[0.1] text-[14px] font-medium text-[#E2E8F0] hover:text-[#F8FAFC] active:bg-white/[0.08] inline-flex items-center justify-center gap-1.5 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              <BackIcon />
              <span>Back to library</span>
            </button>
          </div>
        </div>
      ) : (
        <div className="my-auto w-full max-w-[360px] mx-auto rounded-2xl bg-[#0C1019] border border-white/[0.12] p-3.5 min-[360px]:p-4 space-y-4 [@media(max-height:500px)]:p-3 [@media(max-height:500px)]:space-y-2.5 shadow-2xl">
          <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-2">
            <button
              type="button"
              onClick={onCloseOptions}
              className="justify-self-start min-w-[44px] h-11 px-3 rounded-xl border border-white/[0.1] bg-[#0B0F17]/80 text-[#E2E8F0] hover:text-[#F8FAFC] text-[13px] font-medium inline-flex items-center justify-center gap-1 cursor-pointer active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              {!difficultyChanged && <BackIcon />}
              <span>{difficultyChanged ? "Cancel" : "Back"}</span>
            </button>
            <h2
              id={titleId}
              className="text-center text-[15px] font-semibold text-[#F8FAFC] whitespace-nowrap"
            >
              Options
            </h2>
            <span aria-hidden="true" />
          </div>

          {/* Live playback rows (no orphan Playback header) */}
          <div className="space-y-3 [@media(max-height:500px)]:space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[14px] font-medium text-[#E2E8F0]">
                Scroll Speed
              </span>
              <div
                role="group"
                aria-label="Scroll speed"
                className="w-[156px] min-[360px]:w-[180px] shrink-0 grid grid-cols-[44px_1fr_44px] items-center rounded-xl border border-white/[0.1] bg-[#06080C] overflow-hidden"
              >
                <button
                  type="button"
                  aria-label="Decrease scroll speed"
                  disabled={scrollSpeed <= MIN_SCROLL_SPEED}
                  onClick={() => onSpeedStep(-SCROLL_SPEED_STEP)}
                  className="h-11 rounded-l-xl inline-flex items-center justify-center text-[18px] font-semibold text-[#CBD5E1] hover:bg-white/[0.06] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                >
                  −
                </button>
                <span
                  role="status"
                  aria-live="polite"
                  aria-atomic="true"
                  className="text-center text-[14px] font-semibold sc-mono tabular-nums text-[#F8FAFC]"
                >
                  {formatSpeed(scrollSpeed)}
                </span>
                <button
                  type="button"
                  aria-label="Increase scroll speed"
                  disabled={scrollSpeed >= MAX_SCROLL_SPEED}
                  onClick={() => onSpeedStep(SCROLL_SPEED_STEP)}
                  className="h-11 rounded-r-xl inline-flex items-center justify-center text-[18px] font-semibold text-[#CBD5E1] hover:bg-white/[0.06] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                >
                  +
                </button>
              </div>
            </div>

            <div className="flex items-center justify-between gap-2">
              <span className="text-[14px] font-medium text-[#E2E8F0]">
                Direction
              </span>
              <div
                role="group"
                aria-label="Scroll direction"
                className="w-[156px] min-[360px]:w-[180px] shrink-0 grid grid-cols-2 p-0.5 rounded-xl border border-white/[0.1] bg-[#06080C]"
              >
                {(["up", "down"] as const).map((dir) => {
                  const active = scrollDirection === dir;
                  return (
                    <button
                      key={dir}
                      type="button"
                      aria-pressed={active}
                      onClick={() => onDirectionChange(dir)}
                      className={`relative min-h-[44px] rounded-[10px] text-[13px] font-semibold border transition cursor-pointer inline-flex items-center justify-center focus-visible:z-10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                        active
                          ? "bg-[#1E293B] border-white/[0.16] text-[#F8FAFC]"
                          : "bg-transparent border-transparent text-[#94A3B8] hover:text-[#F8FAFC]"
                      }`}
                    >
                      <span aria-hidden="true" className="mr-1">
                        {dir === "down" ? "↓" : "↑"}
                      </span>
                      <span>{dir === "down" ? "Down" : "Up"}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flex items-center justify-between gap-2">
              <span className="text-[14px] font-medium text-[#E2E8F0]">
                Audio Sync
              </span>
              <div
                role="group"
                aria-label="Audio sync"
                className="w-[156px] min-[360px]:w-[180px] shrink-0 grid grid-cols-[44px_1fr_44px] items-center rounded-xl border border-white/[0.1] bg-[#06080C] overflow-hidden"
              >
                <button
                  type="button"
                  aria-label="Decrease audio sync"
                  disabled={audioOffsetMs <= MIN_AUDIO_OFFSET_MS}
                  onClick={() => onOffsetStep(-5)}
                  className="h-11 rounded-l-xl inline-flex items-center justify-center text-[13px] font-semibold sc-mono text-[#CBD5E1] hover:bg-white/[0.06] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                >
                  −5
                </button>
                <span
                  role="status"
                  aria-live="polite"
                  aria-atomic="true"
                  className="text-center text-[13px] font-semibold sc-mono tabular-nums text-[#F8FAFC]"
                >
                  {formatSignedOffsetMs(audioOffsetMs)}
                </span>
                <button
                  type="button"
                  aria-label="Increase audio sync"
                  disabled={audioOffsetMs >= MAX_AUDIO_OFFSET_MS}
                  onClick={() => onOffsetStep(5)}
                  className="h-11 rounded-r-xl inline-flex items-center justify-center text-[13px] font-semibold sc-mono text-[#CBD5E1] hover:bg-white/[0.06] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                >
                  +5
                </button>
              </div>
            </div>
          </div>

          {/* 1px hairline separating live rows from restart-triggering Difficulty */}
          {availableDifficulties.length > 1 && onSelectDifficulty && (
            <div className="pt-3 [@media(max-height:500px)]:pt-2 border-t border-white/[0.08] flex flex-col gap-1.5 min-[360px]:flex-row min-[360px]:items-center min-[360px]:justify-between min-[360px]:gap-2">
              <div className="min-w-0 flex items-baseline justify-between gap-2 min-[360px]:block">
                <div className="text-[14px] font-medium text-[#E2E8F0]">
                  Difficulty
                </div>
                <div
                  className={`text-[12px] leading-snug ${
                    difficultyChanged
                      ? "text-[#FBBF24] font-medium"
                      : "text-[#94A3B8]"
                  }`}
                >
                  Restarts song
                </div>
              </div>
              <div className="w-full min-[360px]:w-[180px] shrink-0">
                <DifficultyStepper
                  compact
                  className="w-full"
                  dirty={difficultyChanged}
                  charts={availableDifficulties}
                  selected={stagedDifficulty}
                  onSelect={onStageDifficulty}
                />
              </div>
            </div>
          )}

          <button
            type="button"
            onClick={() => {
              if (difficultyChanged && onSelectDifficulty) {
                onSelectDifficulty(stagedDifficulty);
              } else {
                onResume();
              }
            }}
            className="btn-accent w-full h-12 [@media(max-height:500px)]:h-11 rounded-xl text-[15px] font-semibold text-white cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0C1019]"
          >
            {difficultyChanged ? "Apply & restart" : "Resume"}
          </button>
        </div>
      )}
    </div>
  );
}
