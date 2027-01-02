import type { RefObject } from "react";
import type { ScrollDirection } from "./ChartCanvasRenderer";
import { DifficultySwitcherMenu } from "./DifficultySwitcherMenu";
import {
  formatSpeed,
  MAX_SPEED,
  MIN_SPEED,
  SPEED_STEP,
  type StudioPlayMode,
} from "./chartConstants";
import type { DifficultyName, ParsedChart } from "./SmParser";

export interface ChartControlsBarProps {
  charts: ReadonlyArray<ParsedChart>;
  activeDifficulty: DifficultyName | undefined;
  speed: number;
  scrollDirection?: ScrollDirection;
  mode: StudioPlayMode;
  isPlaying: boolean;
  /** True while mid-run in Play Along (playing or inline-paused). */
  midRun?: boolean;
  /** True when showing Desktop Full-Screen Before (renders Collapse instead of Expand). */
  inFullStage?: boolean;
  currentTime: number;
  playModeBtnRef?: RefObject<HTMLButtonElement | null>;
  fullStageBtnRef?: RefObject<HTMLButtonElement | null>;
  onSelectDifficulty: (difficulty: DifficultyName) => void;
  onStepSpeed: (delta: number) => void;
  onToggleScrollDirection?: () => void;
  onSelectWatchMode: () => void;
  onSelectPlayMode: () => void;
  onPauseInline?: () => void;
  onRestart: () => void;
  onEnterFullStage?: () => void;
  onExitFullStage?: () => void;
}

/**
 * Calm borderless-first inline stage toolbar (`h-8` on desktop, `>=44px` touch targets on mobile).
 * Continuous Volume slider lives in bottom `ChartTransportRail` so narrow inline widgets never overlap;
 * active mode toggles use neutral `#1E293B` so `#2563EB` stays strictly reserved for the primary Play CTA.
 */
export function ChartControlsBar({
  charts,
  activeDifficulty,
  speed,
  scrollDirection = "up",
  mode,
  isPlaying,
  midRun = false,
  inFullStage = false,
  playModeBtnRef,
  fullStageBtnRef,
  onSelectDifficulty,
  onStepSpeed,
  onToggleScrollDirection,
  onSelectWatchMode,
  onSelectPlayMode,
  onPauseInline,
  onEnterFullStage,
  onExitFullStage,
}: ChartControlsBarProps) {
  const isDownscroll = scrollDirection === "down";
  const scrollDirLabel = isDownscroll ? "Downscroll on" : "Upscroll on";

  return (
    <div className="flex flex-wrap sm:flex-nowrap items-center sm:justify-start gap-2 text-xs">
      {/* Watch | Play toggle: full-width Row 1 on <640px, compact inline left on >=640px */}
      <div
        role="group"
        aria-label="Playback mode"
        className="grid grid-cols-2 w-full sm:inline-flex sm:w-auto sm:h-8 items-center gap-0.5 rounded-lg bg-[#090C12] sm:bg-transparent p-0.5 sm:p-0 border border-white/[0.1] sm:border-0 shrink-0"
      >
        <button
          type="button"
          aria-pressed={mode === "watch"}
          onClick={(e) => {
            if (e.detail > 0) e.currentTarget.blur();
            onSelectWatchMode();
          }}
          className={
            mode === "watch"
              ? "min-h-[44px] sm:min-h-0 sm:h-full px-2.5 rounded-md bg-[#1E293B] text-[#F8FAFC] font-semibold whitespace-nowrap cursor-pointer transition inline-flex items-center justify-center gap-1 text-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
              : "min-h-[44px] sm:min-h-0 sm:h-full px-2.5 rounded-md text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.05] font-medium whitespace-nowrap cursor-pointer transition inline-flex items-center justify-center gap-1 text-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
          }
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
            className="sm:hidden shrink-0"
          >
            <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" />
            <circle cx="12" cy="12" r="3" />
          </svg>
          <span>Watch</span>
        </button>
        <button
          ref={playModeBtnRef}
          type="button"
          aria-label="Play Along"
          aria-pressed={mode === "play"}
          onClick={(e) => {
            e.currentTarget.blur();
            onSelectPlayMode();
          }}
          className={
            mode === "play"
              ? "min-h-[44px] sm:min-h-0 sm:h-full px-2.5 rounded-md bg-[#1E293B] text-[#F8FAFC] font-semibold whitespace-nowrap cursor-pointer transition inline-flex items-center justify-center gap-1 text-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
              : "min-h-[44px] sm:min-h-0 sm:h-full px-2.5 rounded-md text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.05] font-medium whitespace-nowrap cursor-pointer transition inline-flex items-center justify-center gap-1 text-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
          }
        >
          <svg
            width="12"
            height="12"
            viewBox="0 0 24 24"
            fill="currentColor"
            aria-hidden="true"
            className="sm:hidden shrink-0"
          >
            <polygon points="12 2 16.5 7.5 7.5 7.5" />
            <polygon points="12 22 16.5 16.5 7.5 16.5" />
            <polygon points="2 12 7.5 7.5 7.5 16.5" />
            <polygon points="22 12 16.5 7.5 16.5 16.5" />
          </svg>
          <span>Play</span>
        </button>
      </div>

      <span
        aria-hidden="true"
        className="hidden sm:block w-px h-4 bg-white/[0.1] shrink-0"
      />

      {/* Row 2 left on <640px (shares row with Up/Down, no orphan 3rd row); fixed 156px on >=640px */}
      <div className="flex-1 min-w-0 sm:flex-none sm:w-[156px]">
        <DifficultySwitcherMenu
          charts={charts}
          activeDifficulty={activeDifficulty}
          isPlaying={isPlaying}
          midRun={midRun}
          size="compact"
          onSelectDifficulty={onSelectDifficulty}
        />
      </div>

      {/* Right: borderless h-8 Speed · fixed-width Down/Up · Pause or Expand/Collapse */}
      <div
        className={`${
          onToggleScrollDirection || (inFullStage && Boolean(onExitFullStage))
            ? "flex"
            : "hidden sm:flex"
        } items-center gap-1 shrink-0 sm:ml-auto`}
      >
        <div
          className="hidden sm:inline-flex items-center h-8 sc-mono tabular-nums shrink-0"
          role="group"
          aria-label="Scroll speed"
        >
          <button
            type="button"
            disabled={speed <= MIN_SPEED}
            onClick={(e) => {
              if (e.detail > 0) e.currentTarget.blur();
              onStepSpeed(-SPEED_STEP);
            }}
            aria-label="Decrease scroll speed"
            className="w-6 h-8 rounded-md inline-flex items-center justify-center text-[#CBD5E1] hover:bg-white/[0.06] hover:text-[#F8FAFC] disabled:opacity-35 disabled:cursor-not-allowed transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <svg
              width="10"
              height="10"
              viewBox="0 0 12 12"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              aria-hidden="true"
            >
              <line x1="2.5" y1="6" x2="9.5" y2="6" />
            </svg>
          </button>
          <span
            role="status"
            aria-live="polite"
            aria-atomic="true"
            className="w-11 text-center sc-mono tabular-nums inline-flex items-center justify-center h-full leading-none text-xs text-[#F8FAFC] font-semibold select-none"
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
            className="w-6 h-8 rounded-md inline-flex items-center justify-center text-[#CBD5E1] hover:bg-white/[0.06] hover:text-[#F8FAFC] disabled:opacity-35 disabled:cursor-not-allowed transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <svg
              width="10"
              height="10"
              viewBox="0 0 12 12"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              aria-hidden="true"
            >
              <line x1="2.5" y1="6" x2="9.5" y2="6" />
              <line x1="6" y1="2.5" x2="6" y2="9.5" />
            </svg>
          </button>
        </div>

        {onToggleScrollDirection && (
          <button
            type="button"
            aria-label={
              isDownscroll
                ? "Scroll direction: Downscroll. Switch to Upscroll"
                : "Scroll direction: Upscroll. Switch to Downscroll"
            }
            title={
              isDownscroll
                ? `${scrollDirLabel}. Click for Upscroll`
                : `${scrollDirLabel}. Click for Downscroll`
            }
            onClick={(e) => {
              if (e.detail > 0) e.currentTarget.blur();
              onToggleScrollDirection();
            }}
            className="w-[74px] sm:w-[64px] h-11 sm:h-8 min-h-[44px] sm:min-h-[32px] rounded-lg border border-white/[0.1] sm:border-transparent bg-[#0B0F18] sm:bg-transparent text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.06] text-xs font-medium whitespace-nowrap shrink-0 inline-flex items-center justify-center gap-1 transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <span aria-hidden="true">{isDownscroll ? "↓" : "↑"}</span>
            <span>{isDownscroll ? "Down" : "Up"}</span>
          </button>
        )}

        {(mode === "play" || Boolean(inFullStage ? onExitFullStage : onEnterFullStage)) && (
          <>
            <span
              aria-hidden="true"
              className="hidden sm:block w-px h-4 bg-white/[0.1] shrink-0 mx-0.5"
            />
            {mode === "play" && isPlaying && !inFullStage && onPauseInline ? (
              <button
                type="button"
                onClick={(e) => {
                  e.currentTarget.blur();
                  onPauseInline();
                }}
                aria-label="Pause"
                aria-keyshortcuts="Escape"
                title="Pause (Esc)"
                className="hidden sm:inline-flex items-center gap-1 h-8 px-2 rounded-lg text-xs font-medium text-[#F8FAFC] hover:bg-white/[0.06] whitespace-nowrap shrink-0 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <svg
                  width="12"
                  height="12"
                  viewBox="0 0 24 24"
                  fill="currentColor"
                  aria-hidden="true"
                >
                  <rect x="6" y="4" width="4" height="16" rx="1" />
                  <rect x="14" y="4" width="4" height="16" rx="1" />
                </svg>
                <span>Pause</span>
              </button>
            ) : inFullStage && onExitFullStage ? (
              <button
                type="button"
                onClick={(e) => {
                  e.currentTarget.blur();
                  onExitFullStage();
                }}
                title="Exit full height"
                aria-label="Exit full height"
                className="inline-flex items-center justify-center w-11 h-11 sm:w-8 sm:h-8 rounded-lg border border-white/[0.1] sm:border-transparent bg-[#0B0F18] sm:bg-transparent text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.06] shrink-0 transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.1"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <polyline points="4 14 10 14 10 20" />
                  <polyline points="20 10 14 10 14 4" />
                  <line x1="14" y1="10" x2="21" y2="3" />
                  <line x1="3" y1="21" x2="10" y2="14" />
                </svg>
              </button>
            ) : onEnterFullStage ? (
              <button
                ref={fullStageBtnRef}
                type="button"
                onClick={(e) => {
                  e.currentTarget.blur();
                  onEnterFullStage();
                }}
                title="Full screen"
                aria-label="Full screen"
                className="hidden sm:inline-flex items-center justify-center w-8 h-8 rounded-lg text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.06] shrink-0 transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <svg
                  width="14"
                  height="14"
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
              </button>
            ) : null}
          </>
        )}
      </div>
    </div>
  );
}
