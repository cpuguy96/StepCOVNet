import type { RefObject } from "react";
import type { ScrollDirection } from "./ChartCanvasRenderer";
import { ControlsHelpButton } from "./ControlsHelpButton";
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
  currentTime: number;
  playModeBtnRef?: RefObject<HTMLButtonElement | null>;
  fullStageBtnRef?: RefObject<HTMLButtonElement | null>;
  onSelectDifficulty: (difficulty: DifficultyName) => void;
  onStepSpeed: (delta: number) => void;
  onToggleScrollDirection?: () => void;
  onSelectWatchMode: () => void;
  onSelectPlayMode: () => void;
  onRestart: () => void;
  onEnterFullStage?: () => void;
}

export function ChartControlsBar({
  charts,
  activeDifficulty,
  speed,
  scrollDirection = "up",
  mode,
  isPlaying,
  currentTime,
  playModeBtnRef,
  fullStageBtnRef,
  onSelectDifficulty,
  onStepSpeed,
  onToggleScrollDirection,
  onSelectWatchMode,
  onSelectPlayMode,
  onRestart,
  onEnterFullStage,
}: ChartControlsBarProps) {
  const isDownscroll = scrollDirection === "down";
  const scrollDirLabel = isDownscroll ? "Downscroll on" : "Upscroll on";
  return (
    <div className="flex flex-wrap sm:flex-nowrap items-center justify-between gap-2 sm:gap-1.5 text-xs">
      {/* Mode switch: full-width 2-col (40px touch) on mobile (<640px), compact h-8 inline pill on >=640px */}
      <div className="grid grid-cols-2 w-full sm:inline-flex sm:w-auto sm:h-8 items-center gap-0.5 rounded-lg bg-[#090C12] p-0.5 border border-[#1F293B] shrink-0">
        <button
          type="button"
          aria-pressed={mode === "watch"}
          onClick={(e) => {
            if (e.detail > 0) e.currentTarget.blur();
            onSelectWatchMode();
          }}
          className={
            mode === "watch"
              ? "min-h-[40px] sm:min-h-0 sm:h-full px-2.5 sm:px-1.5 xl:px-2 rounded-md bg-[#2563EB] text-white font-semibold shadow-sm whitespace-nowrap cursor-pointer transition inline-flex items-center justify-center gap-1 text-xs sm:text-[11px]"
              : "min-h-[40px] sm:min-h-0 sm:h-full px-2.5 sm:px-1.5 xl:px-2 rounded-md text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.05] font-medium whitespace-nowrap cursor-pointer transition inline-flex items-center justify-center gap-1 text-xs sm:text-[11px]"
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
              ? "min-h-[40px] sm:min-h-0 sm:h-full px-2.5 sm:px-1.5 xl:px-2 rounded-md bg-[#2563EB] text-white font-semibold shadow-sm whitespace-nowrap cursor-pointer transition inline-flex items-center justify-center gap-1 text-xs sm:text-[11px]"
              : "min-h-[40px] sm:min-h-0 sm:h-full px-2.5 sm:px-1.5 xl:px-2 rounded-md text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.05] font-medium whitespace-nowrap cursor-pointer transition inline-flex items-center justify-center gap-1 text-xs sm:text-[11px]"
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
          <span>
            Play<span className="sm:hidden xl:inline"> Along</span>
          </span>
        </button>
      </div>

      {/* Compact color-coded Difficulty selector: uniform h-8 on desktop, labeled row on mobile */}
      <div className="w-full min-[480px]:w-auto min-w-[136px] min-[480px]:flex-1 sm:flex-initial sm:min-w-[144px] sm:w-[144px] xl:w-[152px] shrink-0 flex items-center gap-2 sm:block">
        <span className="sm:hidden text-xs font-medium text-[#94A3B8] shrink-0">
          Difficulty
        </span>
        <DifficultySwitcherMenu
          charts={charts}
          activeDifficulty={activeDifficulty}
          isPlaying={isPlaying}
          size="compact"
          onSelectDifficulty={onSelectDifficulty}
        />
      </div>

      {/* Right: uniform h-8 desktop cluster — Speed · Up/Down · Restart · Full · ? */}
      <div className="flex items-center gap-1 shrink-0 ml-auto">
        <div
          className="hidden sm:inline-flex items-center h-8 rounded-lg border border-[#1F293B] bg-[#0B0F18] overflow-hidden"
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
            className="w-6 h-full inline-flex items-center justify-center text-[#CBD5E1] hover:bg-[#161D2E] hover:text-[#F8FAFC] disabled:opacity-35 disabled:cursor-not-allowed transition cursor-pointer"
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
            aria-live="polite"
            className="w-10 text-center sc-mono inline-flex items-center justify-center h-full leading-none text-[11px] text-[#60A5FA] font-semibold select-none"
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
            className="w-6 h-full inline-flex items-center justify-center text-[#CBD5E1] hover:bg-[#161D2E] hover:text-[#F8FAFC] disabled:opacity-35 disabled:cursor-not-allowed transition cursor-pointer"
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
            aria-pressed={isDownscroll}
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
              e.currentTarget.blur();
              onToggleScrollDirection();
            }}
            className={
              isDownscroll
                ? "w-[70px] sm:w-[58px] xl:w-[60px] h-10 sm:h-8 min-h-[40px] sm:min-h-[32px] rounded-lg border border-[#38BDF8]/55 bg-[#38BDF8]/12 text-[#7DD3FC] hover:border-[#38BDF8] text-[11px] font-semibold whitespace-nowrap shrink-0 inline-flex items-center justify-center gap-1 transition cursor-pointer"
                : "w-[70px] sm:w-[58px] xl:w-[60px] h-10 sm:h-8 min-h-[40px] sm:min-h-[32px] rounded-lg border border-[#26334A] bg-[#0B0F18] text-[#CBD5E1] hover:text-[#F8FAFC] hover:border-[#38BDF8]/50 text-[11px] font-semibold whitespace-nowrap shrink-0 inline-flex items-center justify-center gap-1 transition cursor-pointer"
            }
          >
            <span aria-hidden="true">{isDownscroll ? "↓" : "↑"}</span>
            <span>{isDownscroll ? "Down" : "Up"}</span>
          </button>
        )}

        {mode === "play" && (
          <>
            {currentTime > 0.25 && (
              <button
                type="button"
                onClick={(e) => {
                  e.currentTarget.blur();
                  onRestart();
                }}
                aria-label="Restart song"
                aria-keyshortcuts="Shift+R"
                title="Restart song (Shift+R)"
                className="w-10 h-10 sm:w-8 sm:h-8 rounded-lg border border-[#26334A] bg-[#0B0F18] text-[#E2E8F0] hover:border-[#3B82F6] text-[11px] font-medium shrink-0 inline-flex items-center justify-center cursor-pointer"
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
              </button>
            )}
            {onEnterFullStage && (
              <button
                ref={fullStageBtnRef}
                type="button"
                onClick={onEnterFullStage}
                title="Expand playfield to full height"
                aria-label="Expand playfield to full height"
                className="hidden sm:inline-flex items-center justify-center gap-1 h-8 w-8 xl:w-auto xl:px-2.5 rounded-lg border border-[#26334A] bg-[#0B0F18] text-[#CBD5E1] hover:text-[#F8FAFC] hover:border-[#38BDF8]/60 text-[11px] font-medium shrink-0 transition cursor-pointer"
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
                >
                  <polyline points="15 3 21 3 21 9" />
                  <polyline points="9 21 3 21 3 15" />
                  <line x1="21" y1="3" x2="14" y2="10" />
                  <line x1="3" y1="21" x2="10" y2="14" />
                </svg>
                <span className="hidden xl:inline">Full</span>
              </button>
            )}
            <ControlsHelpButton isPlaying={isPlaying} size="stage" />
          </>
        )}
      </div>
    </div>
  );
}
