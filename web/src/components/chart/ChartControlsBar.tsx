import type { RefObject } from "react";
import type { ScrollDirection } from "./ChartCanvasRenderer";
import { ControlsHelpButton } from "./ControlsHelpButton";
import {
  DIFFICULTY_STYLES,
  formatSpeed,
  MAX_SPEED,
  MIN_SPEED,
  MOBILE_DIFF_LABELS,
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
    <>
      {/* Difficulty & Speed Controls: clean 5-col equal grid on mobile (zero scrollbars/clipping) */}
      <div className="flex items-center justify-between gap-2 text-xs">
        <div className="grid grid-cols-5 w-full sm:w-auto sm:flex sm:items-center gap-1">
          {charts.map((c) => {
            const active = c.difficulty === activeDifficulty;
            const style = DIFFICULTY_STYLES[c.difficulty];
            return (
              <button
                key={c.difficulty}
                type="button"
                aria-pressed={active}
                onClick={(e) => {
                  e.currentTarget.blur();
                  onSelectDifficulty(c.difficulty);
                }}
                className={
                  active
                    ? `px-1 sm:px-2.5 py-1.5 sm:py-1 rounded-lg border ${style.active} font-semibold text-center transition cursor-pointer`
                    : `px-1 sm:px-2.5 py-1.5 sm:py-1 rounded-lg border border-[#1F293B] bg-[#0B0F18] text-[#94A3B8] ${style.hover} text-center transition cursor-pointer`
                }
              >
                <span className="sm:hidden">
                  {MOBILE_DIFF_LABELS[c.difficulty]}
                </span>
                <span className="hidden sm:inline">{c.difficulty}</span>
              </button>
            );
          })}
        </div>
        <div className="hidden sm:flex items-center gap-1.5 shrink-0">
          <span className="text-[#94A3B8]">Speed</span>
          <div
            className="inline-flex items-center rounded-lg border border-[#1F293B] bg-[#0B0F18] overflow-hidden"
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
              className="px-2 py-1 text-[#CBD5E1] hover:bg-[#161D2E] hover:text-[#F8FAFC] disabled:opacity-35 disabled:cursor-not-allowed transition cursor-pointer"
            >
              −
            </button>
            <span
              aria-live="polite"
              className="w-11 text-center sc-mono text-[#60A5FA] font-semibold select-none"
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
              className="px-2 py-1 text-[#CBD5E1] hover:bg-[#161D2E] hover:text-[#F8FAFC] disabled:opacity-35 disabled:cursor-not-allowed transition cursor-pointer"
            >
              +
            </button>
          </div>
        </div>
      </div>

      {/* Mode Switch Bar: Watch (Auto-preview) vs Play Along (Keyboard / Touch) */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="inline-flex items-center gap-0.5 rounded-lg bg-[#090C12] p-0.5 border border-[#1F293B] shrink-0">
          <button
            type="button"
            aria-pressed={mode === "watch"}
            onClick={(e) => {
              if (e.detail > 0) e.currentTarget.blur();
              onSelectWatchMode();
            }}
            className={
              mode === "watch"
                ? "px-2.5 py-1 rounded-md bg-[#2563EB] text-white font-semibold shadow-sm whitespace-nowrap cursor-pointer transition inline-flex items-center gap-1.5"
                : "px-2.5 py-1 rounded-md text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.05] whitespace-nowrap cursor-pointer transition inline-flex items-center gap-1.5"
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
            >
              <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" />
              <circle cx="12" cy="12" r="3" />
            </svg>
            <span>Watch</span>
          </button>
          <button
            ref={playModeBtnRef}
            type="button"
            aria-pressed={mode === "play"}
            onClick={(e) => {
              e.currentTarget.blur();
              onSelectPlayMode();
            }}
            className={
              mode === "play"
                ? "px-2.5 py-1 rounded-md bg-[#2563EB] text-white font-semibold shadow-sm whitespace-nowrap cursor-pointer transition inline-flex items-center gap-1.5"
                : "px-2.5 py-1 rounded-md border border-[#38BDF8]/35 bg-[#38BDF8]/[0.08] text-[#E0F2FE] hover:bg-[#38BDF8]/[0.16] hover:border-[#38BDF8]/65 font-semibold whitespace-nowrap cursor-pointer transition inline-flex items-center gap-1.5"
            }
          >
            <svg
              width="13"
              height="13"
              viewBox="0 0 24 24"
              fill="currentColor"
              aria-hidden="true"
            >
              <polygon points="12 2 16.5 7.5 7.5 7.5" />
              <polygon points="12 22 16.5 16.5 7.5 16.5" />
              <polygon points="2 12 7.5 7.5 7.5 16.5" />
              <polygon points="22 12 16.5 7.5 16.5 16.5" />
            </svg>
            <span>Play Along</span>
          </button>
        </div>

        <div className="flex items-center gap-1.5 min-w-0 ml-auto">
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
                  ? "min-h-[40px] sm:min-h-[36px] min-w-[40px] sm:min-w-[36px] px-2.5 rounded-md border border-[#38BDF8]/55 bg-[#38BDF8]/12 text-[#7DD3FC] hover:border-[#38BDF8] text-[11px] font-semibold whitespace-nowrap shrink-0 inline-flex items-center justify-center gap-1 transition cursor-pointer"
                  : "min-h-[40px] sm:min-h-[36px] min-w-[40px] sm:min-w-[36px] px-2.5 rounded-md border border-[#26334A] bg-[#0B0F18] text-[#CBD5E1] hover:text-[#F8FAFC] hover:border-[#38BDF8]/50 text-[11px] font-medium whitespace-nowrap shrink-0 inline-flex items-center justify-center gap-1 transition cursor-pointer"
              }
            >
              <span aria-hidden="true">{isDownscroll ? "↓" : "↑"}</span>
              <span>{isDownscroll ? "Down" : "Up"}</span>
            </button>
          )}
          {mode === "play" ? (
            <>
              {currentTime > 0.25 && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.currentTarget.blur();
                    onRestart();
                  }}
                  aria-keyshortcuts="Shift+R"
                  title="Restart song (Shift+R)"
                  className="px-2.5 py-1 rounded-md border border-[#26334A] bg-[#0B0F18] text-[#E2E8F0] hover:border-[#3B82F6] text-[11px] font-medium shrink-0 inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <span>Restart</span>
                </button>
              )}
              {onEnterFullStage && (
                <button
                  ref={fullStageBtnRef}
                  type="button"
                  onClick={onEnterFullStage}
                  title="Expand playfield to full height"
                  aria-label="Expand playfield to full height"
                  className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border border-[#26334A] bg-[#0B0F18] text-[#CBD5E1] hover:text-[#F8FAFC] hover:border-[#38BDF8]/60 text-[11px] font-medium shrink-0 transition cursor-pointer"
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
                  <span>Full height</span>
                </button>
              )}
              <ControlsHelpButton isPlaying={isPlaying} />
            </>
          ) : (
            <span className="hidden sm:inline text-xs text-[#94A3B8] truncate">
              Live preview · Try Play Along with keyboard
            </span>
          )}
        </div>
      </div>
    </>
  );
}
