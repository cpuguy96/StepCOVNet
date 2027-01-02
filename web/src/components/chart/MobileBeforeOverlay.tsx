import { useId, useRef } from "react";
import type { ScrollDirection } from "./ChartCanvasRenderer";
import { DifficultyStepper } from "./DifficultyStepper";
import { useModalFocusRestore } from "./useModalFocusRestore";
import {
  formatSec,
  formatSpeed,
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
  const titleId = useId();
  const dialogRef = useRef<HTMLDivElement>(null);

  useModalFocusRestore(dialogRef);

  return (
    <div
      ref={dialogRef}
      tabIndex={-1}
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      className="absolute inset-0 z-20 flex flex-col justify-between bg-[#06080C]/60 backdrop-blur-[2px] pt-[max(0.5rem,env(safe-area-inset-top))] pb-[max(2.25rem,env(safe-area-inset-bottom))] pl-[max(1rem,env(safe-area-inset-left))] pr-[max(1rem,env(safe-area-inset-right))] focus:outline-none"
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
          <h2
            id={titleId}
            className="text-base font-bold text-[#F8FAFC] leading-snug [text-wrap:balance] line-clamp-2"
          >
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
