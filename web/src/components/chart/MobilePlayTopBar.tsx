import type { RefObject } from "react";
import { DIFF_DOT_COLORS, DIFF_TONAL_TEXT, formatSec } from "./chartConstants";
import type { DifficultyName } from "./SmParser";

export interface MobilePlayTopBarProps {
  title: string;
  activeDifficulty: DifficultyName | undefined;
  meter?: number;
  accuracyPct: number | null;
  currentTime: number;
  totalSec: number;
  progressFillRef?: RefObject<HTMLDivElement | null>;
  isDesktop?: boolean;
  onPause: () => void;
}

/**
 * Zen 1-row Play HUD for Full-Screen Play Along (Mobile Web & Desktop Full-Screen).
 * - Top-Left: Live Accuracy % only (no "Acc" filler, no duplicate Combo).
 * - Center: Song title (single-line truncate) + separated Difficulty tonal text & mono Lv pill.
 * - Top-Right: Universal rhythm-game Pause button (>=44px mobile, h-8 + Esc keycap on desktop).
 * - Bottom edge: 2px GPU-composited cyan progress hairline.
 */
export function MobilePlayTopBar({
  title,
  activeDifficulty,
  meter,
  accuracyPct,
  currentTime,
  totalSec,
  progressFillRef,
  isDesktop = false,
  onPause,
}: MobilePlayTopBarProps) {
  const safeTotal = Number.isFinite(totalSec) && totalSec > 0 ? totalSec : 0;
  const rawNow = Number.isFinite(currentTime) && currentTime > 0 ? currentTime : 0;
  const safeNow = Math.min(safeTotal, rawNow);
  const maxSec = Math.max(1, Math.floor(safeTotal));
  const clampedNow = Math.min(maxSec, Math.floor(safeNow));
  const timeValueText = `${formatSec(safeNow)} of ${formatSec(safeTotal)}`;
  const hasAccuracy = accuracyPct !== null && Number.isFinite(accuracyPct);
  const clampedAcc = hasAccuracy
    ? Math.max(0, Math.min(100, accuracyPct))
    : null;
  const accText = clampedAcc !== null ? `${clampedAcc.toFixed(1)}%` : "--.-%";

  return (
    <header
      className="relative z-20 shrink-0 bg-[#06080C]/92 border-b border-white/[0.08] pt-[max(0.5rem,env(safe-area-inset-top))]"
      style={{ touchAction: "manipulation" }}
    >
      <div className="min-h-[52px] pl-[max(0.75rem,env(safe-area-inset-left))] pr-[max(0.75rem,env(safe-area-inset-right))] sm:px-5 py-1.5 grid grid-cols-[minmax(68px,auto)_1fr_minmax(68px,auto)] items-center gap-2">
        {/* Top-Left: Passive Live Accuracy % only */}
        <div className="sc-mono tabular-nums">
          <span
            className={`text-sm sm:text-base font-bold leading-none ${
              hasAccuracy ? "text-[#F8FAFC]" : "text-[#94A3B8]"
            }`}
          >
            <span className="sr-only">
              {hasAccuracy ? `Accuracy ${accText}` : "Accuracy pending"}
            </span>
            <span aria-hidden="true">{accText}</span>
          </span>
        </div>

        {/* Center: Single-line Title + separated Difficulty / Lv N */}
        <div className="min-w-0 flex flex-col items-center justify-center text-center">
          <div className="text-xs sm:text-sm font-semibold text-[#F8FAFC] truncate max-w-full leading-snug">
            {title}
          </div>
          {activeDifficulty && (
            <div className="mt-0.5 inline-flex items-center gap-1.5 text-xs leading-none">
              <span
                className={`w-1.5 h-1.5 rounded-full shrink-0 ${DIFF_DOT_COLORS[activeDifficulty]}`}
                aria-hidden="true"
              />
              <span
                className={`font-semibold ${DIFF_TONAL_TEXT[activeDifficulty]}`}
              >
                {activeDifficulty}
              </span>
              {meter !== undefined && (
                <span className="px-1.5 py-0.5 rounded bg-white/[0.08] text-xs sc-mono tabular-nums text-[#F8FAFC] leading-none">
                  Lv {meter}
                </span>
              )}
            </div>
          )}
        </div>

        {/* Top-Right: Universal Rhythm-Game Pause */}
        <div className="flex items-center justify-end">
          <button
            type="button"
            onClick={(e) => {
              if (e.detail > 0) e.currentTarget.blur();
              onPause();
            }}
            aria-label="Pause"
            aria-keyshortcuts="Escape"
            title={isDesktop ? "Pause (Esc)" : "Pause"}
            className={
              isDesktop
                ? "h-8 px-2.5 rounded-lg bg-[#131927] border border-white/[0.14] hover:border-white/[0.24] text-[#F8FAFC] inline-flex items-center gap-1.5 text-xs font-medium cursor-pointer transition shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                : "w-11 h-11 rounded-xl bg-white/[0.06] border border-white/[0.14] active:bg-white/[0.12] text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer transition shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            }
          >
            <svg
              width={isDesktop ? 13 : 16}
              height={isDesktop ? 13 : 16}
              viewBox="0 0 24 24"
              fill="currentColor"
              aria-hidden="true"
            >
              <rect x="6" y="4" width="4" height="16" rx="1" />
              <rect x="14" y="4" width="4" height="16" rx="1" />
            </svg>
            {isDesktop && (
              <kbd className="px-1.5 py-0.5 rounded bg-white/[0.08] text-xs sc-mono text-[#CBD5E1] leading-none">
                Esc
              </kbd>
            )}
          </button>
        </div>
      </div>

      {/* Slim 2px GPU-composited progress hairline */}
      <div
        className="w-full h-[2px] bg-white/[0.08] overflow-hidden pointer-events-none"
        role="progressbar"
        aria-label="Song progress"
        aria-valuemin={0}
        aria-valuemax={maxSec}
        aria-valuenow={clampedNow}
        aria-valuetext={timeValueText}
      >
        <div
          ref={progressFillRef}
          className="w-full h-full bg-[#38BDF8] origin-left [transform:scaleX(0)] will-change-transform"
        />
      </div>
    </header>
  );
}
