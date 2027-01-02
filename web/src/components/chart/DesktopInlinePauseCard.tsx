import { useId } from "react";
import { formatSec } from "./chartConstants";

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
  const titleId = useId();
  const safeTotal = Number.isFinite(totalSec) && totalSec > 0 ? totalSec : 0;
  const safeCurrent =
    Number.isFinite(currentTime) && currentTime > 0
      ? safeTotal > 0
        ? Math.min(currentTime, safeTotal)
        : currentTime
      : 0;

  return (
    <div
      role="region"
      aria-labelledby={titleId}
      className="absolute inset-0 z-20 flex items-center justify-center p-4 bg-[#06080C]/65 backdrop-blur-[2px]"
    >
      <div className="w-full max-w-[264px] rounded-2xl bg-[#0B101C]/96 border border-white/[0.14] p-4 space-y-3.5 shadow-2xl">
        <div className="text-center space-y-1">
          <h2 id={titleId} className="text-base font-bold text-[#F8FAFC]">
            Paused
          </h2>
          <div className="text-xs sc-mono tabular-nums text-[#94A3B8]">
            {formatSec(safeCurrent)} / {formatSec(safeTotal)}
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
