import type { ScrollDirection } from "./ChartCanvasRenderer";
import {
  formatSpeed,
  MAX_SPEED,
  MIN_SPEED,
  SPEED_STEP,
} from "./chartConstants";

export interface DesktopFullPauseLiveControlsProps {
  speed: number;
  scrollDirection: ScrollDirection;
  isMuted: boolean;
  displayedVol: number;
  volumeAdjustable: boolean;
  onStepSpeed: (delta: number) => void;
  onSetDirection: (dir: ScrollDirection) => void;
  onToggleMute: () => void;
  onVolumeChange: (nextVol: number) => void;
}

export function DesktopFullPauseLiveControls({
  speed,
  scrollDirection,
  isMuted,
  displayedVol,
  volumeAdjustable,
  onStepSpeed,
  onSetDirection,
  onToggleMute,
  onVolumeChange,
}: DesktopFullPauseLiveControlsProps) {
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-3 text-xs">
        <div className="space-y-1">
          <span className="font-medium text-[#E2E8F0]">Scroll Speed</span>
          <div
            role="group"
            aria-label="Scroll speed"
            className="h-8 flex items-center rounded-lg overflow-hidden bg-[#070A10] border border-white/[0.14] sc-mono tabular-nums"
          >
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
          <div
            role="group"
            aria-label="Direction"
            className="h-8 grid grid-cols-2 p-0.5 rounded-lg bg-[#070A10] border border-white/[0.14]"
          >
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
              aria-pressed={isMuted}
              aria-label="Mute audio"
              aria-keyshortcuts="Shift+M"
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
              aria-valuetext={`${displayedVol}%`}
              style={{
                background: `linear-gradient(to right, #CBD5E1 0%, #CBD5E1 ${displayedVol}%, rgba(255,255,255,0.14) ${displayedVol}%, rgba(255,255,255,0.14) 100%)`,
              }}
              className="sc-volume-range flex-1 w-full min-w-0 h-1 rounded-full cursor-pointer"
            />
          </div>
        </div>
      )}
    </div>
  );
}
