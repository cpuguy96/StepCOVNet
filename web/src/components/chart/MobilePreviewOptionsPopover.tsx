import { type RefObject, useEffect, useRef } from "react";
import type { ScrollDirection } from "./ChartCanvasRenderer";
import { DifficultyStepper } from "./DifficultyStepper";
import {
  formatSpeed,
  MAX_SPEED,
  MIN_SPEED,
  SPEED_STEP,
  type DifficultyChoice,
} from "./chartConstants";
import type { DifficultyName } from "./SmParser";

export interface MobilePreviewOptionsPopoverProps {
  open: boolean;
  id: string;
  triggerRef?: RefObject<HTMLButtonElement | null>;
  charts: ReadonlyArray<DifficultyChoice>;
  activeDifficulty: DifficultyName | undefined;
  speed: number;
  scrollDirection: ScrollDirection;
  downloading: boolean;
  exportLabel?: string;
  onClose: () => void;
  onSelectDifficulty: (difficulty: DifficultyName) => void;
  onStepSpeed: (delta: number) => void;
  onSetDirection: (direction: ScrollDirection) => void;
  onDownloadZip: () => void;
}

/**
 * Single consolidated `<640px` homepage preview options & export popover.
 * Anchored directly below the `StudioWidget` header `⋯` trigger (`top-[66px]`
 * relative to `.sc-instrument`) so Difficulty, Speed, Direction, and secondary
 * Export (.zip) stay 1 tap away at `>=44px` touch heights without crowding
 * the mobile homepage preview card or detaching when an upload banner renders.
 */
export function MobilePreviewOptionsPopover({
  open,
  id,
  triggerRef,
  charts,
  activeDifficulty,
  speed,
  scrollDirection,
  downloading,
  exportLabel = "Export (.zip)",
  onClose,
  onSelectDifficulty,
  onStepSpeed,
  onSetDirection,
  onDownloadZip,
}: MobilePreviewOptionsPopoverProps) {
  const panelRef = useRef<HTMLDivElement>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!open) return;

    const onPointerDown = (e: PointerEvent) => {
      if (!(e.target instanceof Node)) return;
      if (panelRef.current?.contains(e.target)) return;
      if (triggerRef?.current?.contains(e.target)) return;
      onCloseRef.current();
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === "Escape") {
        if (panelRef.current && panelRef.current.offsetParent === null) {
          onCloseRef.current();
          return;
        }
        e.preventDefault();
        e.stopPropagation();
        onCloseRef.current();
        triggerRef?.current?.focus();
      }
    };

    const mq =
      typeof window.matchMedia === "function"
        ? window.matchMedia("(min-width: 640px)")
        : null;
    const onBreakpointChange = (e: MediaQueryListEvent) => {
      if (e.matches) onCloseRef.current();
    };

    document.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown, true);
    mq?.addEventListener("change", onBreakpointChange);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown, true);
      mq?.removeEventListener("change", onBreakpointChange);
    };
  }, [open, triggerRef]);

  if (!open) return null;

  const isDown = scrollDirection === "down";

  return (
    <div
      ref={panelRef}
      id={id}
      role="dialog"
      aria-label="Chart options and export"
      className="sm:hidden absolute right-0 min-[360px]:right-3 top-[66px] z-30 w-[min(100%,288px)] max-h-[348px] overflow-y-auto rounded-2xl bg-[#0B101C]/98 backdrop-blur-md border border-white/[0.14] shadow-[0_20px_44px_-12px_rgba(0,0,0,0.85)] p-3 space-y-3"
      style={{ touchAction: "manipulation" }}
    >
      {activeDifficulty && charts.length > 0 && (
        <DifficultyStepper
          charts={charts}
          selected={activeDifficulty}
          onSelect={onSelectDifficulty}
          ariaLabel="Difficulty"
        />
      )}

      <div className="space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-sm font-medium text-[#E2E8F0] whitespace-nowrap">
            Speed
          </span>
          <div
            className="w-[164px] min-[360px]:w-[180px] shrink-0 rounded-lg border border-white/[0.12] bg-[#070A10] flex items-center overflow-hidden sc-mono tabular-nums"
            role="group"
            aria-label="Scroll speed"
          >
            <button
              type="button"
              disabled={speed <= MIN_SPEED}
              onClick={() => onStepSpeed(-SPEED_STEP)}
              aria-label="Decrease scroll speed"
              className="w-11 h-11 min-h-[44px] rounded-l-lg shrink-0 flex items-center justify-center text-[#CBD5E1] active:bg-white/[0.08] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
            >
              <svg
                width="12"
                height="12"
                viewBox="0 0 12 12"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                aria-hidden="true"
              >
                <line x1="2.5" y1="6" x2="9.5" y2="6" />
              </svg>
            </button>
            <span
              aria-live="polite"
              className="flex-1 text-center text-xs font-semibold text-[#F8FAFC] select-none"
            >
              {formatSpeed(speed)}
            </span>
            <button
              type="button"
              disabled={speed >= MAX_SPEED}
              onClick={() => onStepSpeed(SPEED_STEP)}
              aria-label="Increase scroll speed"
              className="w-11 h-11 min-h-[44px] rounded-r-lg shrink-0 flex items-center justify-center text-[#CBD5E1] active:bg-white/[0.08] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
            >
              <svg
                width="12"
                height="12"
                viewBox="0 0 12 12"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                aria-hidden="true"
              >
                <line x1="2.5" y1="6" x2="9.5" y2="6" />
                <line x1="6" y1="2.5" x2="6" y2="9.5" />
              </svg>
            </button>
          </div>
        </div>

        <div className="flex items-center justify-between gap-2">
          <span className="text-sm font-medium text-[#E2E8F0] whitespace-nowrap">
            Direction
          </span>
          <div
            role="group"
            aria-label="Scroll direction"
            className="w-[164px] min-[360px]:w-[180px] shrink-0 grid grid-cols-2 p-0.5 rounded-lg bg-[#070A10] border border-white/[0.12]"
          >
            <button
              type="button"
              aria-pressed={!isDown}
              onClick={() => onSetDirection("up")}
              className={
                !isDown
                  ? "min-h-[44px] h-11 rounded-md bg-[#1E293B] border border-white/[0.18] text-[#F8FAFC] text-xs font-semibold inline-flex items-center justify-center gap-1 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
                  : "min-h-[44px] h-11 rounded-md border border-transparent text-[#94A3B8] text-xs font-medium inline-flex items-center justify-center gap-1 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
              }
            >
              <span aria-hidden="true">↑</span>
              <span>Up</span>
            </button>
            <button
              type="button"
              aria-pressed={isDown}
              onClick={() => onSetDirection("down")}
              className={
                isDown
                  ? "min-h-[44px] h-11 rounded-md bg-[#1E293B] border border-white/[0.18] text-[#F8FAFC] text-xs font-semibold inline-flex items-center justify-center gap-1 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
                  : "min-h-[44px] h-11 rounded-md border border-transparent text-[#94A3B8] text-xs font-medium inline-flex items-center justify-center gap-1 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
              }
            >
              <span aria-hidden="true">↓</span>
              <span>Down</span>
            </button>
          </div>
        </div>
      </div>

      <div className="pt-2.5 border-t border-white/[0.08]">
        <button
          type="button"
          disabled={downloading}
          onClick={() => {
            onDownloadZip();
            onCloseRef.current();
            triggerRef?.current?.focus();
          }}
          title={
            exportLabel.includes(".sm")
              ? "Export StepMania chart (.sm)"
              : "Export this song & chart folder (.zip) for StepMania"
          }
          className="w-full min-h-[44px] h-11 px-3 rounded-xl bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.12] text-[#F8FAFC] text-sm font-medium inline-flex items-center justify-center gap-2 cursor-pointer disabled:opacity-60 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
            <polyline points="7 10 12 15 17 10" />
            <line x1="12" y1="15" x2="12" y2="3" />
          </svg>
          <span>{downloading ? "Exporting…" : exportLabel}</span>
        </button>
      </div>
    </div>
  );
}
