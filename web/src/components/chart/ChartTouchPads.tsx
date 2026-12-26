import type { RefObject } from "react";
import { PAD_META } from "./chartConstants";
import type { LaneIndex } from "./GameEngine";

function PadArrowSvg({
  rotateDeg,
  large = false,
}: {
  rotateDeg: number;
  large?: boolean;
}) {
  return (
    <svg
      width={large ? 28 : 22}
      height={large ? 28 : 22}
      viewBox="-16 -16 32 32"
      aria-hidden="true"
      className={`${large ? "w-7 h-7" : "w-5 h-5"} pointer-events-none shrink-0`}
      style={{ transform: `rotate(${rotateDeg}deg)` }}
    >
      <path
        d="M 13 0 L 0 -12 L -3.5 -8.5 L 2.5 -3.5 L -12 -3.5 L -12 3.5 L 2.5 3.5 L -3.5 8.5 L 0 12 Z"
        fill="currentColor"
        stroke="rgba(6, 8, 12, 0.7)"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      <path
        d="M 7 0 L 0 -6.4 L -1.8 -4.5 L 1.4 -1.8 L -6.4 -1.8 L -6.4 1.8 L 1.4 1.8 L -1.8 4.5 L 0 6.4 Z"
        fill="rgba(255, 255, 255, 0.34)"
      />
    </svg>
  );
}

export interface ChartTouchPadsProps {
  padBtnRefs: RefObject<
    [
      HTMLButtonElement | null,
      HTMLButtonElement | null,
      HTMLButtonElement | null,
      HTMLButtonElement | null,
    ]
  >;
  fullStage?: boolean;
  onPressInput: (col: LaneIndex, sourceId: string) => void;
  onReleaseInput: (col: LaneIndex, sourceId: string) => void;
}

export function ChartTouchPads({
  padBtnRefs,
  fullStage = false,
  onPressInput,
  onReleaseInput,
}: ChartTouchPadsProps) {
  return (
    <div
      className={
        fullStage
          ? "shrink-0 bg-[#080C15] border-t border-white/[0.1] pb-[max(0.65rem,env(safe-area-inset-bottom))]"
          : "sm:hidden"
      }
    >
      <div
        className={
          fullStage
            ? "max-w-[444px] w-full mx-auto px-1.5 pt-1.5 grid grid-cols-4 gap-1.5 sc-touch-pad"
            : "grid grid-cols-4 gap-1.5 sc-touch-pad"
        }
        role="group"
        aria-label="4-panel dance pads"
        onContextMenu={(e) => e.preventDefault()}
      >
        {PAD_META.map((pad) => (
          <button
            key={pad.col}
            ref={(el) => {
              padBtnRefs.current[pad.col] = el;
            }}
            type="button"
            data-active="false"
            aria-label={pad.ariaLabel}
            title={pad.title}
            onPointerDown={(e) => {
              if (e.pointerType === "mouse" && e.button !== 0) return;
              e.preventDefault();
              try {
                e.currentTarget.setPointerCapture(e.pointerId);
              } catch {
                // Pointer capture unavailable on synthetic events
              }
              if (e.pointerType === "touch") {
                try {
                  navigator.vibrate?.(6);
                } catch {}
              }
              onPressInput(pad.col, `ptr:${e.pointerId}`);
            }}
            onPointerUp={(e) => {
              onReleaseInput(pad.col, `ptr:${e.pointerId}`);
            }}
            onPointerCancel={(e) => {
              onReleaseInput(pad.col, `ptr:${e.pointerId}`);
            }}
            onLostPointerCapture={(e) => {
              onReleaseInput(pad.col, `ptr:${e.pointerId}`);
            }}
            className={`sc-touch-pad ${
              fullStage
                ? "h-[clamp(60px,15dvh,132px)] rounded-2xl"
                : "h-16 rounded-xl"
            } border border-[#26334A] border-b-2 border-b-[#192336] bg-[#0B0F18] hover:border-[#3B82F6] text-[#E2E8F0] flex items-center justify-center font-semibold cursor-pointer transition-transform duration-75 data-[active=true]:border-[#38BDF8] data-[active=true]:bg-[#38BDF8]/25 data-[active=true]:text-[#F8FAFC] data-[active=true]:font-bold data-[active=true]:shadow-[0_0_16px_rgba(56,189,248,0.32)] data-[active=true]:scale-[0.97] data-[active=true]:translate-y-[1px] data-[judge=marvelous]:border-[#38BDF8] data-[judge=marvelous]:shadow-[0_0_18px_rgba(56,189,248,0.5)] data-[judge=perfect]:border-[#FACC15] data-[judge=perfect]:shadow-[0_0_18px_rgba(250,204,21,0.45)] data-[judge=great]:border-[#10B981] data-[judge=great]:shadow-[0_0_18px_rgba(16,185,129,0.45)] data-[judge=good]:border-[#60A5FA] data-[judge=good]:shadow-[0_0_16px_rgba(96,165,250,0.42)]`}
          >
            <PadArrowSvg rotateDeg={pad.rotateDeg} large={fullStage} />
          </button>
        ))}
      </div>
    </div>
  );
}
