import { useEffect, useRef, type RefObject } from "react";
import { PAD_META, triggerTapHaptic } from "./chartConstants";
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
  padTouchesRef?: RefObject<Map<number, LaneIndex>>;
  fullStage?: boolean;
  onTapHaptic?: () => void;
  onPressInput: (col: LaneIndex, sourceId: string) => void;
  onReleaseInput: (col: LaneIndex, sourceId: string) => void;
}

function resolveTouchLane(
  groupEl: HTMLElement,
  touch: Touch,
): LaneIndex {
  const target = touch.target;
  if (target instanceof HTMLElement) {
    const padEl = target.closest<HTMLElement>("[data-pad-col]");
    if (padEl?.dataset.padCol !== undefined) {
      const parsed = Number.parseInt(padEl.dataset.padCol, 10);
      if (parsed >= 0 && parsed <= 3) return parsed as LaneIndex;
    }
  }
  const rect = groupEl.getBoundingClientRect();
  if (rect.width <= 0) return 0;
  const frac = (touch.clientX - rect.left) / rect.width;
  return Math.min(3, Math.max(0, Math.floor(frac * 4))) as LaneIndex;
}

export function ChartTouchPads({
  padBtnRefs,
  padTouchesRef,
  fullStage = false,
  onTapHaptic,
  onPressInput,
  onReleaseInput,
}: ChartTouchPadsProps) {
  const groupRef = useRef<HTMLDivElement>(null);
  const localTouchesRef = useRef<Map<number, LaneIndex>>(new Map());
  const activeTouchesRef = padTouchesRef ?? localTouchesRef;
  const sawNativeTouchRef = useRef(false);
  const onTapHapticRef = useRef(onTapHaptic);
  const onPressRef = useRef(onPressInput);
  const onReleaseRef = useRef(onReleaseInput);
  onTapHapticRef.current = onTapHaptic;
  onPressRef.current = onPressInput;
  onReleaseRef.current = onReleaseInput;

  // Non-passive native touch listeners prevent iOS Safari & Android Chrome from firing
  // long-press callout / selection / pointercancel ~400ms into hold notes, and keep
  // multi-touch holds + simultaneous taps locked to each touch.identifier until touchend.
  useEffect(() => {
    const groupEl = groupRef.current;
    if (!groupEl) return;

    const onTouchStart = (e: TouchEvent) => {
      sawNativeTouchRef.current = true;
      if (e.cancelable) e.preventDefault();
      for (let i = 0; i < e.changedTouches.length; i++) {
        const touch = e.changedTouches[i];
        if (!touch) continue;
        const col = resolveTouchLane(groupEl, touch);
        const prevCol = activeTouchesRef.current.get(touch.identifier);
        if (prevCol !== undefined && prevCol !== col) {
          onReleaseRef.current(prevCol, `touch:${touch.identifier}`);
        }
        activeTouchesRef.current.set(touch.identifier, col);
        triggerTapHaptic(onTapHapticRef.current);
        onPressRef.current(col, `touch:${touch.identifier}`);
      }
    };

    const onTouchMove = (e: TouchEvent) => {
      if (e.cancelable) e.preventDefault();
    };

    const onTouchEndOrCancel = (e: TouchEvent) => {
      if (e.cancelable) e.preventDefault();
      for (let i = 0; i < e.changedTouches.length; i++) {
        const touch = e.changedTouches[i];
        if (!touch) continue;
        const col = activeTouchesRef.current.get(touch.identifier);
        if (col === undefined) continue;
        activeTouchesRef.current.delete(touch.identifier);
        onReleaseRef.current(col, `touch:${touch.identifier}`);
      }
    };

    groupEl.addEventListener("touchstart", onTouchStart, { passive: false });
    groupEl.addEventListener("touchmove", onTouchMove, { passive: false });
    groupEl.addEventListener("touchend", onTouchEndOrCancel, { passive: false });
    groupEl.addEventListener("touchcancel", onTouchEndOrCancel, { passive: false });
    return () => {
      groupEl.removeEventListener("touchstart", onTouchStart);
      groupEl.removeEventListener("touchmove", onTouchMove);
      groupEl.removeEventListener("touchend", onTouchEndOrCancel);
      groupEl.removeEventListener("touchcancel", onTouchEndOrCancel);
    };
  }, [activeTouchesRef]);

  return (
    <div
      className={
        fullStage
          ? "shrink-0 sc-touch-pad bg-[#080C15] border-t border-white/[0.1] pb-[max(0.65rem,env(safe-area-inset-bottom))]"
          : "sm:hidden sc-touch-pad"
      }
    >
      <div
        ref={groupRef}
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
            data-pad-col={pad.col}
            aria-label={pad.ariaLabel}
            title={pad.title}
            onPointerDown={(e) => {
              // Touch is handled by the non-passive native touchstart listener above
              if (
                e.pointerType === "touch" &&
                (sawNativeTouchRef.current || "ontouchstart" in window)
              ) {
                return;
              }
              if (e.pointerType === "mouse" && e.button !== 0) return;
              e.preventDefault();
              try {
                e.currentTarget.setPointerCapture(e.pointerId);
              } catch {
                // Pointer capture unavailable on synthetic events
              }
              onPressInput(pad.col, `ptr:${e.pointerId}`);
            }}
            onPointerUp={(e) => {
              if (
                e.pointerType === "touch" &&
                (sawNativeTouchRef.current || "ontouchstart" in window)
              ) {
                return;
              }
              onReleaseInput(pad.col, `ptr:${e.pointerId}`);
            }}
            onPointerCancel={(e) => {
              if (
                e.pointerType === "touch" &&
                (sawNativeTouchRef.current || "ontouchstart" in window)
              ) {
                return;
              }
              onReleaseInput(pad.col, `ptr:${e.pointerId}`);
            }}
            onLostPointerCapture={(e) => {
              if (
                e.pointerType === "touch" &&
                (sawNativeTouchRef.current || "ontouchstart" in window)
              ) {
                return;
              }
              onReleaseInput(pad.col, `ptr:${e.pointerId}`);
            }}
            className={`sc-touch-pad focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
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
