import {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import {
  POPOVER_HEIGHT_EST_PX,
  POPOVER_WIDTH_PX,
  WALKTHROUGH_STEPS,
  clampSpotlightRect,
  computePopoverPlacement,
  formatWalkthroughAnnouncement,
  resolveNextWalkthroughStep,
  resolvePreviousWalkthroughStep,
  resolveWalkthroughStepCopy,
  type PopoverPlacement,
  type PopoverSide,
  type SpotlightRect,
  type WalkthroughStep,
  type WalkthroughStepDef,
  type WalkthroughTargetId,
} from "./walkthroughLayout";

export {
  WALKTHROUGH_STEPS,
  clampSpotlightRect,
  computePopoverPlacement,
  formatWalkthroughAnnouncement,
  resolveNextWalkthroughStep,
  resolvePreviousWalkthroughStep,
  resolveWalkthroughStepCopy,
  type PopoverPlacement,
  type PopoverSide,
  type SpotlightRect,
  type WalkthroughStep,
  type WalkthroughStepDef,
  type WalkthroughTargetId,
};

export interface WalkthroughOverlayProps {
  open: boolean;
  step: WalkthroughStep;
  hasTrack: boolean;
  hasChart?: boolean;
  isGenerating?: boolean;
  onStepChange: (next: WalkthroughStep) => void;
  onComplete: () => void;
}

export function WalkthroughOverlay({
  open,
  step,
  hasTrack,
  hasChart = false,
  isGenerating = false,
  onStepChange,
  onComplete,
}: WalkthroughOverlayProps) {
  const prevHasTrackRef = useRef(hasTrack);
  const titleId = useId();
  const hintId = useId();
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const isOpenRef = useRef(false);
  const restoreFocusRef = useRef<HTMLElement | null>(null);
  const restoreRafRef = useRef<number>(0);
  const announcedStepRef = useRef<WalkthroughStep | null>(null);
  const [stepAnnouncement, setStepAnnouncement] = useState("");
  const [spot, setSpot] = useState<SpotlightRect | null>(null);

  // Move focus into the walkthrough dialog on open and restore it cleanly on close/unmount.
  useEffect(() => {
    isOpenRef.current = open;
    if (!open || typeof document === "undefined") return;
    if (restoreRafRef.current && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(restoreRafRef.current);
      restoreRafRef.current = 0;
    }
    const activeEl = document.activeElement as HTMLElement | null;
    if (
      !restoreFocusRef.current &&
      activeEl &&
      activeEl !== document.body &&
      !popoverRef.current?.contains(activeEl)
    ) {
      restoreFocusRef.current = activeEl;
    }
    popoverRef.current?.focus({ preventScroll: true });
    return () => {
      isOpenRef.current = false;
      const prev = restoreFocusRef.current;
      if (typeof requestAnimationFrame === "function") {
        restoreRafRef.current = requestAnimationFrame(() => {
          restoreRafRef.current = 0;
          if (isOpenRef.current) return;
          restoreFocusRef.current = null;
          if (prev && prev.isConnected) {
            prev.focus({ preventScroll: true });
          }
        });
      } else {
        restoreFocusRef.current = null;
        if (prev && prev.isConnected) {
          prev.focus({ preventScroll: true });
        }
      }
    };
  }, [open]);
  const [viewport, setViewport] = useState<{ width: number; height: number }>({
    width: typeof window !== "undefined" ? window.innerWidth : 1280,
    height: typeof window !== "undefined" ? window.innerHeight : 800,
  });
  const [popoverHeight, setPopoverHeight] = useState<number>(
    POPOVER_HEIGHT_EST_PX,
  );

  const safeStep = Math.max(
    0,
    Math.min(step, WALKTHROUGH_STEPS.length - 1),
  ) as WalkthroughStep;
  const active = WALKTHROUGH_STEPS[safeStep];
  const isLast = safeStep === WALKTHROUGH_STEPS.length - 1;
  const copy = resolveWalkthroughStepCopy(active, { hasTrack, hasChart });

  // Announce subsequent step transitions via sr-only live region without
  // double-announcing initial open (already spoken via dialog focus + aria-labelledby/describedby).
  useEffect(() => {
    if (!open) {
      announcedStepRef.current = null;
      setStepAnnouncement("");
      return;
    }
    if (announcedStepRef.current === null) {
      announcedStepRef.current = safeStep;
      setStepAnnouncement("");
      return;
    }
    if (announcedStepRef.current !== safeStep) {
      announcedStepRef.current = safeStep;
      setStepAnnouncement(
        formatWalkthroughAnnouncement(safeStep, WALKTHROUGH_STEPS.length, {
          title: copy.title,
          hint: copy.hint,
        }),
      );
    }
  }, [open, safeStep, copy.title, copy.hint]);

  // Auto-advance only on first-run track load (false -> true), never on replay.
  useEffect(() => {
    const prevHasTrack = prevHasTrackRef.current;
    prevHasTrackRef.current = hasTrack;
    if (!open) return;
    const next = resolveNextWalkthroughStep(safeStep, hasTrack, prevHasTrack);
    if (next !== safeStep) {
      onStepChange(next);
    }
  }, [open, safeStep, hasTrack, onStepChange]);

  const measureTarget = useCallback(() => {
    if (typeof window === "undefined" || typeof document === "undefined") return;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    setViewport((prev) =>
      prev.width === vw && prev.height === vh ? prev : { width: vw, height: vh },
    );

    const el = document.querySelector<HTMLElement>(
      `[data-walkthrough-target="${active.target}"]`,
    );
    if (!el) {
      setSpot(null);
      return;
    }
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      setSpot(null);
      return;
    }
    setSpot(
      clampSpotlightRect(
        { top: rect.top, left: rect.left, width: rect.width, height: rect.height },
        { width: vw, height: vh },
      ),
    );
  }, [active.target]);

  // Scroll the target into view and lock the spotlight cutout onto it across resizes/scrolls.
  useLayoutEffect(() => {
    if (!open || typeof window === "undefined" || typeof document === "undefined") {
      return;
    }
    const el = document.querySelector<HTMLElement>(
      `[data-walkthrough-target="${active.target}"]`,
    );
    if (el && typeof el.scrollIntoView === "function") {
      el.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
    measureTarget();

    let rafId = 0;
    const scheduleMeasure = () => {
      if (rafId) cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        rafId = 0;
        measureTarget();
      });
    };
    scheduleMeasure();

    window.addEventListener("resize", scheduleMeasure);
    window.addEventListener("scroll", scheduleMeasure, true);
    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(scheduleMeasure);
      if (el) ro.observe(el);
      if (document.body) ro.observe(document.body);
    }

    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      window.removeEventListener("resize", scheduleMeasure);
      window.removeEventListener("scroll", scheduleMeasure, true);
      ro?.disconnect();
    };
  }, [open, active.target, hasTrack, hasChart, isGenerating, measureTarget]);

  const placement = computePopoverPlacement(spot, viewport, {
    width: POPOVER_WIDTH_PX,
    height: popoverHeight,
  });

  // Measure actual rendered popover height (and observe width-transition reflows via ResizeObserver)
  // so vertical clamping & arrow alignment stay exact when compact side placement narrows the card.
  useLayoutEffect(() => {
    const el = popoverRef.current;
    if (!open || !el) return;
    const syncHeight = () => {
      const h = el.getBoundingClientRect().height;
      if (h > 0) {
        setPopoverHeight((prev) => (Math.abs(prev - h) > 1 ? h : prev));
      }
    };
    syncHeight();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(syncHeight);
    ro.observe(el);
    return () => ro.disconnect();
  }, [
    open,
    safeStep,
    hasTrack,
    hasChart,
    viewport.width,
    viewport.height,
    placement.width,
  ]);

  // Keyboard shortcuts (capture phase): Esc closes, Left/Right arrows navigate steps
  // without leaking into Play Along lane listeners behind the spotlight.
  useEffect(() => {
    if (!open || typeof window === "undefined") return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.repeat || e.metaKey || e.ctrlKey || e.altKey) {
        return;
      }
      // Yield to any other visible tooltip, modal, dialog, menu, or listbox overlay.
      if (
        typeof document !== "undefined" &&
        Array.from(
          document.querySelectorAll(
            '[role="tooltip"], [aria-modal="true"], [role="dialog"], [role="menu"], [role="listbox"]',
          ),
        ).some(
          (el) =>
            el !== popoverRef.current &&
            !popoverRef.current?.contains(el) &&
            el.getClientRects().length > 0,
        )
      ) {
        return;
      }
      const target = e.target as HTMLElement | null;
      const isEditable =
        target !== null &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable);
      if (e.key === "Escape" || e.code === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onComplete();
        return;
      }
      if (isEditable) return;
      if (e.key === "ArrowRight") {
        e.preventDefault();
        e.stopPropagation();
        if (isLast) {
          onComplete();
        } else {
          onStepChange((safeStep + 1) as WalkthroughStep);
        }
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        e.stopPropagation();
        if (safeStep > 0) {
          onStepChange(resolvePreviousWalkthroughStep(safeStep));
        }
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [open, safeStep, isLast, onStepChange, onComplete]);

  if (!open) return null;

  const arrowStyle = (): React.CSSProperties | null => {
    if (placement.side === "right") {
      return { left: -6, top: placement.arrowOffset - 6 };
    }
    if (placement.side === "left") {
      return { right: -6, top: placement.arrowOffset - 6 };
    }
    if (placement.side === "top") {
      return { bottom: -6, left: placement.arrowOffset - 6 };
    }
    if (placement.side === "bottom") {
      return { top: -6, left: placement.arrowOffset - 6 };
    }
    return null;
  };

  const arrowBorderClass =
    placement.side === "right"
      ? "border-l border-b"
      : placement.side === "left"
        ? "border-r border-t"
        : placement.side === "top"
          ? "border-r border-b"
          : "border-l border-t";
  const computedArrowStyle = arrowStyle();

  return (
    <div data-walkthrough-overlay="true">
      {/* 1. Unified dimmed backdrop + glowing spotlight cutout (moves atomically, zero desync) */}
      {spot ? (
        <>
          <div
            aria-hidden="true"
            className="fixed z-40 pointer-events-none sc-spotlight-ring"
            style={{
              top: spot.top,
              left: spot.left,
              width: spot.width,
              height: spot.height,
            }}
          />
          {/* 2. Four click-outside dismiss strips leaving the spotlight hole 100% interactive */}
          <div
            aria-hidden="true"
            onClick={onComplete}
            className="fixed z-40 left-0 right-0 top-0"
            style={{ height: Math.max(0, spot.top) }}
          />
          <div
            aria-hidden="true"
            onClick={onComplete}
            className="fixed z-40 left-0 right-0 bottom-0"
            style={{ top: spot.bottom }}
          />
          <div
            aria-hidden="true"
            onClick={onComplete}
            className="fixed z-40 left-0"
            style={{
              top: spot.top,
              width: Math.max(0, spot.left),
              height: spot.height,
            }}
          />
          <div
            aria-hidden="true"
            onClick={onComplete}
            className="fixed z-40 right-0"
            style={{
              top: spot.top,
              left: spot.right,
              height: spot.height,
            }}
          />
        </>
      ) : (
        <div
          aria-hidden="true"
          onClick={onComplete}
          className="fixed inset-0 z-40 bg-[#03050A]/76"
        />
      )}

      {/* 3. Anchored coachmark card directly adjacent to the spotlight with directional arrow */}
      <div
        ref={popoverRef}
        role="dialog"
        aria-modal="false"
        aria-labelledby={titleId}
        aria-describedby={hintId}
        tabIndex={-1}
        className="fixed z-50 max-w-[calc(100vw-28px)] rounded-2xl bg-[#0C1019]/[0.98] backdrop-blur-md border border-white/[0.14] shadow-[0_20px_56px_rgba(0,0,0,0.78)] p-4 space-y-3 sc-spotlight-popover focus:outline-none"
        style={{
          top: placement.top,
          left: placement.left,
          width: placement.width,
        }}
      >
        {computedArrowStyle && (
          <span
            aria-hidden="true"
            className={`absolute w-3 h-3 rotate-45 bg-[#0C1019] border-white/[0.14] ${arrowBorderClass}`}
            style={computedArrowStyle}
          />
        )}

        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <span className="sc-mono text-xs font-medium text-[#94A3B8] tabular-nums">
              {safeStep + 1} / {WALKTHROUGH_STEPS.length}
            </span>
            <div className="flex items-center gap-0.5">
              {WALKTHROUGH_STEPS.map((item) => {
                const done = item.id < safeStep || (item.id === 0 && hasTrack);
                const current = item.id === safeStep;
                const itemCopy = resolveWalkthroughStepCopy(item, {
                  hasTrack,
                  hasChart,
                });
                return (
                  <button
                    key={item.id}
                    type="button"
                    aria-label={`Step ${item.id + 1}: ${itemCopy.title}`}
                    aria-current={current ? "step" : undefined}
                    onClick={() => onStepChange(item.id)}
                    className="min-w-[24px] h-7 px-1 inline-flex items-center justify-center rounded-md cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 group"
                  >
                    <span
                      aria-hidden="true"
                      className={
                        current
                          ? "h-1.5 w-6 rounded-full bg-[#F8FAFC] transition-all"
                          : done
                            ? "h-1.5 w-3 rounded-full bg-[#10B981]/85 group-hover:bg-[#10B981] transition-all"
                            : "h-1.5 w-3 rounded-full bg-white/20 group-hover:bg-white/40 transition-all"
                      }
                    />
                  </button>
                );
              })}
            </div>
          </div>
          <button
            type="button"
            aria-label="Close walkthrough"
            onClick={onComplete}
            className="w-7 h-7 -mr-1 rounded-lg text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.08] inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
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
              <line x1="18" y1="6" x2="6" y2="18" />
              <line x1="6" y1="6" x2="18" y2="18" />
            </svg>
          </button>
        </div>

        <div
          role="status"
          aria-live="polite"
          aria-atomic="true"
          className="sr-only"
        >
          {stepAnnouncement}
        </div>

        <div className="space-y-1">
          <h2 id={titleId} className="text-sm font-semibold text-[#F8FAFC]">
            <span className="sr-only">
              Walkthrough step {safeStep + 1} of {WALKTHROUGH_STEPS.length}:{" "}
            </span>
            {copy.title}
          </h2>
          <p id={hintId} className="text-xs leading-relaxed text-[#CBD5E1]">
            {copy.hint}
          </p>
        </div>

        <div className="flex items-center justify-between gap-2 pt-1">
          <button
            type="button"
            onClick={onComplete}
            className="h-8 px-2.5 -ml-1 rounded-lg text-xs font-medium text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            Skip
          </button>
          <div className="flex items-center gap-1.5">
            {safeStep > 0 && (
              <button
                type="button"
                onClick={() => onStepChange(resolvePreviousWalkthroughStep(safeStep))}
                className="h-8 px-3 rounded-lg text-xs font-medium text-[#CBD5E1] hover:text-[#F8FAFC] border border-white/[0.12] bg-[#131927] hover:border-white/[0.25] inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                Back
              </button>
            )}
            <button
              type="button"
              onClick={() => {
                if (isLast) {
                  onComplete();
                } else {
                  onStepChange((safeStep + 1) as WalkthroughStep);
                }
              }}
              className="btn-accent h-8 px-3.5 rounded-lg text-xs font-semibold inline-flex items-center justify-center cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0C1019]"
            >
              {isLast ? "Done" : "Next"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
