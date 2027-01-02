import {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type FocusEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";

export type TooltipSide = "top" | "bottom" | "right" | "left";

export interface TooltipBadge {
  text: string;
  tone?: "emerald" | "cyan" | "slate";
}

export interface TooltipProps {
  content: string;
  label?: string;
  badge?: TooltipBadge;
  side?: TooltipSide;
  disabled?: boolean;
  className?: string;
  children: ReactNode;
}

export interface TooltipRect {
  top: number;
  left: number;
  right: number;
  bottom: number;
  width: number;
  height: number;
}

export interface TooltipPlacement {
  side: TooltipSide;
  top: number;
  left: number;
  arrowOffset: number;
}

const TOOLTIP_GAP_PX = 8;
const VIEWPORT_MARGIN_PX = 10;
const HOVER_DELAY_MS = 100;
export const INTERACTIVE_TARGET_SELECTOR =
  'button:not(:disabled), a[href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), label, [role="button"]:not([aria-disabled="true"]), [role="menuitem"]:not([aria-disabled="true"]), [role="tab"]:not([aria-disabled="true"])';

function resolveTargetElement(target: EventTarget | null): Element | null {
  if (!target) return null;
  if (typeof (target as { closest?: unknown }).closest === "function") {
    return target as Element;
  }
  const parent = (target as { parentElement?: Element | null }).parentElement;
  if (parent && typeof parent.closest === "function") {
    return parent;
  }
  return null;
}

function isControlDisabled(control: unknown): boolean {
  if (!control || typeof control !== "object") return true;
  const ctrl = control as {
    disabled?: boolean;
    matches?: (selector: string) => boolean;
    getAttribute?: (name: string) => string | null;
    closest?: (selector: string) => Element | null;
  };
  if (ctrl.disabled) return true;
  if (typeof ctrl.getAttribute === "function" && ctrl.getAttribute("aria-disabled") === "true") {
    return true;
  }
  if (typeof ctrl.closest === "function") {
    try {
      if (Boolean(ctrl.closest("[inert]"))) return true;
    } catch {
      // Ignore environments without [inert] selector matching support.
    }
  }
  if (typeof ctrl.matches === "function") {
    try {
      if (ctrl.matches(":disabled")) return true;
    } catch {
      // Ignore environments without :disabled selector matching support.
    }
  }
  return false;
}

export function isInteractiveTooltipTarget(
  target: EventTarget | null,
  boundary: Element | null = null,
): boolean {
  const el = resolveTargetElement(target);
  if (!el) return false;
  if (typeof el.closest === "function") {
    try {
      if (Boolean(el.closest("[inert]"))) return false;
    } catch {
      // Ignore environments without [inert] selector matching support.
    }
  }
  let match: Element | null = null;
  try {
    match = el.closest(INTERACTIVE_TARGET_SELECTOR);
  } catch {
    return false;
  }
  if (!match) return false;
  if (boundary && !boundary.contains(match)) return false;
  if (typeof match.getAttribute === "function" && match.getAttribute("aria-disabled") === "true") {
    return false;
  }
  if (typeof match.tagName === "string" && match.tagName.toUpperCase() === "LABEL") {
    const labelEl = match as HTMLLabelElement;
    if ("control" in labelEl) {
      return Boolean(labelEl.control && !isControlDisabled(labelEl.control));
    }
    return false;
  }
  return true;
}

export function shouldOpenTooltipOnFocus(
  suppressPointerFocus: boolean,
  target: EventTarget | null,
): boolean {
  if (suppressPointerFocus) return false;
  const matchable = target as { matches?: (selector: string) => boolean } | null;
  if (matchable && typeof matchable.matches === "function") {
    try {
      return matchable.matches(":focus-visible");
    } catch {
      return true;
    }
  }
  return true;
}

export function computeTooltipPlacement(
  trigger: TooltipRect,
  tip: { width: number; height: number },
  viewport: { width: number; height: number },
  preferred: TooltipSide = "top",
): TooltipPlacement {
  const spaceTop = trigger.top - VIEWPORT_MARGIN_PX;
  const spaceBottom = viewport.height - trigger.bottom - VIEWPORT_MARGIN_PX;
  const spaceRight = viewport.width - trigger.right - VIEWPORT_MARGIN_PX;
  const spaceLeft = trigger.left - VIEWPORT_MARGIN_PX;

  let side: TooltipSide = preferred;
  if (preferred === "top" && spaceTop < tip.height + TOOLTIP_GAP_PX && spaceBottom > spaceTop) {
    side = "bottom";
  } else if (
    preferred === "bottom" &&
    spaceBottom < tip.height + TOOLTIP_GAP_PX &&
    spaceTop > spaceBottom
  ) {
    side = "top";
  } else if (preferred === "right" && spaceRight < tip.width + TOOLTIP_GAP_PX) {
    if (spaceLeft >= tip.width + TOOLTIP_GAP_PX) {
      side = "left";
    } else {
      side = spaceBottom >= tip.height + TOOLTIP_GAP_PX ? "bottom" : "top";
    }
  } else if (preferred === "left" && spaceLeft < tip.width + TOOLTIP_GAP_PX) {
    if (spaceRight >= tip.width + TOOLTIP_GAP_PX) {
      side = "right";
    } else {
      side = spaceBottom >= tip.height + TOOLTIP_GAP_PX ? "bottom" : "top";
    }
  }

  const clampX = (x: number) =>
    Math.max(
      VIEWPORT_MARGIN_PX,
      Math.min(x, viewport.width - tip.width - VIEWPORT_MARGIN_PX),
    );
  const clampY = (y: number) =>
    Math.max(
      VIEWPORT_MARGIN_PX,
      Math.min(y, viewport.height - tip.height - VIEWPORT_MARGIN_PX),
    );
  const clampArrow = (offset: number, span: number) =>
    Math.max(12, Math.min(offset, Math.max(12, span - 12)));

  const triggerMidX = trigger.left + trigger.width / 2;
  const triggerMidY = trigger.top + trigger.height / 2;

  if (side === "top") {
    const left = clampX(triggerMidX - tip.width / 2);
    const top = clampY(trigger.top - tip.height - TOOLTIP_GAP_PX);
    return { side, top, left, arrowOffset: clampArrow(triggerMidX - left, tip.width) };
  }
  if (side === "bottom") {
    const left = clampX(triggerMidX - tip.width / 2);
    const top = clampY(trigger.bottom + TOOLTIP_GAP_PX);
    return { side, top, left, arrowOffset: clampArrow(triggerMidX - left, tip.width) };
  }
  if (side === "right") {
    const left = clampX(trigger.right + TOOLTIP_GAP_PX);
    const top = clampY(triggerMidY - tip.height / 2);
    return { side, top, left, arrowOffset: clampArrow(triggerMidY - top, tip.height) };
  }
  const left = clampX(trigger.left - tip.width - TOOLTIP_GAP_PX);
  const top = clampY(triggerMidY - tip.height / 2);
  return { side: "left", top, left, arrowOffset: clampArrow(triggerMidY - top, tip.height) };
}

const useIsomorphicLayoutEffect =
  typeof window !== "undefined" ? useLayoutEffect : useEffect;

export function Tooltip({
  content,
  label,
  badge,
  side = "top",
  disabled = false,
  className = "inline-flex",
  children,
}: TooltipProps) {
  const tooltipId = useId();
  const triggerRef = useRef<HTMLSpanElement | null>(null);
  const tipRef = useRef<HTMLDivElement | null>(null);
  const timerRef = useRef<number | null>(null);
  const suppressFocusRef = useRef(false);
  const [open, setOpen] = useState(false);
  const [placement, setPlacement] = useState<TooltipPlacement | null>(null);

  const clearTimer = useCallback(() => {
    if (timerRef.current !== null && typeof window !== "undefined") {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const hide = useCallback(() => {
    clearTimer();
    setOpen(false);
  }, [clearTimer]);

  const scheduleOpen = useCallback(() => {
    if (disabled || !content) return;
    clearTimer();
    if (typeof window === "undefined") return;
    timerRef.current = window.setTimeout(() => {
      timerRef.current = null;
      setOpen(true);
    }, HOVER_DELAY_MS);
  }, [clearTimer, content, disabled]);

  const openImmediate = useCallback(() => {
    if (disabled || !content) return;
    clearTimer();
    setOpen(true);
  }, [clearTimer, content, disabled]);

  const handleMouseEnter = useCallback(() => {
    suppressFocusRef.current = false;
    scheduleOpen();
  }, [scheduleOpen]);

  const handleMouseLeave = useCallback(() => {
    suppressFocusRef.current = false;
    hide();
  }, [hide]);

  const handlePointerDown = useCallback(
    (e: ReactPointerEvent<HTMLSpanElement>) => {
      if (!isInteractiveTooltipTarget(e.target, triggerRef.current)) return;
      suppressFocusRef.current = true;
      hide();
    },
    [hide],
  );

  const handleClick = useCallback(
    (e: ReactMouseEvent<HTMLSpanElement>) => {
      if (!isInteractiveTooltipTarget(e.target, triggerRef.current)) return;
      suppressFocusRef.current = true;
      hide();
    },
    [hide],
  );

  const handleFocus = useCallback(
    (e: FocusEvent<HTMLSpanElement>) => {
      if (!shouldOpenTooltipOnFocus(suppressFocusRef.current, e.target)) {
        return;
      }
      openImmediate();
    },
    [openImmediate],
  );

  const handleBlur = useCallback(() => {
    suppressFocusRef.current = false;
    hide();
  }, [hide]);

  useEffect(() => {
    if (disabled || !content) {
      hide();
    }
  }, [content, disabled, hide]);

  useEffect(() => () => clearTimer(), [clearTimer]);

  const updatePosition = useCallback(() => {
    if (typeof window === "undefined") return;
    const triggerEl = triggerRef.current;
    const tipEl = tipRef.current;
    if (!triggerEl || !tipEl) return;
    const tr = triggerEl.getBoundingClientRect();
    const tp = tipEl.getBoundingClientRect();
    if (tr.width === 0 && tr.height === 0) return;
    setPlacement(
      computeTooltipPlacement(
        tr,
        { width: tp.width || 200, height: tp.height || 36 },
        { width: window.innerWidth, height: window.innerHeight },
        side,
      ),
    );
  }, [side]);

  useIsomorphicLayoutEffect(() => {
    if (!open) {
      setPlacement(null);
      return;
    }
    updatePosition();
  }, [open, content, label, badge?.text, updatePosition]);

  useEffect(() => {
    if (!open || typeof window === "undefined") return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" || e.code === "Escape") {
        if (e.defaultPrevented || e.repeat || e.metaKey || e.ctrlKey || e.altKey) {
          return;
        }
        e.preventDefault();
        e.stopPropagation();
        hide();
      }
    };
    window.addEventListener("scroll", hide, true);
    window.addEventListener("resize", hide);
    window.addEventListener("keydown", onKeyDown, true);
    return () => {
      window.removeEventListener("scroll", hide, true);
      window.removeEventListener("resize", hide);
      window.removeEventListener("keydown", onKeyDown, true);
    };
  }, [open, hide]);

  if (!content) {
    return <>{children}</>;
  }

  const badgeToneCls =
    badge?.tone === "emerald"
      ? "bg-[#10B981]/14 text-[#34D399] border-[#10B981]/35"
      : badge?.tone === "cyan"
        ? "bg-[#38BDF8]/14 text-[#7DD3FC] border-[#38BDF8]/35"
        : "bg-white/[0.06] text-[#CBD5E1] border-white/[0.12]";

  const arrowPosStyle: React.CSSProperties | undefined = placement
    ? placement.side === "top"
      ? { bottom: -4, left: placement.arrowOffset - 4 }
      : placement.side === "bottom"
        ? { top: -4, left: placement.arrowOffset - 4 }
        : placement.side === "right"
          ? { left: -4, top: placement.arrowOffset - 4 }
          : { right: -4, top: placement.arrowOffset - 4 }
    : undefined;

  const arrowBorderCls =
    placement?.side === "top"
      ? "border-r border-b"
      : placement?.side === "bottom"
        ? "border-l border-t"
        : placement?.side === "right"
          ? "border-l border-b"
          : "border-r border-t";

  return (
    <span
      ref={triggerRef}
      data-tooltip={content}
      data-tooltip-label={label || undefined}
      aria-describedby={open ? tooltipId : undefined}
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
      onPointerDownCapture={handlePointerDown}
      onClick={handleClick}
      onFocus={handleFocus}
      onBlur={handleBlur}
      className={className}
    >
      {children}
      {open &&
        typeof document !== "undefined" &&
        createPortal(
          <div
            ref={tipRef}
            id={tooltipId}
            role="tooltip"
            style={{
              top: placement ? placement.top : -9999,
              left: placement ? placement.left : -9999,
              visibility: placement ? "visible" : "hidden",
            }}
            className="sc-tooltip fixed z-[90] pointer-events-none max-w-[248px] rounded-lg border border-white/[0.18] bg-[#0E1525] px-2.5 py-2 shadow-2xl"
          >
            {placement && arrowPosStyle && (
              <span
                aria-hidden="true"
                style={arrowPosStyle}
                className={`absolute w-2 h-2 rotate-45 bg-[#0E1525] border-white/[0.18] ${arrowBorderCls}`}
              />
            )}
            {(label || badge) && (
              <div className="flex items-center justify-between gap-2 mb-1">
                {label && (
                  <span className="text-xs font-semibold text-[#F8FAFC] leading-none">
                    {label}
                  </span>
                )}
                {badge && (
                  <span
                    className={`px-1.5 py-0.5 rounded text-xs sc-mono font-medium border leading-none shrink-0 ${badgeToneCls}`}
                  >
                    {badge.text}
                  </span>
                )}
              </div>
            )}
            <p className="text-xs leading-snug text-[#CBD5E1]">{content}</p>
          </div>,
          document.body,
        )}
    </span>
  );
}
