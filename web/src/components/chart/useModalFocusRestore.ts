import { useEffect, useRef, type RefObject } from "react";

/**
 * Focus a modal dialog container on mount (and when ``focusKey`` changes) and
 * restore the previously focused element on unmount only when focus is still
 * unassigned or inside ``boundaryRef`` (never stealing focus if the user moved
 * it elsewhere).
 */
export function useModalFocusRestore(
  focusTargetRef: RefObject<HTMLElement | null>,
  boundaryRef: RefObject<HTMLElement | null> = focusTargetRef,
  focusKey?: string | number | boolean,
): void {
  const prevFocusRef = useRef<HTMLElement | null>(null);
  const latestBoundaryRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    latestBoundaryRef.current = boundaryRef.current;
  }, [boundaryRef, focusKey]);

  useEffect(() => {
    if (typeof document === "undefined") return;
    const active = document.activeElement;
    latestBoundaryRef.current = boundaryRef.current;
    prevFocusRef.current =
      active instanceof HTMLElement &&
      active !== document.body &&
      active !== document.documentElement
        ? active
        : null;
    return () => {
      const prev = prevFocusRef.current;
      const cur = document.activeElement;
      const boundary = boundaryRef.current ?? latestBoundaryRef.current;
      const focusStillInDialog =
        !cur ||
        cur === document.body ||
        cur === document.documentElement ||
        Boolean(boundary?.contains(cur));
      if (
        focusStillInDialog &&
        prev &&
        prev.isConnected &&
        prev.closest("[inert]") === null &&
        !prev.hasAttribute("disabled") &&
        !prev.matches?.(":disabled") &&
        prev.getAttribute("aria-disabled") !== "true" &&
        prev.getClientRects().length > 0
      ) {
        prev.focus({ preventScroll: true });
      }
    };
  }, [boundaryRef]);

  useEffect(() => {
    focusTargetRef.current?.focus({ preventScroll: true });
  }, [focusTargetRef, focusKey]);
}
