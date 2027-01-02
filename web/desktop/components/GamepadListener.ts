import { useEffect, useRef } from "react";

export const LANE_KEY_CODES = [
  "ArrowLeft",
  "ArrowDown",
  "ArrowUp",
  "ArrowRight",
] as const;

/**
 * Map standard USB dance pad / gamepad buttons & axes to 4 DDR lanes:
 * 0 = Left, 1 = Down, 2 = Up, 3 = Right.
 */
export function mapGamepadButtonsToLanes(
  buttons: ReadonlyArray<{ pressed: boolean }>,
  axes: ReadonlyArray<number> = [],
): [boolean, boolean, boolean, boolean] {
  const lanes: [boolean, boolean, boolean, boolean] = [false, false, false, false];
  // Standard W3C D-pad indices: 12=Up, 13=Down, 14=Left, 15=Right
  if (buttons[14]?.pressed) lanes[0] = true;
  if (buttons[13]?.pressed) lanes[1] = true;
  if (buttons[12]?.pressed) lanes[2] = true;
  if (buttons[15]?.pressed) lanes[3] = true;
  // Common USB dance pad face buttons: 0=Down/Cross, 1=Right/Circle, 2=Left/Square, 3=Up/Triangle
  if (buttons.length >= 4 && !lanes[0] && !lanes[1] && !lanes[2] && !lanes[3]) {
    if (buttons[2]?.pressed) lanes[0] = true;
    if (buttons[0]?.pressed) lanes[1] = true;
    if (buttons[3]?.pressed) lanes[2] = true;
    if (buttons[1]?.pressed) lanes[3] = true;
  }
  // Axis-mapped dance pads (left stick / hat axes)
  const ax0 = axes[0] ?? 0;
  const ax1 = axes[1] ?? 0;
  if (ax0 < -0.5) lanes[0] = true;
  if (ax0 > 0.5) lanes[3] = true;
  if (ax1 > 0.5) lanes[1] = true;
  if (ax1 < -0.5) lanes[2] = true;
  return lanes;
}

export interface GamepadLike {
  readonly buttons: ReadonlyArray<{ pressed: boolean }>;
  readonly axes?: ReadonlyArray<number>;
}

export function dispatchLaneKeyEvent(
  target: Pick<Window, "dispatchEvent">,
  laneIndex: number,
  pressed: boolean,
): void {
  const code = LANE_KEY_CODES[laneIndex];
  if (!code) return;
  target.dispatchEvent(
    new KeyboardEvent(pressed ? "keydown" : "keyup", {
      key: code,
      code,
      bubbles: true,
      cancelable: true,
    }),
  );
}

export function syncDancePadLanes(
  prev: [boolean, boolean, boolean, boolean],
  pads: ArrayLike<GamepadLike | null> | null | undefined,
  target: Pick<Window, "dispatchEvent">,
  shouldContinue?: () => boolean,
): void {
  const combined: [boolean, boolean, boolean, boolean] = [
    false,
    false,
    false,
    false,
  ];
  if (pads) {
    for (let idx = 0; idx < pads.length; idx++) {
      const pad = pads[idx];
      if (!pad) continue;
      const mapped = mapGamepadButtonsToLanes(pad.buttons, pad.axes ?? []);
      for (let i = 0; i < 4; i++) {
        if (mapped[i]) combined[i] = true;
      }
    }
  }
  for (let i = 0; i < 4; i++) {
    if (shouldContinue && !shouldContinue()) return;
    if (combined[i] !== prev[i]) {
      const next = combined[i];
      prev[i] = next;
      dispatchLaneKeyEvent(target, i, next);
    }
  }
}

export function releaseDancePadLanes(
  prev: [boolean, boolean, boolean, boolean],
  target: Pick<Window, "dispatchEvent">,
): void {
  for (let i = 0; i < 4; i++) {
    if (prev[i]) {
      prev[i] = false;
      dispatchLaneKeyEvent(target, i, false);
    }
  }
}

export function isDocumentFocusedForGamepad(
  doc: { hidden?: boolean; hasFocus?: () => boolean } | null | undefined,
): boolean {
  if (!doc) return true;
  if (doc.hidden) return false;
  if (typeof doc.hasFocus === "function") {
    try {
      return doc.hasFocus();
    } catch {
      return true;
    }
  }
  return true;
}

export function createDancePadPollLoop(opts: {
  prev: [boolean, boolean, boolean, boolean];
  target: Pick<Window, "dispatchEvent" | "addEventListener" | "removeEventListener">;
  getGamepads: () => ArrayLike<GamepadLike | null> | null | undefined;
  doc?: { hidden?: boolean; hasFocus?: () => boolean } | null;
  requestFrame: (cb: FrameRequestCallback) => number;
  cancelFrame: (id: number) => void;
}): () => void {
  const { prev, target, getGamepads, doc, requestFrame, cancelFrame } = opts;
  let cancelled = false;
  let focused = isDocumentFocusedForGamepad(doc);
  let rafId = 0;

  const onBlur = () => {
    focused = false;
    releaseDancePadLanes(prev, target);
  };
  const onFocus = () => {
    focused = isDocumentFocusedForGamepad(doc);
  };

  const poll = () => {
    if (cancelled) return;
    if (!focused || !isDocumentFocusedForGamepad(doc)) {
      releaseDancePadLanes(prev, target);
    } else {
      let pads: ArrayLike<GamepadLike | null> | null | undefined = null;
      try {
        pads = getGamepads();
      } catch {
        pads = null;
      }
      syncDancePadLanes(prev, pads, target, () => !cancelled);
    }
    if (!cancelled) {
      rafId = requestFrame(poll);
    }
  };

  target.addEventListener("blur", onBlur);
  target.addEventListener("focus", onFocus);
  rafId = requestFrame(poll);

  return () => {
    cancelled = true;
    target.removeEventListener("blur", onBlur);
    target.removeEventListener("focus", onFocus);
    cancelFrame(rafId);
    releaseDancePadLanes(prev, target);
  };
}

export function useDancePadGamepad(active: boolean): void {
  const prevRef = useRef<[boolean, boolean, boolean, boolean]>([
    false,
    false,
    false,
    false,
  ]);

  useEffect(() => {
    if (
      !active ||
      typeof window === "undefined" ||
      typeof navigator === "undefined" ||
      typeof navigator.getGamepads !== "function"
    ) {
      return;
    }

    return createDancePadPollLoop({
      prev: prevRef.current,
      target: window,
      getGamepads: () => navigator.getGamepads(),
      doc: typeof document !== "undefined" ? document : null,
      requestFrame: (cb) => requestAnimationFrame(cb),
      cancelFrame: (id) => cancelAnimationFrame(id),
    });
  }, [active]);
}
