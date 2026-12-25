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

export function useDancePadGamepad(active: boolean): void {
  const prevRef = useRef<[boolean, boolean, boolean, boolean]>([
    false,
    false,
    false,
    false,
  ]);

  useEffect(() => {
    if (!active || typeof navigator === "undefined" || typeof navigator.getGamepads !== "function") {
      return;
    }

    let rafId = 0;
    const poll = () => {
      const pads = navigator.getGamepads();
      const combined: [boolean, boolean, boolean, boolean] = [
        false,
        false,
        false,
        false,
      ];
      for (const pad of pads) {
        if (!pad) continue;
        const mapped = mapGamepadButtonsToLanes(pad.buttons, pad.axes);
        for (let i = 0; i < 4; i++) {
          if (mapped[i]) combined[i] = true;
        }
      }
      for (let i = 0; i < 4; i++) {
        if (combined[i] !== prevRef.current[i]) {
          window.dispatchEvent(
            new KeyboardEvent(combined[i] ? "keydown" : "keyup", {
              code: LANE_KEY_CODES[i],
              bubbles: true,
              cancelable: true,
            }),
          );
          prevRef.current[i] = combined[i];
        }
      }
      rafId = requestAnimationFrame(poll);
    };

    rafId = requestAnimationFrame(poll);
    return () => {
      cancelAnimationFrame(rafId);
      for (let i = 0; i < 4; i++) {
        if (prevRef.current[i]) {
          window.dispatchEvent(
            new KeyboardEvent("keyup", {
              code: LANE_KEY_CODES[i],
              bubbles: true,
              cancelable: true,
            }),
          );
          prevRef.current[i] = false;
        }
      }
    };
  }, [active]);
}
