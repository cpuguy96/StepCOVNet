import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  LANE_KEY_CODES,
  createDancePadPollLoop,
  releaseDancePadLanes,
  syncDancePadLanes,
} from "../desktop/components/GamepadListener";
import { isInteractiveTooltipTarget } from "../desktop/components/Tooltip";

class FakeKeyboardEvent {
  type: string;
  key: string;
  code: string;
  bubbles: boolean;
  cancelable: boolean;
  constructor(
    type: string,
    init?: {
      key?: string;
      code?: string;
      bubbles?: boolean;
      cancelable?: boolean;
    },
  ) {
    this.type = type;
    this.key = init?.key ?? "";
    this.code = init?.code ?? "";
    this.bubbles = Boolean(init?.bubbles);
    this.cancelable = Boolean(init?.cancelable);
  }
}

describe("Desktop GamepadListener and Tooltip input guards", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("dispatches both key and code on dance pad transitions and handles sparse/undefined/null pad lists", () => {
    const dispatched: Array<FakeKeyboardEvent> = [];
    vi.stubGlobal("KeyboardEvent", FakeKeyboardEvent);
    const target = {
      dispatchEvent: (ev: Event) => {
        dispatched.push(ev as unknown as FakeKeyboardEvent);
        return true;
      },
    };

    const prev: [boolean, boolean, boolean, boolean] = [
      false,
      false,
      false,
      false,
    ];

    const dpad = Array.from({ length: 16 }, () => ({ pressed: false }));
    dpad[14].pressed = true;
    dpad[15].pressed = true;
    const sparsePads: ArrayLike<{ buttons: Array<{ pressed: boolean }>; axes?: number[] } | null> = {
      length: 3,
      0: null,
      2: { buttons: dpad },
    };
    syncDancePadLanes(prev, sparsePads, target);
    expect(prev).toEqual([true, false, false, true]);
    expect(dispatched).toEqual([
      expect.objectContaining({
        type: "keydown",
        key: LANE_KEY_CODES[0],
        code: LANE_KEY_CODES[0],
        bubbles: true,
        cancelable: true,
      }),
      expect.objectContaining({
        type: "keydown",
        key: LANE_KEY_CODES[3],
        code: LANE_KEY_CODES[3],
        bubbles: true,
        cancelable: true,
      }),
    ]);

    // Holding same buttons emits no duplicate events
    syncDancePadLanes(prev, [{ buttons: dpad, axes: [] }], target);
    expect(dispatched).toHaveLength(2);

    // Null/undefined pads release active lanes cleanly without throwing
    syncDancePadLanes(prev, undefined, target);
    expect(prev).toEqual([false, false, false, false]);
    expect(dispatched.slice(2)).toEqual([
      expect.objectContaining({
        type: "keyup",
        key: LANE_KEY_CODES[0],
        code: LANE_KEY_CODES[0],
      }),
      expect.objectContaining({
        type: "keyup",
        key: LANE_KEY_CODES[3],
        code: LANE_KEY_CODES[3],
      }),
    ]);

    // Explicit releaseDancePadLanes releases held lanes
    const downPad = Array.from({ length: 16 }, () => ({ pressed: false }));
    downPad[13].pressed = true;
    syncDancePadLanes(prev, [{ buttons: downPad }], target);
    expect(prev).toEqual([false, true, false, false]);
    releaseDancePadLanes(prev, target);
    expect(prev).toEqual([false, false, false, false]);
    expect(dispatched[dispatched.length - 1]).toEqual(
      expect.objectContaining({
        type: "keyup",
        key: LANE_KEY_CODES[1],
        code: LANE_KEY_CODES[1],
      }),
    );
  });

  it("suppresses re-press while blurred/unfocused, recovers from getGamepads throw, and never leaks rAF on sync teardown", () => {
    vi.stubGlobal("KeyboardEvent", FakeKeyboardEvent);
    const dispatched: Array<FakeKeyboardEvent> = [];
    const listeners = new Map<string, () => void>();
    let scheduledCb: FrameRequestCallback | null = null;
    let nextRafId = 1;
    let cancelledId = -1;
    let stopLoop: (() => void) | null = null;
    let teardownOnNextDispatch = false;

    const target = {
      addEventListener(type: string, fn: EventListenerOrEventListenerObject) {
        listeners.set(type, fn as () => void);
      },
      removeEventListener(type: string) {
        listeners.delete(type);
      },
      dispatchEvent(ev: Event) {
        dispatched.push(ev as unknown as FakeKeyboardEvent);
        if (teardownOnNextDispatch && stopLoop) {
          teardownOnNextDispatch = false;
          stopLoop();
        }
        return true;
      },
    };

    const heldLeft = Array.from({ length: 16 }, () => ({ pressed: false }));
    heldLeft[14].pressed = true;
    let throwOnPoll = false;
    let docFocused = true;
    const prev: [boolean, boolean, boolean, boolean] = [false, false, false, false];

    stopLoop = createDancePadPollLoop({
      prev,
      target,
      getGamepads: () => {
        if (throwOnPoll) throw new Error("SecurityError");
        return [{ buttons: heldLeft }];
      },
      doc: {
        hidden: false,
        hasFocus: () => docFocused,
      },
      requestFrame: (cb) => {
        scheduledCb = cb;
        return nextRafId++;
      },
      cancelFrame: (id) => {
        cancelledId = id;
        scheduledCb = null;
      },
    });

    // Tick 1 (focused): dispatches ArrowLeft keydown
    scheduledCb!(16);
    expect(dispatched.map((e) => `${e.type}:${e.code}`)).toEqual(["keydown:ArrowLeft"]);

    // Window blur releases held lane, and subsequent rAF tick while unfocused MUST NOT re-press
    docFocused = false;
    listeners.get("blur")!();
    expect(dispatched.map((e) => `${e.type}:${e.code}`)).toEqual([
      "keydown:ArrowLeft",
      "keyup:ArrowLeft",
    ]);
    scheduledCb!(32);
    expect(dispatched).toHaveLength(2);

    // Refocusing resumes polling and detects held pad cleanly
    docFocused = true;
    listeners.get("focus")!();
    scheduledCb!(48);
    expect(dispatched.map((e) => `${e.type}:${e.code}`)).toEqual([
      "keydown:ArrowLeft",
      "keyup:ArrowLeft",
      "keydown:ArrowLeft",
    ]);

    // Throwing getGamepads() releases held lane without crashing poll loop
    throwOnPoll = true;
    scheduledCb!(64);
    expect(dispatched[dispatched.length - 1]).toEqual(
      expect.objectContaining({ type: "keyup", code: "ArrowLeft" }),
    );

    // Synchronous teardown triggered inside dispatchEvent must emit keyup, leave prev clean, and NOT reschedule rAF
    throwOnPoll = false;
    teardownOnNextDispatch = true;
    const tick = scheduledCb!;
    scheduledCb = null;
    tick(80);
    expect(scheduledCb).toBeNull();
    expect(cancelledId).toBeGreaterThan(0);
    expect(listeners.size).toBe(0);
    expect(prev).toEqual([false, false, false, false]);
    expect(dispatched[dispatched.length - 1]).toEqual(
      expect.objectContaining({ type: "keyup", code: "ArrowLeft" }),
    );
  });

  it("rejects [inert] ancestors, [inert] descendants, and inert label controls while accepting active controls", () => {
    const activeButton = {
      tagName: "BUTTON",
      getAttribute: () => null,
      closest(sel: string) {
        return sel === "[inert]" ? null : activeButton;
      },
    };
    const inertAncestorButton = {
      tagName: "BUTTON",
      getAttribute: () => null,
      closest(sel: string) {
        return sel === "[inert]" ? inertAncestorButton : inertAncestorButton;
      },
    };
    const inertSpanInsideButton = {
      tagName: "SPAN",
      getAttribute: () => null,
      closest(sel: string) {
        return sel === "[inert]" ? inertSpanInsideButton : activeButton;
      },
    };
    const throwingClosestButton = {
      tagName: "BUTTON",
      getAttribute: () => null,
      closest(sel: string) {
        if (sel === "[inert]") throw new Error("unsupported selector");
        return throwingClosestButton;
      },
    };
    const inertInputControl = {
      disabled: false,
      getAttribute: () => null,
      closest: (sel: string) => (sel === "[inert]" ? {} : null),
      matches: () => false,
    };
    const labelForInertInput = {
      tagName: "LABEL",
      control: inertInputControl,
      getAttribute: () => null,
      closest(sel: string) {
        return sel === "[inert]" ? null : labelForInertInput;
      },
    };
    const fakeBoundary = {
      contains: () => true,
    } as unknown as Element;

    expect(
      isInteractiveTooltipTarget(activeButton as unknown as EventTarget, fakeBoundary),
    ).toBe(true);
    expect(
      isInteractiveTooltipTarget(
        inertAncestorButton as unknown as EventTarget,
        fakeBoundary,
      ),
    ).toBe(false);
    expect(
      isInteractiveTooltipTarget(
        inertSpanInsideButton as unknown as EventTarget,
        fakeBoundary,
      ),
    ).toBe(false);
    expect(
      isInteractiveTooltipTarget(
        throwingClosestButton as unknown as EventTarget,
        fakeBoundary,
      ),
    ).toBe(true);
    expect(
      isInteractiveTooltipTarget(
        labelForInertInput as unknown as EventTarget,
        fakeBoundary,
      ),
    ).toBe(false);

    const tooltipSrc = fs.readFileSync(
      path.resolve(__dirname, "../desktop/components/Tooltip.tsx"),
      "utf-8",
    );
    expect(tooltipSrc).toContain(
      "e.defaultPrevented || e.repeat || e.metaKey || e.ctrlKey || e.altKey",
    );
  });
});
