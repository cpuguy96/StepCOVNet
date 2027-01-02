import { type RefObject, useCallback, useEffect, useRef } from "react";
import { applyAudioOffsetSec } from "@chart/chartConstants";
import {
  clearVisualLaneGlow,
  keyToLane,
  pressLane,
  releaseLane,
  type GameState,
  type LaneIndex,
} from "@chart/GameEngine";
import { resolveTouchCol } from "../components/MobilePlayCanvas";
import type { PauseView } from "../screens/PlayPauseOverlay";
import type { StagePhase } from "../screens/playAlongHelpers";
import { triggerTapHaptic } from "../services/haptics";

export interface UsePlayAlongInputOptions {
  autoplay: boolean;
  playfieldRef: RefObject<HTMLDivElement | null>;
  gameStateRef: RefObject<GameState>;
  phaseRef: RefObject<StagePhase>;
  pauseViewRef: RefObject<PauseView>;
  songTimeRef: RefObject<number>;
  audioOffsetRef: RefObject<number>;
  hapticsRef: RefObject<boolean>;
  onResume: () => void;
}

export interface PlayAlongInputController {
  pressedVisualRef: RefObject<[boolean, boolean, boolean, boolean]>;
  pressedPressMsRef: RefObject<[number, number, number, number]>;
  pressedReleaseMsRef: RefObject<[number, number, number, number]>;
  releaseAllInputs: (clearVisualGlow?: boolean) => void;
  handlePointerDown: (e: React.PointerEvent<HTMLDivElement>) => void;
  handlePointerUp: (e: React.PointerEvent<HTMLDivElement>) => void;
}

export function usePlayAlongInput({
  autoplay,
  playfieldRef,
  gameStateRef,
  phaseRef,
  pauseViewRef,
  songTimeRef,
  audioOffsetRef,
  hapticsRef,
  onResume,
}: UsePlayAlongInputOptions): PlayAlongInputController {
  // Multi-source input tracking (multi-touch identifiers + pointerId map + keyboard)
  const touchLanesRef = useRef<Map<number, LaneIndex>>(new Map());
  const pointerLanesRef = useRef<Map<number, LaneIndex>>(new Map());
  const keyLanesRef = useRef<Map<string, LaneIndex>>(new Map());
  const pressedVisualRef = useRef<[boolean, boolean, boolean, boolean]>([
    false,
    false,
    false,
    false,
  ]);
  const pressedPressMsRef = useRef<[number, number, number, number]>([
    0, 0, 0, 0,
  ]);
  const pressedReleaseMsRef = useRef<[number, number, number, number]>([
    0, 0, 0, 0,
  ]);

  const isLaneHeldByAnyInput = useCallback((col: LaneIndex): boolean => {
    for (const lane of touchLanesRef.current.values()) {
      if (lane === col) return true;
    }
    for (const lane of pointerLanesRef.current.values()) {
      if (lane === col) return true;
    }
    for (const lane of keyLanesRef.current.values()) {
      if (lane === col) return true;
    }
    return false;
  }, []);

  const releaseAllInputs = useCallback(
    (clearVisualGlow = false) => {
      touchLanesRef.current.clear();
      pointerLanesRef.current.clear();
      keyLanesRef.current.clear();
      const nowMs = performance.now();
      for (let c = 0; c < 4; c++) {
        const wasPressed = pressedVisualRef.current[c];
        pressedVisualRef.current[c] = false;
        if (clearVisualGlow) {
          pressedPressMsRef.current[c] = 0;
          pressedReleaseMsRef.current[c] = 0;
        } else if (wasPressed) {
          pressedReleaseMsRef.current[c] = nowMs;
        }
        releaseLane(gameStateRef.current, c as LaneIndex, nowMs);
      }
      if (clearVisualGlow) {
        clearVisualLaneGlow(gameStateRef.current);
      }
    },
    [gameStateRef],
  );

  const triggerLaneDown = useCallback(
    (col: LaneIndex) => {
      const nowMs = performance.now();
      pressedVisualRef.current[col] = true;
      pressedPressMsRef.current[col] = nowMs;
      void triggerTapHaptic(hapticsRef.current);
      if (
        autoplay ||
        (phaseRef.current !== "playing" && phaseRef.current !== "leadin")
      ) {
        return;
      }
      const effectiveTime = applyAudioOffsetSec(
        songTimeRef.current,
        audioOffsetRef.current,
      );
      pressLane(gameStateRef.current, col, effectiveTime, nowMs);
    },
    [audioOffsetRef, autoplay, gameStateRef, hapticsRef, phaseRef, songTimeRef],
  );

  const triggerLaneUp = useCallback(
    (col: LaneIndex) => {
      if (isLaneHeldByAnyInput(col)) return;
      const nowMs = performance.now();
      const wasPressed = pressedVisualRef.current[col];
      pressedVisualRef.current[col] = false;
      if (wasPressed) {
        pressedReleaseMsRef.current[col] = nowMs;
      }
      if (!autoplay) {
        releaseLane(gameStateRef.current, col, nowMs);
      }
    },
    [autoplay, gameStateRef, isLaneHeldByAnyInput],
  );

  // Keyboard support for desktop testing (Arrow keys / DFJK + Space resume)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.repeat || e.metaKey || e.ctrlKey || e.altKey) {
        return;
      }
      if (e.code === "Space") {
        // Space resumes cleanly from Pause (hands stay on D F J K), and is strictly ignored mid-play
        if (phaseRef.current === "paused" && pauseViewRef.current === "pause") {
          const target = e.target as HTMLElement | null;
          if (!target?.closest?.("button, a, [role='button'], input, select")) {
            e.preventDefault();
            onResume();
          }
        }
        return;
      }
      const col = keyToLane(e.code);
      if (col === null) return;
      if (phaseRef.current === "results" || phaseRef.current === "paused") return;
      e.preventDefault();
      keyLanesRef.current.set(e.code, col);
      triggerLaneDown(col);
    };
    const onKeyUp = (e: KeyboardEvent) => {
      const col = keyLanesRef.current.get(e.code);
      if (col === undefined) return;
      keyLanesRef.current.delete(e.code);
      triggerLaneUp(col);
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [onResume, pauseViewRef, phaseRef, triggerLaneDown, triggerLaneUp]);

  // Full-column gapless multi-touch listeners (non-passive for zero scroll lag)
  useEffect(() => {
    const surface = playfieldRef.current;
    if (!surface) return;

    const handleTouchStart = (e: TouchEvent) => {
      if (phaseRef.current === "paused" || phaseRef.current === "results") return;
      e.preventDefault();
      const rect = surface.getBoundingClientRect();
      for (let i = 0; i < e.changedTouches.length; i++) {
        const t = e.changedTouches[i];
        const col = resolveTouchCol(t.clientX, rect.left, rect.width);
        touchLanesRef.current.set(t.identifier, col);
        triggerLaneDown(col);
      }
    };

    // Lock each touch identifier to its initial lane on touchstart so slight thumb wobble
    // never drops active holds or fires accidental ghost-tap misses on neighboring lanes.
    const handleTouchMove = (e: TouchEvent) => {
      if (phaseRef.current === "paused" || phaseRef.current === "results") return;
      e.preventDefault();
    };

    const handleTouchEnd = (e: TouchEvent) => {
      if (
        (phaseRef.current === "paused" || phaseRef.current === "results") &&
        touchLanesRef.current.size === 0
      ) {
        return;
      }
      e.preventDefault();
      for (let i = 0; i < e.changedTouches.length; i++) {
        const t = e.changedTouches[i];
        const col = touchLanesRef.current.get(t.identifier);
        if (col === undefined) continue;
        touchLanesRef.current.delete(t.identifier);
        triggerLaneUp(col);
      }
    };

    surface.addEventListener("touchstart", handleTouchStart, { passive: false });
    surface.addEventListener("touchmove", handleTouchMove, { passive: false });
    surface.addEventListener("touchend", handleTouchEnd, { passive: false });
    surface.addEventListener("touchcancel", handleTouchEnd, { passive: false });
    return () => {
      surface.removeEventListener("touchstart", handleTouchStart);
      surface.removeEventListener("touchmove", handleTouchMove);
      surface.removeEventListener("touchend", handleTouchEnd);
      surface.removeEventListener("touchcancel", handleTouchEnd);
    };
  }, [phaseRef, playfieldRef, triggerLaneDown, triggerLaneUp]);

  // Pointer fallback for mouse/stylus desktop testing (ignore touch & non-primary mouse buttons)
  const handlePointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.pointerType === "touch") return;
      if (e.pointerType === "mouse" && e.button !== 0) return;
      if (phaseRef.current === "paused" || phaseRef.current === "results") return;
      const rect = e.currentTarget.getBoundingClientRect();
      const col = resolveTouchCol(e.clientX, rect.left, rect.width);
      const prevCol = pointerLanesRef.current.get(e.pointerId);
      if (prevCol !== undefined && prevCol !== col) {
        pointerLanesRef.current.delete(e.pointerId);
        triggerLaneUp(prevCol);
      }
      pointerLanesRef.current.set(e.pointerId, col);
      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        // ignore
      }
      triggerLaneDown(col);
    },
    [phaseRef, triggerLaneDown, triggerLaneUp],
  );

  const handlePointerUp = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.pointerType === "touch") return;
      const col = pointerLanesRef.current.get(e.pointerId);
      if (col === undefined) return;
      pointerLanesRef.current.delete(e.pointerId);
      triggerLaneUp(col);
    },
    [triggerLaneUp],
  );

  return {
    pressedVisualRef,
    pressedPressMsRef,
    pressedReleaseMsRef,
    releaseAllInputs,
    handlePointerDown,
    handlePointerUp,
  };
}
