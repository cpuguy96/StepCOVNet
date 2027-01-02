import { type Dispatch, type RefObject, type SetStateAction, useEffect } from "react";
import { applyAudioOffsetSec } from "@chart/chartConstants";
import {
  advanceGameTime,
  computeAccuracyPct,
  type GameState,
} from "@chart/GameEngine";
import {
  advanceSmoothAudioClock,
  resetSmoothAudioClock,
  type SmoothAudioClock,
} from "@chart/PlaybackClock";
import {
  timeSecToBeat,
  type BpmSegment,
  type ParsedNote,
  type StopSegment,
} from "@chart/SmParser";
import { drawMobilePlayCanvas } from "../components/MobilePlayCanvas";
import {
  RESUME_COUNTDOWN_SEC,
  START_COUNTDOWN_SEC,
  computeCountdownStep,
  resolveStartCountdownFrame,
  type StagePhase,
} from "../screens/playAlongHelpers";
import { triggerHoldCompleteHaptic } from "../services/haptics";
import type { ScrollDirection } from "../types/song";

export interface UsePlayAlongRenderLoopOptions {
  autoplay: boolean;
  bpm: number;
  chartEndSec: number;
  chartLeadInSec: number;
  liveScrollDirection: ScrollDirection;
  notes: readonly ParsedNote[];
  parsedOffset: number;
  parsedBpms: readonly BpmSegment[];
  parsedStops: readonly StopSegment[];
  playfieldRef: RefObject<HTMLDivElement | null>;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  audioRef: RefObject<HTMLAudioElement | null>;
  bgImageRef: RefObject<HTMLImageElement | null>;
  gameStateRef: RefObject<GameState>;
  smoothClockRef: RefObject<SmoothAudioClock>;
  phaseRef: RefObject<StagePhase>;
  songTimeRef: RefObject<number>;
  leadInStartPerfRef: RefObject<number>;
  leadInOffsetSecRef: RefObject<number>;
  countdownStartPerfRef: RefObject<number>;
  pausedSongTimeRef: RefObject<number>;
  audioOffsetRef: RefObject<number>;
  scrollSpeedRef: RefObject<number>;
  hapticsRef: RefObject<boolean>;
  lastHudPaintMsRef: RefObject<number>;
  lastHoldFeedbackAtMsRef: RefObject<[number, number, number, number]>;
  pressedVisualRef: RefObject<[boolean, boolean, boolean, boolean]>;
  pressedPressMsRef: RefObject<[number, number, number, number]>;
  pressedReleaseMsRef: RefObject<[number, number, number, number]>;
  onFinishRun: () => void;
  setCountdownNum: Dispatch<SetStateAction<number>>;
  setPhase: Dispatch<SetStateAction<StagePhase>>;
  setHudAccuracy: Dispatch<SetStateAction<number | null>>;
  setProgressPct: Dispatch<SetStateAction<number>>;
}

/** High-DPI 60/120fps Canvas2D render loop, audio clock smoothing & 15Hz HUD throttle. */
export function usePlayAlongRenderLoop({
  autoplay,
  bpm,
  chartEndSec,
  chartLeadInSec,
  liveScrollDirection,
  notes,
  parsedOffset,
  parsedBpms,
  parsedStops,
  playfieldRef,
  canvasRef,
  audioRef,
  bgImageRef,
  gameStateRef,
  smoothClockRef,
  phaseRef,
  songTimeRef,
  leadInStartPerfRef,
  leadInOffsetSecRef,
  countdownStartPerfRef,
  pausedSongTimeRef,
  audioOffsetRef,
  scrollSpeedRef,
  hapticsRef,
  lastHudPaintMsRef,
  lastHoldFeedbackAtMsRef,
  pressedVisualRef,
  pressedPressMsRef,
  pressedReleaseMsRef,
  onFinishRun,
  setCountdownNum,
  setPhase,
  setHudAccuracy,
  setProgressPct,
}: UsePlayAlongRenderLoopOptions): void {
  useEffect(() => {
    let rafId = 0;
    let lastW = 0;
    let lastH = 0;
    let lastDpr = 0;

    const frame = () => {
      const canvas = canvasRef.current;
      const surface = playfieldRef.current;
      const nowMs = performance.now();
      const curPhase = phaseRef.current;
      const audio = audioRef.current;

      if (curPhase === "start-countdown") {
        const elapsedSec = Math.max(
          0,
          (nowMs - countdownStartPerfRef.current) / 1000,
        );
        const state = resolveStartCountdownFrame(
          elapsedSec,
          chartLeadInSec,
          START_COUNTDOWN_SEC,
        );
        songTimeRef.current = state.songTimeSec;
        if (state.phase === "start-countdown" && state.countdownStep !== null) {
          setCountdownNum((prev) =>
            prev === state.countdownStep ? prev : state.countdownStep!,
          );
        } else if (state.phase === "leadin") {
          leadInOffsetSecRef.current = state.songTimeSec;
          leadInStartPerfRef.current = nowMs;
          phaseRef.current = "leadin";
          setPhase("leadin");
        } else {
          songTimeRef.current = 0;
          phaseRef.current = "playing";
          setPhase("playing");
          resetSmoothAudioClock(smoothClockRef.current, 0, nowMs, true);
          if (audio) {
            delete audio.dataset.scUnlockState;
            audio.muted = false;
            try {
              audio.currentTime = 0;
            } catch {
              // ignore
            }
            void audio.play().catch(() => undefined);
          }
        }
      } else if (curPhase === "leadin") {
        const elapsedSec = Math.max(
          0,
          (nowMs - leadInStartPerfRef.current) / 1000,
        );
        const t = leadInOffsetSecRef.current + elapsedSec;
        songTimeRef.current = t;
        if (!autoplay) {
          advanceGameTime(
            gameStateRef.current,
            applyAudioOffsetSec(t, audioOffsetRef.current),
            nowMs,
          );
        }
        if (t >= 0) {
          songTimeRef.current = 0;
          phaseRef.current = "playing";
          setPhase("playing");
          resetSmoothAudioClock(smoothClockRef.current, 0, nowMs, true);
          if (audio) {
            delete audio.dataset.scUnlockState;
            audio.muted = false;
            try {
              audio.currentTime = 0;
            } catch {
              // ignore
            }
            void audio.play().catch(() => undefined);
          }
        }
      } else if (curPhase === "countdown") {
        const elapsedSec = Math.max(
          0,
          (nowMs - countdownStartPerfRef.current) / 1000,
        );
        const remaining = RESUME_COUNTDOWN_SEC - elapsedSec;
        const step = computeCountdownStep(remaining, RESUME_COUNTDOWN_SEC);
        setCountdownNum((prev) => (prev === step ? prev : step));
        if (remaining <= 0) {
          if (pausedSongTimeRef.current < 0) {
            leadInOffsetSecRef.current = pausedSongTimeRef.current;
            leadInStartPerfRef.current = nowMs;
            songTimeRef.current = pausedSongTimeRef.current;
            phaseRef.current = "leadin";
            setPhase("leadin");
          } else {
            const resumeAt = Math.max(0, pausedSongTimeRef.current);
            songTimeRef.current = resumeAt;
            phaseRef.current = "playing";
            setPhase("playing");
            resetSmoothAudioClock(smoothClockRef.current, resumeAt, nowMs, true);
            if (audio) {
              try {
                if (Math.abs(audio.currentTime - resumeAt) > 0.12) {
                  audio.currentTime = resumeAt;
                }
              } catch {
                // ignore
              }
              void audio.play().catch(() => undefined);
            }
          }
        }
      } else if (curPhase === "playing") {
        const rawSec = audio ? audio.currentTime : songTimeRef.current;
        const pausedOrEnded = audio ? audio.paused || audio.ended : false;
        const canExtrapolate = Boolean(
          audio && !audio.paused && !audio.ended && audio.readyState >= 2,
        );
        const smoothed = advanceSmoothAudioClock(
          smoothClockRef.current,
          rawSec,
          nowMs,
          audio?.playbackRate || 1,
          pausedOrEnded,
          canExtrapolate,
        );
        songTimeRef.current = smoothed;

        const effectiveTime = applyAudioOffsetSec(
          smoothed,
          audioOffsetRef.current,
        );
        if (!autoplay) {
          advanceGameTime(gameStateRef.current, effectiveTime, nowMs);
          for (let col = 0; col < 4; col++) {
            const fb = gameStateRef.current.holdFeedback[col];
            if (fb && fb.atMs > lastHoldFeedbackAtMsRef.current[col]) {
              lastHoldFeedbackAtMsRef.current[col] = fb.atMs;
              if (fb.result === "ok") {
                void triggerHoldCompleteHaptic(hapticsRef.current);
              }
            }
          }
        }

        const totalDur = Math.max(
          chartEndSec,
          audio && Number.isFinite(audio.duration) && audio.duration > 0
            ? audio.duration
            : chartEndSec,
        );
        if (audio?.ended || smoothed >= totalDur + 0.85) {
          onFinishRun();
        }
      }

      if (canvas && surface) {
        const rect = surface.getBoundingClientRect();
        const W = Math.max(1, Math.round(rect.width));
        const H = Math.max(1, Math.round(rect.height));
        const dpr = Math.min(3, Math.max(1, window.devicePixelRatio || 1));

        if (W !== lastW || H !== lastH || dpr !== lastDpr) {
          canvas.width = Math.round(W * dpr);
          canvas.height = Math.round(H * dpr);
          canvas.style.width = `${W}px`;
          canvas.style.height = `${H}px`;
          lastW = W;
          lastH = H;
          lastDpr = dpr;
        }

        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          const effectiveTime = applyAudioOffsetSec(
            songTimeRef.current,
            audioOffsetRef.current,
          );
          const beatPos = timeSecToBeat(
            effectiveTime,
            parsedOffset,
            parsedBpms,
            parsedStops,
          );

          drawMobilePlayCanvas({
            ctx,
            width: W,
            height: H,
            timeSec: effectiveTime,
            beatPos,
            bpm,
            speed: scrollSpeedRef.current,
            scrollDirection: liveScrollDirection,
            notes,
            gameState: autoplay ? null : gameStateRef.current,
            autoplay,
            pressedLanes: pressedVisualRef.current,
            pressedPressMs: pressedPressMsRef.current,
            pressedReleaseMs: pressedReleaseMsRef.current,
            nowMs,
            dpr,
            bgImage: bgImageRef.current,
          });
        }
      }

      // Throttle React top HUD updates (~15Hz) so canvas stays locked at 60/120fps
      if (nowMs - lastHudPaintMsRef.current >= 66) {
        lastHudPaintMsRef.current = nowMs;
        if (!autoplay) {
          setHudAccuracy(
            gameStateRef.current.judgedCount > 0
              ? computeAccuracyPct(gameStateRef.current)
              : null,
          );
        }
        const pct = Math.max(
          0,
          Math.min(100, (Math.max(0, songTimeRef.current) / chartEndSec) * 100),
        );
        setProgressPct(pct);
      }

      rafId = window.requestAnimationFrame(frame);
    };

    rafId = window.requestAnimationFrame(frame);
    return () => window.cancelAnimationFrame(rafId);
  }, [
    audioOffsetRef,
    audioRef,
    autoplay,
    bgImageRef,
    bpm,
    canvasRef,
    chartEndSec,
    chartLeadInSec,
    countdownStartPerfRef,
    gameStateRef,
    hapticsRef,
    lastHoldFeedbackAtMsRef,
    lastHudPaintMsRef,
    leadInOffsetSecRef,
    leadInStartPerfRef,
    liveScrollDirection,
    notes,
    onFinishRun,
    parsedBpms,
    parsedOffset,
    parsedStops,
    pausedSongTimeRef,
    phaseRef,
    playfieldRef,
    pressedPressMsRef,
    pressedReleaseMsRef,
    pressedVisualRef,
    scrollSpeedRef,
    setCountdownNum,
    setHudAccuracy,
    setPhase,
    setProgressPct,
    smoothClockRef,
    songTimeRef,
  ]);
}
