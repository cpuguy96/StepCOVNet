import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Capacitor } from "@capacitor/core";
import { ScreenOrientation } from "@capacitor/screen-orientation";
import { KeepAwake } from "@capacitor-community/keep-awake";
import { DifficultyStepper } from "@chart/DifficultyStepper";
import {
  DIFF_TONAL_TEXT,
  applyAudioOffsetSec,
  computeLeadInSec,
  createFinishResultReporter,
  formatSignedOffsetMs,
  formatSpeed,
  type FinishResultMeta,
} from "@chart/chartConstants";
import {
  advanceGameTime,
  clearVisualLaneGlow,
  computeAccuracyPct,
  createGameState,
  finalizeGame,
  keyToLane,
  pressLane,
  releaseLane,
  summarizeGame,
  type GameState,
  type GameSummary,
  type LaneIndex,
} from "@chart/GameEngine";
import {
  advanceSmoothAudioClock,
  createSmoothAudioClock,
  resetSmoothAudioClock,
} from "@chart/PlaybackClock";
import { parseSm, primaryBpm, timeSecToBeat, type DifficultyName } from "@chart/SmParser";
import { BackIcon, PauseIcon, PlayIcon, RestartIcon } from "../components/Icons";
import { useDialogFocus } from "../components/ChunkErrorBoundary";
import {
  drawMobilePlayCanvas,
  resolveTouchCol,
} from "../components/MobilePlayCanvas";
import { BACK_PRIORITY, useBackHandler } from "../services/backNavigation";
import { exportSongAsSmZip, isShareCanceledError } from "../services/exportSm";
import { toFriendlyMobileError } from "../services/userError";
import { triggerHoldCompleteHaptic, triggerTapHaptic } from "../services/haptics";
import { shouldReplacePersonalBest } from "../services/libraryStore";
import {
  MAX_AUDIO_OFFSET_MS,
  MAX_SCROLL_SPEED,
  MIN_AUDIO_OFFSET_MS,
  MIN_SCROLL_SPEED,
  SCROLL_SPEED_STEP,
  clampAudioOffsetMs,
  clampScrollSpeed,
} from "../services/settingsStore";
import type {
  LibrarySong,
  PersonalBest,
  ScrollDirection,
} from "../types/song";
import { PlayResultsView } from "./PlayResultsView";

export interface PlayAlongScreenProps {
  song: LibrarySong;
  difficulty: DifficultyName;
  scrollSpeed: number;
  scrollDirection: ScrollDirection;
  autoplay: boolean;
  audioOffsetMs: number;
  hapticsEnabled: boolean;
  currentBest?: PersonalBest | null;
  /** Optional audio element pre-unlocked inside the Prep Sheet PLAY tap gesture. */
  preUnlockedAudio?: HTMLAudioElement | null;
  onChangeAudioOffset?: (nextOffsetMs: number) => void;
  onChangeScrollSpeed?: (nextSpeed: number) => void;
  onChangeScrollDirection?: (nextDir: ScrollDirection) => void;
  onRecordResult: (
    songId: string,
    summary: GameSummary,
    meta: FinishResultMeta,
  ) => void;
  onStatusToast: (msg: string) => void;
  onSelectDifficulty?: (difficulty: DifficultyName) => void;
  onPlayManually?: (difficulty: DifficultyName) => void;
  onOpenSongSetup: () => void;
  onExit: () => void;
}

export type StagePhase =
  | "start-countdown"
  | "leadin"
  | "playing"
  | "paused"
  | "countdown"
  | "results";

export type PauseView = "pause" | "options";

export type PlayAlongBackAction =
  | "exit"
  | "close-options"
  | "resume"
  | "pause";

export function resolvePlayAlongBackAction(
  phase: StagePhase,
  pauseView: PauseView,
): PlayAlongBackAction {
  if (phase === "results") return "exit";
  if (phase === "paused") {
    return pauseView === "options" ? "close-options" : "resume";
  }
  return "pause";
}

export const START_COUNTDOWN_SEC = 1.8;
export const RESUME_COUNTDOWN_SEC = 1.8;

/**
 * Decide whether an unmounting PlayAlongScreen effect should pause/reset the
 * audio element. When switching difficulties directly on the same song, the
 * sibling launch bumps `scUnlockSeq` synchronously inside the tap gesture so
 * the outgoing instance must preserve the new unlock state.
 */
export function shouldReleaseAudioOnUnmount(
  ownsAudio: boolean,
  currentUnlockSeq: string | undefined,
  ownedUnlockSeq: string | undefined,
): boolean {
  return (
    ownsAudio ||
    !currentUnlockSeq ||
    currentUnlockSeq === ownedUnlockSeq
  );
}

export function computeCountdownStep(
  remainingSec: number,
  totalSec: number,
): number {
  if (!Number.isFinite(remainingSec) || remainingSec <= 0) return 1;
  const safeTotal = Number.isFinite(totalSec) && totalSec > 0 ? totalSec : 1;
  return Math.max(1, Math.min(3, Math.ceil((remainingSec / safeTotal) * 3)));
}

/**
 * Resolve song playback time & phase during pre-play preparation.
 * While `elapsedSec < START_COUNTDOWN_SEC`, the playfield stays parked at
 * `-chartLeadInSec` so `3-2-1` prepares the player without implying beat timing
 * for the first note. Once prep finishes, arrows smoothly glide down any natural
 * `chartLeadInSec` runway before audio begins at `t = 0`.
 */
export function resolveStartCountdownFrame(
  elapsedSec: number,
  chartLeadInSec: number,
  countdownSec = START_COUNTDOWN_SEC,
): {
  phase: "start-countdown" | "leadin" | "playing";
  songTimeSec: number;
  countdownStep: number | null;
} {
  const safeLeadIn =
    Number.isFinite(chartLeadInSec) && chartLeadInSec > 0.02
      ? chartLeadInSec
      : 0;
  const safeElapsed = Number.isFinite(elapsedSec) ? Math.max(0, elapsedSec) : 0;
  if (safeElapsed < countdownSec) {
    return {
      phase: "start-countdown",
      songTimeSec: -safeLeadIn,
      countdownStep: computeCountdownStep(
        countdownSec - safeElapsed,
        countdownSec,
      ),
    };
  }
  const runwayElapsed = safeElapsed - countdownSec;
  if (safeLeadIn > 0 && runwayElapsed < safeLeadIn) {
    return {
      phase: "leadin",
      songTimeSec: -safeLeadIn + runwayElapsed,
      countdownStep: null,
    };
  }
  return {
    phase: "playing",
    songTimeSec: 0,
    countdownStep: null,
  };
}

export function PlayAlongScreen({
  song,
  difficulty,
  scrollSpeed: initialScrollSpeed,
  scrollDirection,
  autoplay,
  audioOffsetMs: initialAudioOffsetMs,
  hapticsEnabled,
  currentBest = null,
  preUnlockedAudio = null,
  onChangeAudioOffset,
  onChangeScrollSpeed,
  onChangeScrollDirection,
  onRecordResult,
  onStatusToast,
  onSelectDifficulty,
  onPlayManually,
  onOpenSongSetup,
  onExit,
}: PlayAlongScreenProps) {
  const parsed = useMemo(() => parseSm(song.smText), [song.smText]);
  const chart = useMemo(() => {
    return (
      parsed.charts.find((c) => c.difficulty === difficulty) ??
      parsed.charts[parsed.charts.length - 1]
    );
  }, [difficulty, parsed.charts]);

  const activeDifficulty = chart?.difficulty ?? difficulty;
  const activeMeter = chart?.meter ?? 1;
  const notes = useMemo(() => chart?.notes ?? [], [chart]);
  const bpm = useMemo(() => primaryBpm(parsed.bpms), [parsed.bpms]);
  const chartLeadInSec = useMemo(() => computeLeadInSec(chart), [chart]);
  const chartEndSec = useMemo(() => {
    let maxEnd = chart?.durationSec ?? song.durationSec;
    for (const n of notes) {
      if (n.timeSec > maxEnd) maxEnd = n.timeSec;
      if (n.endTimeSec !== undefined && n.endTimeSec > maxEnd) {
        maxEnd = n.endTimeSec;
      }
    }
    return Math.max(1, maxEnd);
  }, [chart?.durationSec, notes, song.durationSec]);

  const [audioOffsetMs, setAudioOffsetMs] = useState<number>(initialAudioOffsetMs);
  const [scrollSpeed, setScrollSpeed] = useState<number>(() =>
    clampScrollSpeed(initialScrollSpeed),
  );
  const [liveScrollDirection, setLiveScrollDirection] =
    useState<ScrollDirection>(scrollDirection);
  const [phase, setPhase] = useState<StagePhase>("start-countdown");
  const [pauseView, setPauseView] = useState<PauseView>("pause");
  const [stagedDifficulty, setStagedDifficulty] =
    useState<DifficultyName>(activeDifficulty);
  const [countdownNum, setCountdownNum] = useState<number>(3);
  const [resultsSummary, setResultsSummary] = useState<GameSummary | null>(null);
  const [isNewBest, setIsNewBest] = useState<boolean>(false);
  const [exporting, setExporting] = useState<boolean>(false);
  const [hudAccuracy, setHudAccuracy] = useState<number | null>(null);
  const [progressPct, setProgressPct] = useState<number>(0);

  // Live refs used inside 60/120fps rAF loop & non-passive touch handlers
  const playfieldRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const ownsAudioRef = useRef<boolean>(false);
  const bgImageRef = useRef<HTMLImageElement | null>(null);

  const gameStateRef = useRef<GameState>(createGameState(notes));
  const smoothClockRef = useRef(createSmoothAudioClock());
  const reporterRef = useRef(createFinishResultReporter());

  const phaseRef = useRef<StagePhase>("start-countdown");
  const pauseViewRef = useRef<PauseView>("pause");
  const updatePauseView = useCallback((next: PauseView) => {
    pauseViewRef.current = next;
    setPauseView(next);
  }, []);
  const songTimeRef = useRef<number>(-chartLeadInSec);
  const leadInStartPerfRef = useRef<number>(0);
  const leadInOffsetSecRef = useRef<number>(-chartLeadInSec);
  const countdownStartPerfRef = useRef<number>(0);
  const pausedSongTimeRef = useRef<number>(0);
  const pausedInStartCountdownRef = useRef<boolean>(false);
  const audioOffsetRef = useRef<number>(initialAudioOffsetMs);
  const scrollSpeedRef = useRef<number>(clampScrollSpeed(initialScrollSpeed));
  const hapticsRef = useRef<boolean>(hapticsEnabled);
  const audioUnlockGenRef = useRef<number>(0);
  const lastHudPaintMsRef = useRef<number>(0);
  const finishedRef = useRef<boolean>(false);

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
  const pressedPressMsRef = useRef<[number, number, number, number]>([0, 0, 0, 0]);
  const pressedReleaseMsRef = useRef<[number, number, number, number]>([0, 0, 0, 0]);
  const lastHoldFeedbackAtMsRef = useRef<[number, number, number, number]>([0, 0, 0, 0]);

  useEffect(() => {
    setAudioOffsetMs(initialAudioOffsetMs);
    audioOffsetRef.current = initialAudioOffsetMs;
  }, [initialAudioOffsetMs]);

  useEffect(() => {
    const clamped = clampScrollSpeed(initialScrollSpeed);
    setScrollSpeed(clamped);
    scrollSpeedRef.current = clamped;
  }, [initialScrollSpeed]);

  useEffect(() => {
    setLiveScrollDirection(scrollDirection);
  }, [scrollDirection]);

  useEffect(() => {
    setStagedDifficulty(activeDifficulty);
  }, [activeDifficulty]);

  useEffect(() => {
    hapticsRef.current = hapticsEnabled;
  }, [hapticsEnabled]);

  useEffect(() => {
    phaseRef.current = phase;
  }, [phase]);

  // Preload optional dimmed song artwork image for Canvas2D backdrop
  useEffect(() => {
    const artUrl = song.jacketUrl ?? song.backgroundUrl;
    if (!artUrl || typeof Image === "undefined") {
      bgImageRef.current = null;
      return;
    }
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = artUrl;
    img.onload = () => {
      bgImageRef.current = img;
    };
    img.onerror = () => {
      bgImageRef.current = null;
    };
    return () => {
      bgImageRef.current = null;
    };
  }, [song.backgroundUrl, song.jacketUrl]);

  // Lock orientation to portrait & keep screen awake during play
  useEffect(() => {
    if (!Capacitor.isNativePlatform()) return;
    void ScreenOrientation.lock({ orientation: "portrait" }).catch(() => undefined);
    void KeepAwake.keepAwake().catch(() => undefined);
    return () => {
      void KeepAwake.allowSleep().catch(() => undefined);
      void ScreenOrientation.unlock().catch(() => undefined);
    };
  }, []);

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

  const releaseAllInputs = useCallback((clearVisualGlow = false) => {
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
  }, []);

  const triggerLaneDown = useCallback((col: LaneIndex) => {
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
  }, [autoplay]);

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
    [autoplay, isLaneHeldByAnyInput],
  );

  const finishRun = useCallback(() => {
    if (finishedRef.current) return;
    finishedRef.current = true;
    const audio = audioRef.current;
    if (audio && !audio.paused) {
      audio.pause();
    }
    const endSec = Math.max(
      chartEndSec,
      audio && Number.isFinite(audio.duration) ? audio.duration : 0,
    );
    // Finalize BEFORE releasing inputs so any active hold still held at audio end scores OK
    if (!autoplay) {
      finalizeGame(gameStateRef.current, endSec, performance.now());
    }
    releaseAllInputs(true);
    const summary = autoplay
      ? {
          counts: {
            marvelous: notes.filter((n) => n.kind !== "mine").length,
            perfect: 0,
            great: 0,
            good: 0,
            miss: 0,
          },
          okCount: 0,
          ngCount: 0,
          holdOkCount: notes.filter((n) => n.kind === "hold" || n.kind === "roll")
            .length,
          holdNgCount: 0,
          earlyCount: 0,
          lateCount: 0,
          meanOffsetMs: null,
          fullCombo: true,
          combo: notes.filter((n) => n.kind !== "mine").length,
          maxCombo: notes.filter((n) => n.kind !== "mine").length,
          judgedCount: notes.filter((n) => n.kind !== "mine").length,
          totalNotes: notes.filter((n) => n.kind !== "mine").length,
          accuracyPct: 100,
          grade: "S" as const,
        }
      : summarizeGame(gameStateRef.current);

    if (!autoplay) {
      const qualifiesBest =
        summary.judgedCount > 0 &&
        shouldReplacePersonalBest(currentBest ?? undefined, {
          accuracyPct: summary.accuracyPct,
          maxCombo: summary.maxCombo,
        });
      setIsNewBest(qualifiesBest);
      reporterRef.current.emit(
        summary,
        { difficulty: activeDifficulty, speed: scrollSpeedRef.current },
        (s, meta) => onRecordResult(song.id, s, meta),
      );
    } else {
      setIsNewBest(false);
    }

    setResultsSummary(summary);
    setProgressPct(100);
    setHudAccuracy(summary.judgedCount > 0 ? summary.accuracyPct : null);
    phaseRef.current = "results";
    setPhase("results");
  }, [
    activeDifficulty,
    autoplay,
    chartEndSec,
    currentBest,
    notes,
    onRecordResult,
    releaseAllInputs,
    song.id,
  ]);

  const startPlaybackRun = useCallback(
    (reuseGestureStart = false) => {
      const audio = audioRef.current;
      const nowMs = performance.now();
      finishedRef.current = false;
      releaseAllInputs(true);
      gameStateRef.current = createGameState(notes);
      lastHoldFeedbackAtMsRef.current = [0, 0, 0, 0];
      reporterRef.current.reset();
      resetSmoothAudioClock(smoothClockRef.current, 0, nowMs, false);
      setResultsSummary(null);
      setIsNewBest(false);
      setHudAccuracy(null);
      setProgressPct(0);
      updatePauseView("pause");
      setStagedDifficulty(activeDifficulty);

      const isPriming =
        reuseGestureStart && audio?.dataset.scUnlockState === "priming";

      audioUnlockGenRef.current += 1;
      if (audio && !isPriming) {
        delete audio.dataset.scUnlockState;
        audio.pause();
        try {
          audio.currentTime = 0;
        } catch {
          // Ignore seek before metadata ready
        }
        audio.muted = false;
      }
      // Park the playfield calmly at -chartLeadInSec while the 3-2-1 prep countdown
      // gives the player time to get ready before arrows begin gliding in.
      const parkedStart = chartLeadInSec > 0.02 ? -chartLeadInSec : 0;
      pausedInStartCountdownRef.current = false;
      songTimeRef.current = parkedStart;
      leadInOffsetSecRef.current = parkedStart;
      countdownStartPerfRef.current = nowMs;
      setCountdownNum(3);
      phaseRef.current = "start-countdown";
      setPhase("start-countdown");
    },
    [activeDifficulty, chartLeadInSec, notes, releaseAllInputs, updatePauseView],
  );

  const handlePause = useCallback(() => {
    const cur = phaseRef.current;
    if (
      cur !== "playing" &&
      cur !== "leadin" &&
      cur !== "countdown" &&
      cur !== "start-countdown"
    ) {
      return;
    }
    pausedInStartCountdownRef.current = cur === "start-countdown";
    pausedSongTimeRef.current = songTimeRef.current;
    audioUnlockGenRef.current += 1;
    releaseAllInputs(true);
    const audio = audioRef.current;
    if (audio) {
      delete audio.dataset.scUnlockState;
      audio.muted = false;
      if (!audio.paused) {
        audio.pause();
      }
    }
    phaseRef.current = "paused";
    updatePauseView("pause");
    setStagedDifficulty(activeDifficulty);
    setPhase("paused");
  }, [activeDifficulty, releaseAllInputs, updatePauseView]);

  const handleResume = useCallback(() => {
    if (phaseRef.current !== "paused") return;
    updatePauseView("pause");
    const nowMs = performance.now();
    countdownStartPerfRef.current = nowMs;
    setCountdownNum(3);
    if (pausedInStartCountdownRef.current) {
      pausedInStartCountdownRef.current = false;
      songTimeRef.current = chartLeadInSec > 0.02 ? -chartLeadInSec : 0;
      phaseRef.current = "start-countdown";
      setPhase("start-countdown");
      return;
    }
    phaseRef.current = "countdown";
    setPhase("countdown");
  }, [chartLeadInSec, updatePauseView]);

  // Initialize audio element (reusing pre-unlocked element when provided) and launch run
  useEffect(() => {
    const audio = preUnlockedAudio ?? new Audio();
    const ownedUnlockSeq = audio.dataset.scUnlockSeq;
    ownsAudioRef.current = !preUnlockedAudio;
    audioRef.current = audio;
    audio.setAttribute("playsinline", "true");
    audio.preload = "auto";
    if (audio.dataset.scSrc !== song.audioUrl) {
      delete audio.dataset.scUnlockState;
      audio.muted = false;
      audio.src = song.audioUrl;
      audio.dataset.scSrc = song.audioUrl;
    }

    const onEnded = () => {
      if (phaseRef.current === "playing") {
        finishRun();
      }
    };
    audio.addEventListener("ended", onEnded);

    startPlaybackRun(true);

    return () => {
      audioUnlockGenRef.current += 1;
      releaseAllInputs();
      audio.removeEventListener("ended", onEnded);
      // Preserve a newer sibling launch's synchronous gesture priming on the shared audio element
      if (
        shouldReleaseAudioOnUnmount(
          ownsAudioRef.current,
          audio.dataset.scUnlockSeq,
          ownedUnlockSeq,
        )
      ) {
        delete audio.dataset.scUnlockState;
        audio.muted = false;
        audio.pause();
      }
      if (ownsAudioRef.current) {
        audio.src = "";
      }
      audioRef.current = null;
    };
    // Intentionally tied to song & difficulty launch identity
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [song.id, song.audioUrl, activeDifficulty, autoplay]);

  // Pause automatically if app/tab goes into background; release held inputs on window focus loss
  useEffect(() => {
    const onVisibility = () => {
      if (document.hidden) {
        handlePause();
      }
    };
    const onWindowBlur = () => {
      releaseAllInputs();
    };
    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("blur", onWindowBlur);
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("blur", onWindowBlur);
    };
  }, [handlePause, releaseAllInputs]);

  // Android back swipe & Escape: Pause while playing/counting down, close Pause->Options, resume Pause, or exit Results
  useBackHandler(BACK_PRIORITY.PLAY_STAGE, () => {
    const action = resolvePlayAlongBackAction(
      phaseRef.current,
      pauseViewRef.current,
    );
    if (action === "exit") {
      onExit();
    } else if (action === "close-options") {
      setStagedDifficulty(activeDifficulty);
      updatePauseView("pause");
    } else if (action === "resume") {
      handleResume();
    } else {
      handlePause();
    }
    return true;
  });

  // Keyboard support for desktop testing (Arrow keys / DFJK + Space resume)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.repeat) return;
      if (e.code === "Space") {
        // Space resumes cleanly from Pause (hands stay on D F J K), and is strictly ignored mid-play
        if (phaseRef.current === "paused" && pauseViewRef.current === "pause") {
          const target = e.target as HTMLElement | null;
          if (!target?.closest?.("button, a, [role='button'], input, select")) {
            e.preventDefault();
            handleResume();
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
  }, [handleResume, triggerLaneDown, triggerLaneUp]);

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
  }, [triggerLaneDown, triggerLaneUp]);

  // High-DPI 60/120fps render & clock loop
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
        const elapsedSec = Math.max(0, (nowMs - leadInStartPerfRef.current) / 1000);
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
        const elapsedSec = Math.max(0, (nowMs - countdownStartPerfRef.current) / 1000);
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
        const canExtrapolate = Boolean(audio && !audio.paused && !audio.ended && audio.readyState >= 2);
        const smoothed = advanceSmoothAudioClock(
          smoothClockRef.current,
          rawSec,
          nowMs,
          audio?.playbackRate || 1,
          pausedOrEnded,
          canExtrapolate,
        );
        songTimeRef.current = smoothed;

        const effectiveTime = applyAudioOffsetSec(smoothed, audioOffsetRef.current);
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
          finishRun();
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
            parsed.offset,
            parsed.bpms,
            parsed.stops,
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
  }, [autoplay, bpm, chartEndSec, chartLeadInSec, finishRun, liveScrollDirection, notes, parsed.bpms, parsed.offset, parsed.stops]);

  // Pointer fallback for mouse/stylus desktop testing (ignore touch & non-primary mouse buttons)
  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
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
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "touch") return;
    const col = pointerLanesRef.current.get(e.pointerId);
    if (col === undefined) return;
    pointerLanesRef.current.delete(e.pointerId);
    triggerLaneUp(col);
  };

  const handleOffsetStep = (delta: number) => {
    const next = clampAudioOffsetMs(audioOffsetMs + delta);
    setAudioOffsetMs(next);
    audioOffsetRef.current = next;
    onChangeAudioOffset?.(next);
  };

  const handleSpeedStep = (delta: number) => {
    const next = clampScrollSpeed(scrollSpeed + delta);
    setScrollSpeed(next);
    scrollSpeedRef.current = next;
    onChangeScrollSpeed?.(next);
  };

  const handleDirectionChange = (next: ScrollDirection) => {
    setLiveScrollDirection(next);
    onChangeScrollDirection?.(next);
  };

  const handleExportSm = async () => {
    setExporting(true);
    try {
      const zipName = await exportSongAsSmZip(song);
      if (zipName) {
        onStatusToast(`Exported ${zipName}`);
      }
    } catch (err) {
      if (!isShareCanceledError(err)) {
        onStatusToast(
          toFriendlyMobileError(
            err,
            "Could not export this song. Please try again.",
          ),
        );
      }
    } finally {
      setExporting(false);
    }
  };

  const availableDifficulties = useMemo(
    () =>
      parsed.charts.map((c) => ({
        difficulty: c.difficulty,
        meter: c.meter,
      })),
    [parsed.charts],
  );
  const difficultyChanged = stagedDifficulty !== activeDifficulty;
  const hasOverlayModal = phase === "paused" || phase === "results";
  const pauseDialogRef = useRef<HTMLDivElement | null>(null);
  useDialogFocus(phase === "paused", pauseDialogRef, { focusKey: pauseView });

  return (
    <div className="absolute inset-0 z-50 bg-[#06080C] flex flex-col overflow-hidden select-none">
      <div
        aria-hidden={hasOverlayModal ? "true" : undefined}
        inert={hasOverlayModal}
        className="flex-1 min-h-0 flex flex-col overflow-hidden"
      >
      {/* Zen 1-Row Play HUD: Top-Left Accuracy % only · Center Title + separated Difficulty / Lv N · Top-Right Pause */}
      <header className="relative z-20 shrink-0 bg-[#06080C]/92 border-b border-white/[0.08]">
        <div className="sc-safe-top-bar" aria-hidden="true" />
        <div className="relative">
          <div className="min-h-[52px] px-3 py-1.5 flex items-center gap-2.5">
            {/* Top-Left: Accuracy % or unmistakable Autoplay pill badge */}
            <div className="min-w-[68px] shrink-0 text-left sc-mono tabular-nums">
              {autoplay ? (
                <span className="inline-flex items-center px-2 py-1 rounded-lg bg-[#38BDF8]/15 border border-[#38BDF8]/40 text-[12px] font-sans font-semibold text-[#7DD3FC] leading-none">
                  Autoplay
                </span>
              ) : (
                <div
                  className={`text-[15px] font-bold leading-none ${
                    hudAccuracy === null ? "text-[#94A3B8]" : "text-[#F8FAFC]"
                  }`}
                >
                  {hudAccuracy !== null ? `${hudAccuracy.toFixed(1)}%` : "--.-%"}
                </div>
              )}
            </div>

            {/* Center: Single-line Title + real tonal Difficulty & mono Lv N (never overwritten by Autoplay) */}
            <div className="min-w-0 flex-1 flex flex-col items-center justify-center">
              <span className="text-[13px] font-semibold text-[#F8FAFC] truncate max-w-full leading-tight">
                {song.title}
              </span>
              <div className="mt-1 inline-flex items-center gap-1.5 leading-none">
                <span
                  className={`text-[12px] font-semibold ${DIFF_TONAL_TEXT[activeDifficulty]}`}
                >
                  {activeDifficulty}
                </span>
                <span className="px-1.5 py-0.5 rounded bg-[#131927] border border-white/[0.08] text-[12px] font-semibold sc-mono tabular-nums text-[#F8FAFC]">
                  Lv {activeMeter}
                </span>
              </div>
            </div>

            {/* Top-Right: 44x44px Pause */}
            <button
              type="button"
              onClick={handlePause}
              aria-label="Pause game"
              className="w-11 h-11 shrink-0 rounded-xl bg-white/[0.05] border border-white/[0.1] text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              <PauseIcon />
            </button>
          </div>

          {/* 2px cyan progress hairline */}
          <div
            role="progressbar"
            aria-valuenow={Math.round(progressPct)}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label="Song progress"
            className="h-[2px] w-full bg-white/[0.08] overflow-hidden"
          >
            <div
              className="h-full bg-[#38BDF8] transition-[width] duration-75"
              style={{ width: `${progressPct}%` }}
            />
          </div>
        </div>
      </header>

      {/* Full-column gapless multi-touch playfield */}
      <div
        ref={playfieldRef}
        onPointerDown={handlePointerDown}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onLostPointerCapture={handlePointerUp}
        className="flex-1 relative min-h-0 sc-touch-pad bg-[#06080C] overflow-hidden"
        aria-label="Playfield touch lanes"
      >
        <canvas ref={canvasRef} className="block w-full h-full pointer-events-none" />

        {/* Translucent 3-2-1 start / resume preparation countdown (playfield parked) */}
        {(phase === "start-countdown" || phase === "countdown") && (
          <div
            aria-live="assertive"
            className="absolute inset-0 flex flex-col items-center justify-center bg-[#06080C]/35 pointer-events-none"
          >
            <span className="text-[14px] font-semibold tracking-wide text-[#7DD3FC] drop-shadow-[0_2px_8px_rgba(6,8,12,0.9)]">
              {phase === "start-countdown" ? "Get ready" : "Resuming"}
            </span>
            <div
              key={countdownNum}
              className="sc-countdown-pop mt-1 text-[88px] font-black leading-none text-[#F8FAFC] sc-mono tabular-nums drop-shadow-[0_0_24px_rgba(56,189,248,0.75)]"
            >
              {countdownNum}
            </div>
          </div>
        )}
      </div>
      </div>

      {/* Full-Viewport Scrim (z-30 covers Zen Top HUD cleanly): 3-Row Pause & Pause -> Options */}
      {phase === "paused" && (
        <div
          ref={pauseDialogRef}
          tabIndex={-1}
          role="dialog"
          aria-modal="true"
          aria-label={pauseView === "options" ? "Options" : "Paused"}
          className="absolute inset-0 z-30 bg-[#06080C]/82 backdrop-blur-md flex flex-col px-3 min-[360px]:px-4 pt-safe-top pb-[calc(var(--sc-safe-bottom)+1rem)] [@media(max-height:500px)]:pt-[calc(var(--sc-safe-top)+0.5rem)] [@media(max-height:500px)]:pb-[calc(var(--sc-safe-bottom)+0.5rem)] sc-scroll focus:outline-none"
        >
          {pauseView === "pause" ? (
            <div className="my-auto w-full max-w-[340px] mx-auto rounded-2xl bg-[#0C1019] border border-white/[0.12] p-5 space-y-4 [@media(max-height:500px)]:p-3.5 [@media(max-height:500px)]:space-y-3 shadow-2xl">
              <div className="text-center space-y-1.5">
                <div className="text-[12px] font-medium text-[#94A3B8]">
                  Paused
                </div>
                <h2 className="text-[19px] font-semibold text-[#F8FAFC] leading-snug break-words">
                  {song.title}
                </h2>
                <div className="inline-flex flex-wrap items-center justify-center gap-1.5">
                  <span
                    className={`text-[13px] font-semibold ${DIFF_TONAL_TEXT[activeDifficulty]}`}
                  >
                    {activeDifficulty}
                  </span>
                  <span className="px-2 py-0.5 rounded-md bg-[#131927] border border-white/[0.08] text-[12px] font-semibold sc-mono tabular-nums text-[#F8FAFC]">
                    Lv {activeMeter}
                  </span>
                  {autoplay && (
                    <span className="px-2 py-0.5 rounded-md bg-[#38BDF8]/15 border border-[#38BDF8]/35 text-[12px] font-semibold text-[#7DD3FC]">
                      Autoplay
                    </span>
                  )}
                </div>
              </div>

              <div className="space-y-2.5">
                <button
                  type="button"
                  onClick={handleResume}
                  className="btn-accent w-full h-12 rounded-xl text-[15px] font-semibold text-white inline-flex items-center justify-center gap-2 cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0C1019]"
                >
                  <PlayIcon />
                  <span>Resume</span>
                </button>

                <div className="grid grid-cols-2 gap-2.5">
                  <button
                    type="button"
                    onClick={() => startPlaybackRun(false)}
                    className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold text-[#F8FAFC] inline-flex items-center justify-center gap-1.5 cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  >
                    <RestartIcon />
                    <span>Restart</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => updatePauseView("options")}
                    className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  >
                    Options
                  </button>
                </div>

                <button
                  type="button"
                  onClick={onExit}
                  className="w-full min-h-[44px] rounded-xl bg-[#0B0F18] border border-white/[0.1] text-[14px] font-medium text-[#E2E8F0] hover:text-[#F8FAFC] active:bg-white/[0.08] inline-flex items-center justify-center gap-1.5 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  <BackIcon />
                  <span>Back to library</span>
                </button>
              </div>
            </div>
          ) : (
            <div className="my-auto w-full max-w-[360px] mx-auto rounded-2xl bg-[#0C1019] border border-white/[0.12] p-3.5 min-[360px]:p-4 space-y-4 [@media(max-height:500px)]:p-3 [@media(max-height:500px)]:space-y-2.5 shadow-2xl">
              <div className="grid grid-cols-[88px_1fr_88px] items-center">
                <button
                  type="button"
                  onClick={() => {
                    setStagedDifficulty(activeDifficulty);
                    updatePauseView("pause");
                  }}
                  className="justify-self-start min-w-[44px] h-11 px-3 rounded-xl border border-white/[0.1] bg-[#0B0F17]/80 text-[#E2E8F0] hover:text-[#F8FAFC] text-[13px] font-medium inline-flex items-center justify-center gap-1 cursor-pointer active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  {!difficultyChanged && <BackIcon />}
                  <span>{difficultyChanged ? "Cancel" : "Back"}</span>
                </button>
                <h2 className="text-center text-[15px] font-semibold text-[#F8FAFC]">
                  Options
                </h2>
                <span aria-hidden="true" />
              </div>

              {/* Live playback rows (no orphan Playback header) */}
              <div className="space-y-3 [@media(max-height:500px)]:space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[14px] font-medium text-[#E2E8F0]">
                    Scroll Speed
                  </span>
                  <div className="w-[156px] min-[360px]:w-[180px] shrink-0 grid grid-cols-[44px_1fr_44px] items-center rounded-xl border border-white/[0.1] bg-[#06080C] overflow-hidden">
                    <button
                      type="button"
                      aria-label="Decrease scroll speed"
                      disabled={scrollSpeed <= MIN_SCROLL_SPEED}
                      onClick={() => handleSpeedStep(-SCROLL_SPEED_STEP)}
                      className="h-11 rounded-l-xl inline-flex items-center justify-center text-[18px] font-semibold text-[#CBD5E1] hover:bg-white/[0.06] disabled:opacity-35 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                    >
                      −
                    </button>
                    <span
                      aria-live="polite"
                      className="text-center text-[14px] font-semibold sc-mono tabular-nums text-[#F8FAFC]"
                    >
                      {formatSpeed(scrollSpeed)}
                    </span>
                    <button
                      type="button"
                      aria-label="Increase scroll speed"
                      disabled={scrollSpeed >= MAX_SCROLL_SPEED}
                      onClick={() => handleSpeedStep(SCROLL_SPEED_STEP)}
                      className="h-11 rounded-r-xl inline-flex items-center justify-center text-[18px] font-semibold text-[#CBD5E1] hover:bg-white/[0.06] disabled:opacity-35 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                    >
                      +
                    </button>
                  </div>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <span className="text-[14px] font-medium text-[#E2E8F0]">
                    Direction
                  </span>
                  <div
                    role="group"
                    aria-label="Scroll direction"
                    className="w-[156px] min-[360px]:w-[180px] shrink-0 grid grid-cols-2 p-0.5 rounded-xl border border-white/[0.1] bg-[#06080C]"
                  >
                    {(["up", "down"] as const).map((dir) => {
                      const active = liveScrollDirection === dir;
                      return (
                        <button
                          key={dir}
                          type="button"
                          aria-pressed={active}
                          onClick={() => handleDirectionChange(dir)}
                          className={`relative min-h-[44px] rounded-[10px] text-[13px] font-semibold border transition cursor-pointer inline-flex items-center justify-center focus-visible:z-10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                            active
                              ? "bg-[#1E293B] border-white/[0.16] text-[#F8FAFC]"
                              : "bg-transparent border-transparent text-[#94A3B8] hover:text-[#F8FAFC]"
                          }`}
                        >
                          <span aria-hidden="true" className="mr-1">
                            {dir === "down" ? "↓" : "↑"}
                          </span>
                          <span>{dir === "down" ? "Down" : "Up"}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <span className="text-[14px] font-medium text-[#E2E8F0]">
                    Audio Sync
                  </span>
                  <div className="w-[156px] min-[360px]:w-[180px] shrink-0 grid grid-cols-[44px_1fr_44px] items-center rounded-xl border border-white/[0.1] bg-[#06080C] overflow-hidden">
                    <button
                      type="button"
                      aria-label="Decrease audio sync"
                      disabled={audioOffsetMs <= MIN_AUDIO_OFFSET_MS}
                      onClick={() => handleOffsetStep(-5)}
                      className="h-11 rounded-l-xl inline-flex items-center justify-center text-[13px] font-semibold sc-mono text-[#CBD5E1] hover:bg-white/[0.06] disabled:opacity-35 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                    >
                      −5
                    </button>
                    <span
                      aria-live="polite"
                      className="text-center text-[13px] font-semibold sc-mono tabular-nums text-[#F8FAFC]"
                    >
                      {formatSignedOffsetMs(audioOffsetMs)}
                    </span>
                    <button
                      type="button"
                      aria-label="Increase audio sync"
                      disabled={audioOffsetMs >= MAX_AUDIO_OFFSET_MS}
                      onClick={() => handleOffsetStep(5)}
                      className="h-11 rounded-r-xl inline-flex items-center justify-center text-[13px] font-semibold sc-mono text-[#CBD5E1] hover:bg-white/[0.06] disabled:opacity-35 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                    >
                      +5
                    </button>
                  </div>
                </div>
              </div>

              {/* 1px hairline separating live rows from restart-triggering Difficulty */}
              {availableDifficulties.length > 1 && onSelectDifficulty && (
                <div className="pt-3 [@media(max-height:500px)]:pt-2 border-t border-white/[0.08] flex flex-col gap-1.5 min-[360px]:flex-row min-[360px]:items-center min-[360px]:justify-between min-[360px]:gap-2">
                  <div className="min-w-0 flex items-baseline justify-between gap-2 min-[360px]:block">
                    <div className="text-[14px] font-medium text-[#E2E8F0]">
                      Difficulty
                    </div>
                    <div
                      className={`text-[12px] leading-snug ${
                        difficultyChanged
                          ? "text-[#FBBF24] font-medium"
                          : "text-[#94A3B8]"
                      }`}
                    >
                      Restarts song
                    </div>
                  </div>
                  <div className="w-full min-[360px]:w-[180px] shrink-0">
                    <DifficultyStepper
                      compact
                      className="w-full"
                      dirty={difficultyChanged}
                      charts={availableDifficulties}
                      selected={stagedDifficulty}
                      onSelect={setStagedDifficulty}
                    />
                  </div>
                </div>
              )}

              <button
                type="button"
                onClick={() => {
                  if (difficultyChanged && onSelectDifficulty) {
                    onSelectDifficulty(stagedDifficulty);
                  } else {
                    handleResume();
                  }
                }}
                className="btn-accent w-full h-12 [@media(max-height:500px)]:h-11 rounded-xl text-[15px] font-semibold text-white cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0C1019]"
              >
                {difficultyChanged ? "Apply & restart" : "Resume"}
              </button>
            </div>
          )}
        </div>
      )}

      {/* Arcade Results Screen */}
      {phase === "results" && resultsSummary && (
        <PlayResultsView
          songTitle={song.title}
          difficulty={activeDifficulty}
          meter={activeMeter}
          summary={resultsSummary}
          audioOffsetMs={audioOffsetMs}
          autoplay={autoplay}
          isNewBest={isNewBest}
          exporting={exporting}
          availableDifficulties={availableDifficulties}
          onPlayAgain={() => startPlaybackRun(false)}
          onSelectDifficulty={onSelectDifficulty}
          onPlayManually={onPlayManually}
          onOpenSongSetup={onOpenSongSetup}
          onExportSm={() => void handleExportSm()}
          onExitLibrary={onExit}
        />
      )}
    </div>
  );
}
