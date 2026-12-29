import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { App } from "@capacitor/app";
import { Capacitor } from "@capacitor/core";
import { ScreenOrientation } from "@capacitor/screen-orientation";
import { KeepAwake } from "@capacitor-community/keep-awake";
import {
  DIFFICULTY_STYLES,
  applyAudioOffsetSec,
  computeLeadInSec,
  createFinishResultReporter,
  formatSignedOffsetMs,
  formatSpeed,
  type FinishResultMeta,
} from "@chart/chartConstants";
import {
  advanceGameTime,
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
import { PauseIcon, PlayIcon, RestartIcon } from "../components/Icons";
import {
  drawMobilePlayCanvas,
  resolveTouchCol,
} from "../components/MobilePlayCanvas";
import { exportSongAsSmZip, isShareCanceledError } from "../services/exportSm";
import { triggerTapHaptic } from "../services/haptics";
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
  onRecordResult: (
    songId: string,
    summary: GameSummary,
    meta: FinishResultMeta,
  ) => void;
  onStatusToast: (msg: string) => void;
  onSelectDifficulty?: (difficulty: DifficultyName) => void;
  onOpenSongSetup: () => void;
  onExit: () => void;
}

type StagePhase =
  | "start-countdown"
  | "leadin"
  | "playing"
  | "paused"
  | "countdown"
  | "results";

export const START_COUNTDOWN_SEC = 1.8;
export const RESUME_COUNTDOWN_SEC = 1.8;

/**
 * Decide whether an unmounting PlayAlongScreen effect should pause/reset the
 * audio element. When switching difficulties directly on the same song, the
 * sibling launch bumps `scUnlockToken` synchronously inside the tap gesture so
 * the outgoing instance must preserve the new unlock state.
 */
export function shouldReleaseAudioOnUnmount(
  ownsAudio: boolean,
  currentUnlockToken: string | undefined,
  ownedUnlockToken: string | undefined,
): boolean {
  return (
    ownsAudio ||
    !currentUnlockToken ||
    currentUnlockToken === ownedUnlockToken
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
  onRecordResult,
  onStatusToast,
  onSelectDifficulty,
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
  const [phase, setPhase] = useState<StagePhase>("start-countdown");
  const [countdownNum, setCountdownNum] = useState<number>(3);
  const [resultsSummary, setResultsSummary] = useState<GameSummary | null>(null);
  const [isNewBest, setIsNewBest] = useState<boolean>(false);
  const [exporting, setExporting] = useState<boolean>(false);
  const [hudAccuracy, setHudAccuracy] = useState<number | null>(null);
  const [hudCombo, setHudCombo] = useState<number>(0);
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

  // Multi-source input tracking (multi-touch identifiers + pointer + keyboard)
  const touchLanesRef = useRef<Map<number, LaneIndex>>(new Map());
  const pointerLaneRef = useRef<LaneIndex | null>(null);
  const keyLanesRef = useRef<Map<string, LaneIndex>>(new Map());
  const pressedVisualRef = useRef<[boolean, boolean, boolean, boolean]>([
    false,
    false,
    false,
    false,
  ]);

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
    if (pointerLaneRef.current === col) return true;
    for (const lane of keyLanesRef.current.values()) {
      if (lane === col) return true;
    }
    return false;
  }, []);

  const releaseAllInputs = useCallback(() => {
    touchLanesRef.current.clear();
    pointerLaneRef.current = null;
    keyLanesRef.current.clear();
    pressedVisualRef.current = [false, false, false, false];
    for (let c = 0; c < 4; c++) {
      releaseLane(gameStateRef.current, c as LaneIndex);
    }
  }, []);

  const triggerLaneDown = useCallback((col: LaneIndex) => {
    pressedVisualRef.current[col] = true;
    void triggerTapHaptic(hapticsRef.current);
    if (autoplay || phaseRef.current !== "playing") return;
    const effectiveTime = applyAudioOffsetSec(
      Math.max(0, songTimeRef.current),
      audioOffsetRef.current,
    );
    pressLane(gameStateRef.current, col, effectiveTime, performance.now());
  }, [autoplay]);

  const triggerLaneUp = useCallback(
    (col: LaneIndex) => {
      if (isLaneHeldByAnyInput(col)) return;
      pressedVisualRef.current[col] = false;
      if (!autoplay) {
        releaseLane(gameStateRef.current, col);
      }
    },
    [autoplay, isLaneHeldByAnyInput],
  );

  const finishRun = useCallback(() => {
    if (finishedRef.current) return;
    finishedRef.current = true;
    releaseAllInputs();
    const audio = audioRef.current;
    if (audio && !audio.paused) {
      audio.pause();
    }
    const endSec = Math.max(
      chartEndSec,
      audio && Number.isFinite(audio.duration) ? audio.duration : 0,
    );
    if (!autoplay) {
      finalizeGame(gameStateRef.current, endSec, performance.now());
    }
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
    setHudCombo(summary.combo);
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
      releaseAllInputs();
      gameStateRef.current = createGameState(notes);
      reporterRef.current.reset();
      resetSmoothAudioClock(smoothClockRef.current, 0, nowMs, false);
      setResultsSummary(null);
      setIsNewBest(false);
      setHudAccuracy(null);
      setHudCombo(0);
      setProgressPct(0);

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
    [chartLeadInSec, notes, releaseAllInputs],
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
    releaseAllInputs();
    const audio = audioRef.current;
    if (audio) {
      delete audio.dataset.scUnlockState;
      audio.muted = false;
      if (!audio.paused) {
        audio.pause();
      }
    }
    phaseRef.current = "paused";
    setPhase("paused");
  }, [releaseAllInputs]);

  const handleResume = useCallback(() => {
    if (phaseRef.current !== "paused") return;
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
  }, [chartLeadInSec]);

  // Initialize audio element (reusing pre-unlocked element when provided) and launch run
  useEffect(() => {
    const audio = preUnlockedAudio ?? new Audio();
    const ownedUnlockToken = audio.dataset.scUnlockToken;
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
          audio.dataset.scUnlockToken,
          ownedUnlockToken,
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

  // Pause automatically if app/tab goes into background
  useEffect(() => {
    const onVisibility = () => {
      if (document.hidden) {
        handlePause();
      }
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => document.removeEventListener("visibilitychange", onVisibility);
  }, [handlePause]);

  // Android hardware Back button opens Pause (or exits from Results)
  useEffect(() => {
    if (!Capacitor.isNativePlatform()) return;
    let removed = false;
    let removeFn: (() => Promise<void>) | null = null;
    void App.addListener("backButton", () => {
      if (removed) return;
      const cur = phaseRef.current;
      if (cur === "results") {
        onExit();
      } else if (cur === "paused") {
        handleResume();
      } else {
        handlePause();
      }
    }).then((handle) => {
      if (removed) {
        void handle.remove();
      } else {
        removeFn = () => handle.remove();
      }
    });
    return () => {
      removed = true;
      if (removeFn) void removeFn();
    };
  }, [handlePause, handleResume, onExit]);

  // Keyboard support for desktop testing (Arrow keys / DFJK + Escape/Space pause)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.repeat) return;
      if (e.code === "Escape" || e.code === "Space") {
        if (
          phaseRef.current === "playing" ||
          phaseRef.current === "leadin" ||
          phaseRef.current === "countdown" ||
          phaseRef.current === "start-countdown"
        ) {
          e.preventDefault();
          handlePause();
        } else if (phaseRef.current === "paused") {
          e.preventDefault();
          handleResume();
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
  }, [handlePause, handleResume, triggerLaneDown, triggerLaneUp]);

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

    const handleTouchMove = (e: TouchEvent) => {
      if (phaseRef.current === "paused" || phaseRef.current === "results") return;
      e.preventDefault();
      const rect = surface.getBoundingClientRect();
      for (let i = 0; i < e.changedTouches.length; i++) {
        const t = e.changedTouches[i];
        const nextCol = resolveTouchCol(t.clientX, rect.left, rect.width);
        const prevCol = touchLanesRef.current.get(t.identifier);
        if (prevCol === nextCol) continue;
        touchLanesRef.current.set(t.identifier, nextCol);
        if (prevCol !== undefined) {
          triggerLaneUp(prevCol);
        }
        triggerLaneDown(nextCol);
      }
    };

    const handleTouchEnd = (e: TouchEvent) => {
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
            scrollDirection,
            notes,
            gameState: autoplay ? null : gameStateRef.current,
            autoplay,
            pressedLanes: pressedVisualRef.current,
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
          setHudCombo(gameStateRef.current.combo);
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
  }, [autoplay, bpm, chartEndSec, chartLeadInSec, finishRun, notes, parsed.bpms, parsed.offset, parsed.stops, scrollDirection]);

  // Pointer fallback for mouse/stylus desktop testing (ignore touch to prevent double-firing)
  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "touch") return;
    if (phaseRef.current === "paused" || phaseRef.current === "results") return;
    const rect = e.currentTarget.getBoundingClientRect();
    const col = resolveTouchCol(e.clientX, rect.left, rect.width);
    pointerLaneRef.current = col;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    triggerLaneDown(col);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "touch" || pointerLaneRef.current === null) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const nextCol = resolveTouchCol(e.clientX, rect.left, rect.width);
    const prevCol = pointerLaneRef.current;
    if (prevCol === nextCol) return;
    pointerLaneRef.current = nextCol;
    triggerLaneUp(prevCol);
    triggerLaneDown(nextCol);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "touch" || pointerLaneRef.current === null) return;
    const col = pointerLaneRef.current;
    pointerLaneRef.current = null;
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

  const handleExportSm = async () => {
    setExporting(true);
    try {
      const zipName = await exportSongAsSmZip(song);
      if (zipName) {
        onStatusToast(`Exported ${zipName}`);
      }
    } catch (err) {
      if (!isShareCanceledError(err)) {
        onStatusToast(err instanceof Error ? err.message : "Export failed.");
      }
    } finally {
      setExporting(false);
    }
  };

  const diffBadge = autoplay
    ? "Autoplay"
    : `${activeDifficulty} Lv ${activeMeter}`;
  const diffBadgeTone = autoplay
    ? "bg-white/[0.07] border-white/[0.14] text-[#CBD5E1]"
    : DIFFICULTY_STYLES[activeDifficulty].active;

  return (
    <div className="absolute inset-0 z-50 bg-[#06080C] flex flex-col overflow-hidden select-none">
      {/* Minimal immersive top HUD strip (~52px + safe-area top) */}
      <header className="relative z-20 shrink-0 bg-[#06080C]/90 border-b border-white/[0.08]">
        <div className="sc-safe-top-bar" aria-hidden="true" />
        <div className="relative">
          {/* Topmost 3px glowing progress bar below Android/iOS status bar */}
          <div
            role="progressbar"
            aria-valuenow={Math.round(progressPct)}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label="Song progress"
            className="absolute top-0 left-0 right-0 h-[3px] bg-white/[0.08]"
          >
            <div
              className="h-full bg-gradient-to-r from-[#38BDF8] to-[#3B82F6] shadow-[0_0_8px_rgba(56,189,248,0.8)] transition-[width] duration-75"
              style={{ width: `${progressPct}%` }}
            />
          </div>

          <div className="min-h-[52px] pt-[5px] pb-[3px] px-2.5 flex items-center gap-2.5">
            <button
              type="button"
              onClick={handlePause}
              aria-label="Pause game"
              className="w-11 h-11 shrink-0 rounded-xl bg-white/[0.06] border border-white/[0.12] text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer active:scale-95 transition"
            >
              <PauseIcon />
            </button>

            <div className="min-w-0 flex-1 flex flex-col items-center justify-center">
              <span
                className={`px-2 py-0.5 rounded-md border text-[11px] font-semibold sc-mono tabular-nums leading-none ${diffBadgeTone}`}
              >
                {diffBadge}
              </span>
              <span className="text-[13px] font-semibold text-[#F8FAFC] truncate max-w-full mt-1 leading-snug">
                {song.title}
              </span>
            </div>

            <div className="min-w-[66px] shrink-0 text-right pr-1 sc-mono tabular-nums">
              <div
                className={`text-[16px] font-bold leading-none ${
                  !autoplay && hudAccuracy === null
                    ? "text-[#94A3B8]"
                    : "text-[#F8FAFC]"
                }`}
              >
                {autoplay
                  ? "Auto"
                  : hudAccuracy !== null
                    ? `${hudAccuracy.toFixed(1)}%`
                    : "--.-%"}
              </div>
              <div className="text-[11px] font-medium text-[#94A3B8] mt-1 leading-none">
                {autoplay ? `${activeDifficulty} ${activeMeter}` : hudCombo >= 2 ? `${hudCombo}x` : "Ready"}
              </div>
            </div>
          </div>
        </div>
      </header>

      {/* Full-column gapless multi-touch playfield */}
      <div
        ref={playfieldRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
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

      {/* Translucent Pause Modal */}
      {phase === "paused" && (
        <div
          role="dialog"
          aria-label="Paused"
          className="absolute inset-0 z-30 bg-[#06080C]/85 backdrop-blur-md flex flex-col px-5 pt-safe-top pb-safe-nav sc-scroll"
        >
          <div className="my-auto rounded-3xl bg-[#0C1019]/95 border border-white/[0.12] p-5 space-y-4 shadow-2xl">
            <div className="text-center">
              <div className="text-[13px] font-semibold text-[#38BDF8]">
                Paused
              </div>
              <h2 className="text-[20px] font-semibold text-[#F8FAFC] truncate mt-1">
                {song.title}
              </h2>
            </div>

            <button
              type="button"
              onClick={handleResume}
              className="btn-accent w-full h-[52px] rounded-2xl text-[16px] font-bold inline-flex items-center justify-center gap-2 cursor-pointer"
            >
              <PlayIcon />
              <span>Resume</span>
            </button>

            <button
              type="button"
              onClick={() => startPlaybackRun(false)}
              className="w-full h-12 rounded-xl bg-[#131927] border border-white/[0.12] text-[15px] font-semibold text-[#F8FAFC] inline-flex items-center justify-center gap-2 cursor-pointer"
            >
              <RestartIcon />
              <span>Restart</span>
            </button>

            {/* Quick inline Offset & Scroll Speed tweaks */}
            <div className="rounded-2xl bg-black/25 border border-white/[0.08] p-3 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[13px] font-medium text-[#CBD5E1]">
                  Audio Offset
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    aria-label="Decrease audio offset"
                    disabled={audioOffsetMs <= MIN_AUDIO_OFFSET_MS}
                    onClick={() => handleOffsetStep(-5)}
                    className="min-w-[44px] h-11 px-2 rounded-lg bg-[#131927] border border-white/[0.12] text-[13px] font-semibold sc-mono text-[#E2E8F0] cursor-pointer disabled:opacity-35"
                  >
                    -5
                  </button>
                  <span className="w-[62px] text-center text-[13px] font-bold sc-mono tabular-nums text-[#38BDF8]">
                    {formatSignedOffsetMs(audioOffsetMs)}
                  </span>
                  <button
                    type="button"
                    aria-label="Increase audio offset"
                    disabled={audioOffsetMs >= MAX_AUDIO_OFFSET_MS}
                    onClick={() => handleOffsetStep(5)}
                    className="min-w-[44px] h-11 px-2 rounded-lg bg-[#131927] border border-white/[0.12] text-[13px] font-semibold sc-mono text-[#E2E8F0] cursor-pointer disabled:opacity-35"
                  >
                    +5
                  </button>
                </div>
              </div>

              <div className="flex items-center justify-between gap-2 pt-2 border-t border-white/[0.07]">
                <span className="text-[13px] font-medium text-[#CBD5E1]">
                  Scroll Speed
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    aria-label="Decrease scroll speed"
                    disabled={scrollSpeed <= MIN_SCROLL_SPEED}
                    onClick={() => handleSpeedStep(-SCROLL_SPEED_STEP)}
                    className="min-w-[44px] h-11 rounded-lg bg-[#131927] border border-white/[0.12] text-[16px] font-bold text-[#E2E8F0] cursor-pointer disabled:opacity-35"
                  >
                    -
                  </button>
                  <span className="w-[62px] text-center text-[13px] font-bold sc-mono tabular-nums text-[#38BDF8]">
                    {formatSpeed(scrollSpeed)}
                  </span>
                  <button
                    type="button"
                    aria-label="Increase scroll speed"
                    disabled={scrollSpeed >= MAX_SCROLL_SPEED}
                    onClick={() => handleSpeedStep(SCROLL_SPEED_STEP)}
                    className="min-w-[44px] h-11 rounded-lg bg-[#131927] border border-white/[0.12] text-[16px] font-bold text-[#E2E8F0] cursor-pointer disabled:opacity-35"
                  >
                    +
                  </button>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2.5 pt-1">
              <button
                type="button"
                onClick={onOpenSongSetup}
                className="h-12 rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold text-[#E2E8F0] cursor-pointer"
              >
                Change Difficulty
              </button>
              <button
                type="button"
                onClick={onExit}
                className="h-12 rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold text-[#FF5C77] cursor-pointer"
              >
                Quit to Library
              </button>
            </div>
          </div>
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
          availableDifficulties={parsed.charts.map((c) => ({
            difficulty: c.difficulty,
            meter: c.meter,
          }))}
          onPlayAgain={() => startPlaybackRun(false)}
          onSelectDifficulty={onSelectDifficulty}
          onOpenSongSetup={onOpenSongSetup}
          onExportSm={() => void handleExportSm()}
          onExitLibrary={onExit}
        />
      )}
    </div>
  );
}
