import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  computeLeadInSec,
  configurePlaybackAudioSession,
  createFinishResultReporter,
  type FinishResultMeta,
} from "@chart/chartConstants";
import {
  createGameState,
  finalizeGame,
  summarizeGame,
  type GameState,
  type GameSummary,
} from "@chart/GameEngine";
import {
  createSmoothAudioClock,
  resetSmoothAudioClock,
} from "@chart/PlaybackClock";
import { parseSm, primaryBpm, type DifficultyName } from "@chart/SmParser";
import { usePlayAlongEffects } from "../hooks/usePlayAlongEffects";
import { usePlayAlongInput } from "../hooks/usePlayAlongInput";
import { usePlayAlongRenderLoop } from "../hooks/usePlayAlongRenderLoop";
import { BACK_PRIORITY, useBackHandler } from "../services/backNavigation";
import { exportSongAsSmZip, isShareCanceledError } from "../services/exportSm";
import { shouldReplacePersonalBest } from "../services/libraryStore";
import {
  clampAudioOffsetMs,
  clampScrollSpeed,
} from "../services/settingsStore";
import { toFriendlyMobileError } from "../services/userError";
import type {
  LibrarySong,
  PersonalBest,
  ScrollDirection,
} from "../types/song";
import {
  RESUME_COUNTDOWN_SEC,
  START_COUNTDOWN_SEC,
  buildAutoplaySummary,
  computeCountdownStep,
  resolvePlayAlongBackAction,
  resolveStartCountdownFrame,
  shouldReleaseAudioOnUnmount,
  type PlayAlongBackAction,
  type StagePhase,
} from "./playAlongHelpers";
import { PlayAlongCountdownOverlay, PlayAlongHud } from "./PlayAlongHud";
import { PlayPauseOverlay, type PauseView } from "./PlayPauseOverlay";
import { PlayResultsView } from "./PlayResultsView";

export type { PauseView, PlayAlongBackAction, StagePhase };
export {
  RESUME_COUNTDOWN_SEC,
  START_COUNTDOWN_SEC,
  computeCountdownStep,
  resolvePlayAlongBackAction,
  resolveStartCountdownFrame,
  shouldReleaseAudioOnUnmount,
};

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

  const [audioOffsetMs, setAudioOffsetMs] =
    useState<number>(initialAudioOffsetMs);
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
  const [resultsSummary, setResultsSummary] = useState<GameSummary | null>(
    null,
  );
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
  const lastHoldFeedbackAtMsRef = useRef<[number, number, number, number]>([
    0, 0, 0, 0,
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

  const handleResume = useCallback(() => {
    if (phaseRef.current !== "paused") return;
    configurePlaybackAudioSession();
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

  const {
    pressedVisualRef,
    pressedPressMsRef,
    pressedReleaseMsRef,
    releaseAllInputs,
    handlePointerDown,
    handlePointerUp,
  } = usePlayAlongInput({
    autoplay,
    playfieldRef,
    gameStateRef,
    phaseRef,
    pauseViewRef,
    songTimeRef,
    audioOffsetRef,
    hapticsRef,
    onResume: handleResume,
  });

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
      ? buildAutoplaySummary(notes)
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
      configurePlaybackAudioSession();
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

  usePlayAlongEffects({
    songId: song.id,
    audioUrl: song.audioUrl,
    jacketUrl: song.jacketUrl,
    backgroundUrl: song.backgroundUrl,
    activeDifficulty,
    autoplay,
    preUnlockedAudio,
    audioRef,
    ownsAudioRef,
    bgImageRef,
    phaseRef,
    audioUnlockGenRef,
    onStartPlaybackRun: startPlaybackRun,
    onFinishRun: finishRun,
    onPause: handlePause,
    onReleaseAllInputs: releaseAllInputs,
  });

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

  usePlayAlongRenderLoop({
    autoplay,
    bpm,
    chartEndSec,
    chartLeadInSec,
    liveScrollDirection,
    notes,
    parsedOffset: parsed.offset,
    parsedBpms: parsed.bpms,
    parsedStops: parsed.stops,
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
    onFinishRun: finishRun,
    setCountdownNum,
    setPhase,
    setHudAccuracy,
    setProgressPct,
  });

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
  const hasOverlayModal = phase === "paused" || phase === "results";

  return (
    <div className="absolute inset-0 z-50 bg-[#06080C] flex flex-col overflow-hidden select-none">
      <div
        aria-hidden={hasOverlayModal ? "true" : undefined}
        inert={hasOverlayModal}
        className="flex-1 min-h-0 flex flex-col overflow-hidden"
      >
        <PlayAlongHud
          songTitle={song.title}
          activeDifficulty={activeDifficulty}
          activeMeter={activeMeter}
          autoplay={autoplay}
          hudAccuracy={hudAccuracy}
          progressPct={progressPct}
          onPause={handlePause}
        />

        {/* Full-column gapless multi-touch playfield */}
        <div
          ref={playfieldRef}
          role="region"
          onPointerDown={handlePointerDown}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          onLostPointerCapture={handlePointerUp}
          className="flex-1 relative min-h-0 sc-touch-pad bg-[#06080C] overflow-hidden"
          aria-label="Playfield touch lanes"
        >
          <canvas
            ref={canvasRef}
            className="block w-full h-full pointer-events-none"
          />

          {/* Translucent 3-2-1 start / resume preparation countdown (playfield parked) */}
          {(phase === "start-countdown" || phase === "countdown") && (
            <PlayAlongCountdownOverlay
              mode={phase}
              countdownNum={countdownNum}
            />
          )}
        </div>
      </div>

      {/* Full-Viewport Scrim (z-30 covers Zen Top HUD cleanly): 3-Row Pause & Pause -> Options */}
      {phase === "paused" && (
        <PlayPauseOverlay
          songTitle={song.title}
          activeDifficulty={activeDifficulty}
          activeMeter={activeMeter}
          autoplay={autoplay}
          pauseView={pauseView}
          scrollSpeed={scrollSpeed}
          scrollDirection={liveScrollDirection}
          audioOffsetMs={audioOffsetMs}
          availableDifficulties={availableDifficulties}
          stagedDifficulty={stagedDifficulty}
          onResume={handleResume}
          onRestart={() => startPlaybackRun(false)}
          onOpenOptions={() => updatePauseView("options")}
          onCloseOptions={() => {
            setStagedDifficulty(activeDifficulty);
            updatePauseView("pause");
          }}
          onSpeedStep={handleSpeedStep}
          onDirectionChange={handleDirectionChange}
          onOffsetStep={handleOffsetStep}
          onStageDifficulty={setStagedDifficulty}
          onSelectDifficulty={onSelectDifficulty}
          onExitLibrary={onExit}
        />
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
