import {
  type ChangeEvent,
  Suspense,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  LazyChunkBoundary,
  createRetryableLazy,
} from "../../lib/retryableLazy";
import {
  clearCanvasRendererCaches,
  computeLaneGeometry,
  drawChartCanvas,
  type ScrollDirection,
} from "./ChartCanvasRenderer";
import { ChartControlsBar } from "./ChartControlsBar";
import { ChartTransportRail } from "./ChartTransportRail";
import { MobilePlayTopBar } from "./MobilePlayTopBar";
import { MobilePreviewOptionsPopover } from "./MobilePreviewOptionsPopover";
import { TrackSwitcherMenu } from "./TrackSwitcherMenu";
import {
  applyAudioOffsetSec,
  applyAudioSeekIfReady,
  clampAudioOffsetMs,
  clampSpeed,
  computeLeadInSec,
  computeSuggestedAudioOffsetMs,
  configurePlaybackAudioSession,
  createFinishResultReporter,
  DEFAULT_SPEED,
  DEFAULT_VOLUME,
  DIFF_DOT_COLORS,
  DIFF_TONAL_TEXT,
  formatSpeed,
  MAX_SPEED,
  MIN_SPEED,
  needsAudioReload,
  primeAudioElementForGesture,
  readStoredScrollDirection,
  resetAudioToStart,
  resolveDefaultScrollDirection,
  resolveResumePositionSec,
  resolveTransportShortcut,
  runCustomExportZip,
  SPEED_STEP,
  stepTrackIndex,
  triggerHoldCompleteHaptic,
  triggerTapHaptic,
  writeStoredScrollDirection,
  type ChartPreviewerProps,
  type FinishResultMeta,
  type GameResultsSummary,
  type StudioPlayMode,
} from "./chartConstants";
import {
  advanceGameTime,
  clearVisualLaneGlow,
  computeAccuracyPct,
  createGameState,
  finalizeGame,
  keyToLane,
  pressLane,
  releaseLane,
  resetGameForSeek,
  summarizeGame,
  type GameState,
  type GameSummary,
  type LaneIndex,
} from "./GameEngine";
import {
  advanceSmoothAudioClock,
  clampAudioSeekSec,
  createSilentClock,
  createSmoothAudioClock,
  readSilentClockSec,
  resetSmoothAudioClock,
  resolveSilentFallbackStartSec,
  startSilentClock,
  stopSilentClock,
  type SilentClockState,
  type SmoothAudioClock,
} from "./PlaybackClock";
import {
  parseSm,
  primaryBpm,
  timeSecToBeat,
  type DifficultyName,
  type ParsedChart,
  type ParsedSimfile,
} from "./SmParser";

const loadPauseOverlayChunk = () => import("./ChartPauseOverlay");
const lazyDesktopFullPauseOverlay = createRetryableLazy(() =>
  loadPauseOverlayChunk().then((m) => ({ default: m.DesktopFullPauseOverlay })),
);
const lazyDesktopInlinePauseCard = createRetryableLazy(() =>
  loadPauseOverlayChunk().then((m) => ({ default: m.DesktopInlinePauseCard })),
);
const lazyMobileBeforeOverlay = createRetryableLazy(() =>
  loadPauseOverlayChunk().then((m) => ({ default: m.MobileBeforeOverlay })),
);
const lazyMobilePauseOptionsOverlay = createRetryableLazy(() =>
  loadPauseOverlayChunk().then((m) => ({ default: m.MobilePauseOptionsOverlay })),
);
const lazyChartResultsOverlay = createRetryableLazy(() =>
  import("./ChartResultsOverlay").then((m) => ({
    default: m.ChartResultsOverlay,
  })),
);
const DesktopFullPauseOverlay = lazyDesktopFullPauseOverlay.Component;
const DesktopInlinePauseCard = lazyDesktopInlinePauseCard.Component;
const MobileBeforeOverlay = lazyMobileBeforeOverlay.Component;
const MobilePauseOptionsOverlay = lazyMobilePauseOptionsOverlay.Component;
const ChartResultsOverlay = lazyChartResultsOverlay.Component;

export {
  applyAudioOffsetSec,
  clampAudioOffsetMs,
  computeSuggestedAudioOffsetMs,
  type ChartPreviewerProps,
  type FinishResultMeta,
  type GameResultsSummary,
  type ScrollDirection,
  type StudioPlayMode,
};

export const WEB_PLAY_COUNTDOWN_SEC = 1.8;

export function computeWebPlayPrepSec(mode: StudioPlayMode): number {
  return mode === "play" ? WEB_PLAY_COUNTDOWN_SEC : 0;
}

export interface AudioPauseEventGuardState {
  playPending: boolean;
  primingIntent: number;
  preRollActive: boolean;
  silentClockActive: boolean;
  audioPaused: boolean;
  audioEnded: boolean;
}

/**
 * Returns true when a native `<audio>` `pause` event must not clear `isPlaying`.
 * Notably, HTMLMediaElement dispatches `pause` with `ended === true` right before
 * `ended`; ignoring that intermediate `pause` prevents flashing the Before screen
 * between active play and Results (or a Watch loop restart).
 */
export function shouldIgnoreAudioPauseEvent(
  state: AudioPauseEventGuardState,
): boolean {
  return (
    state.playPending ||
    state.primingIntent !== 0 ||
    state.preRollActive ||
    state.silentClockActive ||
    !state.audioPaused ||
    state.audioEnded
  );
}

export function computeWebPlayLeadInSec(
  mode: StudioPlayMode,
  chartLeadInSec: number,
): number {
  if (mode !== "play") return 0;
  const safeLeadIn =
    Number.isFinite(chartLeadInSec) && chartLeadInSec > 0 ? chartLeadInSec : 0;
  return safeLeadIn;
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
 * Resolve web Play Along pre-roll playback time & countdown step.
 * - Start (`resumeAtSec === null`): during `prepSec`, the chart stays calmly parked at
 *   `-chartLeadInSec` so `Get ready · 3-2-1` prepares the player before arrows glide down
 *   any natural `chartLeadInSec` runway.
 * - Mid-song resume (`resumeAtSec >= 0`): during `prepSec`, arrows stay frozen at
 *   `resumeAtSec` while `Resuming · 3-2-1` gives the player time to set up their hands.
 */
export function resolveWebPreRollFrame(
  elapsedSec: number,
  prepSec: number,
  chartLeadInSec: number,
  resumeAtSec: number | null = null,
): {
  done: boolean;
  timeSec: number;
  countdownStep: number | null;
} {
  const safePrep = Number.isFinite(prepSec) && prepSec > 0.02 ? prepSec : 0;
  const safeRunway =
    Number.isFinite(chartLeadInSec) && chartLeadInSec > 0.02
      ? chartLeadInSec
      : 0;
  const safeElapsed = Number.isFinite(elapsedSec) ? Math.max(0, elapsedSec) : 0;

  if (
    resumeAtSec !== null &&
    Number.isFinite(resumeAtSec) &&
    resumeAtSec >= 0
  ) {
    if (safePrep > 0 && safeElapsed < safePrep) {
      return {
        done: false,
        timeSec: resumeAtSec,
        countdownStep: computeCountdownStep(safePrep - safeElapsed, safePrep),
      };
    }
    return {
      done: true,
      timeSec: resumeAtSec,
      countdownStep: null,
    };
  }

  if (safePrep > 0 && safeElapsed < safePrep) {
    return {
      done: false,
      timeSec: -safeRunway,
      countdownStep: computeCountdownStep(safePrep - safeElapsed, safePrep),
    };
  }
  const runwayElapsed = safeElapsed - safePrep;
  if (safeRunway > 0 && runwayElapsed < safeRunway) {
    return {
      done: false,
      timeSec: -safeRunway + runwayElapsed,
      countdownStep: null,
    };
  }
  return {
    done: true,
    timeSec: 0,
    countdownStep: null,
  };
}

const useIsomorphicLayoutEffect =
  typeof window !== "undefined" ? useLayoutEffect : useEffect;

/**
 * Choose focus target when exiting Full-Screen back to inline mode.
 * In Play mode, focus the non-button stage container (`tabIndex={-1}`) instead of
 * the `Full screen` button so immediately pressing `Space` starts/resumes playback
 * instead of activating the button and bouncing back into Full-Screen.
 */
export function resolveExitFullStageFocusTarget(
  mode: StudioPlayMode,
): "stage-root" | "play-mode-btn" {
  return mode === "play" ? "stage-root" : "play-mode-btn";
}

/**
 * Return `true` only when the playfield should accept live arrow presses
 * (keyboard, mouse, or touch). On Before Play, Paused, and Results screens the
 * rAF loop is stopped, so ignoring lane presses prevents frozen lit receptors
 * and preserves touch scrolling and keyboard navigation.
 */
export function canAcceptPlayLaneInput(
  mode: StudioPlayMode,
  isPlaying: boolean,
): boolean {
  return mode === "play" && isPlaying;
}

export default function ChartPreviewer({
  chartId,
  title,
  smText,
  audioUrl,
  audioFilename,
  audioBlob,
  bannerUrl,
  backgroundUrl,
  jacketUrl,
  bannerData = null,
  backgroundData = null,
  jacketData = null,
  jacketFilename,
  defaultDifficulty = "Hard",
  onDifficultyChange,
  defaultScrollDirection,
  playMode,
  initialPlayMode,
  onPlayModeChange,
  onExitPlayAlong,
  onPlayingChange,
  onStatusToast,
  downloadTriggerRef,
  onDownloadingChange,
  hideDesktopExport = false,
  tracks,
  activeTrackId,
  onSelectTrack,
  audioOffsetMs = 0,
  onTapHaptic,
  onFinishResult,
  onExportZip,
  inlineLayout = "web",
  primaryCtaYields = false,
  onStagePhaseChange,
  onFullStageChange,
  mobileOptionsMenuId,
  mobileOptionsTriggerRef,
  mobileOptionsOpen: controlledMobileOptionsOpen,
  onMobileOptionsOpenChange,
  mobileExportLabel,
}: ChartPreviewerProps) {
  const simfile: ParsedSimfile = useMemo(() => parseSm(smText), [smText]);
  const trackResetKey = chartId ? `${chartId}\0${audioUrl}` : `${audioUrl}\0${smText}`;
  const [selectedDiff, setSelectedDiff] =
    useState<DifficultyName>(defaultDifficulty);
  const initialMode: StudioPlayMode = playMode ?? initialPlayMode ?? "watch";
  const [internalMode, setInternalMode] = useState<StudioPlayMode>(initialMode);
  const mode: StudioPlayMode = playMode ?? internalMode;

  const [speed, setSpeed] = useState<number>(DEFAULT_SPEED);
  const [scrollDirection, setScrollDirection] = useState<ScrollDirection>(
    defaultScrollDirection ?? "up",
  );
  const scrollDirectionRef = useRef<ScrollDirection>(scrollDirection);
  scrollDirectionRef.current = scrollDirection;
  const [isPlaying, setIsPlaying] = useState(false);
  const [playPaused, setPlayPaused] = useState(false);
  const [mobileOptionsSource, setMobileOptionsSource] = useState<
    "before" | "pause" | null
  >(null);
  const compactMobileWeb =
    inlineLayout === "web" && Boolean(onMobileOptionsOpenChange);
  const mobilePreviewOpen = Boolean(controlledMobileOptionsOpen);
  const closeMobilePreview = useCallback(() => {
    onMobileOptionsOpenChange?.(false);
  }, [onMobileOptionsOpenChange]);
  const [hudAccuracyPct, setHudAccuracyPct] = useState<number | null>(null);
  const [countdownStep, setCountdownStep] = useState<number | null>(null);
  const [countdownLabel, setCountdownLabel] = useState<"Get ready" | "Resuming">(
    "Get ready",
  );
  const [isMuted, setIsMuted] = useState(initialMode === "watch");
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [downloading, setDownloading] = useState(false);
  const [resultsSummary, setResultsSummary] = useState<GameSummary | null>(
    null,
  );
  const playPausedRef = useRef<boolean>(false);
  playPausedRef.current = playPaused;
  const mobileOptionsSourceRef = useRef<"before" | "pause" | null>(null);
  mobileOptionsSourceRef.current = mobileOptionsSource;
  const resultsSummaryRef = useRef<GameSummary | null>(null);
  resultsSummaryRef.current = resultsSummary;
  const desktopFullStageRef = useRef<boolean>(false);
  const mobilePlayStageRef = useRef<boolean>(false);
  const pendingAutoStartRef = useRef<{ expectedTrackId?: string } | null>(null);
  const [volume, setVolume] = useState<number>(DEFAULT_VOLUME);
  const [volumeAdjustable, setVolumeAdjustable] = useState<boolean>(true);
  const [isMobileViewport, setIsMobileViewport] = useState<boolean>(false);
  const [isCoarsePointer, setIsCoarsePointer] = useState<boolean>(false);
  const [desktopFullStage, setDesktopFullStage] = useState<boolean>(false);
  desktopFullStageRef.current = desktopFullStage;
  const fullStageActiveRef = useRef<boolean>(false);
  const isTouchStageRef = useRef<boolean>(false);
  const stageRootRef = useRef<HTMLDivElement | null>(null);
  const fullStageBtnRef = useRef<HTMLButtonElement | null>(null);
  const playModeBtnRef = useRef<HTMLButtonElement | null>(null);
  const wasFullStageRef = useRef<boolean>(false);

  const canvasContainerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const progressFillRef = useRef<HTMLDivElement | null>(null);
  const seekInputRef = useRef<HTMLInputElement | null>(null);
  const totalSecRef = useRef<number>(0);
  const canvasPointersRef = useRef<Map<number, LaneIndex>>(new Map());
  const canvasTouchesRef = useRef<Map<number, LaneIndex>>(new Map());
  const sawCanvasNativeTouchRef = useRef<boolean>(false);
  const audioGestureUnlockedRef = useRef<boolean>(false);
  const wantAudioPlayingRef = useRef<boolean>(false);
  const rafRef = useRef<number>(0);
  const lastUiTimeRef = useRef<number>(0);
  const renderFrameRef = useRef<() => void>(() => {});
  const isPlayingRef = useRef<boolean>(false);
  const modeRef = useRef<StudioPlayMode>(mode);
  const clockRef = useRef<SmoothAudioClock>(createSmoothAudioClock());
  const canvasMetricsRef = useRef({ width: 520, height: 340, dpr: 1 });
  const lastHoldFeedbackAtMsRef = useRef<[number, number, number, number]>([
    0, 0, 0, 0,
  ]);
  const lastLaneWasTouchRef = useRef<[boolean, boolean, boolean, boolean]>([
    false,
    false,
    false,
    false,
  ]);
  const laneSourcesRef = useRef<
    [Set<string>, Set<string>, Set<string>, Set<string>]
  >([new Set(), new Set(), new Set(), new Set()]);
  const isMountedRef = useRef<boolean>(true);
  const lastTrackKeyRef = useRef<string>(trackResetKey);
  const lastAudioUrlRef = useRef<string>(audioUrl);
  const playIntentRef = useRef<number>(0);
  const fadeRafRef = useRef<number>(0);
  const primingIntentRef = useRef<number>(0);
  const suppressPrimePauseUntilMsRef = useRef<number>(0);
  const volumeAdjustableRef = useRef<boolean>(true);
  const preRollRef = useRef<{
    active: boolean;
    atRest: boolean;
    startPerfMs: number;
    prepSec: number;
    remainingSec: number;
    totalSec: number;
    resumeAtSec: number | null;
    intent: number;
    fadeOnStart: boolean;
    autoplayFallback: boolean;
  }>({
    active: false,
    atRest: false,
    startPerfMs: 0,
    prepSec: 0,
    remainingSec: 0,
    totalSec: 0,
    resumeAtSec: null,
    intent: 0,
    fadeOnStart: false,
    autoplayFallback: false,
  });
  const isMutedRef = useRef<boolean>(true);
  const userMutePrefRef = useRef<boolean | null>(null);
  const volumeRef = useRef<number>(DEFAULT_VOLUME);
  const lastNonZeroVolumeRef = useRef<number>(DEFAULT_VOLUME);
  const playPendingRef = useRef<boolean>(false);
  const downloadingRef = useRef<boolean>(false);
  const silentClockRef = useRef<SilentClockState>(createSilentClock());
  const pendingAudioSeekRef = useRef<number | null>(null);
  const scrubbingTimeRef = useRef<number | null>(null);
  const scrubCleanupRef = useRef<(() => void) | null>(null);
  const activeChartDurationRef = useRef<number>(0);
  const onStatusToastRef = useRef(onStatusToast);
  onStatusToastRef.current = onStatusToast;
  const audioOffsetMsRef = useRef<number>(clampAudioOffsetMs(audioOffsetMs));
  audioOffsetMsRef.current = clampAudioOffsetMs(audioOffsetMs);
  const onTapHapticRef = useRef(onTapHaptic);
  onTapHapticRef.current = onTapHaptic;
  const onFinishResultRef = useRef(onFinishResult);
  onFinishResultRef.current = onFinishResult;
  const onExportZipRef = useRef(onExportZip);
  onExportZipRef.current = onExportZip;
  const onExitPlayAlongRef = useRef(onExitPlayAlong);
  onExitPlayAlongRef.current = onExitPlayAlong;
  const speedRef = useRef<number>(speed);
  speedRef.current = speed;
  const activeDiffRef = useRef<DifficultyName>(defaultDifficulty);
  const finishReporterRef = useRef(createFinishResultReporter());
  const togglePlaybackRef = useRef<() => Promise<void>>(async () => {});
  const toggleMuteRef = useRef<() => void>(() => {});
  const startFromBeginningRef = useRef<() => Promise<void>>(async () => {});

  const clearPreRoll = useCallback(() => {
    const pr = preRollRef.current;
    pr.active = false;
    pr.atRest = false;
    pr.startPerfMs = 0;
    pr.prepSec = 0;
    pr.remainingSec = 0;
    pr.totalSec = 0;
    pr.resumeAtSec = null;
    pr.fadeOnStart = false;
    pr.autoplayFallback = false;
    setCountdownStep((prev) => (prev === null ? prev : null));
  }, []);

  const clearSilentClock = useCallback(() => {
    stopSilentClock(silentClockRef.current);
    pendingAudioSeekRef.current = null;
  }, []);

  const bumpPlayIntent = useCallback((): number => {
    playPendingRef.current = false;
    suppressPrimePauseUntilMsRef.current = 0;
    return ++playIntentRef.current;
  }, []);

  const reloadAudio = useCallback((audio: HTMLAudioElement) => {
    audioGestureUnlockedRef.current = false;
    audio.load();
  }, []);

  const getLoopDurationSec = useCallback((): number => {
    const audio = audioRef.current;
    if (audio && Number.isFinite(audio.duration) && audio.duration > 0) {
      return audio.duration;
    }
    return activeChartDurationRef.current;
  }, []);

  const seekAudioSafely = useCallback(
    (audio: HTMLAudioElement, targetSec: number) => {
      const clamped = clampAudioSeekSec(targetSec, audio.duration);
      if (applyAudioSeekIfReady(audio, clamped)) {
        pendingAudioSeekRef.current = null;
      } else {
        pendingAudioSeekRef.current = clamped;
      }
    },
    [],
  );

  const flushPendingAudioSeek = useCallback((audio: HTMLAudioElement) => {
    if (pendingAudioSeekRef.current === null) return;
    const target = clampAudioSeekSec(pendingAudioSeekRef.current, audio.duration);
    if (applyAudioSeekIfReady(audio, target)) {
      pendingAudioSeekRef.current = null;
      if (
        !audio.paused &&
        !silentClockRef.current.active &&
        !preRollRef.current.active
      ) {
        resetSmoothAudioClock(
          clockRef.current,
          audio.currentTime,
          performance.now(),
          true,
        );
      }
    }
  }, []);

  const parkAtStart = useCallback(
    (leadInSec: number, prepSec = computeWebPlayPrepSec(modeRef.current)) => {
      const pr = preRollRef.current;
      const validLeadIn = leadInSec > 0.02 ? leadInSec : 0;
      const validPrep = prepSec > 0.02 ? prepSec : 0;
      pr.active = false;
      pr.atRest = validLeadIn > 0 || validPrep > 0;
      pr.startPerfMs = 0;
      pr.prepSec = validPrep;
      pr.remainingSec = validLeadIn;
      pr.totalSec = validPrep + validLeadIn;
      pr.resumeAtSec = null;
      pr.intent = playIntentRef.current;
      pr.fadeOnStart = false;
      pr.autoplayFallback = false;
      setCountdownStep((prev) => (prev === null ? prev : null));
    },
    [],
  );

  const stopVolumeFade = useCallback((restoreFull = true) => {
    if (fadeRafRef.current) {
      cancelAnimationFrame(fadeRafRef.current);
      fadeRafRef.current = 0;
    }
    if (restoreFull && audioRef.current) {
      audioRef.current.volume = volumeRef.current;
    }
  }, []);

  const startVolumeFadeIn = useCallback(
    (audio: HTMLAudioElement, durationMs = 220) => {
      stopVolumeFade(false);
      audio.volume = 0;
      const startMs = performance.now();
      const step = (nowMs: number) => {
        if (!isMountedRef.current || audio.paused) {
          fadeRafRef.current = 0;
          audio.volume = volumeRef.current;
          return;
        }
        const t = Math.min(1, (nowMs - startMs) / durationMs);
        audio.volume = t * volumeRef.current;
        if (t < 1) {
          fadeRafRef.current = requestAnimationFrame(step);
        } else {
          fadeRafRef.current = 0;
        }
      };
      fadeRafRef.current = requestAnimationFrame(step);
    },
    [stopVolumeFade],
  );

  useEffect(() => {
    isMountedRef.current = true;
    const audio = audioRef.current;
    if (audio) {
      audio.defaultMuted = modeRef.current === "watch";
      // Detect iOS / iPadOS read-only HTMLMediaElement.volume so we never show a fake volume slider
      try {
        audio.volume = 0.5;
        const canAdjust = Math.abs(audio.volume - 0.5) < 0.05;
        volumeAdjustableRef.current = canAdjust;
        setVolumeAdjustable(canAdjust);
        audio.volume = canAdjust ? volumeRef.current : 1;
      } catch {
        volumeAdjustableRef.current = false;
        setVolumeAdjustable(false);
      }
    }
    return () => {
      isMountedRef.current = false;
      scrubCleanupRef.current?.();
      scrubCleanupRef.current = null;
      scrubbingTimeRef.current = null;
      stopVolumeFade(false);
    };
  }, [stopVolumeFade]);

  useEffect(() => {
    const fallback = resolveDefaultScrollDirection(defaultScrollDirection);
    const stored = readStoredScrollDirection(fallback);
    scrollDirectionRef.current = stored;
    setScrollDirection((prev) => (prev === stored ? prev : stored));
  }, [defaultScrollDirection]);

  const handleToggleScrollDirection = useCallback(() => {
    setScrollDirection((prev) => {
      const next: ScrollDirection = prev === "up" ? "down" : "up";
      scrollDirectionRef.current = next;
      writeStoredScrollDirection(next);
      return next;
    });
  }, []);

  useEffect(() => {
    onPlayingChange?.(isPlaying);
  }, [isPlaying, onPlayingChange]);

  const activeChart: ParsedChart | undefined = useMemo(() => {
    return (
      simfile.charts.find((c) => c.difficulty === selectedDiff) ??
      simfile.charts[simfile.charts.length - 1]
    );
  }, [simfile.charts, selectedDiff]);
  activeDiffRef.current = activeChart?.difficulty ?? selectedDiff;

  const onDifficultyChangeRef = useRef(onDifficultyChange);
  onDifficultyChangeRef.current = onDifficultyChange;

  useEffect(() => {
    if (activeChart?.difficulty) {
      onDifficultyChangeRef.current?.(activeChart.difficulty);
    }
  }, [activeChart?.difficulty]);

  const activeLeadInSec = useMemo(
    () => computeLeadInSec(activeChart),
    [activeChart],
  );
  const activeLeadInRef = useRef<number>(activeLeadInSec);
  activeLeadInRef.current = activeLeadInSec;
  activeChartDurationRef.current = activeChart?.durationSec ?? 0;

  const gameStateRef = useRef<GameState>(
    createGameState(activeChart?.notes ?? []),
  );

  useEffect(() => {
    isPlayingRef.current = isPlaying;
  }, [isPlaying]);

  // Keep modeRef synchronously current across render and controlled prop updates
  modeRef.current = mode;

  const setMode = useCallback(
    (next: StudioPlayMode) => {
      modeRef.current = next;
      if (playMode === undefined) {
        setInternalMode(next);
      }
      onPlayModeChange?.(next);
    },
    [onPlayModeChange, playMode],
  );

  const releaseAllInputs = useCallback((clearVisualGlow = false) => {
    canvasPointersRef.current.clear();
    canvasTouchesRef.current.clear();
    const gs = gameStateRef.current;
    const nowMs = performance.now();
    let hadVisualGlow = false;
    for (let c = 0; c < 4; c++) {
      const col = c as LaneIndex;
      if (
        gs.pressedLanes[col] ||
        gs.lanePressMs[col] > 0 ||
        gs.laneReleaseMs[col] > 0
      ) {
        hadVisualGlow = true;
      }
      laneSourcesRef.current[col].clear();
      releaseLane(gs, col, nowMs);
    }
    if (clearVisualGlow || !isPlayingRef.current) {
      clearVisualLaneGlow(gs);
      if (hadVisualGlow && !isPlayingRef.current) {
        renderFrameRef.current();
      }
    }
  }, []);

  // Unlock media element for unmuted playback inside a user gesture so post-countdown
  // audio.play() succeeds on iOS Safari / WKWebView and desktop browsers without blips.
  const primeAudioInGesture = useCallback(
    (
      audio: HTMLAudioElement,
      expectedIntent: number,
      preservePosition = false,
    ) => {
      if (audioGestureUnlockedRef.current && !needsAudioReload(audio)) {
        configurePlaybackAudioSession();
        return;
      }
      if (needsAudioReload(audio)) {
        reloadAudio(audio);
      }
      primingIntentRef.current = expectedIntent;
      void primeAudioElementForGesture(audio, {
        volumeAdjustable: volumeAdjustableRef.current,
        preservePosition,
        shouldStayPaused: () =>
          primingIntentRef.current === expectedIntent &&
          (!isPlayingRef.current || preRollRef.current.active),
        isIntentActive: () => primingIntentRef.current === expectedIntent,
        restoreVolume: () =>
          volumeAdjustableRef.current ? volumeRef.current : 1,
        restoreMuted: () => isMutedRef.current,
        onSuppressPrimePause: () => {
          suppressPrimePauseUntilMsRef.current = performance.now() + 250;
        },
        onClearPrimePause: () => {
          suppressPrimePauseUntilMsRef.current = 0;
        },
        onUnlocked: () => {
          audioGestureUnlockedRef.current = true;
        },
        onSettled: () => {
          if (primingIntentRef.current === expectedIntent) {
            primingIntentRef.current = 0;
          }
        },
      });
    },
    [reloadAudio],
  );

  const engageSilentWatchFallback = useCallback(
    (audio: HTMLAudioElement, expectedIntent: number, startSecOverride?: number) => {
      if (
        !isMountedRef.current ||
        playIntentRef.current !== expectedIntent ||
        modeRef.current !== "watch"
      ) {
        isPlayingRef.current = false;
        setIsPlaying(false);
        return;
      }
      const pendingSeek = pendingAudioSeekRef.current;
      pendingAudioSeekRef.current = null;
      audio.muted = true;
      isMutedRef.current = true;
      setIsMuted(true);
      const startSec = resolveSilentFallbackStartSec(
        startSecOverride,
        pendingSeek,
        audio.currentTime,
      );
      const nowMs = performance.now();
      startSilentClock(silentClockRef.current, startSec, nowMs);
      resetSmoothAudioClock(clockRef.current, startSec, nowMs, false);
      isPlayingRef.current = true;
      setIsPlaying(true);
    },
    [],
  );

  const applyMuted = useCallback(
    (muted: boolean, explicitUser = false) => {
      if (explicitUser) {
        userMutePrefRef.current = muted;
        if (!muted) {
          configurePlaybackAudioSession();
        }
      }
      isMutedRef.current = muted;
      const audio = audioRef.current;
      if (!muted && volumeRef.current <= 0) {
        const restored =
          lastNonZeroVolumeRef.current > 0
            ? lastNonZeroVolumeRef.current
            : DEFAULT_VOLUME;
        volumeRef.current = restored;
        setVolume(restored);
        if (audio && volumeAdjustableRef.current) {
          audio.volume = restored;
        }
      }
      if (
        explicitUser &&
        !muted &&
        audio &&
        silentClockRef.current.active &&
        isPlayingRef.current
      ) {
        // Seamless handoff from silent Watch clock to live <audio> inside the user gesture
        const nowMs = performance.now();
        const handoffSec = readSilentClockSec(
          silentClockRef.current,
          nowMs,
          getLoopDurationSec(),
          modeRef.current === "watch",
        );
        stopSilentClock(silentClockRef.current);
        const intent = bumpPlayIntent();
        wantAudioPlayingRef.current = true;
        primingIntentRef.current = 0;
        if (needsAudioReload(audio)) {
          reloadAudio(audio);
        }
        seekAudioSafely(audio, handoffSec);
        resetSmoothAudioClock(clockRef.current, handoffSec, nowMs, false);
        if (volumeAdjustableRef.current) {
          audio.volume = volumeRef.current;
        }
        audio.muted = false;
        setIsMuted(false);
        playPendingRef.current = true;
        void audio
          .play()
          .then(() => {
            if (!audio.muted) {
              audioGestureUnlockedRef.current = true;
            }
            if (!isMountedRef.current || playIntentRef.current !== intent) {
              if (!wantAudioPlayingRef.current && !audio.paused) {
                audio.pause();
              }
              return;
            }
            flushPendingAudioSeek(audio);
            isMutedRef.current = audio.muted;
            setIsMuted(audio.muted);
            isPlayingRef.current = true;
            setIsPlaying(true);
          })
          .catch(() => {
            if (!isMountedRef.current || playIntentRef.current !== intent) {
              return;
            }
            engageSilentWatchFallback(audio, intent, handoffSec);
            if (audio.error) {
              onStatusToastRef.current?.(
                "Audio failed to load. Please refresh the page.",
              );
            }
          })
          .finally(() => {
            if (playIntentRef.current === intent) {
              playPendingRef.current = false;
            }
          });
        return;
      }
      if (
        explicitUser &&
        !muted &&
        audio &&
        preRollRef.current.active &&
        audio.paused &&
        primingIntentRef.current === 0
      ) {
        primeAudioInGesture(
          audio,
          preRollRef.current.intent,
          preRollRef.current.resumeAtSec !== null,
        );
      } else if (audio && primingIntentRef.current === 0) {
        audio.muted = muted;
        if (explicitUser && !muted && !audio.paused) {
          audioGestureUnlockedRef.current = true;
        }
      }
      setIsMuted(muted);
    },
    [
      bumpPlayIntent,
      engageSilentWatchFallback,
      flushPendingAudioSeek,
      getLoopDurationSec,
      primeAudioInGesture,
      reloadAudio,
      seekAudioSafely,
    ],
  );

  const attemptAutoplay = useCallback(
    async (
      audio: HTMLAudioElement,
      expectedIntent: number,
      startMuted: boolean,
    ) => {
      wantAudioPlayingRef.current = true;
      primingIntentRef.current = 0;
      stopSilentClock(silentClockRef.current);
      if (audio.error) {
        reloadAudio(audio);
      }
      audio.volume = volumeRef.current;
      audio.muted = startMuted;
      isMutedRef.current = startMuted;
      setIsMuted(startMuted);
      playPendingRef.current = true;
      try {
        try {
          await audio.play();
          if (
            !isMountedRef.current ||
            playIntentRef.current !== expectedIntent
          ) {
            if (!wantAudioPlayingRef.current && !audio.paused) {
              audio.pause();
            }
            return;
          }
          isMutedRef.current = audio.muted;
          setIsMuted(audio.muted);
          isPlayingRef.current = true;
          setIsPlaying(true);
        } catch {
          if (
            !isMountedRef.current ||
            playIntentRef.current !== expectedIntent
          ) {
            return;
          }
          if (startMuted) {
            // Browser blocked muted <audio>.play() (Safari/Firefox/Brave/strict Chrome):
            // keep Watch chart scrolling smoothly on wall-clock until user unmutes.
            engageSilentWatchFallback(audio, expectedIntent);
            return;
          }
          // Browser blocked unmuted autoplay: fall back to muted showcase
          audio.muted = true;
          isMutedRef.current = true;
          setIsMuted(true);
          try {
            await audio.play();
            if (
              !isMountedRef.current ||
              playIntentRef.current !== expectedIntent
            ) {
              if (!wantAudioPlayingRef.current && !audio.paused) {
                audio.pause();
              }
              return;
            }
            isMutedRef.current = audio.muted;
            setIsMuted(audio.muted);
            isPlayingRef.current = true;
            setIsPlaying(true);
          } catch {
            if (
              !isMountedRef.current ||
              playIntentRef.current !== expectedIntent
            ) {
              return;
            }
            engageSilentWatchFallback(audio, expectedIntent);
          }
        }
      } finally {
        if (playIntentRef.current === expectedIntent) {
          playPendingRef.current = false;
        }
      }
    },
    [engageSilentWatchFallback, reloadAudio],
  );

  const launchAudioAtZero = useCallback(
    (
      audio: HTMLAudioElement,
      expectedIntent: number,
      fadeOnStart: boolean,
      autoplayFallback: boolean,
    ) => {
      if (!isMountedRef.current || playIntentRef.current !== expectedIntent) {
        return;
      }
      // Clear any prior prime token unconditionally so normal mute/event handling applies
      wantAudioPlayingRef.current = true;
      primingIntentRef.current = 0;
      suppressPrimePauseUntilMsRef.current = 0;
      pendingAudioSeekRef.current = null;
      resetAudioToStart(audio);
      if (autoplayFallback) {
        void attemptAutoplay(audio, expectedIntent, isMutedRef.current);
        return;
      }
      configurePlaybackAudioSession();
      // Never call audio.load() outside a user gesture on healthy readyState===0 (wipes iOS unlock)
      if (audio.error) {
        reloadAudio(audio);
      }
      audio.muted = isMutedRef.current;
      if (volumeAdjustableRef.current) {
        audio.volume = fadeOnStart ? 0 : volumeRef.current;
      }
      playPendingRef.current = true;
      void audio
        .play()
        .then(() => {
          if (!audio.muted) {
            audioGestureUnlockedRef.current = true;
          }
          if (
            !isMountedRef.current ||
            playIntentRef.current !== expectedIntent
          ) {
            if (!wantAudioPlayingRef.current && !audio.paused) {
              audio.pause();
            }
            return;
          }
          resetSmoothAudioClock(
            clockRef.current,
            audio.currentTime,
            performance.now(),
            true,
          );
          isMutedRef.current = audio.muted;
          setIsMuted(audio.muted);
          isPlayingRef.current = true;
          setIsPlaying(true);
          if (fadeOnStart && volumeAdjustableRef.current) {
            startVolumeFadeIn(audio, 220);
          }
        })
        .catch(() => {
          if (
            !isMountedRef.current ||
            playIntentRef.current !== expectedIntent
          ) {
            return;
          }
          audioGestureUnlockedRef.current = false;
          wantAudioPlayingRef.current = false;
          resetAudioToStart(audio);
          resetSmoothAudioClock(clockRef.current, 0, performance.now(), false);
          lastUiTimeRef.current = 0;
          setCurrentTime(0);
          if (volumeAdjustableRef.current) {
            audio.volume = volumeRef.current;
          }
          isPlayingRef.current = false;
          setIsPlaying(false);
          releaseAllInputs(true);
          onStatusToastRef.current?.(
            modeRef.current === "play"
              ? "Press Start to begin this song."
              : "Press Play to begin this song.",
          );
        })
        .finally(() => {
          if (playIntentRef.current === expectedIntent) {
            playPendingRef.current = false;
          }
        });
    },
    [attemptAutoplay, releaseAllInputs, reloadAudio, startVolumeFadeIn],
  );

  const launchAudioAtTime = useCallback(
    (
      audio: HTMLAudioElement,
      resumeAtSec: number,
      expectedIntent: number,
    ) => {
      if (!isMountedRef.current || playIntentRef.current !== expectedIntent) {
        return;
      }
      wantAudioPlayingRef.current = true;
      primingIntentRef.current = 0;
      suppressPrimePauseUntilMsRef.current = 0;
      configurePlaybackAudioSession();
      if (audio.error) {
        reloadAudio(audio);
      }
      const safeTarget = Math.max(0, resumeAtSec);
      if (Math.abs(audio.currentTime - safeTarget) > 0.12) {
        seekAudioSafely(audio, safeTarget);
      }
      audio.muted = isMutedRef.current;
      if (volumeAdjustableRef.current) {
        audio.volume = volumeRef.current;
      }
      playPendingRef.current = true;
      void audio
        .play()
        .then(() => {
          if (!audio.muted) {
            audioGestureUnlockedRef.current = true;
          }
          if (
            !isMountedRef.current ||
            playIntentRef.current !== expectedIntent
          ) {
            if (!wantAudioPlayingRef.current && !audio.paused) {
              audio.pause();
            }
            return;
          }
          flushPendingAudioSeek(audio);
          resetSmoothAudioClock(
            clockRef.current,
            audio.currentTime,
            performance.now(),
            true,
          );
          isMutedRef.current = audio.muted;
          setIsMuted(audio.muted);
          isPlayingRef.current = true;
          setIsPlaying(true);
        })
        .catch(() => {
          if (
            !isMountedRef.current ||
            playIntentRef.current !== expectedIntent
          ) {
            return;
          }
          audioGestureUnlockedRef.current = false;
          wantAudioPlayingRef.current = false;
          resetSmoothAudioClock(
            clockRef.current,
            safeTarget,
            performance.now(),
            false,
          );
          lastUiTimeRef.current = safeTarget;
          setCurrentTime(safeTarget);
          isPlayingRef.current = false;
          setIsPlaying(false);
          if (modeRef.current === "play") {
            playPausedRef.current = true;
            setPlayPaused(true);
          }
          releaseAllInputs(true);
          onStatusToastRef.current?.(
            "Click Resume to allow browser audio playback.",
          );
        })
        .finally(() => {
          if (playIntentRef.current === expectedIntent) {
            playPendingRef.current = false;
          }
        });
    },
    [flushPendingAudioSeek, releaseAllInputs, reloadAudio, seekAudioSafely],
  );

  const beginPlaybackWithLeadIn = useCallback(
    (
      audio: HTMLAudioElement,
      leadInSec: number,
      expectedIntent: number,
      opts: {
        muted: boolean;
        fadeOnStart: boolean;
        autoplayFallback: boolean;
        primeAudio: boolean;
        prepSec?: number;
      },
    ) => {
      applyMuted(opts.muted);
      const validLeadIn = leadInSec > 0.02 ? leadInSec : 0;
      const validPrep =
        opts.prepSec !== undefined && opts.prepSec > 0.02 ? opts.prepSec : 0;
      if (validLeadIn <= 0 && validPrep <= 0) {
        clearPreRoll();
        launchAudioAtZero(
          audio,
          expectedIntent,
          opts.fadeOnStart,
          opts.autoplayFallback,
        );
        return;
      }
      const pr = preRollRef.current;
      pr.active = true;
      pr.atRest = false;
      pr.startPerfMs = performance.now();
      pr.prepSec = validPrep;
      pr.remainingSec = validLeadIn;
      pr.totalSec = validPrep + validLeadIn;
      pr.resumeAtSec = null;
      pr.intent = expectedIntent;
      pr.fadeOnStart = opts.fadeOnStart;
      pr.autoplayFallback = opts.autoplayFallback;
      setCountdownLabel("Get ready");
      if (modeRef.current === "play" && validPrep > 0) {
        const step = computeCountdownStep(validPrep, validPrep);
        setCountdownStep((prev) => (prev === step ? prev : step));
      } else {
        setCountdownStep((prev) => (prev === null ? prev : null));
      }
      isPlayingRef.current = true;
      setIsPlaying(true);

      if (opts.primeAudio) {
        primeAudioInGesture(audio, expectedIntent);
      }
    },
    [applyMuted, clearPreRoll, launchAudioAtZero, primeAudioInGesture],
  );

  const beginResumeCountdown = useCallback(
    (
      audio: HTMLAudioElement,
      resumeAtSec: number,
      expectedIntent: number,
      muted: boolean,
    ) => {
      applyMuted(muted);
      const safeResume = Math.max(0, resumeAtSec);
      const prepSec = WEB_PLAY_COUNTDOWN_SEC;
      const pr = preRollRef.current;
      pr.active = true;
      pr.atRest = false;
      pr.startPerfMs = performance.now();
      pr.prepSec = prepSec;
      pr.remainingSec = 0;
      pr.totalSec = prepSec;
      pr.resumeAtSec = safeResume;
      pr.intent = expectedIntent;
      pr.fadeOnStart = false;
      pr.autoplayFallback = false;
      setCountdownLabel("Resuming");
      const step = computeCountdownStep(prepSec, prepSec);
      setCountdownStep((prev) => (prev === step ? prev : step));
      isPlayingRef.current = true;
      setIsPlaying(true);
      primeAudioInGesture(audio, expectedIntent, true);
    },
    [applyMuted, primeAudioInGesture],
  );

  const peekPlaybackTimeSec = useCallback(
    (nowMs: number): number => {
      if (scrubbingTimeRef.current !== null) {
        return scrubbingTimeRef.current;
      }
      const audio = audioRef.current;
      if (!audio) return 0;
      const pr = preRollRef.current;
      if (pr.active) {
        const elapsed = Math.max(0, (nowMs - pr.startPerfMs) / 1000);
        return resolveWebPreRollFrame(
          elapsed,
          pr.prepSec,
          pr.remainingSec,
          pr.resumeAtSec,
        ).timeSec;
      }
      if (silentClockRef.current.active) {
        return readSilentClockSec(
          silentClockRef.current,
          nowMs,
          getLoopDurationSec(),
          modeRef.current === "watch",
        );
      }
      if (pendingAudioSeekRef.current !== null) {
        return pendingAudioSeekRef.current;
      }
      if (audio.paused && pr.atRest) {
        return -pr.remainingSec;
      }
      return advanceSmoothAudioClock(
        clockRef.current,
        audio.currentTime,
        nowMs,
        audio.playbackRate || 1,
        audio.paused || audio.ended,
        audio.readyState >= 3,
      );
    },
    [getLoopDurationSec],
  );

  const flushPreRollIfDue = useCallback(
    (nowMs: number): number => {
      const audio = audioRef.current;
      const pr = preRollRef.current;
      if (audio && pr.active) {
        const elapsed = Math.max(0, (nowMs - pr.startPerfMs) / 1000);
        const state = resolveWebPreRollFrame(
          elapsed,
          pr.prepSec,
          pr.remainingSec,
          pr.resumeAtSec,
        );
        if (!state.done) {
          if (modeRef.current === "play") {
            setCountdownStep((prev) =>
              prev === state.countdownStep ? prev : state.countdownStep,
            );
          }
          return state.timeSec;
        }
        const { intent, fadeOnStart, autoplayFallback, resumeAtSec } = pr;
        clearPreRoll();
        if (resumeAtSec !== null) {
          resetSmoothAudioClock(clockRef.current, resumeAtSec, nowMs, false);
          launchAudioAtTime(audio, resumeAtSec, intent);
          return resumeAtSec;
        }
        resetSmoothAudioClock(clockRef.current, 0, nowMs, false);
        launchAudioAtZero(audio, intent, fadeOnStart, autoplayFallback);
        return 0;
      }
      return peekPlaybackTimeSec(nowMs);
    },
    [clearPreRoll, launchAudioAtTime, launchAudioAtZero, peekPlaybackTimeSec],
  );

  const getEffectiveResetTime = useCallback((): number => {
    const audio = audioRef.current;
    if (silentClockRef.current.active) {
      return readSilentClockSec(
        silentClockRef.current,
        performance.now(),
        getLoopDurationSec(),
        modeRef.current === "watch",
      );
    }
    if (pendingAudioSeekRef.current !== null) {
      return pendingAudioSeekRef.current;
    }
    if (!audio || audio.ended || preRollRef.current.atRest || preRollRef.current.active) {
      return 0;
    }
    const d =
      Number.isFinite(audio.duration) && audio.duration > 0
        ? audio.duration
        : (activeChart?.durationSec ?? 0);
    if (d > 0 && audio.currentTime >= d - 0.1) return 0;
    return audio.currentTime;
  }, [activeChart?.durationSec, getLoopDurationSec]);

  useEffect(() => {
    if (
      simfile.charts.length > 0 &&
      !simfile.charts.some((c) => c.difficulty === selectedDiff)
    ) {
      setSelectedDiff(simfile.charts[simfile.charts.length - 1].difficulty);
    }
  }, [simfile.charts, selectedDiff]);

  // Rebuild game state whenever chart changes (Watch keeps timestamp; Play Along resets cleanly to start via handleSelectDifficulty)
  useEffect(() => {
    const isTrackChange = lastTrackKeyRef.current !== trackResetKey;
    gameStateRef.current = createGameState(activeChart?.notes ?? []);
    if (!isTrackChange) {
      const parkedAtStart =
        !isPlayingRef.current &&
        pendingAudioSeekRef.current === null &&
        (preRollRef.current.atRest || (audioRef.current?.currentTime ?? 0) <= 0.02);
      if (parkedAtStart && modeRef.current === "play") {
        parkAtStart(
          computeWebPlayLeadInSec("play", computeLeadInSec(activeChart)),
          computeWebPlayPrepSec("play"),
        );
      } else {
        const t = applyAudioOffsetSec(
          getEffectiveResetTime(),
          audioOffsetMsRef.current,
        );
        if (t > 0.1) {
          resetGameForSeek(gameStateRef.current, t);
        }
      }
    }
    releaseAllInputs();
    finishReporterRef.current.reset();
    setResultsSummary(null);
    if (!isTrackChange) {
      renderFrameRef.current();
    }
  }, [
    activeChart,
    trackResetKey,
    getEffectiveResetTime,
    parkAtStart,
    releaseAllInputs,
  ]);

  const handleSelectDifficulty = useCallback(
    (nextDiff: DifficultyName, autoStart = false) => {
      if (nextDiff === activeChart?.difficulty) {
        if (autoStart && modeRef.current === "play") {
          void startFromBeginningRef.current();
        }
        return;
      }
      if (modeRef.current === "play") {
        const wasMidRun = isPlayingRef.current || playPausedRef.current;
        const expectedIntent = bumpPlayIntent();
        wantAudioPlayingRef.current = false;
        primingIntentRef.current = 0;
        stopVolumeFade(true);
        clearSilentClock();
        const audio = audioRef.current;
        if (audio) {
          audio.pause();
          resetAudioToStart(audio);
        }
        resetSmoothAudioClock(clockRef.current, 0, performance.now(), false);
        const nextChart = simfile.charts.find((c) => c.difficulty === nextDiff);
        parkAtStart(
          computeWebPlayLeadInSec("play", computeLeadInSec(nextChart)),
          computeWebPlayPrepSec("play"),
        );
        isPlayingRef.current = false;
        playPausedRef.current = false;
        setIsPlaying(false);
        setPlayPaused(false);
        setMobileOptionsSource(null);
        setHudAccuracyPct(null);
        setCurrentTime(0);
        lastUiTimeRef.current = 0;
        finishReporterRef.current.reset();
        setResultsSummary(null);
        releaseAllInputs();
        if (autoStart) {
          configurePlaybackAudioSession();
          if (audio) {
            primeAudioInGesture(audio, expectedIntent);
          }
          pendingAutoStartRef.current = {};
        } else {
          pendingAutoStartRef.current = null;
        }
        if (!autoStart && wasMidRun) {
          onStatusToastRef.current?.(`Switched to ${nextDiff}`);
        }
      }
      setSelectedDiff(nextDiff);
    },
    [
      activeChart?.difficulty,
      bumpPlayIntent,
      clearSilentClock,
      parkAtStart,
      primeAudioInGesture,
      releaseAllInputs,
      simfile.charts,
      stopVolumeFade,
    ],
  );

  // Reset cleanly on mount & track switch:
  // - Watch mode starts audio immediately at 0.00s across every song (muted on initial page open)
  // - Play Along mode never auto-starts; parks with Play Along lead-in runway and waits for Space / Start
  useEffect(() => {
    const expectedIntent = bumpPlayIntent();
    wantAudioPlayingRef.current = false;
    const audioUrlChanged = lastAudioUrlRef.current !== audioUrl;
    lastTrackKeyRef.current = trackResetKey;
    lastAudioUrlRef.current = audioUrl;

    const audio = audioRef.current;
    const mutedNow = userMutePrefRef.current ?? (modeRef.current === "watch");
    const nextLeadIn = activeLeadInRef.current;
    primingIntentRef.current = 0;
    scrubCleanupRef.current?.();
    scrubCleanupRef.current = null;
    scrubbingTimeRef.current = null;
    stopVolumeFade(true);
    clearPreRoll();
    clearSilentClock();
    if (audio) {
      audio.pause();
      if (audioUrlChanged) {
        reloadAudio(audio);
      }
      resetAudioToStart(audio);
      audio.muted = mutedNow;
    }
    isMutedRef.current = mutedNow;
    resetSmoothAudioClock(clockRef.current, 0, performance.now(), false);
    isPlayingRef.current = false;
    playPausedRef.current = false;
    setIsPlaying(false);
    setPlayPaused(false);
    setMobileOptionsSource(null);
    setHudAccuracyPct(null);
    setIsMuted(mutedNow);
    setCurrentTime(0);
    const resolvedDur =
      !audioUrlChanged &&
      audio &&
      Number.isFinite(audio.duration) &&
      audio.duration > 0
        ? audio.duration
        : activeChartDurationRef.current;
    setDuration(resolvedDur);
    finishReporterRef.current.reset();
    setResultsSummary(null);
    lastUiTimeRef.current = 0;
    resetGameForSeek(gameStateRef.current, 0);
    releaseAllInputs();

    if (audio && modeRef.current === "watch") {
      pendingAutoStartRef.current = null;
      void attemptAutoplay(audio, expectedIntent, mutedNow);
    } else if (
      pendingAutoStartRef.current &&
      (!pendingAutoStartRef.current.expectedTrackId ||
        pendingAutoStartRef.current.expectedTrackId === activeTrackId)
    ) {
      pendingAutoStartRef.current = null;
      parkAtStart(nextLeadIn);
      void startFromBeginningRef.current();
    } else {
      parkAtStart(nextLeadIn);
    }
    renderFrameRef.current();
  }, [
    activeTrackId,
    audioUrl,
    trackResetKey,
    attemptAutoplay,
    bumpPlayIntent,
    clearPreRoll,
    clearSilentClock,
    parkAtStart,
    releaseAllInputs,
    reloadAudio,
    stopVolumeFade,
  ]);

  // Auto-start cleanly after an explicit Apply & restart / Results Play difficulty switch
  // (never consume an intent waiting on an in-flight track switch).
  useEffect(() => {
    const pending = pendingAutoStartRef.current;
    if (!pending || pending.expectedTrackId) return;
    if (modeRef.current !== "play") {
      pendingAutoStartRef.current = null;
      return;
    }
    pendingAutoStartRef.current = null;
    void startFromBeginningRef.current();
  }, [activeChart]);

  // Reset scoring cleanly and reconcile mute preference when toggling Watch <-> Play Along
  useEffect(() => {
    releaseAllInputs();
    finishReporterRef.current.reset();
    setResultsSummary(null);
    playPausedRef.current = false;
    setPlayPaused(false);
    setMobileOptionsSource(null);
    setHudAccuracyPct(null);
    if (mode === "play") {
      applyMuted(userMutePrefRef.current ?? false);
      if (
        !isPlayingRef.current &&
        !preRollRef.current.active &&
        !preRollRef.current.atRest &&
        (audioRef.current?.currentTime ?? 0) <= 0.02
      ) {
        parkAtStart(activeLeadInRef.current, computeWebPlayPrepSec("play"));
      }
      resetGameForSeek(
        gameStateRef.current,
        applyAudioOffsetSec(getEffectiveResetTime(), audioOffsetMsRef.current),
      );
    } else {
      clearPreRoll();
      if (userMutePrefRef.current === null) {
        applyMuted(true);
      }
    }
    renderFrameRef.current();
  }, [
    mode,
    applyMuted,
    clearPreRoll,
    getEffectiveResetTime,
    parkAtStart,
    releaseAllInputs,
  ]);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio || !Number.isFinite(audio.duration) || audio.duration <= 0) {
      setDuration(activeChart?.durationSec ?? 0);
    }
  }, [activeChart?.durationSec]);

  const pressInput = useCallback(
    (col: LaneIndex, sourceId: string) => {
      if (!canAcceptPlayLaneInput(modeRef.current, isPlayingRef.current)) return;
      const sources = laneSourcesRef.current[col];
      if (sources.has(sourceId)) return;
      sources.add(sourceId);
      lastLaneWasTouchRef.current[col] = sourceId.startsWith("cvstouch:");

      const gs = gameStateRef.current;
      const nowMs = performance.now();
      const pr = preRollRef.current;
      const countdownFrozen =
        pr.active &&
        pr.prepSec > 0 &&
        (nowMs - pr.startPerfMs) / 1000 < pr.prepSec;
      if (!countdownFrozen) {
        const rawTSec = peekPlaybackTimeSec(nowMs);
        const tSec = applyAudioOffsetSec(rawTSec, audioOffsetMsRef.current);
        pressLane(gs, col, tSec, nowMs);
      } else {
        gs.pressedLanes[col] = true;
        gs.lanePressMs[col] = nowMs;
      }
      // Paint immediate visual response on the same input frame (zero rAF wait)
      renderFrameRef.current();
    },
    [peekPlaybackTimeSec],
  );

  const releaseInput = useCallback(
    (col: LaneIndex, sourceId: string) => {
      const sources = laneSourcesRef.current[col];
      if (!sources.delete(sourceId)) return;
      if (sources.size > 0) return;

      const gs = gameStateRef.current;
      releaseLane(gs, col, performance.now());
      if (!isPlayingRef.current) {
        gs.lanePressMs[col] = 0;
        gs.laneReleaseMs[col] = 0;
      }
      renderFrameRef.current();
    },
    [],
  );

  const mapCanvasClientXToLane = useCallback((clientX: number): LaneIndex => {
    const canvas = canvasRef.current;
    if (!canvas) return 0;
    const rect = canvas.getBoundingClientRect();
    const W = rect.width > 0 ? rect.width : 320;
    const H = rect.height > 0 ? rect.height : 340;
    const { laneW, startX } = computeLaneGeometry(
      W,
      !isTouchStageRef.current,
      fullStageActiveRef.current,
      H,
    );
    const relX = clientX - rect.left;
    // Extend outer edges to canvas bounds so there are zero dead gutter zones on mobile
    if (relX < startX + laneW) return 0;
    if (relX < startX + laneW * 2) return 1;
    if (relX < startX + laneW * 3) return 2;
    return 3;
  }, []);

  // Native non-passive touch listeners on the canvas in Play Along prevent iOS Safari &
  // Android Chrome from firing long-press callout / selection / pointercancel mid-hold.
  useEffect(() => {
    if (mode !== "play") return;
    const canvas = canvasRef.current;
    if (!canvas) return;

    const onTouchStart = (e: TouchEvent) => {
      if (!canAcceptPlayLaneInput(modeRef.current, isPlayingRef.current)) return;
      sawCanvasNativeTouchRef.current = true;
      if (e.cancelable) e.preventDefault();
      for (let i = 0; i < e.changedTouches.length; i++) {
        const touch = e.changedTouches[i];
        if (!touch) continue;
        const col = mapCanvasClientXToLane(touch.clientX);
        const prevCol = canvasTouchesRef.current.get(touch.identifier);
        if (prevCol !== undefined && prevCol !== col) {
          releaseInput(prevCol, `cvstouch:${touch.identifier}`);
        }
        canvasTouchesRef.current.set(touch.identifier, col);
        triggerTapHaptic(onTapHapticRef.current);
        pressInput(col, `cvstouch:${touch.identifier}`);
      }
    };

    const onTouchMove = (e: TouchEvent) => {
      if (!canAcceptPlayLaneInput(modeRef.current, isPlayingRef.current)) return;
      if (e.cancelable) e.preventDefault();
    };

    const onTouchEndOrCancel = (e: TouchEvent) => {
      if (
        !canAcceptPlayLaneInput(modeRef.current, isPlayingRef.current) &&
        canvasTouchesRef.current.size === 0
      ) {
        return;
      }
      if (e.cancelable) e.preventDefault();
      for (let i = 0; i < e.changedTouches.length; i++) {
        const touch = e.changedTouches[i];
        if (!touch) continue;
        const col = canvasTouchesRef.current.get(touch.identifier);
        if (col === undefined) continue;
        canvasTouchesRef.current.delete(touch.identifier);
        releaseInput(col, `cvstouch:${touch.identifier}`);
      }
    };

    canvas.addEventListener("touchstart", onTouchStart, { passive: false });
    canvas.addEventListener("touchmove", onTouchMove, { passive: false });
    canvas.addEventListener("touchend", onTouchEndOrCancel, { passive: false });
    canvas.addEventListener("touchcancel", onTouchEndOrCancel, {
      passive: false,
    });
    return () => {
      canvas.removeEventListener("touchstart", onTouchStart);
      canvas.removeEventListener("touchmove", onTouchMove);
      canvas.removeEventListener("touchend", onTouchEndOrCancel);
      canvas.removeEventListener("touchcancel", onTouchEndOrCancel);
    };
  }, [mapCanvasClientXToLane, mode, pressInput, releaseInput]);

  // Keyboard bindings across both Watch and Play Along (never hijacking editable inputs or anchors)
  useEffect(() => {
    const NON_TEXT_INPUT_TYPES = new Set([
      "range",
      "button",
      "checkbox",
      "radio",
      "submit",
      "reset",
    ]);

    const isEditableTarget = (target: EventTarget | null): boolean => {
      if (!(target instanceof HTMLElement)) return false;
      if (target.isContentEditable) return true;
      if (target instanceof HTMLInputElement) {
        return !NON_TEXT_INPUT_TYPES.has(target.type.toLowerCase());
      }
      const tag = target.tagName;
      return tag === "TEXTAREA" || tag === "SELECT";
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (isEditableTarget(e.target)) return;

      const shortcut = resolveTransportShortcut(e, modeRef.current);
      if (shortcut === "mute") {
        e.preventDefault();
        if (e.repeat) return;
        toggleMuteRef.current();
        return;
      }

      if (shortcut === "restart") {
        e.preventDefault();
        if (e.repeat) return;
        if (document.activeElement instanceof HTMLButtonElement) {
          document.activeElement.blur();
        }
        void startFromBeginningRef.current();
        return;
      }

      if (e.code === "Escape") {
        if (e.defaultPrevented || e.repeat) return;
        if (modeRef.current === "play") {
          if (mobileOptionsSourceRef.current !== null) {
            e.preventDefault();
            setMobileOptionsSource(null);
            return;
          }
          if (resultsSummaryRef.current) {
            e.preventDefault();
            exitResultsToStartRef.current(mobilePlayStageRef.current);
            return;
          }
          if (isPlayingRef.current) {
            e.preventDefault();
            void togglePlaybackRef.current();
            return;
          }
          if (playPausedRef.current && !desktopFullStageRef.current) {
            e.preventDefault();
            void togglePlaybackRef.current();
            return;
          }
        }
        return;
      }

      if (e.code === "Space") {
        if (
          e.target instanceof HTMLAnchorElement ||
          e.target instanceof HTMLButtonElement ||
          (e.target instanceof HTMLElement &&
            e.target.getAttribute("role") === "button")
        ) {
          return;
        }
        e.preventDefault();
        if (e.repeat) return;
        if (modeRef.current === "play") {
          // Hands-on-keys rhythm ergonomics: Space starts from Before, resumes from Inline Pause
          // (Full-Screen Pause handles Space directly so dirty edits are never discarded), and
          // is strictly ignored during active Play & countdowns so thumb brushes near D/F/J/K never pause.
          if (
            !isPlayingRef.current &&
            !resultsSummaryRef.current &&
            (!playPausedRef.current || !desktopFullStageRef.current)
          ) {
            void togglePlaybackRef.current();
          }
          return;
        }
        void togglePlaybackRef.current();
        return;
      }

      if (!canAcceptPlayLaneInput(modeRef.current, isPlayingRef.current)) return;

      const col = keyToLane(e.code);
      if (col === null) return;
      e.preventDefault();
      if (e.repeat) return;
      pressInput(col, `key:${e.code}`);
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (modeRef.current !== "play") return;
      const col = keyToLane(e.code);
      if (col === null) return;
      releaseInput(col, `key:${e.code}`);
    };

    const onWindowBlur = () => releaseAllInputs();
    const onVisibility = () => {
      if (document.hidden) releaseAllInputs();
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onWindowBlur);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onWindowBlur);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [pressInput, releaseInput, releaseAllInputs]);

  const bpm = primaryBpm(simfile.bpms);

  // Keep canvas backing buffer dimensions synced to layout independent of Pause/Play
  // so toggling playback never tears down ResizeObserver or flashes the backing store.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let cancelled = false;

    const syncCanvasMetrics = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      const containerW = canvasContainerRef.current?.clientWidth ?? 0;
      const W = containerW > 0 ? containerW : rect.width > 0 ? rect.width : 520;
      const H = rect.height > 0 ? rect.height : 290;
      const pixelW = Math.max(1, Math.floor(W * dpr));
      const pixelH = Math.max(1, Math.floor(H * dpr));
      if (canvas.width !== pixelW || canvas.height !== pixelH) {
        canvas.width = pixelW;
        canvas.height = pixelH;
      }
      canvasMetricsRef.current = { width: W, height: H, dpr };
    };

    syncCanvasMetrics();
    renderFrameRef.current();

    let resizeRaf = 0;
    const scheduleResizeRender = () => {
      if (cancelled || resizeRaf !== 0) return;
      resizeRaf = requestAnimationFrame(() => {
        resizeRaf = 0;
        if (!cancelled) {
          syncCanvasMetrics();
          renderFrameRef.current();
        }
      });
    };

    const onContextRestored = () => {
      if (cancelled) return;
      const ctx =
        canvas.getContext("2d", { alpha: false }) ?? canvas.getContext("2d");
      clearCanvasRendererCaches(ctx);
      syncCanvasMetrics();
      renderFrameRef.current();
    };

    const onVisibilityResume = () => {
      if (cancelled || document.hidden) return;
      const audio = audioRef.current;
      if (
        audio &&
        !audio.paused &&
        !silentClockRef.current.active &&
        !preRollRef.current.active
      ) {
        resetSmoothAudioClock(
          clockRef.current,
          audio.currentTime,
          performance.now(),
          true,
        );
      }
      syncCanvasMetrics();
      renderFrameRef.current();
    };

    const ro =
      typeof ResizeObserver !== "undefined"
        ? new ResizeObserver(() => {
            if (!cancelled) {
              syncCanvasMetrics();
              renderFrameRef.current();
            }
          })
        : null;
    if (canvasContainerRef.current) {
      ro?.observe(canvasContainerRef.current);
    }
    ro?.observe(canvas);
    canvas.addEventListener("contextrestored", onContextRestored);
    document.addEventListener("visibilitychange", onVisibilityResume);
    window.addEventListener("resize", scheduleResizeRender);

    return () => {
      cancelled = true;
      if (resizeRaf !== 0) {
        cancelAnimationFrame(resizeRaf);
      }
      canvas.removeEventListener("contextrestored", onContextRestored);
      document.removeEventListener("visibilitychange", onVisibilityResume);
      window.removeEventListener("resize", scheduleResizeRender);
      ro?.disconnect();
    };
  }, [desktopFullStage, isCoarsePointer, isMobileViewport, mode]);

  // Pure single-frame renderer + cleanly cancelled playback rAF loop
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx =
      canvas.getContext("2d", { alpha: false }) ?? canvas.getContext("2d");
    if (!ctx) return;

    let cancelled = false;

    const renderFrame = () => {
      const nowMs = performance.now();
      const audio = audioRef.current;
      const rawTSec = flushPreRollIfDue(nowMs);
      const tSec = applyAudioOffsetSec(rawTSec, audioOffsetMsRef.current);
      const beatPos = timeSecToBeat(
        tSec,
        simfile.offset,
        simfile.bpms,
        simfile.stops,
      );

      const prNow = preRollRef.current;
      const countdownFrozen =
        prNow.active &&
        prNow.prepSec > 0 &&
        (nowMs - prNow.startPerfMs) / 1000 < prNow.prepSec;
      if (
        modeRef.current === "play" &&
        !countdownFrozen &&
        (prNow.active || (audio && !audio.paused))
      ) {
        advanceGameTime(gameStateRef.current, tSec, nowMs);
        for (let col = 0; col < 4; col++) {
          const fb = gameStateRef.current.holdFeedback[col];
          if (fb && fb.atMs > lastHoldFeedbackAtMsRef.current[col]) {
            lastHoldFeedbackAtMsRef.current[col] = fb.atMs;
            if (fb.result === "ok" && lastLaneWasTouchRef.current[col]) {
              triggerHoldCompleteHaptic(onTapHapticRef.current);
            }
          }
        }
      }

      const mediaRunning =
        silentClockRef.current.active || Boolean(audio && !audio.paused);

      // Safety net matching Mobile PlayAlongScreen: if a media pipeline sets
      // `audio.ended` without dispatching `ended`, finalize cleanly instead of sticking.
      if (
        modeRef.current === "play" &&
        isPlayingRef.current &&
        !preRollRef.current.active &&
        !resultsSummaryRef.current &&
        audio?.ended
      ) {
        handleAudioEndedRef.current();
        return;
      }

      // Update song progress indicator directly at native 60/120Hz via GPU-composited scaleX
      // (zero CSS width transition lurching, zero React re-renders, instant snap on Restart/Seek).
      const totalDur = totalSecRef.current;
      const safeRawT = Number.isFinite(rawTSec) ? rawTSec : 0;
      const progressFrac = audio?.ended
        ? 1
        : totalDur > 0
          ? Math.min(1, Math.max(0, safeRawT / totalDur))
          : 0;
      if (progressFillRef.current) {
        progressFillRef.current.style.transform = `scaleX(${progressFrac})`;
      }
      if (seekInputRef.current && scrubbingTimeRef.current === null) {
        seekInputRef.current.value = String(
          audio?.ended
            ? Math.max(1, totalDur)
            : Math.min(Math.max(0, safeRawT), Math.max(1, totalDur)),
        );
      }

      if (
        scrubbingTimeRef.current === null &&
        !preRollRef.current.active &&
        mediaRunning
      ) {
        // Throttle React re-renders during Play Along to keep mobile 60/120Hz rAF silky smooth,
        // while updating immediately when crossing the 0.25s Restart button threshold.
        const crossedRestartThreshold =
          modeRef.current === "play" &&
          lastUiTimeRef.current <= 0.25 &&
          rawTSec > 0.25;
        const uiInterval =
          modeRef.current === "watch"
            ? 0.1
            : fullStageActiveRef.current
              ? 0.5
              : 0.25;
        if (
          crossedRestartThreshold ||
          Math.abs(rawTSec - lastUiTimeRef.current) >= uiInterval
        ) {
          lastUiTimeRef.current = rawTSec;
          setCurrentTime(rawTSec);
          if (modeRef.current === "play") {
            const gs = gameStateRef.current;
            setHudAccuracyPct(
              gs.judgedCount > 0 ? computeAccuracyPct(gs) : null,
            );
          }
        }
      }

      const { width: W, height: H, dpr } = canvasMetricsRef.current;
      const expectedW = Math.max(1, Math.floor(W * dpr));
      const expectedH = Math.max(1, Math.floor(H * dpr));
      if (canvas.width !== expectedW || canvas.height !== expectedH) {
        canvas.width = expectedW;
        canvas.height = expectedH;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      drawChartCanvas({
        ctx,
        width: W,
        height: H,
        timeSec: tSec,
        beatPos,
        bpm,
        speed,
        notes: activeChart?.notes ?? [],
        mode: modeRef.current,
        gameState: modeRef.current === "play" ? gameStateRef.current : null,
        nowMs,
        isDesktopViewport: !isTouchStageRef.current,
        isPlaying: isPlayingRef.current,
        fullStage: fullStageActiveRef.current,
        dpr,
        scrollDirection: scrollDirectionRef.current,
      });
    };

    renderFrameRef.current = renderFrame;

    const tick = () => {
      if (cancelled) return;
      renderFrame();
      if (isPlaying && !cancelled) {
        rafRef.current = requestAnimationFrame(tick);
      }
    };

    // Paint synchronously on state transition (zero stale frame on Pause/Play toggle)
    renderFrame();
    if (isPlaying) {
      rafRef.current = requestAnimationFrame(tick);
    }

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafRef.current);
    };
  }, [
    activeChart,
    bpm,
    flushPreRollIfDue,
    isPlaying,
    mode,
    simfile.bpms,
    simfile.offset,
    simfile.stops,
    speed,
  ]);

  const startFromBeginning = async () => {
    const audio = audioRef.current;
    if (!audio) return;
    const intent = bumpPlayIntent();
    stopVolumeFade(true);
    clearPreRoll();
    clearSilentClock();
    audio.pause();
    resetAudioToStart(audio);
    resetSmoothAudioClock(clockRef.current, 0, performance.now(), false);
    resetGameForSeek(gameStateRef.current, 0);
    playPausedRef.current = false;
    setPlayPaused(false);
    setMobileOptionsSource(null);
    setHudAccuracyPct(null);
    setCurrentTime(0);
    lastUiTimeRef.current = 0;
    finishReporterRef.current.reset();
    setResultsSummary(null);
    releaseAllInputs(true);
    if (
      document.activeElement instanceof HTMLInputElement &&
      document.activeElement.type === "range"
    ) {
      document.activeElement.blur();
    }
    const startMuted =
      userMutePrefRef.current ??
      (modeRef.current === "watch" ? isMutedRef.current : false);
    const leadInSec = computeWebPlayLeadInSec(
      modeRef.current,
      activeLeadInRef.current,
    );
    beginPlaybackWithLeadIn(audio, leadInSec, intent, {
      muted: startMuted,
      fadeOnStart: false,
      autoplayFallback: modeRef.current === "watch" && startMuted,
      primeAudio: true,
      prepSec: computeWebPlayPrepSec(modeRef.current),
    });
  };

  const togglePlayback = async () => {
    const audio = audioRef.current;
    if (!audio) return;
    if (!isPlayingRef.current && !playPendingRef.current) {
      const effectiveCurTime = pendingAudioSeekRef.current ?? audio.currentTime;
      const atEnd =
        audio.ended ||
        (totalSec > 0 && effectiveCurTime >= totalSec - 0.1);
      if (resultsSummary || atEnd) {
        await startFromBeginning();
        return;
      }
      const intent = bumpPlayIntent();
      if (
        document.activeElement instanceof HTMLInputElement &&
        document.activeElement.type === "range"
      ) {
        document.activeElement.blur();
      }
      const wasPlayPaused = playPausedRef.current;
      stopVolumeFade(true);
      playPausedRef.current = false;
      setPlayPaused(false);
      setMobileOptionsSource(null);
      const targetMuted =
        userMutePrefRef.current ??
        (modeRef.current === "watch" ? isMutedRef.current : false);
      if (
        preRollRef.current.atRest &&
        (preRollRef.current.remainingSec > 0.02 ||
          preRollRef.current.prepSec > 0.02)
      ) {
        beginPlaybackWithLeadIn(audio, preRollRef.current.remainingSec, intent, {
          muted: targetMuted,
          fadeOnStart: false,
          autoplayFallback: modeRef.current === "watch" && targetMuted,
          primeAudio: true,
          prepSec: preRollRef.current.prepSec,
        });
        return;
      }
      if (modeRef.current === "play" && wasPlayPaused) {
        const resumeAt = resolveResumePositionSec(
          audio,
          pendingAudioSeekRef.current,
          lastUiTimeRef.current,
        );
        beginResumeCountdown(audio, resumeAt, intent, targetMuted);
        return;
      }
      if (needsAudioReload(audio)) {
        reloadAudio(audio);
      }
      configurePlaybackAudioSession();
      wantAudioPlayingRef.current = true;
      primingIntentRef.current = 0;
      applyMuted(targetMuted);
      playPendingRef.current = true;
      // Set optimistic playing state immediately so mobile Play/Pause buttons and the
      // Paused overlay never flicker back and forth while audio.play() starts up.
      isPlayingRef.current = true;
      setIsPlaying(true);
      try {
        await audio.play();
        if (!audio.muted) {
          audioGestureUnlockedRef.current = true;
        }
        if (!isMountedRef.current || playIntentRef.current !== intent) {
          if (!wantAudioPlayingRef.current && !audio.paused) {
            audio.pause();
          }
          return;
        }
        flushPendingAudioSeek(audio);
        isMutedRef.current = audio.muted;
        setIsMuted(audio.muted);
        isPlayingRef.current = true;
        setIsPlaying(true);
      } catch {
        if (!isMountedRef.current || playIntentRef.current !== intent) return;
        if (modeRef.current === "watch" && targetMuted) {
          engageSilentWatchFallback(
            audio,
            intent,
            pendingAudioSeekRef.current ??
              Math.max(audio.currentTime, lastUiTimeRef.current),
          );
          return;
        }
        wantAudioPlayingRef.current = false;
        isPlayingRef.current = false;
        setIsPlaying(false);
        releaseAllInputs();
        onStatusToastRef.current?.(
          audio.error
            ? "Audio failed to load. Please refresh the page."
            : "Click Play again to allow browser audio playback.",
        );
      } finally {
        if (playIntentRef.current === intent) {
          playPendingRef.current = false;
        }
      }
    } else {
      bumpPlayIntent();
      wantAudioPlayingRef.current = false;
      primingIntentRef.current = 0;
      stopVolumeFade(true);
      audio.muted = isMutedRef.current;
      if (preRollRef.current.active) {
        if (preRollRef.current.resumeAtSec !== null) {
          const resumeAt = preRollRef.current.resumeAtSec;
          clearPreRoll();
          seekAudioSafely(audio, resumeAt);
          resetSmoothAudioClock(
            clockRef.current,
            resumeAt,
            performance.now(),
            false,
          );
          lastUiTimeRef.current = resumeAt;
          setCurrentTime(resumeAt);
        } else {
          const elapsed = Math.max(
            0,
            (performance.now() - preRollRef.current.startPerfMs) / 1000,
          );
          const remainingRunway =
            elapsed < preRollRef.current.prepSec
              ? preRollRef.current.remainingSec
              : Math.max(0, -peekPlaybackTimeSec(performance.now()));
          parkAtStart(remainingRunway, computeWebPlayPrepSec(modeRef.current));
        }
      } else if (silentClockRef.current.active) {
        const nowMs = performance.now();
        const curT = readSilentClockSec(
          silentClockRef.current,
          nowMs,
          getLoopDurationSec(),
          modeRef.current === "watch",
        );
        stopSilentClock(silentClockRef.current);
        seekAudioSafely(audio, curT);
        resetSmoothAudioClock(clockRef.current, curT, nowMs, false);
        lastUiTimeRef.current = curT;
        setCurrentTime(curT);
      } else {
        const curT = peekPlaybackTimeSec(performance.now());
        if (curT >= 0) {
          lastUiTimeRef.current = curT;
          setCurrentTime(curT);
        }
      }
      audio.pause();
      isPlayingRef.current = false;
      setIsPlaying(false);
      if (modeRef.current === "play") {
        playPausedRef.current = true;
        setPlayPaused(true);
      }
      releaseAllInputs();
    }
  };

  togglePlaybackRef.current = togglePlayback;
  startFromBeginningRef.current = startFromBeginning;

  const toggleMute = () => {
    const nextMuted = !isMutedRef.current;
    applyMuted(nextMuted, true);
  };

  toggleMuteRef.current = toggleMute;

  const handleVolumeValue = (nextRaw: number) => {
    if (!Number.isFinite(nextRaw)) return;
    const next = Math.min(1, Math.max(0, nextRaw));
    stopVolumeFade(false);
    volumeRef.current = next;
    setVolume(next);
    if (next > 0) {
      lastNonZeroVolumeRef.current = next;
    }
    if (audioRef.current) {
      audioRef.current.volume = next;
    }
    if (next === 0) {
      applyMuted(true, true);
    } else if (isMutedRef.current) {
      applyMuted(false, true);
    }
  };

  const handleVolumeChange = (e: ChangeEvent<HTMLInputElement>) => {
    handleVolumeValue(Number.parseFloat(e.target.value));
  };

  useEffect(() => {
    if (mode === "play") {
      scrubCleanupRef.current?.();
      scrubCleanupRef.current = null;
      scrubbingTimeRef.current = null;
    }
  }, [mode]);

  const finishScrub = useCallback(() => {
    scrubCleanupRef.current?.();
    scrubCleanupRef.current = null;
    const target = scrubbingTimeRef.current;
    scrubbingTimeRef.current = null;
    if (target === null) return;
    const audio = audioRef.current;
    if (audio && modeRef.current !== "play") {
      if (silentClockRef.current.active) {
        startSilentClock(silentClockRef.current, target, performance.now());
      }
      seekAudioSafely(audio, target);
      resetSmoothAudioClock(
        clockRef.current,
        target,
        performance.now(),
        !audio.paused,
      );
      lastUiTimeRef.current = target;
      setCurrentTime(target);
      renderFrameRef.current();
    }
  }, [seekAudioSafely]);

  const handleSeekStart = useCallback(() => {
    if (modeRef.current === "play") return;
    scrubbingTimeRef.current = lastUiTimeRef.current;
    scrubCleanupRef.current?.();
    const onGlobalRelease = () => finishScrub();
    window.addEventListener("pointerup", onGlobalRelease);
    window.addEventListener("pointercancel", onGlobalRelease);
    window.addEventListener("blur", onGlobalRelease);
    scrubCleanupRef.current = () => {
      window.removeEventListener("pointerup", onGlobalRelease);
      window.removeEventListener("pointercancel", onGlobalRelease);
      window.removeEventListener("blur", onGlobalRelease);
    };
  }, [finishScrub]);

  const handleSeek = (e: ChangeEvent<HTMLInputElement>) => {
    if (modeRef.current === "play") return;
    const val = Number.parseFloat(e.target.value);
    const audio = audioRef.current;
    if (audio && Number.isFinite(val)) {
      const wasInPreRoll = preRollRef.current.active;
      const wasSilent = silentClockRef.current.active;
      const isDragging = scrubbingTimeRef.current !== null;
      clearPreRoll();
      if (isDragging) {
        scrubbingTimeRef.current = val;
      }
      if (wasSilent) {
        startSilentClock(silentClockRef.current, val, performance.now());
      }
      if (wasInPreRoll && needsAudioReload(audio)) {
        reloadAudio(audio);
      }
      // During active pointer drag, preview canvas smoothly at 60fps and commit the
      // audio range seek once on pointer release so rapid drags never abort 206 requests.
      if (!isDragging) {
        seekAudioSafely(audio, val);
      }
      resetSmoothAudioClock(
        clockRef.current,
        val,
        performance.now(),
        !audio.paused,
      );
      lastUiTimeRef.current = val;
      setCurrentTime(val);
      finishReporterRef.current.reset();
      setResultsSummary(null);
      releaseAllInputs();
      if (wasInPreRoll) {
        const intent = bumpPlayIntent();
        configurePlaybackAudioSession();
        wantAudioPlayingRef.current = true;
        primingIntentRef.current = 0;
        if (volumeAdjustableRef.current) {
          audio.volume = volumeRef.current;
        }
        audio.muted = isMutedRef.current;
        playPendingRef.current = true;
        void audio
          .play()
          .then(() => {
            if (!audio.muted) {
              audioGestureUnlockedRef.current = true;
            }
            if (!isMountedRef.current || playIntentRef.current !== intent) {
              if (!wantAudioPlayingRef.current && !audio.paused) {
                audio.pause();
              }
              return;
            }
            flushPendingAudioSeek(audio);
          })
          .catch(() => {
            if (!isMountedRef.current || playIntentRef.current !== intent) return;
            if (modeRef.current === "watch" && isMutedRef.current) {
              engageSilentWatchFallback(audio, intent, val);
              return;
            }
            wantAudioPlayingRef.current = false;
            isPlayingRef.current = false;
            setIsPlaying(false);
          })
          .finally(() => {
            if (playIntentRef.current === intent) {
              playPendingRef.current = false;
            }
          });
      }
      renderFrameRef.current();
    }
  };

  const handleDownloadZip = async () => {
    const customExport = onExportZipRef.current;
    if (customExport) {
      await runCustomExportZip(customExport, {
        isBusy: () => downloadingRef.current,
        setBusy: (busy) => {
          downloadingRef.current = busy;
          if (isMountedRef.current) {
            setDownloading(busy);
          }
        },
        onErrorToast: (msg) => onStatusToastRef.current?.(msg),
      });
      return;
    }
    if (downloadingRef.current) return;
    downloadingRef.current = true;
    setDownloading(true);
    try {
      const fetchOptionalBlob = async (url?: string): Promise<Blob | null> => {
        if (!url) return null;
        try {
          const res = await fetch(url);
          return res.ok ? await res.blob() : null;
        } catch {
          return null;
        }
      };
      const [data, resolvedBanner, resolvedBg, resolvedJacket] =
        await Promise.all([
          audioBlob
            ? Promise.resolve(audioBlob)
            : fetch(audioUrl).then((res) => {
                if (!res.ok)
                  throw new Error("Could not load the song audio. Please try again.");
                return res.blob();
              }),
          bannerData ? Promise.resolve(bannerData) : fetchOptionalBlob(bannerUrl),
          backgroundData
            ? Promise.resolve(backgroundData)
            : fetchOptionalBlob(backgroundUrl),
          jacketData ? Promise.resolve(jacketData) : fetchOptionalBlob(jacketUrl),
        ]);
      const resolvedJacketFilename =
        jacketFilename || (resolvedJacket ? "jacket.png" : undefined);
      const { buildStepManiaZip } = await import("./SmPackager");
      const { zipBlob, zipFilename } = await buildStepManiaZip({
        title,
        smText,
        audioData: data,
        audioFilename,
        bannerData: resolvedBanner,
        backgroundData: resolvedBg,
        jacketData: resolvedJacket,
        jacketFilename: resolvedJacketFilename,
      });
      const url = URL.createObjectURL(zipBlob);
      const a = document.createElement("a");
      a.href = url;
      a.download = zipFilename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
      onStatusToastRef.current?.(
        `Downloaded ${zipFilename}. Unzip into StepMania/Songs/`,
      );
    } catch (err) {
      onStatusToastRef.current?.(
        err instanceof Error ? err.message : "Could not package song folder.",
      );
    } finally {
      downloadingRef.current = false;
      setDownloading(false);
    }
  };

  const handleDownloadZipRef = useRef<() => Promise<void>>(handleDownloadZip);
  handleDownloadZipRef.current = handleDownloadZip;

  useEffect(() => {
    if (!downloadTriggerRef) return;
    downloadTriggerRef.current = () => {
      void handleDownloadZipRef.current();
    };
    return () => {
      downloadTriggerRef.current = null;
    };
  }, [downloadTriggerRef]);

  const onDownloadingChangeRef = useRef(onDownloadingChange);
  onDownloadingChangeRef.current = onDownloadingChange;

  useEffect(() => {
    onDownloadingChangeRef.current?.(downloading);
  }, [downloading]);

  useEffect(() => {
    return () => {
      onDownloadingChangeRef.current?.(false);
    };
  }, []);


  const handleSelectWatchMode = useCallback(() => {
    if (mode !== "watch") {
      const nextMuted = userMutePrefRef.current ?? true;
      const wasInPreRoll = preRollRef.current.active || preRollRef.current.atRest;
      clearPreRoll();
      applyMuted(nextMuted);
      setMode("watch");
      const audio = audioRef.current;
      if (audio && (!isPlayingRef.current || wasInPreRoll)) {
        const intent = bumpPlayIntent();
        if (audio.ended || wasInPreRoll) {
          resetAudioToStart(audio);
          setCurrentTime(0);
          lastUiTimeRef.current = 0;
          setResultsSummary(null);
        }
        void attemptAutoplay(audio, intent, nextMuted);
      }
    }
  }, [applyMuted, attemptAutoplay, bumpPlayIntent, clearPreRoll, mode, setMode]);

  const handleSelectPlayMode = useCallback(() => {
    if (mode !== "play") {
      bumpPlayIntent();
      wantAudioPlayingRef.current = false;
      primingIntentRef.current = 0;
      scrubCleanupRef.current?.();
      scrubCleanupRef.current = null;
      scrubbingTimeRef.current = null;
      stopVolumeFade(true);
      clearSilentClock();
      const audio = audioRef.current;
      if (audio) {
        audio.pause();
        resetAudioToStart(audio);
      }
      resetSmoothAudioClock(clockRef.current, 0, performance.now(), false);
      parkAtStart(activeLeadInRef.current, computeWebPlayPrepSec("play"));
      isPlayingRef.current = false;
      setIsPlaying(false);
      setCurrentTime(0);
      lastUiTimeRef.current = 0;
      finishReporterRef.current.reset();
      setResultsSummary(null);
      releaseAllInputs();
      resetGameForSeek(gameStateRef.current, 0);
      setMode("play");
    }
  }, [
    bumpPlayIntent,
    clearSilentClock,
    mode,
    parkAtStart,
    releaseAllInputs,
    setMode,
    stopVolumeFade,
  ]);

  const totalSec = duration > 0 ? duration : (activeChart?.durationSec ?? 0);
  totalSecRef.current = totalSec;
  const isTouchStage = isMobileViewport || isCoarsePointer;
  const mobilePlayStage = isTouchStage && mode === "play";
  mobilePlayStageRef.current = mobilePlayStage;
  const fullStageActive = mobilePlayStage || desktopFullStage;
  isTouchStageRef.current = isTouchStage;
  fullStageActiveRef.current = fullStageActive;

  const nextHigherChart = useMemo(() => {
    if (!activeChart) return null;
    const idx = simfile.charts.findIndex(
      (c) => c.difficulty === activeChart.difficulty,
    );
    if (idx < 0 || idx + 1 >= simfile.charts.length) return null;
    const next = simfile.charts[idx + 1];
    return { difficulty: next.difficulty, meter: next.meter };
  }, [activeChart, simfile.charts]);

  const nextTrackOption = useMemo(() => {
    if (!tracks || tracks.length <= 1 || !onSelectTrack) return null;
    const activeIdx = Math.max(
      0,
      tracks.findIndex((t) => t.id === activeTrackId),
    );
    const nextIdx = stepTrackIndex(activeIdx, 1, tracks.length);
    return nextIdx >= 0 ? tracks[nextIdx] : null;
  }, [activeTrackId, onSelectTrack, tracks]);

  useIsomorphicLayoutEffect(() => {
    const dur = totalSecRef.current;
    const ended = Boolean(audioRef.current?.ended);
    const rawT = peekPlaybackTimeSec(performance.now());
    const safeT = Number.isFinite(rawT) ? rawT : 0;
    const clamped = ended
      ? Math.max(1, dur)
      : Math.min(Math.max(0, safeT), Math.max(1, dur));
    const frac = ended
      ? 1
      : dur > 0
        ? Math.min(1, Math.max(0, safeT / dur))
        : 0;
    if (progressFillRef.current) {
      progressFillRef.current.style.transform = `scaleX(${frac})`;
    }
    if (seekInputRef.current && scrubbingTimeRef.current === null) {
      seekInputRef.current.value = String(clamped);
    }
  }, [fullStageActive, mode, peekPlaybackTimeSec, totalSec]);

  useEffect(() => {
    renderFrameRef.current();
  }, [audioOffsetMs, fullStageActive, isTouchStage, scrollDirection]);

  useEffect(() => {
    releaseAllInputs();
  }, [mobilePlayStage, releaseAllInputs]);

  useEffect(() => {
    onFullStageChange?.(fullStageActive);
  }, [fullStageActive, onFullStageChange]);

  useEffect(() => {
    if (!onStagePhaseChange) return;
    const phase =
      mode === "play" && resultsSummary
        ? "results"
        : isPlaying
          ? "playing"
          : mode === "play" && playPaused
            ? "paused"
            : "before";
    onStagePhaseChange(phase);
  }, [isPlaying, mode, onStagePhaseChange, playPaused, resultsSummary]);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      return;
    }
    const mqDesktopWidth = window.matchMedia("(min-width: 640px)");
    const mqCoarse = window.matchMedia("(pointer: coarse)");
    const sync = () => {
      const mobile = !mqDesktopWidth.matches;
      const coarse = mqCoarse.matches;
      isTouchStageRef.current = mobile || coarse;
      setIsMobileViewport(mobile);
      setIsCoarsePointer(coarse);
    };
    sync();
    mqDesktopWidth.addEventListener("change", sync);
    mqCoarse.addEventListener("change", sync);
    return () => {
      mqDesktopWidth.removeEventListener("change", sync);
      mqCoarse.removeEventListener("change", sync);
    };
  }, []);

  const exitFullStage = useCallback(() => {
    if (mobilePlayStage) {
      if (onExitPlayAlongRef.current) {
        bumpPlayIntent();
        wantAudioPlayingRef.current = false;
        primingIntentRef.current = 0;
        stopVolumeFade(true);
        clearPreRoll();
        clearSilentClock();
        audioRef.current?.pause();
        isPlayingRef.current = false;
        setIsPlaying(false);
        releaseAllInputs();
        onExitPlayAlongRef.current();
        return;
      }
      handleSelectWatchMode();
    } else {
      setDesktopFullStage(false);
      onExitPlayAlongRef.current?.();
    }
  }, [
    bumpPlayIntent,
    clearPreRoll,
    clearSilentClock,
    handleSelectWatchMode,
    mobilePlayStage,
    releaseAllInputs,
    stopVolumeFade,
  ]);

  const exitFullStageRef = useRef(exitFullStage);
  exitFullStageRef.current = exitFullStage;

  const exitResultsToStart = useCallback(
    (collapseFullStage = false) => {
      bumpPlayIntent();
      wantAudioPlayingRef.current = false;
      primingIntentRef.current = 0;
      stopVolumeFade(true);
      clearPreRoll();
      clearSilentClock();
      const audio = audioRef.current;
      if (audio) {
        audio.pause();
        resetAudioToStart(audio);
      }
      resetSmoothAudioClock(clockRef.current, 0, performance.now(), false);
      resetGameForSeek(gameStateRef.current, 0);
      parkAtStart(
        computeWebPlayLeadInSec("play", activeLeadInRef.current),
        computeWebPlayPrepSec("play"),
      );
      isPlayingRef.current = false;
      playPausedRef.current = false;
      setIsPlaying(false);
      setPlayPaused(false);
      setResultsSummary(null);
      setHudAccuracyPct(null);
      setCurrentTime(0);
      lastUiTimeRef.current = 0;
      finishReporterRef.current.reset();
      if (progressFillRef.current) {
        progressFillRef.current.style.transform = "scaleX(0)";
      }
      if (seekInputRef.current) {
        seekInputRef.current.value = "0";
      }
      releaseAllInputs();
      renderFrameRef.current();
      if (collapseFullStage) {
        if (mobilePlayStageRef.current) {
          exitFullStageRef.current();
        } else {
          setDesktopFullStage(false);
        }
      }
    },
    [
      bumpPlayIntent,
      clearPreRoll,
      clearSilentClock,
      parkAtStart,
      releaseAllInputs,
      stopVolumeFade,
    ],
  );
  const exitResultsToStartRef = useRef(exitResultsToStart);
  exitResultsToStartRef.current = exitResultsToStart;

  const handleAudioEndedRef = useRef<() => void>(() => {});
  handleAudioEndedRef.current = () => {
    if (modeRef.current === "watch") {
      const audio = audioRef.current;
      if (audio) {
        // Safari / mobile HTTP 206 safety net: seamlessly restart loop if `ended` fires
        const intent = bumpPlayIntent();
        clearPreRoll();
        clearSilentClock();
        resetAudioToStart(audio);
        resetSmoothAudioClock(
          clockRef.current,
          0,
          performance.now(),
          false,
        );
        lastUiTimeRef.current = 0;
        setCurrentTime(0);
        void attemptAutoplay(audio, intent, isMutedRef.current);
        return;
      }
    }
    if (modeRef.current === "play") {
      if (resultsSummaryRef.current) {
        return;
      }
      if (!isPlayingRef.current && !audioRef.current?.ended) {
        return;
      }
    }
    wantAudioPlayingRef.current = false;
    clearPreRoll();
    clearSilentClock();
    if (modeRef.current === "play") {
      const audioDur =
        audioRef.current?.duration &&
        Number.isFinite(audioRef.current.duration)
          ? audioRef.current.duration
          : totalSec;
      resetSmoothAudioClock(
        clockRef.current,
        audioDur,
        performance.now(),
        false,
      );
      lastUiTimeRef.current = audioDur;
      setCurrentTime(audioDur);
      finalizeGame(
        gameStateRef.current,
        Math.max(
          0,
          applyAudioOffsetSec(audioDur, audioOffsetMsRef.current),
        ),
        performance.now(),
      );
      releaseAllInputs(true);
      isPlayingRef.current = false;
      playPausedRef.current = false;
      setIsPlaying(false);
      setPlayPaused(false);
      renderFrameRef.current();
      if (progressFillRef.current) {
        progressFillRef.current.style.transform = "scaleX(1)";
      }
      const summary = summarizeGame(gameStateRef.current);
      if (summary.judgedCount > 0) {
        resultsSummaryRef.current = summary;
        setResultsSummary(summary);
        finishReporterRef.current.emit(
          summary,
          {
            difficulty: activeDiffRef.current,
            speed: speedRef.current,
          },
          onFinishResultRef.current,
        );
      } else {
        exitResultsToStartRef.current(false);
      }
    } else {
      isPlayingRef.current = false;
      playPausedRef.current = false;
      setIsPlaying(false);
      setPlayPaused(false);
      releaseAllInputs();
    }
  };

  useEffect(() => {
    if (!fullStageActive) {
      if (wasFullStageRef.current) {
        wasFullStageRef.current = false;
        const focusTarget = resolveExitFullStageFocusTarget(modeRef.current);
        const nextFocusEl =
          focusTarget === "stage-root"
            ? stageRootRef.current
            : playModeBtnRef.current;
        if (
          nextFocusEl &&
          nextFocusEl.isConnected &&
          (focusTarget === "stage-root" || nextFocusEl.offsetParent !== null)
        ) {
          nextFocusEl.focus({ preventScroll: true });
        }
      }
      return;
    }
    wasFullStageRef.current = true;
    stageRootRef.current?.focus({ preventScroll: true });

    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    // Occlude background page siblings (header, footer, hero, sidebar) from
    // assistive tech and pointer/focus while the full-screen stage dialog is open,
    // without silencing live toast regions or occluding portaled modals/tooltips.
    const SKIP_TAGS = new Set(["SCRIPT", "STYLE", "TEMPLATE", "LINK", "NOSCRIPT"]);
    const isExemptSibling = (el: HTMLElement): boolean => {
      if (SKIP_TAGS.has(el.tagName)) return true;
      const role = el.getAttribute("role");
      if (
        role === "status" ||
        role === "alert" ||
        role === "dialog" ||
        role === "alertdialog" ||
        el.hasAttribute("aria-live") ||
        el.getAttribute("aria-modal") === "true" ||
        el.classList.contains("sc-tooltip")
      ) {
        return true;
      }
      return Boolean(
        el.querySelector(
          '[aria-live], [role="status"], [role="alert"], [aria-modal="true"]',
        ),
      );
    };
    const occludedSiblings: Array<{
      el: HTMLElement;
      prevInertAttr: string | null;
      prevAriaHidden: string | null;
    }> = [];
    let curNode: HTMLElement | null = stageRootRef.current;
    while (curNode && curNode.parentElement && curNode !== document.body) {
      for (const child of Array.from(curNode.parentElement.children)) {
        if (
          child !== curNode &&
          child instanceof HTMLElement &&
          !isExemptSibling(child)
        ) {
          occludedSiblings.push({
            el: child,
            prevInertAttr: child.getAttribute("inert"),
            prevAriaHidden: child.getAttribute("aria-hidden"),
          });
          if ("inert" in child) child.inert = true;
          child.setAttribute("inert", "");
          child.setAttribute("aria-hidden", "true");
        }
      }
      curNode = curNode.parentElement;
    }

    const onStageKeyDown = (e: KeyboardEvent) => {
      if (e.code === "Escape") {
        if (e.defaultPrevented || e.repeat || e.metaKey || e.ctrlKey || e.altKey) {
          return;
        }
        // Exit Full-Screen on Esc in Watch mode or when parked at Before (0:00);
        // active Play / Pause / Results / Mobile Options handle Esc directly.
        if (mobileOptionsSourceRef.current !== null) return;
        if (modeRef.current === "watch" && desktopFullStageRef.current) {
          e.preventDefault();
          setDesktopFullStage(false);
          return;
        }
        if (
          !isPlayingRef.current &&
          !playPausedRef.current &&
          !resultsSummaryRef.current
        ) {
          e.preventDefault();
          if (mobilePlayStageRef.current) {
            exitFullStageRef.current();
          } else {
            setDesktopFullStage(false);
          }
        }
        return;
      }
      if (e.key === "Tab" && stageRootRef.current) {
        const trapRoot =
          stageRootRef.current.querySelector<HTMLElement>('[aria-modal="true"]') ??
          stageRootRef.current;
        const focusables = Array.from(
          trapRoot.querySelectorAll<HTMLElement>(
            'button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])',
          ),
        ).filter((el) => el.offsetParent !== null);
        if (focusables.length === 0) {
          e.preventDefault();
          return;
        }
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        const active = document.activeElement as HTMLElement | null;
        if (e.shiftKey) {
          if (
            !active ||
            active === trapRoot ||
            active === first ||
            !trapRoot.contains(active)
          ) {
            e.preventDefault();
            last.focus();
          }
        } else if (
          !active ||
          active === last ||
          !trapRoot.contains(active)
        ) {
          e.preventDefault();
          first.focus();
        }
      }
    };

    window.addEventListener("keydown", onStageKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      for (const { el, prevInertAttr, prevAriaHidden } of occludedSiblings) {
        if (prevInertAttr === null) {
          if ("inert" in el) el.inert = false;
          el.removeAttribute("inert");
        } else {
          if ("inert" in el) el.inert = true;
          el.setAttribute("inert", prevInertAttr);
        }
        if (prevAriaHidden === null) {
          el.removeAttribute("aria-hidden");
        } else {
          el.setAttribute("aria-hidden", prevAriaHidden);
        }
      }
      window.removeEventListener("keydown", onStageKeyDown);
    };
  }, [fullStageActive]);

  const showDesktopFullZen =
    !mobilePlayStage &&
    desktopFullStage &&
    mode === "play" &&
    (isPlaying || playPaused) &&
    !resultsSummary;
  const showDesktopFullChrome =
    !mobilePlayStage &&
    desktopFullStage &&
    (mode === "watch" || (!isPlaying && !playPaused && !resultsSummary));
  const showMobileBefore =
    mobilePlayStage && !isPlaying && !playPaused && !resultsSummary;
  const showMobileZenHud =
    mobilePlayStage && (isPlaying || playPaused) && !resultsSummary;
  const showZenHud = showMobileZenHud || showDesktopFullZen;
  const showInlineResults = Boolean(
    resultsSummary && mode === "play" && !fullStageActive,
  );
  const showTransportRail =
    (!fullStageActive && !showInlineResults) || showDesktopFullChrome;
  const hasInnerModal =
    (showMobileBefore && mobileOptionsSource === null) ||
    (mobilePlayStage &&
      !resultsSummary &&
      (mobileOptionsSource !== null || playPaused)) ||
    (!mobilePlayStage &&
      desktopFullStage &&
      mode === "play" &&
      playPaused &&
      !resultsSummary) ||
    Boolean(resultsSummary && mode === "play" && fullStageActive);
  const diffChoices = useMemo(
    () =>
      simfile.charts.map((c) => ({
        difficulty: c.difficulty,
        meter: c.meter,
      })),
    [simfile.charts],
  );

  useEffect(() => {
    if (fullStageActive || mode === "play") {
      closeMobilePreview();
      void Promise.all([
        lazyDesktopFullPauseOverlay.load(),
        lazyDesktopInlinePauseCard.load(),
        lazyMobileBeforeOverlay.load(),
        lazyMobilePauseOptionsOverlay.load(),
        lazyChartResultsOverlay.load(),
      ]).catch(() => {});
    }
  }, [fullStageActive, mode, closeMobilePreview]);

  return (
    <div
      ref={stageRootRef}
      role={fullStageActive && !hasInnerModal ? "dialog" : undefined}
      aria-modal={fullStageActive && !hasInnerModal ? true : undefined}
      aria-label={fullStageActive ? `${title} Play Along stage` : undefined}
      data-play-escape-active={
        mode === "play" &&
        (isPlaying ||
          playPaused ||
          Boolean(resultsSummary) ||
          mobileOptionsSource !== null)
          ? "true"
          : undefined
      }
      tabIndex={-1}
      className={
        fullStageActive
          ? "fixed inset-0 z-50 flex flex-col bg-[#06080C] h-[100dvh] w-full overscroll-none select-none focus:outline-none"
          : "flex-1 min-h-0 flex flex-col gap-2.5 focus:outline-none"
      }
    >
      <audio
        ref={audioRef}
        src={audioUrl}
        loop={mode === "watch"}
        preload="auto"
        // eslint-disable-next-line react/no-unknown-property -- iOS Safari inline media hint
        playsInline
        className="hidden"
        onLoadedMetadata={(e) => {
          if (volumeAdjustableRef.current) {
            e.currentTarget.volume = volumeRef.current;
          }
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) setDuration(d);
          flushPendingAudioSeek(e.currentTarget);
        }}
        onLoadedData={(e) => {
          flushPendingAudioSeek(e.currentTarget);
        }}
        onCanPlay={(e) => {
          flushPendingAudioSeek(e.currentTarget);
        }}
        onCanPlayThrough={(e) => {
          flushPendingAudioSeek(e.currentTarget);
        }}
        onProgress={(e) => {
          if (pendingAudioSeekRef.current !== null) {
            flushPendingAudioSeek(e.currentTarget);
          }
        }}
        onError={(e) => {
          if (!audioUrl || primingIntentRef.current !== 0) return;
          if (!e.currentTarget.error) return;
          playPendingRef.current = false;
          clearPreRoll();
          clearSilentClock();
          isPlayingRef.current = false;
          setIsPlaying(false);
          onStatusToastRef.current?.(
            "Could not stream this song's audio. Try another track or retry.",
          );
        }}
        onPlaying={(e) => {
          if (primingIntentRef.current !== 0 || e.currentTarget.paused) return;
          suppressPrimePauseUntilMsRef.current = 0;
          flushPendingAudioSeek(e.currentTarget);
          if (
            !preRollRef.current.active &&
            !silentClockRef.current.active &&
            pendingAudioSeekRef.current === null
          ) {
            const cur = e.currentTarget.currentTime;
            if (
              !clockRef.current.wasPlaying ||
              Math.abs(clockRef.current.smoothedTime - cur) > 0.15
            ) {
              resetSmoothAudioClock(clockRef.current, cur, performance.now(), true);
            }
          }
        }}
        onPlay={(e) => {
          if (primingIntentRef.current !== 0 || e.currentTarget.paused) return;
          if (silentClockRef.current.active) {
            stopSilentClock(silentClockRef.current);
            const cur = e.currentTarget.currentTime;
            resetSmoothAudioClock(
              clockRef.current,
              cur,
              performance.now(),
              true,
            );
          }
          isPlayingRef.current = true;
          setIsPlaying(true);
          isMutedRef.current = e.currentTarget.muted;
          setIsMuted(e.currentTarget.muted);
          finishReporterRef.current.reset();
          setResultsSummary(null);
        }}
        onPause={(e) => {
          if (suppressPrimePauseUntilMsRef.current > 0) {
            const withinWindow =
              performance.now() <= suppressPrimePauseUntilMsRef.current;
            suppressPrimePauseUntilMsRef.current = 0;
            if (withinWindow) return;
          }
          if (
            shouldIgnoreAudioPauseEvent({
              playPending: playPendingRef.current,
              primingIntent: primingIntentRef.current,
              preRollActive: preRollRef.current.active,
              silentClockActive: silentClockRef.current.active,
              audioPaused: e.currentTarget.paused,
              audioEnded: e.currentTarget.ended,
            })
          ) {
            return;
          }
          const wasActivePlay =
            isPlayingRef.current && modeRef.current === "play";
          isPlayingRef.current = false;
          setIsPlaying(false);
          if (wasActivePlay && !playPausedRef.current) {
            playPausedRef.current = true;
            setPlayPaused(true);
          }
          releaseAllInputs();
        }}
        onEnded={() => {
          handleAudioEndedRef.current();
        }}
      />

      {showZenHud ? (
        <MobilePlayTopBar
          title={title}
          activeDifficulty={activeChart?.difficulty}
          meter={activeChart?.meter}
          accuracyPct={hudAccuracyPct}
          currentTime={currentTime}
          totalSec={totalSec}
          progressFillRef={progressFillRef}
          isDesktop={!mobilePlayStage}
          onPause={() => void togglePlayback()}
        />
      ) : (!fullStageActive && !showInlineResults) || showDesktopFullChrome ? (
        <div
          className={
            showDesktopFullChrome
              ? "px-3 sm:px-4 py-2 border-b border-white/[0.08] bg-[#080B12] shrink-0 flex flex-wrap sm:flex-nowrap items-center justify-between gap-x-3 gap-y-2"
              : compactMobileWeb
                ? "hidden sm:block"
                : ""
          }
        >
          {showDesktopFullChrome &&
            (tracks && tracks.length > 1 && onSelectTrack ? (
              <TrackSwitcherMenu
                tracks={tracks}
                activeTrackId={activeTrackId}
                isPlaying={isPlaying}
                midRun={false}
                onSelectTrack={onSelectTrack}
              />
            ) : (
              <div className="inline-flex items-center gap-2 min-w-0 max-w-[280px] shrink">
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                  className="shrink-0 text-[#94A3B8]"
                >
                  <path d="M9 18V5l12-2v13" />
                  <circle cx="6" cy="18" r="3" />
                  <circle cx="18" cy="16" r="3" />
                </svg>
                <span className="text-sm font-semibold text-[#F8FAFC] truncate">
                  {title}
                </span>
              </div>
            ))}
          <div className={showDesktopFullChrome ? "w-full sm:w-auto sm:flex-1 min-w-0" : ""}>
            <ChartControlsBar
              charts={simfile.charts}
              activeDifficulty={activeChart?.difficulty}
              speed={speed}
              scrollDirection={scrollDirection}
              mode={mode}
              isPlaying={isPlaying}
              midRun={mode === "play" && (isPlaying || playPaused)}
              inFullStage={showDesktopFullChrome}
              currentTime={currentTime}
              playModeBtnRef={playModeBtnRef}
              fullStageBtnRef={fullStageBtnRef}
              onSelectDifficulty={(diff) => handleSelectDifficulty(diff, false)}
              onStepSpeed={(delta) => setSpeed((s) => clampSpeed(s + delta))}
              onToggleScrollDirection={handleToggleScrollDirection}
              onSelectWatchMode={handleSelectWatchMode}
              onSelectPlayMode={handleSelectPlayMode}
              onPauseInline={() => void togglePlayback()}
              onRestart={() => void startFromBeginning()}
              onEnterFullStage={() => setDesktopFullStage(true)}
              onExitFullStage={() => setDesktopFullStage(false)}
            />
          </div>
        </div>
      ) : null}

      {/* Consolidated <640px Homepage Preview Options & Export Popover */}
      {compactMobileWeb && !fullStageActive && !showInlineResults && (
        <MobilePreviewOptionsPopover
          open={mobilePreviewOpen}
          id={mobileOptionsMenuId ?? "mobile-preview-options"}
          triggerRef={mobileOptionsTriggerRef}
          charts={diffChoices}
          activeDifficulty={activeChart?.difficulty}
          speed={speed}
          scrollDirection={scrollDirection}
          downloading={downloading}
          exportLabel={mobileExportLabel}
          onClose={closeMobilePreview}
          onSelectDifficulty={(diff) => handleSelectDifficulty(diff, false)}
          onStepSpeed={(delta) => setSpeed((s) => clampSpeed(s + delta))}
          onSetDirection={(dir) => {
            scrollDirectionRef.current = dir;
            writeStoredScrollDirection(dir);
            setScrollDirection(dir);
          }}
          onDownloadZip={handleDownloadZip}
        />
      )}

      {/* 4-Panel Scrolling Arrow Canvas + Context-Native Overlays */}
      <div
        ref={canvasContainerRef}
        className={
          fullStageActive
            ? "relative flex-1 min-h-0 overflow-hidden bg-[#06080C]"
            : `relative rounded-xl overflow-hidden border border-white/[0.08] bg-[#06080C] transition-[height] duration-300 ease-out motion-reduce:transition-none ${
                inlineLayout === "studio"
                  ? "flex-1 min-h-[220px] xl:min-h-[320px]"
                  : showInlineResults
                    ? "h-[430px] sm:h-[598px]"
                    : mode === "play"
                      ? "h-[340px] sm:h-[500px]"
                      : "h-[340px]"
              }`
        }
      >
        {!fullStageActive && (
          <div className="pointer-events-none absolute inset-x-3 sm:inset-x-3.5 top-2 z-10 flex flex-wrap items-center justify-between gap-2">
            <div className="min-w-0 flex items-center gap-1.5 text-xs sc-mono text-[#94A3B8] px-2 py-0.5 rounded-md bg-[#06080C]/75">
              <span className="text-[#CBD5E1] font-medium whitespace-nowrap">
                {Math.round(bpm)} BPM
              </span>
              {activeChart && (
                <>
                  <span aria-hidden="true" className="text-[#475569]">
                    ·
                  </span>
                  {compactMobileWeb && (
                    <span className="sm:hidden inline-flex items-center gap-1.5 whitespace-nowrap">
                      <span
                        className={`w-2 h-2 rounded-full shrink-0 ${DIFF_DOT_COLORS[activeChart.difficulty]}`}
                        aria-hidden="true"
                      />
                      <span
                        className={`font-sans font-semibold ${DIFF_TONAL_TEXT[activeChart.difficulty]}`}
                      >
                        {activeChart.difficulty}
                      </span>
                    </span>
                  )}
                  <span className="text-[#94A3B8] whitespace-nowrap">
                    Lv {activeChart.meter}
                  </span>
                </>
              )}
            </div>
            {!compactMobileWeb && (
              <div
                className="pointer-events-auto ml-auto sm:hidden inline-flex items-center h-[38px] rounded-lg bg-[#090C12]/90 border border-white/[0.14] text-xs sc-mono overflow-hidden shrink-0"
                role="group"
                aria-label="Scroll speed"
              >
                <button
                  type="button"
                  disabled={speed <= MIN_SPEED}
                  onClick={() => setSpeed((s) => clampSpeed(s - SPEED_STEP))}
                  aria-label="Decrease scroll speed"
                  className="min-w-[36px] min-h-[36px] h-full px-1.5 rounded-l-lg text-[#CBD5E1] active:bg-[#161D2E] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                >
                  −
                </button>
                <span
                  aria-live="polite"
                  className="w-10 text-center text-[#F8FAFC] font-semibold select-none"
                >
                  {formatSpeed(speed)}
                </span>
                <button
                  type="button"
                  disabled={speed >= MAX_SPEED}
                  onClick={() => setSpeed((s) => clampSpeed(s + SPEED_STEP))}
                  aria-label="Increase scroll speed"
                  className="min-w-[36px] min-h-[36px] h-full px-1.5 rounded-r-lg text-[#CBD5E1] active:bg-[#161D2E] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                >
                  +
                </button>
              </div>
            )}
          </div>
        )}
        <canvas
          ref={canvasRef}
          onContextMenu={(e) => {
            if (canAcceptPlayLaneInput(mode, isPlaying)) e.preventDefault();
          }}
          onPointerDown={(e) => {
            if (!canAcceptPlayLaneInput(modeRef.current, isPlayingRef.current)) {
              return;
            }
            // Touch is handled by the non-passive native touchstart listener above
            if (
              e.pointerType === "touch" &&
              (sawCanvasNativeTouchRef.current || "ontouchstart" in window)
            ) {
              return;
            }
            if (e.pointerType === "mouse" && e.button !== 0) return;
            e.preventDefault();
            try {
              e.currentTarget.setPointerCapture(e.pointerId);
            } catch {
              // Pointer capture unavailable on synthetic events
            }
            const col = mapCanvasClientXToLane(e.clientX);
            canvasPointersRef.current.set(e.pointerId, col);
            pressInput(col, `cvs:${e.pointerId}`);
          }}
          onPointerUp={(e) => {
            if (
              e.pointerType === "touch" &&
              (sawCanvasNativeTouchRef.current || "ontouchstart" in window)
            ) {
              return;
            }
            const col = canvasPointersRef.current.get(e.pointerId);
            if (col === undefined) return;
            canvasPointersRef.current.delete(e.pointerId);
            releaseInput(col, `cvs:${e.pointerId}`);
          }}
          onPointerCancel={(e) => {
            if (
              e.pointerType === "touch" &&
              (sawCanvasNativeTouchRef.current || "ontouchstart" in window)
            ) {
              return;
            }
            const col = canvasPointersRef.current.get(e.pointerId);
            if (col === undefined) return;
            canvasPointersRef.current.delete(e.pointerId);
            releaseInput(col, `cvs:${e.pointerId}`);
          }}
          onLostPointerCapture={(e) => {
            if (
              e.pointerType === "touch" &&
              (sawCanvasNativeTouchRef.current || "ontouchstart" in window)
            ) {
              return;
            }
            const col = canvasPointersRef.current.get(e.pointerId);
            if (col === undefined) return;
            canvasPointersRef.current.delete(e.pointerId);
            releaseInput(col, `cvs:${e.pointerId}`);
          }}
          className={`w-full h-full block ${
            canAcceptPlayLaneInput(mode, isPlaying)
              ? "sc-touch-pad cursor-pointer"
              : fullStageActive
                ? "sc-touch-pad"
                : ""
          }`}
          aria-label="4-panel scrolling dance chart studio"
        />

        {mode === "watch" && (
          <div className="pointer-events-none absolute inset-x-2.5 sm:inset-x-3 bottom-2.5 sm:bottom-3 z-10 flex flex-wrap items-center justify-between gap-2">
            {isPlaying && isMuted && (
              <button
                type="button"
                aria-label="Tap for sound"
                onClick={(e) => {
                  e.currentTarget.blur();
                  applyMuted(false, true);
                }}
                className="pointer-events-auto max-w-full min-h-[44px] sm:min-h-0 px-3 sm:px-2.5 py-2 sm:py-1.5 rounded-xl sm:rounded-lg bg-[#090C12]/90 border border-white/[0.16] text-[#F8FAFC] hover:border-white/30 text-xs font-semibold shadow-lg inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                  <line x1="23" y1="9" x2="17" y2="15" />
                  <line x1="17" y1="9" x2="23" y2="15" />
                </svg>
                {compactMobileWeb ? (
                  <span>Tap for sound</span>
                ) : (
                  <>
                    <span className="hidden min-[340px]:inline">Tap for sound</span>
                    <span className="min-[340px]:hidden">Sound</span>
                  </>
                )}
              </button>
            )}

            <button
              type="button"
              onClick={(e) => {
                e.currentTarget.blur();
                handleSelectPlayMode();
              }}
              className={`pointer-events-auto ml-auto max-w-full min-h-[44px] sm:min-h-0 px-3.5 py-2 rounded-xl text-xs font-semibold focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                compactMobileWeb ? "hidden sm:inline-flex" : "inline-flex"
              } items-center gap-1.5 whitespace-nowrap cursor-pointer ${
                (primaryCtaYields && !desktopFullStage) || !isPlaying
                  ? "bg-[#1E293B] border border-white/[0.2] text-[#F8FAFC] hover:bg-[#26354D]"
                  : "btn-accent shadow-[0_8px_24px_rgba(37,99,235,0.4)] focus-visible:ring-offset-1 focus-visible:ring-offset-[#06080C]"
              }`}
            >
              <svg
                width="13"
                height="13"
                viewBox="0 0 24 24"
                fill="currentColor"
                aria-hidden="true"
                className="shrink-0"
              >
                <polygon points="12 2 16.5 7.5 7.5 7.5" />
                <polygon points="12 22 16.5 16.5 7.5 16.5" />
                <polygon points="2 12 7.5 7.5 7.5 16.5" />
                <polygon points="22 12 16.5 7.5 16.5 16.5" />
              </svg>
              <span>Play along</span>
            </button>
          </div>
        )}

        {mode === "play" &&
          isPlaying &&
          countdownStep !== null &&
          !resultsSummary && (
            <div
              aria-live="assertive"
              className="pointer-events-none absolute inset-0 z-10 flex flex-col items-center justify-center bg-[#06080C]/35"
            >
              <span className="text-sm font-semibold tracking-wide text-[#7DD3FC] drop-shadow-[0_2px_8px_rgba(6,8,12,0.9)]">
                {countdownLabel}
              </span>
              <span className="mt-1 text-[72px] sm:text-[88px] font-black leading-none text-[#F8FAFC] sc-mono tabular-nums drop-shadow-[0_0_24px_rgba(56,189,248,0.8)]">
                {countdownStep}
              </span>
            </div>
          )}

        {/* Desktop Before Start (compact centered Play [Space] over empty 0:00 track — no Ready Card or difficulty wall) */}
        {!isPlaying &&
          !playPaused &&
          !resultsSummary &&
          !showMobileBefore && (
            <div
              className={`pointer-events-none absolute inset-x-0 top-9 ${
                mode === "watch" ? "bottom-14" : "bottom-2"
              } z-10 ${
                compactMobileWeb && mode === "watch" ? "hidden sm:flex" : "flex"
              } items-center justify-center px-3 bg-[radial-gradient(closest-side,rgba(6,8,12,0.58),transparent_85%)]`}
            >
              <button
                type="button"
                onClick={(e) => {
                  e.currentTarget.blur();
                  void togglePlayback();
                }}
                aria-label={
                  mode === "play"
                    ? "Play"
                    : currentTime <= 0.25
                      ? "Preview song"
                      : "Resume song"
                }
                className={`pointer-events-auto min-h-[48px] px-7 py-3 rounded-2xl text-sm font-bold inline-flex items-center gap-2.5 cursor-pointer whitespace-nowrap transition shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                  primaryCtaYields && !desktopFullStage
                    ? "bg-[#1E293B] border border-white/[0.22] text-[#F8FAFC]"
                    : "btn-accent ring-1 ring-[#7DD3FC]/35 shadow-[0_12px_32px_rgba(37,99,235,0.48)] text-white focus-visible:ring-offset-1 focus-visible:ring-offset-[#06080C]"
                }`}
              >
                <svg
                  width="15"
                  height="15"
                  viewBox="0 0 24 24"
                  fill="currentColor"
                  aria-hidden="true"
                  className="shrink-0"
                >
                  <polygon points="6 4 20 12 6 20 6 4" />
                </svg>
                <span>
                  {mode === "play"
                    ? "Play"
                    : currentTime <= 0.25
                      ? "Watch"
                      : "Resume"}
                </span>
                <kbd className="hidden sm:inline-block px-1.5 py-0.5 rounded bg-black/28 text-xs sc-mono text-[#E2E8F0] font-semibold leading-none">
                  Space
                </kbd>
              </button>
            </div>
          )}

        {/* Desktop Inline Pause: canvas-scoped scrim + compact Paused card (live top bar & bottom Volume stay clickable!) */}
        {mode === "play" &&
          playPaused &&
          !resultsSummary &&
          !fullStageActive && (
            <LazyChunkBoundary
              label="pause overlay"
              variant="overlay"
              onRetry={() => lazyDesktopInlinePauseCard.reset()}
              onDismiss={() => void togglePlayback()}
            >
              <Suspense
                fallback={
                  <div
                    role="status"
                    aria-label="Loading pause menu"
                    className="absolute inset-0 z-20 bg-[#06080C]/82"
                  />
                }
              >
                <DesktopInlinePauseCard
                  currentTime={currentTime}
                  totalSec={totalSec}
                  onResume={() => void togglePlayback()}
                  onRestart={() => void startFromBeginning()}
                  onEnterFullScreen={() => setDesktopFullStage(true)}
                />
              </Suspense>
            </LazyChunkBoundary>
          )}

        {/* Inline Results (Desktop Web inside StudioWidget / Desktop Studio inside Right Stage) */}
        {showInlineResults && resultsSummary && (
          <LazyChunkBoundary
            label="results view"
            variant="overlay"
            onRetry={() => lazyChartResultsOverlay.reset()}
            onDismiss={() => exitResultsToStart(false)}
          >
            <Suspense
              fallback={
                <div
                  role="status"
                  aria-label="Loading results"
                  className="absolute inset-0 z-20 bg-[#06080C] flex items-center justify-center"
                >
                  <span
                    aria-hidden="true"
                    className="w-6 h-6 rounded-full border-2 border-[#38BDF8]/30 border-t-[#38BDF8] animate-spin"
                  />
                </div>
              }
            >
              <ChartResultsOverlay
                title={title}
                difficulty={activeChart?.difficulty}
                meter={activeChart?.meter}
                resultsSummary={resultsSummary}
                downloading={downloading}
                fullStage={false}
                compactInline={inlineLayout === "web"}
                hideExport={hideDesktopExport}
                exportTitle={
                  mobileExportLabel?.includes(".sm")
                    ? "Export StepMania chart (.sm)"
                    : undefined
                }
                isMobile={isTouchStage}
                exitLabel="Back"
                availableDifficulties={diffChoices}
                nextDifficulty={nextHigherChart}
                nextTrackTitle={nextTrackOption?.title ?? null}
                onExit={() => exitResultsToStart(false)}
                onEnterFullScreen={() => setDesktopFullStage(true)}
                onPlayAgain={() => void startFromBeginning()}
                onDownloadZip={handleDownloadZip}
                onSelectNextDifficulty={(diff) => handleSelectDifficulty(diff, true)}
                onSelectNextTrack={
                  nextTrackOption && onSelectTrack
                    ? () => onSelectTrack(nextTrackOption.id)
                    : undefined
                }
              />
            </Suspense>
          </LazyChunkBoundary>
        )}
      </div>

      {/* Full-Viewport Overlays for Mobile Web & Desktop Full-Screen (cover Zen HUD cleanly) */}
      {showMobileBefore && activeChart && mobileOptionsSource === null && (
        <LazyChunkBoundary
          label="ready screen"
          variant="overlay"
          onRetry={() => lazyMobileBeforeOverlay.reset()}
          onDismiss={exitFullStage}
        >
          <Suspense
            fallback={
              <div
                role="status"
                aria-label="Loading ready screen"
                className="absolute inset-0 z-30 bg-[#06080C]/82"
              />
            }
          >
            <MobileBeforeOverlay
              title={title}
              bpm={bpm}
              totalSec={totalSec}
              charts={diffChoices}
              activeDifficulty={activeChart.difficulty}
              speed={speed}
              scrollDirection={scrollDirection}
              isMuted={isMuted}
              onBack={exitFullStage}
              onSelectDifficulty={(diff) => handleSelectDifficulty(diff, false)}
              onPlay={() => void togglePlayback()}
              onOpenOptions={() => setMobileOptionsSource("before")}
            />
          </Suspense>
        </LazyChunkBoundary>
      )}

      {mobilePlayStage &&
        activeChart &&
        !resultsSummary &&
        (mobileOptionsSource !== null || playPaused) && (
          <LazyChunkBoundary
            label="pause menu"
            variant="overlay"
            onRetry={() => lazyMobilePauseOptionsOverlay.reset()}
            onDismiss={exitFullStage}
          >
            <Suspense
              fallback={
                <div
                  role="status"
                  aria-label="Loading pause menu"
                  className="absolute inset-0 z-30 bg-[#06080C]/82"
                />
              }
            >
              <MobilePauseOptionsOverlay
                mode={mobileOptionsSource !== null ? "options" : "pause"}
                source={mobileOptionsSource ?? "pause"}
                title={title}
                charts={diffChoices}
                activeDifficulty={activeChart.difficulty}
                meter={activeChart.meter}
                tracks={tracks}
                activeTrackId={activeTrackId}
                speed={speed}
                scrollDirection={scrollDirection}
                isMuted={isMuted}
                onResume={() => void togglePlayback()}
                onRestart={() => void startFromBeginning()}
                onBackToSongs={exitFullStage}
                onOpenOptions={() => setMobileOptionsSource("pause")}
                onCloseOptions={() => setMobileOptionsSource(null)}
                onStepSpeed={(delta) => setSpeed((s) => clampSpeed(s + delta))}
                onSetDirection={(dir) => {
                  scrollDirectionRef.current = dir;
                  writeStoredScrollDirection(dir);
                  setScrollDirection(dir);
                }}
                onSetMuted={(m) => applyMuted(m, true)}
                onCommitChanges={({ difficulty: nextDiff, trackId, shouldRestartPlay }) => {
                  setMobileOptionsSource(null);
                  const songChanged = Boolean(
                    trackId && trackId !== activeTrackId && onSelectTrack,
                  );
                  const diffChanged = nextDiff !== activeChart.difficulty;
                  if (songChanged && trackId && onSelectTrack) {
                    configurePlaybackAudioSession();
                    // On strict iOS Safari (!volumeAdjustable), changing <audio src> in useEffect
                    // drops gesture unlock, so park cleanly at 0:00 Ready Card instead of failing play().
                    pendingAutoStartRef.current =
                      shouldRestartPlay && volumeAdjustableRef.current
                        ? { expectedTrackId: trackId }
                        : null;
                    if (diffChanged) {
                      setSelectedDiff(nextDiff);
                    }
                    onSelectTrack(trackId);
                    return;
                  }
                  if (diffChanged) {
                    handleSelectDifficulty(nextDiff, shouldRestartPlay);
                    return;
                  }
                  if (mobileOptionsSource === "pause") {
                    void togglePlayback();
                  }
                }}
              />
            </Suspense>
          </LazyChunkBoundary>
        )}

      {/* Full-Screen Desktop 2-Column Landscape Pause & settings */}
      {!mobilePlayStage &&
        desktopFullStage &&
        mode === "play" &&
        playPaused &&
        !resultsSummary &&
        activeChart && (
          <LazyChunkBoundary
            label="pause menu"
            variant="overlay"
            onRetry={() => lazyDesktopFullPauseOverlay.reset()}
            onDismiss={() => setDesktopFullStage(false)}
          >
            <Suspense
              fallback={
                <div
                  role="status"
                  aria-label="Loading pause menu"
                  className="absolute inset-0 z-30 bg-[#06080C]/82"
                />
              }
            >
              <DesktopFullPauseOverlay
                title={title}
                charts={diffChoices}
                activeDifficulty={activeChart.difficulty}
                meter={activeChart.meter}
                tracks={tracks}
                activeTrackId={activeTrackId}
                speed={speed}
                scrollDirection={scrollDirection}
                isMuted={isMuted}
                volume={volume}
                volumeAdjustable={volumeAdjustable}
                onResume={() => void togglePlayback()}
                onRestart={() => void startFromBeginning()}
                onExitFullHeight={() => setDesktopFullStage(false)}
                onStepSpeed={(delta) => setSpeed((s) => clampSpeed(s + delta))}
                onSetDirection={(dir) => {
                  scrollDirectionRef.current = dir;
                  writeStoredScrollDirection(dir);
                  setScrollDirection(dir);
                }}
                onToggleMute={toggleMute}
                onVolumeChange={handleVolumeValue}
                onApplyRestart={({ difficulty: nextDiff, trackId }) => {
                  const songChanged = Boolean(
                    trackId && trackId !== activeTrackId && onSelectTrack,
                  );
                  const diffChanged = nextDiff !== activeChart.difficulty;
                  if (songChanged && trackId && onSelectTrack) {
                    configurePlaybackAudioSession();
                    pendingAutoStartRef.current = volumeAdjustableRef.current
                      ? { expectedTrackId: trackId }
                      : null;
                    if (diffChanged) {
                      setSelectedDiff(nextDiff);
                    }
                    onSelectTrack(trackId);
                    return;
                  }
                  if (diffChanged) {
                    handleSelectDifficulty(nextDiff, true);
                    return;
                  }
                  void startFromBeginning();
                }}
              />
            </Suspense>
          </LazyChunkBoundary>
        )}

      {/* Full-Screen Results (Mobile Web Play Along & Desktop Full-Screen) */}
      {resultsSummary && mode === "play" && fullStageActive && (
        <LazyChunkBoundary
          label="results view"
          variant="overlay"
          onRetry={() => lazyChartResultsOverlay.reset()}
          onDismiss={() => exitResultsToStart(mobilePlayStage)}
        >
          <Suspense
            fallback={
              <div
                role="status"
                aria-label="Loading results"
                className="absolute inset-0 z-40 bg-[#06080C] flex items-center justify-center"
              >
                <span
                  aria-hidden="true"
                  className="w-6 h-6 rounded-full border-2 border-[#38BDF8]/30 border-t-[#38BDF8] animate-spin"
                />
              </div>
            }
          >
            <ChartResultsOverlay
              title={title}
              difficulty={activeChart?.difficulty}
              meter={activeChart?.meter}
              resultsSummary={resultsSummary}
              downloading={downloading}
              fullStage={true}
              compactInline={false}
              exportTitle={
                mobileExportLabel?.includes(".sm")
                  ? "Export StepMania chart (.sm)"
                  : undefined
              }
              isMobile={mobilePlayStage}
              exitLabel={mobilePlayStage ? "Exit Play Along" : "Back"}
              availableDifficulties={diffChoices}
              nextDifficulty={nextHigherChart}
              nextTrackTitle={nextTrackOption?.title ?? null}
              onExit={() => exitResultsToStart(mobilePlayStage)}
              onExitFullHeight={
                !mobilePlayStage ? () => setDesktopFullStage(false) : undefined
              }
              onPlayAgain={() => void startFromBeginning()}
              onDownloadZip={handleDownloadZip}
              onSelectNextDifficulty={(diff) => handleSelectDifficulty(diff, true)}
              onSelectNextTrack={
                nextTrackOption && onSelectTrack
                  ? () => onSelectTrack(nextTrackOption.id)
                  : undefined
              }
            />
          </Suspense>
        </LazyChunkBoundary>
      )}

      {showTransportRail && (
        <div className={showDesktopFullChrome ? "px-4 py-2 border-t border-white/[0.08] bg-[#080B12] shrink-0" : ""}>
          <ChartTransportRail
            mode={mode}
            isPlaying={isPlaying}
            isMuted={isMuted}
            volume={volume}
            volumeAdjustable={volumeAdjustable}
            currentTime={currentTime}
            totalSec={totalSec}
            progressFillRef={progressFillRef}
            seekInputRef={seekInputRef}
            downloading={downloading}
            hideDesktopExport={hideDesktopExport || showDesktopFullChrome}
            hideMobileExport={compactMobileWeb && hideDesktopExport}
            onMobilePlay={
              compactMobileWeb && mode === "watch"
                ? handleSelectPlayMode
                : undefined
            }
            onTogglePlayback={() => void togglePlayback()}
            onSeekStart={handleSeekStart}
            onSeek={handleSeek}
            onSeekEnd={finishScrub}
            onToggleMute={toggleMute}
            onVolumeChange={handleVolumeChange}
            onDownloadZip={handleDownloadZip}
          />
        </div>
      )}
    </div>
  );
}
